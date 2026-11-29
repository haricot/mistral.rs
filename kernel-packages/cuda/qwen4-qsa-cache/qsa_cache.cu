#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Keys in the bounded open-address table are physical rows + 1 in the high
// 32 bits; low bits saturate at 2. Zero is the empty entry. No pool-sized scratch.
__device__ uint32_t bucket(uint32_t key,uint32_t mask){
    return (key*2654435761u)&mask;
}
__device__ bool valid(int64_t x,uint32_t limit){return x>=0&&uint64_t(x)<limit;}
extern "C" __global__ void dkr_qsa_claim(const int64_t *routes,int64_t *claims,
    uint32_t tokens,uint32_t limit,uint32_t capacity){
    const uint64_t t=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(t>=tokens||!valid(routes[t],limit))return;
    const uint32_t key=uint32_t(routes[t])+1,mask=capacity-1;
    const unsigned long long first=(uint64_t(key)<<32)|1ull;
    const unsigned long long duplicate=first+1ull;
    auto *table=reinterpret_cast<unsigned long long*>(claims);
    uint32_t b=bucket(key,mask);
    for(uint32_t i=0;i<capacity;++i,b=(b+1)&mask){
        const unsigned long long old=atomicCAS(table+b,0ull,first);
        if(old==0ull)return;
        if(uint32_t(old>>32)==key){
            atomicCAS(table+b,first,duplicate);
            return;
        }
    }
}
__device__ bool unique(const int64_t *claims,int64_t row,uint32_t capacity){
    const uint32_t key=uint32_t(row)+1,mask=capacity-1;
    uint32_t b=bucket(key,mask);
    for(uint32_t i=0;i<capacity;++i,b=(b+1)&mask){
        const uint64_t entry=uint64_t(claims[b]);
        if(!entry)return false;
        if(uint32_t(entry>>32)==key)return uint32_t(entry)==1;
    }
    return false;
}
template<bool Ragged>
__device__ void resolve(const uint32_t *tables,const uint32_t *kv,
    const int32_t *seq,const int32_t *local,const int32_t *starts,const int32_t *lengths,
    int64_t *routes,uint32_t tokens,uint32_t seqs,uint32_t qlen,uint32_t table_width,
    uint32_t page_size,uint32_t ratio,uint32_t aux_rows,uint32_t key_rows){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=tokens)return;
    routes[i]=-1;
    uint32_t s,l,start,n;
    if(Ragged){
        if(seq[i]<0||local[i]<0)return;
        s=uint32_t(seq[i]);l=uint32_t(local[i]);
        if(s>=seqs||starts[s]<0||lengths[s]<0)return;
        start=uint32_t(starts[s]);n=uint32_t(lengths[s]);
    }else{
        s=uint32_t(i)/qlen;l=uint32_t(i)%qlen;
        if(s>=seqs)return;
        start=s*qlen;n=qlen;
    }
    if(start>tokens||n>tokens-start||l>=n||uint64_t(start)+l!=i||kv[s]<n||
       kv[s]>0x7fffffffu||uint64_t(kv[s])>uint64_t(table_width)*page_size)return;
    const uint64_t end=uint64_t(kv[s])-n+l+1;
    if(end<ratio||end%ratio)return;
    const uint64_t pos=end-ratio,page=pos/page_size,offset=pos%page_size;
    if(page>=table_width||offset+ratio>page_size)return;
    const uint32_t physical=tables[uint64_t(s)*table_width+page];
    const uint64_t first=uint64_t(physical)*page_size+offset;
    // The compressed group is wholly within this page because ratio divides
    // page_size. Validate before narrowing to an I64 physical row.
    if(first>=aux_rows||ratio>uint64_t(aux_rows)-first||first%ratio||first/ratio>=key_rows)return;
    routes[i]=int64_t(first);
}
extern "C" __global__ void dkr_qsa_resolve_rect(const uint32_t *tables,const uint32_t *kv,
    int64_t *routes,uint32_t tokens,uint32_t seqs,uint32_t qlen,uint32_t table_width,
    uint32_t page_size,uint32_t ratio,uint32_t aux_rows,uint32_t key_rows){
    resolve<false>(tables,kv,nullptr,nullptr,nullptr,nullptr,routes,tokens,seqs,qlen,table_width,page_size,ratio,aux_rows,key_rows);
}
extern "C" __global__ void dkr_qsa_resolve_ragged(const uint32_t *tables,const uint32_t *kv,
    const int32_t *seq,const int32_t *local,const int32_t *starts,const int32_t *lengths,
    int64_t *routes,uint32_t tokens,uint32_t seqs,uint32_t qlen,uint32_t table_width,
    uint32_t page_size,uint32_t ratio,uint32_t aux_rows,uint32_t key_rows){
    resolve<true>(tables,kv,seq,local,starts,lengths,routes,tokens,seqs,qlen,table_width,page_size,ratio,aux_rows,key_rows);
}
template<class T> __device__ __forceinline__ float f(T v){return static_cast<float>(v);}
template<class T> __device__ __forceinline__ T cast(float v);
template<> __device__ __forceinline__ __half cast<__half>(float v){return __float2half_rn(v);}
template<> __device__ __forceinline__ __nv_bfloat16 cast<__nv_bfloat16>(float v){return __float2bfloat16_rn(v);}
template<class T>
__device__ void write_aux(const T *packed,const int64_t *slots,const int64_t *claims,T *aux,
    uint32_t tokens,uint32_t aux_rows,uint32_t width,uint32_t capacity){
    const uint32_t t=blockIdx.x;
    if(t>=tokens)return;
    const int64_t slot=slots[t];
    if(!valid(slot,aux_rows)||!unique(claims,slot,capacity))return;
    for(uint32_t d=threadIdx.x;d<width;d+=blockDim.x)
        aux[uint64_t(slot)*width+d]=packed[uint64_t(t)*width+d];
}
template<class T>
__device__ void finalize(const T *aux,const int64_t *routes,const float *weight,const int64_t *claims,T *keys,
    uint32_t tokens,uint32_t aux_rows,uint32_t key_rows,uint32_t ratio,uint32_t half_rot,uint32_t width,uint32_t capacity,float eps){
    const uint64_t t=uint64_t(blockIdx.x)*8+(threadIdx.x>>5);
    const uint32_t lane=threadIdx.x&31;
    if(t>=tokens)return;
    const int64_t first=routes[t];
    if(!valid(first,aux_rows)||uint64_t(first)%ratio||ratio>uint64_t(aux_rows)-first||
       uint64_t(first)/ratio>=key_rows||!unique(claims,first,capacity))return;
    float v[4]={0.f,0.f,0.f,0.f};
    for(uint32_t m=0;m<ratio;++m){
        const T *src=aux+(uint64_t(first)+m)*width;
        #pragma unroll
        for(int i=0;i<4;++i)v[i]+=f(src[lane*4+i]);
    }
    float ss=0.f;
    #pragma unroll
    for(int i=0;i<4;++i){
        v[i]=f(cast<T>(v[i]/float(ratio)));
        ss=fmaf(v[i],v[i],ss);
    }
    for(int o=16;o>0;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);
    const float inv=rsqrtf(ss/128.f+eps);
    #pragma unroll
    for(int i=0;i<4;++i)v[i]=f(cast<T>(v[i]*inv*weight[lane*4+i]));
    const T *cs=aux+uint64_t(first)*width+128;
    const T *sn=cs+half_rot;
    T *dst=keys+(uint64_t(first)/ratio)*128;
    #pragma unroll
    for(int i=0;i<4;++i){
        const uint32_t d=lane*4+i;
        // half_rot divisible by 4, <=64; warp partners are valid even outside
        // the rotated prefix. All lanes participate in every shuffle.
        const uint32_t partner_lane=(d<half_rot?lane+half_rot/4:lane+32-half_rot/4)&31;
        const float partner=__shfl_sync(0xffffffffu,v[i],partner_lane);
        float out=v[i];
        if(d<half_rot)out=v[i]*f(cs[d])-partner*f(sn[d]);
        else if(d<2*half_rot)out=v[i]*f(cs[d-half_rot])+partner*f(sn[d-half_rot]);
        dst[d]=cast<T>(out);
    }
}

extern "C" __global__ void dkr_qsa_aux_write_f16(const __half *packed,const int64_t *slots,const int64_t *claims,__half *aux,uint32_t tokens,uint32_t aux_rows,uint32_t width,uint32_t capacity){
    write_aux(packed,slots,claims,aux,tokens,aux_rows,width,capacity);
}
extern "C" __global__ void dkr_qsa_finalize_f16(const __half *aux,const int64_t *routes,const float *weight,const int64_t *claims,__half *keys,uint32_t tokens,uint32_t aux_rows,uint32_t key_rows,uint32_t ratio,uint32_t half_rot,uint32_t width,uint32_t capacity,float eps){
    finalize(aux,routes,weight,claims,keys,tokens,aux_rows,key_rows,ratio,half_rot,width,capacity,eps);
}

extern "C" __global__ void dkr_qsa_aux_write_bf16(const __nv_bfloat16 *packed,const int64_t *slots,const int64_t *claims,__nv_bfloat16 *aux,uint32_t tokens,uint32_t aux_rows,uint32_t width,uint32_t capacity){
    write_aux(packed,slots,claims,aux,tokens,aux_rows,width,capacity);
}
extern "C" __global__ void dkr_qsa_finalize_bf16(const __nv_bfloat16 *aux,const int64_t *routes,const float *weight,const int64_t *claims,__nv_bfloat16 *keys,uint32_t tokens,uint32_t aux_rows,uint32_t key_rows,uint32_t ratio,uint32_t half_rot,uint32_t width,uint32_t capacity,float eps){
    finalize(aux,routes,weight,claims,keys,tokens,aux_rows,key_rows,ratio,half_rot,width,capacity,eps);
}
