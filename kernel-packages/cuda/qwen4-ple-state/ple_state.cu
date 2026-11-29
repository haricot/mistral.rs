#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// All pointer arguments are individual typed tensors. Packed sequence
// metadata is [slots | starts | lengths] for ragged, slots only for rect.
// GPU metadata is checked before dereferencing any derived index.
constexpr uint32_t PAD=0xffffffffu;
constexpr int MAX_NGRAM=8, MAX_HEADS=64, MAX_STATE=16;
struct Layout {
    const uint32_t *meta;
    const int32_t *seq;
    const int32_t *local;
    uint32_t tokens, seqs, qlen, pool;
};
template<bool Ragged>
__device__ bool sequence(const Layout& l,uint32_t s,uint32_t& start,uint32_t& len){
    if(s>=l.seqs)return false;
    if(Ragged){
        start=l.meta[uint64_t(l.seqs)+s];
        len=l.meta[uint64_t(l.seqs)*2+s];
    }else{
        const uint64_t a=uint64_t(s)*l.qlen;
        if(a>l.tokens)return false;
        start=uint32_t(a);len=l.qlen;
    }
    return start<=l.tokens&&len<=l.tokens-start;
}
template<bool Ragged>
__device__ bool token(const Layout& l,uint32_t t,uint32_t& s,uint32_t& local){
    if(t>=l.tokens)return false;
    if(Ragged){
        if(l.seq[t]<0||l.local[t]<0)return false;
        s=uint32_t(l.seq[t]);local=uint32_t(l.local[t]);
    }else{
        if(!l.qlen)return false;
        s=t/l.qlen;local=t%l.qlen;
    }
    uint32_t a,n;
    return sequence<Ragged>(l,s,a,n)&&local<n&&a+local==t;
}
__device__ bool valid_slot(const Layout& l,uint32_t slot){
    return slot!=PAD&&slot<l.pool;
}
// No duplicate writers: malformed repeated live slots leave the state intact.
// The hybrid-cache allocator is expected to provide unique live slots.
__device__ bool unique_slot(const Layout& l,uint32_t s,uint32_t slot){
    if(!valid_slot(l,slot))return false;
    for(uint32_t i=0;i<l.seqs;++i)if(i!=s&&l.meta[i]==slot)return false;
    return true;
}
template<class T> __device__ __forceinline__ float f(T v){return static_cast<float>(v);}
template<class T> __device__ __forceinline__ T cast(float v){return static_cast<T>(v);}
template<> __device__ __forceinline__ __half cast<__half>(float v){return __float2half_rn(v);}
template<> __device__ __forceinline__ __nv_bfloat16 cast<__nv_bfloat16>(float v){return __float2bfloat16_rn(v);}

template<bool Ragged>
__device__ void hash_body(const uint32_t *tokens,const float *history,const int64_t *params,
    int64_t *out,const Layout& l,uint32_t hist_len,uint32_t ngram,uint32_t hpn,uint32_t heads,uint32_t eos){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=l.tokens)return;
    const uint32_t t=uint32_t(i);
    const int64_t *vocab=params+MAX_NGRAM,*offsets=vocab+MAX_HEADS;
    int64_t *row=out+i*heads;
    uint32_t seq,local;
    if(!token<Ragged>(l,t,seq,local)){
        for(uint32_t h=0;h<heads;++h)row[h]=offsets[h];
        return;
    }
    const uint32_t slot=l.meta[seq];
    uint64_t ctx[MAX_NGRAM];ctx[0]=tokens[t];
    bool cut=false;
    for(uint32_t s=1;s<ngram;++s){
        const int64_t j=int64_t(local)-s;
        uint32_t tok=eos;
        bool none=false;
        if(j>=0)tok=tokens[t-s];
        else{
            const int64_t h=int64_t(hist_len)+j;
            if(h<0||!valid_slot(l,slot))none=true;
            else{
                const float stored=history[uint64_t(slot)*hist_len+h];
                if(!(stored>=1.f&&stored<4294967296.f))none=true;
                else tok=uint32_t(stored)-1u;
            }
        }
        cut=cut||none||tok==eos;ctx[s]=cut?eos:tok;
    }
    uint64_t mixed=ctx[0]*uint64_t(params[0]);
    for(uint32_t n=2;n<=ngram;++n){
        mixed^=ctx[n-1]*uint64_t(params[n-1]);
        const uint32_t base=(n-2)*hpn;
        for(uint32_t g=0;g<hpn;++g){
            const uint32_t h=base+g;
            const uint64_t v=uint64_t(vocab[h]);
            row[h]=v?int64_t(mixed%v+uint64_t(offsets[h])):offsets[h];
        }
    }
}
template<bool Ragged>
__device__ void history_body(const uint32_t *tokens,float *history,const Layout& l,uint32_t hist_len){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=l.seqs)return;
    const uint32_t s=uint32_t(i),slot=l.meta[s];uint32_t start,len;
    if(!sequence<Ragged>(l,s,start,len)||!len||!unique_slot(l,s,slot))return;
    float *h=history+uint64_t(slot)*hist_len;
    float next[MAX_NGRAM];
    for(uint32_t j=0;j<hist_len;++j){
        const uint64_t e=uint64_t(len)+j;
        next[j]=e<hist_len?h[e]:float(tokens[uint64_t(start)+e-hist_len])+1.f;
    }
    for(uint32_t j=0;j<hist_len;++j)h[j]=next[j];
}
template<class T,bool Ragged>
__device__ void conv_body(const T *normed,const T *gated,const T *residual,const T *weight,
    const T *state,T *out,const Layout& l,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=uint64_t(l.tokens)*channels)return;
    const uint32_t t=i/channels,c=i%channels;
    uint32_t seq,local;
    if(!token<Ragged>(l,t,seq,local)){out[i]=residual[i];return;}
    const uint32_t slot=l.meta[seq];
    float acc=0.f;
    for(uint32_t k=0;k<kernel;++k){
        const int64_t j=int64_t(local)-int64_t(kernel-1-k)*dilation;
        float x=0.f;
        if(j>=0)x=f(normed[uint64_t(t-(local-uint32_t(j)))*channels+c]);
        else if(valid_slot(l,slot)&&int64_t(state_len)+j>=0)
            x=f(state[(uint64_t(slot)*channels+c)*state_len+int64_t(state_len)+j]);
        acc=fmaf(f(weight[uint64_t(c)*kernel+k]),x,acc);
    }
    out[i]=cast<T>(f(residual[i])+f(gated[i])+acc*(1.f/(1.f+__expf(-acc))));
}
template<class T,bool Ragged>
__device__ void conv_update_body(const T *normed,T *state,const Layout& l,uint32_t channels,uint32_t state_len){
    const uint32_t seq=blockIdx.x;
    if(seq>=l.seqs)return;
    __shared__ uint32_t start,len,slot,valid;
    if(threadIdx.x==0){
        slot=l.meta[seq];
        uint32_t a=0,n=0;
        valid=sequence<Ragged>(l,seq,a,n)&&n&&unique_slot(l,seq,slot);
        start=a;len=n;
    }
    __syncthreads();
    if(!valid)return;
    for(uint32_t c=threadIdx.x;c<channels;c+=blockDim.x){
        T *dst=state+(uint64_t(slot)*channels+c)*state_len;
        float next[MAX_STATE];
        for(uint32_t j=0;j<state_len;++j){
            const uint64_t e=uint64_t(len)+j;
            next[j]=e<state_len?f(dst[e]):f(normed[(uint64_t(start)+e-state_len)*channels+c]);
        }
        for(uint32_t j=0;j<state_len;++j)dst[j]=cast<T>(next[j]);
    }
}

extern "C" __global__ void dkr_qwen4_ple_hash_rect(const uint32_t *tokens,const float *history,const int64_t *params,const uint32_t *meta,int64_t *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t hist_len,uint32_t ngram,uint32_t hpn,uint32_t heads,uint32_t eos){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    hash_body<false>(tokens,history,params,out,l,hist_len,ngram,hpn,heads,eos);
}
extern "C" __global__ void dkr_qwen4_ple_history_rect(const uint32_t *tokens,const uint32_t *meta,float *history,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t hist_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    history_body<false>(tokens,history,l,hist_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_rect_f16(const __half *normed,const __half *gated,const __half *residual,const __half *weight,const __half *state,const uint32_t *meta,__half *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_body<__half,false>(normed,gated,residual,weight,state,out,l,channels,kernel,dilation,state_len);
}
extern "C" __global__ void dkr_qwen4_ple_conv_update_rect_f16(const __half *normed,const uint32_t *meta,__half *state,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_update_body<__half,false>(normed,state,l,channels,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_rect_bf16(const __nv_bfloat16 *normed,const __nv_bfloat16 *gated,const __nv_bfloat16 *residual,const __nv_bfloat16 *weight,const __nv_bfloat16 *state,const uint32_t *meta,__nv_bfloat16 *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_body<__nv_bfloat16,false>(normed,gated,residual,weight,state,out,l,channels,kernel,dilation,state_len);
}
extern "C" __global__ void dkr_qwen4_ple_conv_update_rect_bf16(const __nv_bfloat16 *normed,const uint32_t *meta,__nv_bfloat16 *state,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_update_body<__nv_bfloat16,false>(normed,state,l,channels,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_rect_f32(const float *normed,const float *gated,const float *residual,const float *weight,const float *state,const uint32_t *meta,float *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_body<float,false>(normed,gated,residual,weight,state,out,l,channels,kernel,dilation,state_len);
}
extern "C" __global__ void dkr_qwen4_ple_conv_update_rect_f32(const float *normed,const uint32_t *meta,float *state,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_update_body<float,false>(normed,state,l,channels,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_hash_ragged(const uint32_t *tokens,const float *history,const int64_t *params,const uint32_t *meta,const int32_t *seq,const int32_t *local,int64_t *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t hist_len,uint32_t ngram,uint32_t hpn,uint32_t heads,uint32_t eos){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    hash_body<true>(tokens,history,params,out,l,hist_len,ngram,hpn,heads,eos);
}
extern "C" __global__ void dkr_qwen4_ple_history_ragged(const uint32_t *tokens,const uint32_t *meta,float *history,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t hist_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    history_body<true>(tokens,history,l,hist_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_ragged_f16(const __half *normed,const __half *gated,const __half *residual,const __half *weight,const __half *state,const uint32_t *meta,const int32_t *seq,const int32_t *local,__half *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    conv_body<__half,true>(normed,gated,residual,weight,state,out,l,channels,kernel,dilation,state_len);
}
extern "C" __global__ void dkr_qwen4_ple_conv_update_ragged_f16(const __half *normed,const uint32_t *meta,__half *state,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_update_body<__half,true>(normed,state,l,channels,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_ragged_bf16(const __nv_bfloat16 *normed,const __nv_bfloat16 *gated,const __nv_bfloat16 *residual,const __nv_bfloat16 *weight,const __nv_bfloat16 *state,const uint32_t *meta,const int32_t *seq,const int32_t *local,__nv_bfloat16 *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    conv_body<__nv_bfloat16,true>(normed,gated,residual,weight,state,out,l,channels,kernel,dilation,state_len);
}
extern "C" __global__ void dkr_qwen4_ple_conv_update_ragged_bf16(const __nv_bfloat16 *normed,const uint32_t *meta,__nv_bfloat16 *state,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_update_body<__nv_bfloat16,true>(normed,state,l,channels,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_ragged_f32(const float *normed,const float *gated,const float *residual,const float *weight,const float *state,const uint32_t *meta,const int32_t *seq,const int32_t *local,float *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    conv_body<float,true>(normed,gated,residual,weight,state,out,l,channels,kernel,dilation,state_len);
}
extern "C" __global__ void dkr_qwen4_ple_conv_update_ragged_f32(const float *normed,const uint32_t *meta,float *state,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_update_body<float,true>(normed,state,l,channels,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_stateless_rect_f16(const __half *normed,const __half *gated,const __half *residual,const __half *weight,const uint32_t *meta,__half *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_body<__half,false>(normed,gated,residual,weight,nullptr,out,l,channels,kernel,dilation,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_stateless_rect_bf16(const __nv_bfloat16 *normed,const __nv_bfloat16 *gated,const __nv_bfloat16 *residual,const __nv_bfloat16 *weight,const uint32_t *meta,__nv_bfloat16 *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_body<__nv_bfloat16,false>(normed,gated,residual,weight,nullptr,out,l,channels,kernel,dilation,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_stateless_rect_f32(const float *normed,const float *gated,const float *residual,const float *weight,const uint32_t *meta,float *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,nullptr,nullptr,tokens_n,seqs,qlen,pool};
    conv_body<float,false>(normed,gated,residual,weight,nullptr,out,l,channels,kernel,dilation,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_stateless_ragged_f16(const __half *normed,const __half *gated,const __half *residual,const __half *weight,const uint32_t *meta,const int32_t *seq,const int32_t *local,__half *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    conv_body<__half,true>(normed,gated,residual,weight,nullptr,out,l,channels,kernel,dilation,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_stateless_ragged_bf16(const __nv_bfloat16 *normed,const __nv_bfloat16 *gated,const __nv_bfloat16 *residual,const __nv_bfloat16 *weight,const uint32_t *meta,const int32_t *seq,const int32_t *local,__nv_bfloat16 *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    conv_body<__nv_bfloat16,true>(normed,gated,residual,weight,nullptr,out,l,channels,kernel,dilation,state_len);
}

extern "C" __global__ void dkr_qwen4_ple_conv_stateless_ragged_f32(const float *normed,const float *gated,const float *residual,const float *weight,const uint32_t *meta,const int32_t *seq,const int32_t *local,float *out,uint32_t tokens_n,uint32_t seqs,uint32_t qlen,uint32_t pool,uint32_t channels,uint32_t kernel,uint32_t dilation,uint32_t state_len){
    Layout l{meta,seq,local,tokens_n,seqs,qlen,pool};
    conv_body<float,true>(normed,gated,residual,weight,nullptr,out,l,channels,kernel,dilation,state_len);
}
