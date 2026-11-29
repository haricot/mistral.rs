#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// One typed input allocation per launch, disjoint columns of a fresh output.
// No device pointer table, no host pointer-array ABI.
template<class T,bool Gather>
__device__ void pack(const T *input,const uint32_t *indices,T *out,
    uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,
    uint32_t offset,uint32_t start){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=uint64_t(rows)*width)return;
    const uint32_t r=i/width,c=i%width;
    const uint64_t source=Gather?uint64_t(indices[r]):uint64_t(start)+r;
    out[uint64_t(r)*out_width+offset+c]=source<source_rows?input[source*width+c]:static_cast<T>(NAN);
}
template<class T> __device__ __forceinline__ T cast(float x){return static_cast<T>(x);}
template<> __device__ __forceinline__ __half cast<__half>(float x){return __float2half_rn(x);}
template<> __device__ __forceinline__ __nv_bfloat16 cast<__nv_bfloat16>(float x){return __float2bfloat16_rn(x);}

// Historical layer-specific RMS weights and rounded normalization before
// partial NeoX rotary; positions index the original RoPE tables.
template<class T>
__device__ void keys(const T *input,const T *weights,const T *cos,const T *sin,
    const uint32_t *positions,T *out,uint32_t heads,uint32_t rows,
    uint32_t head_dim,uint32_t rot_dim,uint32_t rope_rows,float eps){
    __shared__ float sum[256];
    const uint64_t row=blockIdx.x,base=row*head_dim;
    const uint32_t token=row%rows,layer=row/rows/heads,tid=threadIdx.x;
    const uint32_t pos=positions[token];
    // Fail safely for corrupted GPU positions: no table access out of bounds.
    // The production caller validates the position range before upload.
    if(pos>=rope_rows){
        for(uint64_t j=tid;j<head_dim;j+=blockDim.x)out[base+j]=cast<T>(NAN);
        return;
    }
    float acc=0.f;
    for(uint64_t j=tid;j<head_dim;j+=blockDim.x){
        float v=static_cast<float>(input[base+j]);acc+=v*v;
    }
    sum[tid]=acc;__syncthreads();
    for(uint32_t s=128;s>0;s/=2){
        if(tid<s)sum[tid]+=sum[tid+s];
        __syncthreads();
    }
    const float inv=rsqrtf(sum[0]/float(head_dim)+eps);
    const T *w=weights+uint64_t(layer)*head_dim;
    const uint64_t rope=uint64_t(pos)*rot_dim;
    for(uint64_t j=tid;j<rot_dim;j+=blockDim.x){
        const uint64_t k=j+rot_dim;
        const float x=static_cast<float>(cast<T>(static_cast<float>(input[base+j])*inv*static_cast<float>(w[j])));
        const float y=static_cast<float>(cast<T>(static_cast<float>(input[base+k])*inv*static_cast<float>(w[k])));
        const float c=static_cast<float>(cos[rope+j]),s=static_cast<float>(sin[rope+j]);
        out[base+j]=cast<T>(x*c-y*s);out[base+k]=cast<T>(y*c+x*s);
    }
    for(uint64_t j=uint64_t(rot_dim)*2+tid;j<head_dim;j+=blockDim.x)
        out[base+j]=cast<T>(static_cast<float>(input[base+j])*inv*static_cast<float>(w[j]));
}

extern "C" __global__ void dkr_dflash_pack_range_f16(const __half *input,__half *out,uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,uint32_t offset,uint32_t start){
    pack<__half,false>(input,nullptr,out,source_rows,rows,width,out_width,offset,start);
}
extern "C" __global__ void dkr_dflash_pack_gather_f16(const __half *input,const uint32_t *indices,__half *out,uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,uint32_t offset){
    pack<__half,true>(input,indices,out,source_rows,rows,width,out_width,offset,0);
}
extern "C" __global__ void dkr_dflash_context_keys_f16(const __half *input,const __half *weights,const __half *cos,const __half *sin,const uint32_t *positions,__half *out,uint32_t heads,uint32_t rows,uint32_t head_dim,uint32_t rot_dim,uint32_t rope_rows,float eps){
    keys(input,weights,cos,sin,positions,out,heads,rows,head_dim,rot_dim,rope_rows,eps);
}

extern "C" __global__ void dkr_dflash_pack_range_bf16(const __nv_bfloat16 *input,__nv_bfloat16 *out,uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,uint32_t offset,uint32_t start){
    pack<__nv_bfloat16,false>(input,nullptr,out,source_rows,rows,width,out_width,offset,start);
}
extern "C" __global__ void dkr_dflash_pack_gather_bf16(const __nv_bfloat16 *input,const uint32_t *indices,__nv_bfloat16 *out,uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,uint32_t offset){
    pack<__nv_bfloat16,true>(input,indices,out,source_rows,rows,width,out_width,offset,0);
}
extern "C" __global__ void dkr_dflash_context_keys_bf16(const __nv_bfloat16 *input,const __nv_bfloat16 *weights,const __nv_bfloat16 *cos,const __nv_bfloat16 *sin,const uint32_t *positions,__nv_bfloat16 *out,uint32_t heads,uint32_t rows,uint32_t head_dim,uint32_t rot_dim,uint32_t rope_rows,float eps){
    keys(input,weights,cos,sin,positions,out,heads,rows,head_dim,rot_dim,rope_rows,eps);
}

extern "C" __global__ void dkr_dflash_pack_range_f32(const float *input,float *out,uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,uint32_t offset,uint32_t start){
    pack<float,false>(input,nullptr,out,source_rows,rows,width,out_width,offset,start);
}
extern "C" __global__ void dkr_dflash_pack_gather_f32(const float *input,const uint32_t *indices,float *out,uint32_t source_rows,uint32_t rows,uint32_t width,uint32_t out_width,uint32_t offset){
    pack<float,true>(input,indices,out,source_rows,rows,width,out_width,offset,0);
}
extern "C" __global__ void dkr_dflash_context_keys_f32(const float *input,const float *weights,const float *cos,const float *sin,const uint32_t *positions,float *out,uint32_t heads,uint32_t rows,uint32_t head_dim,uint32_t rot_dim,uint32_t rope_rows,float eps){
    keys(input,weights,cos,sin,positions,out,heads,rows,head_dim,rot_dim,rope_rows,eps);
}
