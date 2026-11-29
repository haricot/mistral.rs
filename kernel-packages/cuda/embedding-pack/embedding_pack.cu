// Symmetric embedding preparation; exact legacy group32 scale and rounding.
// Two passes permit Candle's single writable-storage lock per custom operation.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
constexpr int kGroup=32;
constexpr int kWarps=8;
template<typename T>
__device__ __forceinline__ void make_scales(const T *source,__half *scales,uint32_t groups,uint32_t bits){
    const uint64_t group=uint64_t(blockIdx.x)*kWarps+(threadIdx.x>>5);
    const int lane=threadIdx.x&31;
    if(group>=groups)return;
    const float value=static_cast<float>(source[group*kGroup+lane]);
    float amax=fabsf(value);
    #pragma unroll
    for(int offset=kGroup/2;offset>0;offset>>=1)
        amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,offset));
    const float qmax=bits==8?127.0f:7.0f;
    if(lane==0)scales[group]=__float2half_rn(__fdiv_rn(amax,qmax));
}
template<typename T,int Bits>
__device__ __forceinline__ void pack(const T *source,const __half *scales,uint8_t *data,uint32_t groups){
    const uint64_t group=uint64_t(blockIdx.x)*kWarps+(threadIdx.x>>5);
    const int lane=threadIdx.x&31;
    if(group>=groups)return;
    const float value=static_cast<float>(source[group*kGroup+lane]);
    constexpr float qmax=Bits==8?127.0f:7.0f;
    const float d=__half2float(scales[group]);
    const float inv=d>0.0f?__fdiv_rn(1.0f,d):0.0f;
    const int q=(int)fminf(qmax,fmaxf(-qmax,roundf(__fmul_rn(value,inv))));
    if constexpr(Bits==8){
        data[group*kGroup+lane]=(uint8_t)(signed char)q;
    }else{
        const int next=__shfl_down_sync(0xffffffff,q,1);
        if((lane&1)==0)data[group*(kGroup/2)+lane/2]=(uint8_t)((q+8)|((next+8)<<4));
    }
}
} // namespace

extern "C" __global__ void dkr_embedding_pack_scale_f32(const float *source,__half *scales,uint32_t groups,uint32_t bits){
    make_scales(source,scales,groups,bits);
}
extern "C" __global__ void dkr_embedding_pack_int4_f32(const float *source,const __half *scales,uint8_t *data,uint32_t groups){
    pack<float,4>(source,scales,data,groups);
}
extern "C" __global__ void dkr_embedding_pack_int8_f32(const float *source,const __half *scales,uint8_t *data,uint32_t groups){
    pack<float,8>(source,scales,data,groups);
}

extern "C" __global__ void dkr_embedding_pack_scale_f16(const __half *source,__half *scales,uint32_t groups,uint32_t bits){
    make_scales(source,scales,groups,bits);
}
extern "C" __global__ void dkr_embedding_pack_int4_f16(const __half *source,const __half *scales,uint8_t *data,uint32_t groups){
    pack<__half,4>(source,scales,data,groups);
}
extern "C" __global__ void dkr_embedding_pack_int8_f16(const __half *source,const __half *scales,uint8_t *data,uint32_t groups){
    pack<__half,8>(source,scales,data,groups);
}

extern "C" __global__ void dkr_embedding_pack_scale_bf16(const __nv_bfloat16 *source,__half *scales,uint32_t groups,uint32_t bits){
    make_scales(source,scales,groups,bits);
}
extern "C" __global__ void dkr_embedding_pack_int4_bf16(const __nv_bfloat16 *source,const __half *scales,uint8_t *data,uint32_t groups){
    pack<__nv_bfloat16,4>(source,scales,data,groups);
}
extern "C" __global__ void dkr_embedding_pack_int8_bf16(const __nv_bfloat16 *source,const __half *scales,uint8_t *data,uint32_t groups){
    pack<__nv_bfloat16,8>(source,scales,data,groups);
}
