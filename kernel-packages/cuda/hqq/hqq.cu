// HQQ plane-major packing. The packed row index is not an AFQ bitstream.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// Explicit intermediate rounding preserves the legacy (T(code)-zero)*scale
// rather than performing the entire expression in F32 or using FMA.
template<typename T>
__device__ __forceinline__ T hqq_value(uint32_t code,T zero,T scale){
    const T difference=static_cast<T>(float(code)-static_cast<float>(zero));
    return static_cast<T>(static_cast<float>(difference)*static_cast<float>(scale));
}
template<typename T,int Bits>
__device__ void hqq_dequant_u8(const uint8_t *weight,const T *scales,const T *zeros,T *output,uint32_t packed,uint32_t width){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=packed)return;
    const uint32_t col=i%width;
    const uint32_t value=weight[i];
    constexpr uint32_t mask=(1u<<Bits)-1;
    #pragma unroll
    for(int plane=0;plane<8/Bits;++plane)
        output[i+uint64_t(plane)*packed]=hqq_value<T>((value>>(8-Bits*(plane+1)))&mask,zeros[col],scales[col]);
}
template<typename T>
__device__ void hqq_dequant_i32(const int32_t *weight,const T *scales,const T *zeros,T *output,uint32_t packed,uint32_t width){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=packed)return;
    const uint32_t col=i%width,value=static_cast<uint32_t>(weight[i]);
    #pragma unroll
    for(int plane=0;plane<10;++plane)
        output[i+uint64_t(plane)*packed]=hqq_value<T>((value>>(27-3*plane))&7u,zeros[col],scales[col]);
}
template<int Bits>
__device__ void hqq_pack_u8(const uint8_t *input,uint8_t *output,uint32_t packed){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=packed)return;
    constexpr uint32_t mask=(1u<<Bits)-1;
    uint32_t v=0;
    #pragma unroll
    for(int plane=0;plane<8/Bits;++plane)
        v|=(uint32_t(input[i+uint64_t(plane)*packed])&mask)<<(8-Bits*(plane+1));
    output[i]=static_cast<uint8_t>(v);
}
extern "C" __global__ void dkr_hqq_pack_u8(const uint8_t *input,uint8_t *output,uint32_t packed,uint32_t bits){
    switch(bits){
    case 1:hqq_pack_u8<1>(input,output,packed);return;
    case 2:hqq_pack_u8<2>(input,output,packed);return;
    case 4:hqq_pack_u8<4>(input,output,packed);return;
    case 8:hqq_pack_u8<8>(input,output,packed);return;
    default:return;
    }
}
extern "C" __global__ void dkr_hqq_pack_u32(const uint32_t *input,int32_t *output,uint32_t packed){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=packed)return;
    uint32_t v=0;
    #pragma unroll
    for(int plane=0;plane<10;++plane)
        v|=(input[i+uint64_t(plane)*packed]&7u)<<(27-3*plane);
    output[i]=static_cast<int32_t>(v);
}

extern "C" __global__ void dkr_hqq_dequant_u8_f32(const uint8_t *weight,const float *scales,const float *zeros,float *output,uint32_t packed,uint32_t width,uint32_t bits){
    switch(bits){
    case 1:hqq_dequant_u8<float,1>(weight,scales,zeros,output,packed,width);return;
    case 2:hqq_dequant_u8<float,2>(weight,scales,zeros,output,packed,width);return;
    case 4:hqq_dequant_u8<float,4>(weight,scales,zeros,output,packed,width);return;
    case 8:hqq_dequant_u8<float,8>(weight,scales,zeros,output,packed,width);return;
    default:return;
    }
}
extern "C" __global__ void dkr_hqq_dequant_i32_f32(const int32_t *weight,const float *scales,const float *zeros,float *output,uint32_t packed,uint32_t width){
    hqq_dequant_i32(weight,scales,zeros,output,packed,width);
}

extern "C" __global__ void dkr_hqq_dequant_u8_f16(const uint8_t *weight,const __half *scales,const __half *zeros,__half *output,uint32_t packed,uint32_t width,uint32_t bits){
    switch(bits){
    case 1:hqq_dequant_u8<__half,1>(weight,scales,zeros,output,packed,width);return;
    case 2:hqq_dequant_u8<__half,2>(weight,scales,zeros,output,packed,width);return;
    case 4:hqq_dequant_u8<__half,4>(weight,scales,zeros,output,packed,width);return;
    case 8:hqq_dequant_u8<__half,8>(weight,scales,zeros,output,packed,width);return;
    default:return;
    }
}
extern "C" __global__ void dkr_hqq_dequant_i32_f16(const int32_t *weight,const __half *scales,const __half *zeros,__half *output,uint32_t packed,uint32_t width){
    hqq_dequant_i32(weight,scales,zeros,output,packed,width);
}

extern "C" __global__ void dkr_hqq_dequant_u8_bf16(const uint8_t *weight,const __nv_bfloat16 *scales,const __nv_bfloat16 *zeros,__nv_bfloat16 *output,uint32_t packed,uint32_t width,uint32_t bits){
    switch(bits){
    case 1:hqq_dequant_u8<__nv_bfloat16,1>(weight,scales,zeros,output,packed,width);return;
    case 2:hqq_dequant_u8<__nv_bfloat16,2>(weight,scales,zeros,output,packed,width);return;
    case 4:hqq_dequant_u8<__nv_bfloat16,4>(weight,scales,zeros,output,packed,width);return;
    case 8:hqq_dequant_u8<__nv_bfloat16,8>(weight,scales,zeros,output,packed,width);return;
    default:return;
    }
}
extern "C" __global__ void dkr_hqq_dequant_i32_bf16(const int32_t *weight,const __nv_bfloat16 *scales,const __nv_bfloat16 *zeros,__nv_bfloat16 *output,uint32_t packed,uint32_t width){
    hqq_dequant_i32(weight,scales,zeros,output,packed,width);
}
