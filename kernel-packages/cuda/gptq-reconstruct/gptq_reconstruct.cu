/* Adapted from the existing GPTQ/ExLlama q_gemm.cu and its shared
 * ExLlama v2 qdq headers; preserve the original quantized representations. */
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../../../mistralrs-quant/kernels/gptq/qdq_2.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_3.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_4.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_8.cuh"

namespace {
template<int Bits>
__device__ __forceinline__ uint32_t code(const int32_t *p,uint64_t i,uint64_t stride){
    const uint64_t bit=i*Bits;
    const unsigned shift=bit%32;
    uint32_t word=uint32_t(p[(bit/32)*stride])>>shift;
    if(shift+Bits>32)word|=uint32_t(p[(bit/32+1)*stride])<<(32-shift);
    return word&((1u<<Bits)-1);
}
template<int Bits>
__device__ __forceinline__ void gptq(const int32_t *weight,const int32_t *zeros,const half *scales,
    const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    constexpr int Rows=Bits==3?32:32/Bits;
    const uint64_t column=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t row=uint64_t(blockIdx.y)*Rows;
    if(column>=n||row>=k)return;
    const uint64_t zw=uint64_t(n)*Bits/32;
    for(int j=0;j<Rows;++j){
        const uint64_t r=row+j;
        if(r>=k)break;
        const int g=index[r];
        if(g<0||uint32_t(g)>=groups){output[r*n+column]=__float2half_rn(0.f);continue;}
        const int q=int(code<Bits>(weight+column,r,n));
        const int z=int(code<Bits>(zeros+uint64_t(g)*zw,column,1))+1;
        output[r*n+column]=__hmul(__int2half_rn(q-z),scales[uint64_t(g)*n+column]);
    }
}
// ExLlama weights are shuffled before storage. Reuse its exact half2 decoder,
// but use one column per thread and one 32-row tile. No divergent CTA barrier.
template<int Bits>
__device__ __forceinline__ void exllama(const int32_t *weight,const int32_t *zeros,const half *scales,
    const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    const uint64_t column=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t row=uint64_t(blockIdx.y)*32;
    if(column>=n||row>=k)return;
    const uint64_t group=row/(k/groups);
    const uint64_t zw=uint64_t(n)*Bits/32;
    const uint32_t zero=code<Bits>(zeros+group*zw,column,1)+1;
    const half2 scale=__half2half2(scales[group*n+column]);
    const int32_t *w=weight+(row/32*Bits)*n+column;
    half2 dq[16];
    if constexpr(Bits==2){
        half2 tmp[8];
        for(int p=0;p<2;++p){dequant_2bit_16(uint32_t(w[p*n]),tmp,n,zero);
            for(int j=0;j<8;++j)dq[p*8+j]=tmp[j];}
    }else if constexpr(Bits==3){
        dequant_3bit_32(uint32_t(w[0]),uint32_t(w[n]),uint32_t(w[uint64_t(2)*n]),dq,n,zero);
    }else if constexpr(Bits==4){
        half2 tmp[4],z[2],y[2];
        dequant_4bit_8_prep_zero(zero,z,y);
        for(int p=0;p<4;++p){dequant_4bit_8_gptq(uint32_t(w[uint64_t(p)*n]),tmp,z,y,n,false);
            for(int j=0;j<4;++j)dq[p*4+j]=tmp[j];}
    }else{
        half2 tmp[4];
        for(int p=0;p<4;++p){dequant_8bit_8(uint32_t(w[uint64_t(2*p)*n]),uint32_t(w[uint64_t(2*p+1)*n]),tmp,n,zero);
            for(int j=0;j<4;++j)dq[p*4+j]=tmp[j];}
    }
    for(int j=0;j<16;++j){
        const half2 v=__hmul2(scale,dq[j]);
        const int lo=index[row+2*j],hi=index[row+2*j+1];
        // The adapter admits only a validated, privately owned permutation.
        if(lo>=0&&uint32_t(lo)<k)output[uint64_t(lo)*n+column]=__low2half(v);
        if(hi>=0&&uint32_t(hi)<k)output[uint64_t(hi)*n+column]=__high2half(v);
    }
}
} // namespace

extern "C" __global__ void dkr_gptq_reconstruct_gptq2_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    gptq<2>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_gptq3_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    gptq<3>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_gptq4_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    gptq<4>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_gptq8_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    gptq<8>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_exllama2_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    exllama<2>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_exllama3_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    exllama<3>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_exllama4_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    exllama<4>(weight,zeros,scales,index,output,k,n,groups);
}

extern "C" __global__ void dkr_gptq_reconstruct_exllama8_f16(const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t k,uint32_t n,uint32_t groups){
    exllama<8>(weight,zeros,scales,index,output,k,n,groups);
}
