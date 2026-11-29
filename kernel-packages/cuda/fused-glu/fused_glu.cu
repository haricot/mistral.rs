#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// Preserve the historical activation enum and two-stage rounding.
__device__ __forceinline__ float activation(float x,int act){
    switch(act){
        case 0:return x/(1.f+expf(-x));
        case 1:return 0.5f*x*(1.f+tanhf(0.7978845608f*(x+0.044715f*(x*x*x))));
        case 2:return fmaxf(x,0.f);
        case 3:return x*normcdff(x);
        case 4:return 1.f/(1.f+expf(-x));
        default:return NAN;
    }
}
template<class T> __device__ __forceinline__ T rounded(float x){return static_cast<T>(x);}
template<> __device__ __forceinline__ __half rounded<__half>(float x){return __float2half_rn(x);}
template<> __device__ __forceinline__ __nv_bfloat16 rounded<__nv_bfloat16>(float x){return __float2bfloat16_rn(x);}
template<class T> __device__ __forceinline__ T product(T g,T u,int act){
    T a=rounded<T>(activation(static_cast<float>(g),act));
    return rounded<T>(static_cast<float>(a)*static_cast<float>(u));
}
__device__ __forceinline__ float gptoss(float g,float u,float alpha,float limit){
    g=fminf(g,limit);
    u=fmaxf(fminf(u,limit),-limit);
    const float glu=g*(1.f/(1.f+expf(-g*alpha)));
    return (u+1.f)*glu;
}
template<class T,bool GPT>
__device__ void pair_body(const T *gate,const T *up,T *out,uint32_t rows,uint32_t cols,
                          uint32_t gp,uint32_t upitch,uint32_t gs,uint32_t us,int act,float alpha,float limit){
    uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=uint64_t(rows)*cols)return;
    const uint64_t r=i/cols,c=i%cols;
    T g=gate[r*gp+c*gs],u=up[r*upitch+c*us];
    if(GPT)out[i]=rounded<T>(gptoss(static_cast<float>(g),static_cast<float>(u),alpha,limit));
    else out[i]=product(g,u,act);
}

extern "C" __global__ void dkr_fused_glu_pair_f16(const __half *gate,const __half *up,__half *out,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,uint32_t gate_step,uint32_t up_step,int32_t act){
    pair_body<__half,false>(gate,up,out,rows,cols,gate_pitch,up_pitch,gate_step,up_step,act,0.f,0.f);
}
extern "C" __global__ void dkr_fused_glu_gptoss_f16(const __half *gate,const __half *up,__half *out,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,uint32_t gate_step,uint32_t up_step,float alpha,float limit){
    pair_body<__half,true>(gate,up,out,rows,cols,gate_pitch,up_pitch,gate_step,up_step,0,alpha,limit);
}

extern "C" __global__ void dkr_fused_glu_pair_bf16(const __nv_bfloat16 *gate,const __nv_bfloat16 *up,__nv_bfloat16 *out,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,uint32_t gate_step,uint32_t up_step,int32_t act){
    pair_body<__nv_bfloat16,false>(gate,up,out,rows,cols,gate_pitch,up_pitch,gate_step,up_step,act,0.f,0.f);
}
extern "C" __global__ void dkr_fused_glu_gptoss_bf16(const __nv_bfloat16 *gate,const __nv_bfloat16 *up,__nv_bfloat16 *out,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,uint32_t gate_step,uint32_t up_step,float alpha,float limit){
    pair_body<__nv_bfloat16,true>(gate,up,out,rows,cols,gate_pitch,up_pitch,gate_step,up_step,0,alpha,limit);
}

extern "C" __global__ void dkr_fused_glu_pair_f32(const float *gate,const float *up,float *out,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,uint32_t gate_step,uint32_t up_step,int32_t act){
    pair_body<float,false>(gate,up,out,rows,cols,gate_pitch,up_pitch,gate_step,up_step,act,0.f,0.f);
}
extern "C" __global__ void dkr_fused_glu_gptoss_f32(const float *gate,const float *up,float *out,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,uint32_t gate_step,uint32_t up_step,float alpha,float limit){
    pair_body<float,true>(gate,up,out,rows,cols,gate_pitch,up_pitch,gate_step,up_step,0,alpha,limit);
}

// One warp per group of 128, four elements per lane. Padded rows are
// explicitly initialized, including scale=1, rather than left undefined.
extern "C" __global__ void dkr_fused_glu_quant_bf16(const __nv_bfloat16 *gate,const __nv_bfloat16 *up,
    __nv_fp8_e4m3 *out,float *scales,uint32_t rows,uint32_t cols,uint32_t gate_pitch,uint32_t up_pitch,
    uint32_t scale_stride,int32_t act){
    const uint64_t group=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    const uint32_t lane=threadIdx.x%32,groups=cols/128;
    if(group>=uint64_t(scale_stride)*groups)return;
    const uint32_t row=group/groups,cg=group%groups;
    float values[4],maximum=0.f;
    #pragma unroll
    for(int j=0;j<4;++j){
        const uint32_t c=cg*128+lane+j*32;
        values[j]=row<rows?static_cast<float>(product(gate[uint64_t(row)*gate_pitch+c],up[uint64_t(row)*up_pitch+c],act)):0.f;
        maximum=fmaxf(maximum,fabsf(values[j]));
    }
    for(int step=16;step>0;step/=2)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,step));
    const float q=maximum==0.f?1.f:448.f/maximum;
    if(lane==0)scales[uint64_t(cg)*scale_stride+row]=1.f/q;
    #pragma unroll
    for(int j=0;j<4;++j)out[uint64_t(row)*cols+cg*128+lane+j*32]=__nv_fp8_e4m3(values[j]*q);
}
