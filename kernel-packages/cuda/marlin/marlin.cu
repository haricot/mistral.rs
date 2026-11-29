// Typed entry wrappers for the original Marlin device algorithms.
#if !defined(DKR_MARLIN_IMAGE)
#error "DKR_MARLIN_IMAGE must identify the physical shard"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "Marlin needs SM80+ mma.sync and cp.async"
#endif
#if DKR_MARLIN_IMAGE < 5
#include "marlin_device.cuh"
#else
#include "marlin_repack_device.cuh"
#endif

#if DKR_MARLIN_IMAGE == 1
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,8,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,8,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,8,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n256_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,16,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n256_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,16,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n256_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,16,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n256_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,2,16,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n256_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,2,16,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n256_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,2,16,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n256_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,3,16,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n256_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,3,16,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n256_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,3,16,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m4_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,4,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m4_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,4,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m4_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,4,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n64_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,4,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n64_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,4,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n64_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,4,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n64_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,4,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n64_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,4,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n64_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,4,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n64_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,4,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n64_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,4,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n64_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,4,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
#endif

#if DKR_MARLIN_IMAGE == 2
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,8,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,8,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,8,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n256_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,16,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n256_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,16,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n256_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,16,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n256_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,2,16,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n256_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,2,16,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n256_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,2,16,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n256_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,3,16,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n256_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,3,16,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n256_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,3,16,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m4_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,4,8,4,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m4_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,4,8,4,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m4_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,4,8,4,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n64_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,4,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n64_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,4,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m1_n64_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,4,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n64_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,4,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n64_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,4,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m2_n64_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,4,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n64_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,4,8,4,-1,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n64_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,4,8,4,4,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_gptq_m3_n64_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,4,8,4,8,ScalarTypeID::kU4B8,false,false,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),nullptr,nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
#endif

#if DKR_MARLIN_IMAGE == 3
extern "C" __global__ void dkr_marlin_awq_m1_n128_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,8,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,8,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,8,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n256_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,16,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n256_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,16,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n256_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,1,16,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n256_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,2,16,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n256_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,2,16,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n256_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,2,16,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n256_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,3,16,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n256_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,3,16,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n256_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,256,3,16,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m4_n128_k64_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,4,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m4_n128_k64_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,4,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m4_n128_k64_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,4,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n64_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,4,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n64_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,4,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n64_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,1,4,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n64_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,4,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n64_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,4,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n64_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,2,4,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n64_k128_gcol_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,4,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n64_k128_g64_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,4,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n64_k128_g128_f16(const half *activation,const int32_t *weight,const half *scales,const int32_t *zeros,half *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<half,128,3,4,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
#endif

#if DKR_MARLIN_IMAGE == 4
extern "C" __global__ void dkr_marlin_awq_m1_n128_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,8,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,8,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,8,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n256_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,16,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n256_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,16,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n256_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,1,16,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n256_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,2,16,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n256_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,2,16,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n256_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,2,16,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n256_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,3,16,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n256_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,3,16,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n256_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,256,3,16,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m4_n128_k64_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,4,8,4,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m4_n128_k64_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,4,8,4,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m4_n128_k64_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,4,8,4,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n64_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,4,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n64_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,4,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m1_n64_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,1,4,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n64_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,4,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n64_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,4,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m2_n64_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,2,4,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n64_k128_gcol_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,4,8,4,-1,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n64_k128_g64_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,4,8,4,4,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
extern "C" __global__ void dkr_marlin_awq_m3_n64_k128_g128_bf16(const nv_bfloat16 *activation,const int32_t *weight,const nv_bfloat16 *scales,const int32_t *zeros,nv_bfloat16 *output,uint32_t *locks,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
    extern __shared__ int4 sh[];
    Marlin<nv_bfloat16,128,3,4,8,4,8,ScalarTypeID::kU4,false,true,4,false>(
        reinterpret_cast<const int4 *>(activation),reinterpret_cast<const int4 *>(weight),reinterpret_cast<int4 *>(output),
        reinterpret_cast<const int4 *>(scales),reinterpret_cast<const int4 *>(zeros),nullptr,
        int(m),int(n),int(k),int(groups),reinterpret_cast<int *>(locks),sh);
}
#endif

#if DKR_MARLIN_IMAGE == 5
extern "C" __global__ void dkr_marlin_repack_gptq4_i32(const int32_t *weight,int32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,4,false>(reinterpret_cast<const uint32_t *>(weight),nullptr,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq4_u32(const uint32_t *weight,uint32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,4,false>(reinterpret_cast<const uint32_t *>(weight),nullptr,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq4_perm_i32(const int32_t *weight,const uint32_t *permutation,int32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,4,true>(reinterpret_cast<const uint32_t *>(weight),permutation,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq4_perm_u32(const uint32_t *weight,const uint32_t *permutation,uint32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,4,true>(reinterpret_cast<const uint32_t *>(weight),permutation,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq8_i32(const int32_t *weight,int32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,8,false>(reinterpret_cast<const uint32_t *>(weight),nullptr,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq8_u32(const uint32_t *weight,uint32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,8,false>(reinterpret_cast<const uint32_t *>(weight),nullptr,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq8_perm_i32(const int32_t *weight,const uint32_t *permutation,int32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,8,true>(reinterpret_cast<const uint32_t *>(weight),permutation,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_gptq8_perm_u32(const uint32_t *weight,const uint32_t *permutation,uint32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    gptq_marlin_repack_kernel<256,8,true>(reinterpret_cast<const uint32_t *>(weight),permutation,reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_awq4_i32(const int32_t *weight,int32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    awq_marlin_repack_kernel<256,4>(reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_awq4_u32(const uint32_t *weight,uint32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    awq_marlin_repack_kernel<256,4>(reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_awq8_i32(const int32_t *weight,int32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    awq_marlin_repack_kernel<256,8>(reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
extern "C" __global__ void dkr_marlin_repack_awq8_u32(const uint32_t *weight,uint32_t *output,uint32_t k,uint32_t n) {
    extern __shared__ int4 sh[];
    awq_marlin_repack_kernel<256,8>(reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<uint32_t *>(output),int(k),int(n),sh);
}
#endif
