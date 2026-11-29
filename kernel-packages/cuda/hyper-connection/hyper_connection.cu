#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

// Device math retained from mistralrs-core/src/cuda/hyper_connection.cu.
// Typed entrypoints below bind all tensors explicitly; no host launcher.

#define HC_THREADS 128
#define HC_WARP_SIZE 32

constexpr int HC_COMBINE_VECTOR = 4;
constexpr int HC_COMBINE_RETAINED_VALUES = 32;
constexpr uintptr_t HC_COMBINE_ALIGNMENT = 16;
constexpr int HC_UP_VECTOR = 8;
constexpr int HC_UP_LANES = 8;
constexpr int HC_UP_THREADS = 256;

template <typename T, int V> struct alignas(sizeof(T) * V) HcPack {
  T x[V];
};

template <typename T> __device__ __forceinline__ float hc_f(T v) {
  return (float)v;
}
template <typename T> __device__ __forceinline__ T hc_t(float v);
template <> __device__ __forceinline__ float hc_t<float>(float v) { return v; }
template <> __device__ __forceinline__ __half hc_t<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 hc_t<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float hc_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hc_silu(float x) { return x * hc_sigmoid(x); }

__device__ __forceinline__ float hc_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  return v;
}

// All threads must call; blockDim.x must be a multiple of 32 and <= 1024.
__device__ __forceinline__ float hc_block_sum(float v, float *smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  v = hc_warp_sum(v);
  __syncthreads();
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  v = threadIdx.x < warps ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    v = hc_warp_sum(v);
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  return smem[0];
}

template <int FORMAT>
__device__ __forceinline__ float hc_weight(const void *weight, size_t i) {
  if constexpr (FORMAT == 1) {
    return __bfloat162float(((const __nv_bfloat16 *)weight)[i]);
  } else {
    return __half2float(((const __half *)weight)[i]);
  }
}

template <typename T, int FORMAT>
__device__ void hc_up_mix_kernel(const T *__restrict__ lo, const void *up,
                                 const T *__restrict__ xn, T *__restrict__ out,
                                 int hidden, int rank, int hc) {
  const int warp = threadIdx.x / HC_WARP_SIZE;
  const int lane = threadIdx.x % HC_WARP_SIZE;
  const int h = blockIdx.x * (HC_THREADS / HC_WARP_SIZE) + warp;
  if (h >= hidden) {
    return;
  }
  const int token = blockIdx.y;
  const T *input = lo + (size_t)token * rank;
  float mixed = 0.0f;
  for (int stream = 0; stream < hc; ++stream) {
    const int row = stream * hidden + h;
    float sum = 0.0f;
    for (int k = lane; k < rank; k += HC_WARP_SIZE) {
      sum = fmaf(hc_f(input[k]), hc_weight<FORMAT>(up, (size_t)row * rank + k),
                 sum);
    }
    sum = hc_warp_sum(sum);
    if (lane == 0) {
      mixed += hc_f(xn[(size_t)token * hc * hidden + row]) *
               hc_sigmoid(hc_f(hc_t<T>(sum)));
    }
  }
  if (lane == 0) {
    out[(size_t)token * hidden + h] = hc_t<T>(mixed / hc);
  }
}

template <typename T, bool STRIDED>
__device__ void hc_silu_kernel(const T *__restrict__ input,
                               T *__restrict__ output, size_t elements,
                               size_t columns, size_t row_stride, int hc) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    const size_t source =
        STRIDED ? (i / columns) * row_stride + i % columns : i;
    const float scaled = hc_f(hc_t<T>(hc_f(input[source]) / hc));
    output[i] = hc_t<T>(hc_silu(scaled));
  }
}

template <typename T, int FORMAT>
__device__ void
hc_up_mix_vector_kernel(const T *__restrict__ lo, const void *__restrict__ up,
                        const T *__restrict__ xn, T *__restrict__ out,
                        int hidden, int rank, int hc) {
  using Weight = std::conditional_t<FORMAT == 1, __nv_bfloat16, __half>;
  const int lane = threadIdx.x % HC_UP_LANES;
  const int h =
      blockIdx.x * (HC_UP_THREADS / HC_UP_LANES) + threadIdx.x / HC_UP_LANES;
  if (h >= hidden)
    return;
  const int token = blockIdx.y;
  const auto *input = reinterpret_cast<const HcPack<T, HC_UP_VECTOR> *>(
      lo + (size_t)token * rank);
  float mixed = 0.0f;
  for (int stream = 0; stream < hc; ++stream) {
    const int row = stream * hidden + h;
    const auto *weight = reinterpret_cast<const HcPack<Weight, HC_UP_VECTOR> *>(
        static_cast<const Weight *>(up) + (size_t)row * rank);
    float sum = 0.0f;
    for (int k = lane; k < rank / HC_UP_VECTOR; k += HC_UP_LANES) {
      const auto x = input[k];
      const auto w = weight[k];
#pragma unroll
      for (int component = 0; component < HC_UP_VECTOR; ++component)
        sum = fmaf(hc_f(x.x[component]), hc_f(w.x[component]), sum);
    }
#pragma unroll
    for (int offset = HC_UP_LANES / 2; offset > 0; offset /= 2)
      sum += __shfl_xor_sync(__activemask(), sum, offset, HC_UP_LANES);
    if (lane == 0)
      mixed += hc_f(xn[(size_t)token * hc * hidden + row]) *
               hc_sigmoid(hc_f(hc_t<T>(sum)));
  }
  if (lane == 0)
    out[(size_t)token * hidden + h] = hc_t<T>(mixed / hc);
}

template <typename T>
__device__ void
hc_norm_kernel(const T *__restrict__ x, const float *__restrict__ weight,
               T *__restrict__ out, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const int stream = row % hc;
  const T *xr = x + row * hidden;
  const float *wr = weight + (size_t)stream * hidden;
  T *orow = out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = hc_f(xr[i]);
    ss = fmaf(v, v, ss);
  }
  ss = hc_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    orow[i] = hc_t<T>(hc_f(xr[i]) * inv * wr[i]);
  }
}

template <typename T>
__device__ void hc_mix_kernel(const T *__restrict__ xn,
                              const T *__restrict__ gate, T *__restrict__ out,
                              size_t total, int hc, int hidden) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const size_t t = idx / hidden;
  const int i = idx - t * hidden;
  float acc = 0.0f;
  for (int c = 0; c < hc; ++c) {
    const size_t o = (t * hc + c) * hidden + i;
    acc = fmaf(hc_f(xn[o]), hc_sigmoid(hc_f(gate[o])), acc);
  }
  out[idx] = hc_t<T>(acc / (float)hc);
}

// next_weight enables grouped RMSNorm of the rounded residual for the next
// mixer.
template <typename T, bool STRIDED>
__device__ void
hc_combine_kernel(const T *__restrict__ res, const T *__restrict__ block_out,
                  const T *__restrict__ inject, T *__restrict__ res_out,
                  const float *__restrict__ next_weight, T *__restrict__ xn_out,
                  size_t inject_stride, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const size_t t = row / hc;
  const int stream = row - t * hc;
  const size_t inject_index = STRIDED ? t * inject_stride + stream : row;
  const float w = 2.0f * hc_sigmoid(hc_f(inject[inject_index]) / (float)hc);
  const T *rr = res + row * hidden;
  const T *br = block_out + t * hidden;
  T *orow = res_out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const T v = hc_t<T>(fmaf(hc_f(br[i]), w, hc_f(rr[i])));
    orow[i] = v;
    const float vf = hc_f(v);
    ss = fmaf(vf, vf, ss);
  }
  if (next_weight == nullptr) {
    return;
  }
  ss = hc_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  const float *wr = next_weight + (size_t)stream * hidden;
  T *xr = xn_out + row * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    xr[i] = hc_t<T>(hc_f(orow[i]) * inv * wr[i]);
  }
}


extern "C" __global__ void dkr_hc_silu_f16(const __half *input,__half *out,uint32_t elements,uint32_t columns,uint32_t pitch,uint32_t hc) {
    hc_silu_kernel<__half,true>(input,out,elements,columns,pitch,hc);
}

extern "C" __global__ void dkr_hc_norm_f16(const __half *input,const float *weight,__half *out,uint32_t hc,uint32_t hidden,float eps) {
    hc_norm_kernel<__half>(input,weight,out,hc,hidden,eps);
}

extern "C" __global__ void dkr_hc_mix_f16(const __half *input,const __half *gate,__half *out,uint32_t elements,uint32_t hc,uint32_t hidden) {
    hc_mix_kernel<__half>(input,gate,out,elements,hc,hidden);
}

extern "C" __global__ void dkr_hc_combine_f16(const __half *res,const __half *block,const __half *inject,__half *out,uint32_t pitch,uint32_t hc,uint32_t hidden) {
    hc_combine_kernel<__half,true>(res,block,inject,out,nullptr,nullptr,pitch,hc,hidden,0.f);
}

extern "C" __global__ void dkr_hc_combine_norm_f16(const __half *res,const __half *block,const __half *inject,__half *out,const float *weight,__half *normed,uint32_t pitch,uint32_t hc,uint32_t hidden,float eps) {
    hc_combine_kernel<__half,true>(res,block,inject,out,weight,normed,pitch,hc,hidden,eps);
}

extern "C" __global__ void dkr_hc_silu_bf16(const __nv_bfloat16 *input,__nv_bfloat16 *out,uint32_t elements,uint32_t columns,uint32_t pitch,uint32_t hc) {
    hc_silu_kernel<__nv_bfloat16,true>(input,out,elements,columns,pitch,hc);
}

extern "C" __global__ void dkr_hc_norm_bf16(const __nv_bfloat16 *input,const float *weight,__nv_bfloat16 *out,uint32_t hc,uint32_t hidden,float eps) {
    hc_norm_kernel<__nv_bfloat16>(input,weight,out,hc,hidden,eps);
}

extern "C" __global__ void dkr_hc_mix_bf16(const __nv_bfloat16 *input,const __nv_bfloat16 *gate,__nv_bfloat16 *out,uint32_t elements,uint32_t hc,uint32_t hidden) {
    hc_mix_kernel<__nv_bfloat16>(input,gate,out,elements,hc,hidden);
}

extern "C" __global__ void dkr_hc_combine_bf16(const __nv_bfloat16 *res,const __nv_bfloat16 *block,const __nv_bfloat16 *inject,__nv_bfloat16 *out,uint32_t pitch,uint32_t hc,uint32_t hidden) {
    hc_combine_kernel<__nv_bfloat16,true>(res,block,inject,out,nullptr,nullptr,pitch,hc,hidden,0.f);
}

extern "C" __global__ void dkr_hc_combine_norm_bf16(const __nv_bfloat16 *res,const __nv_bfloat16 *block,const __nv_bfloat16 *inject,__nv_bfloat16 *out,const float *weight,__nv_bfloat16 *normed,uint32_t pitch,uint32_t hc,uint32_t hidden,float eps) {
    hc_combine_kernel<__nv_bfloat16,true>(res,block,inject,out,weight,normed,pitch,hc,hidden,eps);
}

extern "C" __global__ void dkr_hc_silu_f32(const float *input,float *out,uint32_t elements,uint32_t columns,uint32_t pitch,uint32_t hc) {
    hc_silu_kernel<float,true>(input,out,elements,columns,pitch,hc);
}

extern "C" __global__ void dkr_hc_norm_f32(const float *input,const float *weight,float *out,uint32_t hc,uint32_t hidden,float eps) {
    hc_norm_kernel<float>(input,weight,out,hc,hidden,eps);
}

extern "C" __global__ void dkr_hc_mix_f32(const float *input,const float *gate,float *out,uint32_t elements,uint32_t hc,uint32_t hidden) {
    hc_mix_kernel<float>(input,gate,out,elements,hc,hidden);
}

extern "C" __global__ void dkr_hc_combine_f32(const float *res,const float *block,const float *inject,float *out,uint32_t pitch,uint32_t hc,uint32_t hidden) {
    hc_combine_kernel<float,true>(res,block,inject,out,nullptr,nullptr,pitch,hc,hidden,0.f);
}

extern "C" __global__ void dkr_hc_combine_norm_f32(const float *res,const float *block,const float *inject,float *out,const float *weight,float *normed,uint32_t pitch,uint32_t hc,uint32_t hidden,float eps) {
    hc_combine_kernel<float,true>(res,block,inject,out,weight,normed,pitch,hc,hidden,eps);
}

extern "C" __global__ void dkr_hc_up_scalar_f16_f16(const __half *lo,const __half *weight,const __half *input,__half *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_kernel<__half,0>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_vector_f16_f16(const __half *lo,const __half *weight,const __half *input,__half *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_vector_kernel<__half,0>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_scalar_f16_bf16(const __half *lo,const __nv_bfloat16 *weight,const __half *input,__half *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_kernel<__half,1>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_vector_f16_bf16(const __half *lo,const __nv_bfloat16 *weight,const __half *input,__half *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_vector_kernel<__half,1>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_scalar_bf16_f16(const __nv_bfloat16 *lo,const __half *weight,const __nv_bfloat16 *input,__nv_bfloat16 *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_kernel<__nv_bfloat16,0>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_vector_bf16_f16(const __nv_bfloat16 *lo,const __half *weight,const __nv_bfloat16 *input,__nv_bfloat16 *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_vector_kernel<__nv_bfloat16,0>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_scalar_bf16_bf16(const __nv_bfloat16 *lo,const __nv_bfloat16 *weight,const __nv_bfloat16 *input,__nv_bfloat16 *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_kernel<__nv_bfloat16,1>(lo,weight,input,out,hidden,rank,hc);
}

extern "C" __global__ void dkr_hc_up_vector_bf16_bf16(const __nv_bfloat16 *lo,const __nv_bfloat16 *weight,const __nv_bfloat16 *input,__nv_bfloat16 *out,uint32_t hidden,uint32_t rank,uint32_t hc) {
    hc_up_mix_vector_kernel<__nv_bfloat16,1>(lo,weight,input,out,hidden,rank,hc);
}
