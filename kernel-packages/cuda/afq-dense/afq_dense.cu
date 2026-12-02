/*
 * AFQ (Affine Fast Quantization) CUDA Kernels
 *
 * Implements dequantization and quantization operations for AFQ format.
 * Supports 2, 3, 4, 6, 8-bit quantization with group sizes 32, 64, 128.
 */

#include "../../../mistralrs-quant/kernels/afq/afq_utils.cuh"
#include <type_traits>
#include <cfloat>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ============================================================================
// Dequantization Kernels
// ============================================================================

// Generic dequantization kernel for power-of-2 bit widths (2, 4, 8)
// Weight layout: [rows, cols * bits / 32] as u32
// Output layout: [rows, cols]
template <typename T, int bits, int group_size>
__device__ void afq_dequantize_kernel(const uint32_t *__restrict__ w_q,
                                      const T *__restrict__ scales,
                                      const T *__restrict__ biases,
                                      T *__restrict__ output, int rows,
                                      int cols) {
  constexpr int values_per_u32 = 32 / bits;
  const int packed_cols = cols * bits / 32;
  const int groups_per_row = cols / group_size;

  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total_elements = (int64_t)rows * cols;

  if (tid >= total_elements)
    return;

  int row = tid / cols;
  int col = tid % cols;

  // Calculate packed position
  int packed_col = col / values_per_u32;
  int value_idx = col % values_per_u32;

  // Load packed value
  uint32_t packed = w_q[(int64_t)row * packed_cols + packed_col];

  // Extract quantized value
  uint32_t q = extract_bits<bits>(packed, value_idx);

  // Get scale and bias for this group
  int group_idx = col / group_size;
  int64_t group_offset = (int64_t)row * groups_per_row + group_idx;
  T scale = scales[group_offset];
  T bias = biases[group_offset];

  // Dequantize: w = q * scale + bias
  output[tid] = dequant_value<T>(q, scale, bias);
}

// Specialized dequantization kernel for 3-bit (non-power-of-2)
// 8 values packed into 3 bytes (24 bits)
template <typename T, int group_size>
__device__ void afq_dequantize_3bit_kernel(const uint8_t *__restrict__ w_q,
                                           const T *__restrict__ scales,
                                           const T *__restrict__ biases,
                                           T *__restrict__ output, int rows,
                                           int cols) {
  const int groups_per_row = cols / group_size;
  // 8 values per 3 bytes
  const int packed_cols = (cols * 3 + 7) / 8;

  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total_elements = (int64_t)rows * cols;

  if (tid >= total_elements)
    return;

  int row = tid / cols;
  int col = tid % cols;

  // Calculate byte position for 3-bit extraction
  const uint8_t *row_data = w_q + (int64_t)row * packed_cols;
  uint32_t q = extract_3bit(row_data, col);

  // Get scale and bias
  int group_idx = col / group_size;
  int64_t group_offset = (int64_t)row * groups_per_row + group_idx;
  T scale = scales[group_offset];
  T bias = biases[group_offset];

  output[tid] = dequant_value<T>(q, scale, bias);
}

// Specialized dequantization kernel for 6-bit (non-power-of-2)
// 4 values packed into 3 bytes (24 bits)
template <typename T, int group_size>
__device__ void afq_dequantize_6bit_kernel(const uint8_t *__restrict__ w_q,
                                           const T *__restrict__ scales,
                                           const T *__restrict__ biases,
                                           T *__restrict__ output, int rows,
                                           int cols) {
  const int groups_per_row = cols / group_size;
  // 4 values per 3 bytes
  const int packed_cols = (cols * 6 + 7) / 8;

  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total_elements = (int64_t)rows * cols;

  if (tid >= total_elements)
    return;

  int row = tid / cols;
  int col = tid % cols;

  // Calculate byte position for 6-bit extraction
  const uint8_t *row_data = w_q + (int64_t)row * packed_cols;
  uint32_t q = extract_6bit(row_data, col);

  // Get scale and bias
  int group_idx = col / group_size;
  int64_t group_offset = (int64_t)row * groups_per_row + group_idx;
  T scale = scales[group_offset];
  T bias = biases[group_offset];

  output[tid] = dequant_value<T>(q, scale, bias);
}

// ============================================================================
// Quantization Kernels
// ============================================================================

// Compute scale and bias for a group using warp reduction
template <typename T>
__device__ void compute_scale_bias_warp(const T *w, int group_start, int cols,
                                        int group_size, float &scale,
                                        float &bias) {
  int lane = threadIdx.x % AFQ_WARP_SIZE;

  float local_min = FLT_MAX;
  float local_max = -FLT_MAX;

  // Each lane processes multiple elements if group_size > warp_size
  for (int i = lane; i < group_size; i += AFQ_WARP_SIZE) {
    int col = group_start + i;
    if (col < cols) {
      float val;
      if constexpr (std::is_same_v<T, float>) {
        val = w[col];
      } else if constexpr (std::is_same_v<T, __half>) {
        val = __half2float(w[col]);
      } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        val = __bfloat162float(w[col]);
      }
      local_min = fminf(local_min, val);
      local_max = fmaxf(local_max, val);
    }
  }

  // Warp reduce to find global min/max
  float group_min = warp_reduce_min(local_min);
  float group_max = warp_reduce_max(local_max);

  // Broadcast from lane 0
  group_min = __shfl_sync(0xffffffff, group_min, 0);
  group_max = __shfl_sync(0xffffffff, group_max, 0);

  // Compute scale and bias
  float range = group_max - group_min;
  scale = fmaxf(range, 1e-7f);
  bias = group_min;
}

// Generic quantization kernel for power-of-2 bit widths
template <typename T, int bits, int group_size>
__device__ void
afq_quantize_kernel(const T *__restrict__ w, uint32_t *__restrict__ w_q,
                    T *__restrict__ scales, T *__restrict__ biases, int rows,
                    int cols) {
  constexpr int values_per_u32 = 32 / bits;
  constexpr uint32_t max_q = (1u << bits) - 1;
  const int packed_cols = cols * bits / 32;
  const int groups_per_row = cols / group_size;

  // Each warp processes one group
  int64_t global_thread = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t warp_id = global_thread / AFQ_WARP_SIZE;
  int lane = threadIdx.x % AFQ_WARP_SIZE;

  int64_t total_groups = (int64_t)rows * groups_per_row;
  if (warp_id >= total_groups)
    return;

  int row = warp_id / groups_per_row;
  int group_idx = warp_id % groups_per_row;
  int group_start = group_idx * group_size;

  const T *row_w = w + (int64_t)row * cols;

  // Compute scale and bias
  float scale, bias;
  compute_scale_bias_warp(row_w, group_start, cols, group_size, scale, bias);

  // Write scale and bias (only lane 0)
  if (lane == 0) {
    float n_bins = (float)max_q;
    float final_scale = scale / n_bins;
    int64_t group_offset = (int64_t)row * groups_per_row + group_idx;

    if constexpr (std::is_same_v<T, float>) {
      scales[group_offset] = final_scale;
      biases[group_offset] = bias;
    } else if constexpr (std::is_same_v<T, __half>) {
      scales[group_offset] = __float2half(final_scale);
      biases[group_offset] = __float2half(bias);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      scales[group_offset] = __float2bfloat16(final_scale);
      biases[group_offset] = __float2bfloat16(bias);
    }
  }

  // Quantize and pack values
  float inv_scale = (float)max_q / scale;

  for (int i = lane; i < group_size; i += AFQ_WARP_SIZE) {
    int col = group_start + i;
    if (col >= cols)
      continue;

    float val;
    if constexpr (std::is_same_v<T, float>) {
      val = row_w[col];
    } else if constexpr (std::is_same_v<T, __half>) {
      val = __half2float(row_w[col]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      val = __bfloat162float(row_w[col]);
    }

    // Quantize
    float q_float = roundf((val - bias) * inv_scale);
    uint32_t q = min(max((int)q_float, 0), (int)max_q);

    // Pack into u32 using atomic OR
    int packed_col = col / values_per_u32;
    int shift = (col % values_per_u32) * bits;
    atomicOr(&w_q[(int64_t)row * packed_cols + packed_col], q << shift);
  }
}

// ============================================================================
// Extern "C" Launch Functions - Dequantize
// ============================================================================

// ============================================================================
// Configuration
// ============================================================================

// QMV (quantized matrix-vector) kernel configuration
#define QMV_BLOCK_SIZE 256
#define QMV_ROWS_PER_BLOCK 4

// QMM (quantized matrix-matrix) kernel configuration
#define QMM_TILE_M 64
#define QMM_TILE_N 64
#define QMM_TILE_K 32

// ============================================================================
// Quantized Matrix-Vector Multiply (QMV)
// Computes: y = x @ W^T where W is quantized
// x: [M, K], W: [N, K] (quantized), y: [M, N]
// Optimized for small M (generation phase)
// ============================================================================

// QMV kernel for power-of-2 bit widths
template <typename T, int bits, int group_size>
__device__ void
afq_qmv_kernel(const T *__restrict__ x, const uint32_t *__restrict__ w_q,
               const T *__restrict__ scales, const T *__restrict__ biases,
               T *__restrict__ y, int M, int N, int K) {
  constexpr int values_per_u32 = 32 / bits;
  const int packed_K = K * bits / 32;
  const int groups_per_row = K / group_size;

  // Each warp processes one output element y[m, n]
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / AFQ_WARP_SIZE;
  int lane = threadIdx.x % AFQ_WARP_SIZE;

  int total_outputs = M * N;
  if (warp_id >= total_outputs)
    return;

  int m = warp_id / N;
  int n = warp_id % N;

  const T *x_row = x + m * K;
  const uint32_t *w_row = w_q + n * packed_K;
  const T *scales_row = scales + n * groups_per_row;
  const T *biases_row = biases + n * groups_per_row;

  float acc = 0.0f;

  // Each lane processes multiple K elements
  for (int k = lane; k < K; k += AFQ_WARP_SIZE) {
    // Get quantized weight
    int packed_idx = k / values_per_u32;
    int value_idx = k % values_per_u32;
    uint32_t packed = w_row[packed_idx];
    uint32_t q = extract_bits<bits>(packed, value_idx);

    // Get scale and bias
    int group_idx = k / group_size;
    float scale, bias;
    if constexpr (std::is_same_v<T, float>) {
      scale = scales_row[group_idx];
      bias = biases_row[group_idx];
    } else if constexpr (std::is_same_v<T, __half>) {
      scale = __half2float(scales_row[group_idx]);
      bias = __half2float(biases_row[group_idx]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      scale = __bfloat162float(scales_row[group_idx]);
      bias = __bfloat162float(biases_row[group_idx]);
    }

    // Dequantize: w = q * scale + bias
    float w = (float)q * scale + bias;

    // Get input
    float x_val;
    if constexpr (std::is_same_v<T, float>) {
      x_val = x_row[k];
    } else if constexpr (std::is_same_v<T, __half>) {
      x_val = __half2float(x_row[k]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      x_val = __bfloat162float(x_row[k]);
    }

    acc = fmaf(x_val, w, acc);
  }

  // Warp reduce
  acc = warp_reduce_sum(acc);

  // Lane 0 writes result
  if (lane == 0) {
    if constexpr (std::is_same_v<T, float>) {
      y[m * N + n] = acc;
    } else if constexpr (std::is_same_v<T, __half>) {
      y[m * N + n] = __float2half(acc);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      y[m * N + n] = __float2bfloat16(acc);
    }
  }
}

// QMV kernel for 3-bit (non-power-of-2)
template <typename T, int group_size>
__device__ void
afq_qmv_3bit_kernel(const T *__restrict__ x, const uint8_t *__restrict__ w_q,
                    const T *__restrict__ scales, const T *__restrict__ biases,
                    T *__restrict__ y, int M, int N, int K) {
  const int packed_K = (K * 3 + 7) / 8;
  const int groups_per_row = K / group_size;

  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / AFQ_WARP_SIZE;
  int lane = threadIdx.x % AFQ_WARP_SIZE;

  int total_outputs = M * N;
  if (warp_id >= total_outputs)
    return;

  int m = warp_id / N;
  int n = warp_id % N;

  const T *x_row = x + m * K;
  const uint8_t *w_row = w_q + n * packed_K;
  const T *scales_row = scales + n * groups_per_row;
  const T *biases_row = biases + n * groups_per_row;

  float acc = 0.0f;

  for (int k = lane; k < K; k += AFQ_WARP_SIZE) {
    uint32_t q = extract_3bit(w_row, k);

    int group_idx = k / group_size;
    float scale, bias;
    if constexpr (std::is_same_v<T, float>) {
      scale = scales_row[group_idx];
      bias = biases_row[group_idx];
    } else if constexpr (std::is_same_v<T, __half>) {
      scale = __half2float(scales_row[group_idx]);
      bias = __half2float(biases_row[group_idx]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      scale = __bfloat162float(scales_row[group_idx]);
      bias = __bfloat162float(biases_row[group_idx]);
    }

    float w = (float)q * scale + bias;

    float x_val;
    if constexpr (std::is_same_v<T, float>) {
      x_val = x_row[k];
    } else if constexpr (std::is_same_v<T, __half>) {
      x_val = __half2float(x_row[k]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      x_val = __bfloat162float(x_row[k]);
    }

    acc = fmaf(x_val, w, acc);
  }

  acc = warp_reduce_sum(acc);

  if (lane == 0) {
    if constexpr (std::is_same_v<T, float>) {
      y[m * N + n] = acc;
    } else if constexpr (std::is_same_v<T, __half>) {
      y[m * N + n] = __float2half(acc);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      y[m * N + n] = __float2bfloat16(acc);
    }
  }
}

// QMV kernel for 6-bit (non-power-of-2)
template <typename T, int group_size>
__device__ void
afq_qmv_6bit_kernel(const T *__restrict__ x, const uint8_t *__restrict__ w_q,
                    const T *__restrict__ scales, const T *__restrict__ biases,
                    T *__restrict__ y, int M, int N, int K) {
  const int packed_K = (K * 6 + 7) / 8;
  const int groups_per_row = K / group_size;

  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / AFQ_WARP_SIZE;
  int lane = threadIdx.x % AFQ_WARP_SIZE;

  int total_outputs = M * N;
  if (warp_id >= total_outputs)
    return;

  int m = warp_id / N;
  int n = warp_id % N;

  const T *x_row = x + m * K;
  const uint8_t *w_row = w_q + n * packed_K;
  const T *scales_row = scales + n * groups_per_row;
  const T *biases_row = biases + n * groups_per_row;

  float acc = 0.0f;

  for (int k = lane; k < K; k += AFQ_WARP_SIZE) {
    uint32_t q = extract_6bit(w_row, k);

    int group_idx = k / group_size;
    float scale, bias;
    if constexpr (std::is_same_v<T, float>) {
      scale = scales_row[group_idx];
      bias = biases_row[group_idx];
    } else if constexpr (std::is_same_v<T, __half>) {
      scale = __half2float(scales_row[group_idx]);
      bias = __half2float(biases_row[group_idx]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      scale = __bfloat162float(scales_row[group_idx]);
      bias = __bfloat162float(biases_row[group_idx]);
    }

    float w = (float)q * scale + bias;

    float x_val;
    if constexpr (std::is_same_v<T, float>) {
      x_val = x_row[k];
    } else if constexpr (std::is_same_v<T, __half>) {
      x_val = __half2float(x_row[k]);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      x_val = __bfloat162float(x_row[k]);
    }

    acc = fmaf(x_val, w, acc);
  }

  acc = warp_reduce_sum(acc);

  if (lane == 0) {
    if constexpr (std::is_same_v<T, float>) {
      y[m * N + n] = acc;
    } else if constexpr (std::is_same_v<T, __half>) {
      y[m * N + n] = __float2half(acc);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      y[m * N + n] = __float2bfloat16(acc);
    }
  }
}

// ============================================================================
// Quantized Matrix-Matrix Multiply (QMM) - Tiled version
// Computes: y = x @ W^T where W is quantized
// x: [M, K], W: [N, K] (quantized), y: [M, N]
// Optimized for larger M (prefill phase)
// ============================================================================

// Tiled QMM kernel using shared memory
template <typename T, int bits, int group_size, int TILE_M = 32,
          int TILE_N = 32, int TILE_K = 32>
__device__ void
afq_qmm_kernel(const T *__restrict__ x, const uint32_t *__restrict__ w_q,
               const T *__restrict__ scales, const T *__restrict__ biases,
               T *__restrict__ y, int M, int N, int K,
               float (&x_tile)[TILE_M][TILE_K],
               float (&w_tile)[TILE_N][TILE_K]) {
  constexpr int values_per_u32 = 32 / bits;
  const int packed_K = K * bits / 32;
  const int groups_per_row = K / group_size;

  int bm = blockIdx.y * TILE_M;
  int bn = blockIdx.x * TILE_N;
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  // Accumulator
  float acc = 0.0f;

  // Process K dimension in tiles
  for (int bk = 0; bk < K; bk += TILE_K) {
    // Load x tile
    int m_idx = bm + ty;
    int k_idx = bk + tx;
    if (m_idx < M && k_idx < K) {
      if constexpr (std::is_same_v<T, float>) {
        x_tile[ty][tx] = x[m_idx * K + k_idx];
      } else if constexpr (std::is_same_v<T, __half>) {
        x_tile[ty][tx] = __half2float(x[m_idx * K + k_idx]);
      } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        x_tile[ty][tx] = __bfloat162float(x[m_idx * K + k_idx]);
      }
    } else {
      x_tile[ty][tx] = 0.0f;
    }

    // Load and dequantize w tile
    int n_idx = bn + ty;
    if (n_idx < N && k_idx < K) {
      int packed_idx = k_idx / values_per_u32;
      int value_idx = k_idx % values_per_u32;
      uint32_t packed = w_q[n_idx * packed_K + packed_idx];
      uint32_t q = extract_bits<bits>(packed, value_idx);

      int group_idx = k_idx / group_size;
      float scale, bias;
      if constexpr (std::is_same_v<T, float>) {
        scale = scales[n_idx * groups_per_row + group_idx];
        bias = biases[n_idx * groups_per_row + group_idx];
      } else if constexpr (std::is_same_v<T, __half>) {
        scale = __half2float(scales[n_idx * groups_per_row + group_idx]);
        bias = __half2float(biases[n_idx * groups_per_row + group_idx]);
      } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        scale = __bfloat162float(scales[n_idx * groups_per_row + group_idx]);
        bias = __bfloat162float(biases[n_idx * groups_per_row + group_idx]);
      }

      w_tile[ty][tx] = (float)q * scale + bias;
    } else {
      w_tile[ty][tx] = 0.0f;
    }

    __syncthreads();

    // Compute partial dot product
#pragma unroll
    for (int k = 0; k < TILE_K; k++) {
      acc = fmaf(x_tile[ty][k], w_tile[tx][k], acc);
    }

    __syncthreads();
  }

  // Write result
  int m_out = bm + ty;
  int n_out = bn + tx;
  if (m_out < M && n_out < N) {
    if constexpr (std::is_same_v<T, float>) {
      y[m_out * N + n_out] = acc;
    } else if constexpr (std::is_same_v<T, __half>) {
      y[m_out * N + n_out] = __float2half(acc);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      y[m_out * N + n_out] = __float2bfloat16(acc);
    }
  }
}

// ============================================================================
// Extern "C" Launch Functions - QMV
// ============================================================================


// Historical CPU quantization for 3/6 bit: preserve constant-group scale
// and contiguous little-endian bitstream. Each group starts at a word boundary.
template<typename T,int bits,int group_size>
__device__ void afq_quantize_cross_word(const T *input,uint32_t *weight,T *scales,T *biases,int rows,int cols){
    const uint64_t warp=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    const int lane=threadIdx.x&31,groups=cols/group_size;
    if(warp>=uint64_t(rows)*groups)return;
    const uint64_t row=warp/groups;
    const int start=int(warp%groups)*group_size;
    const T *x=input+row*cols;
    float lo=FLT_MAX,hi=-FLT_MAX;
    for(int i=lane;i<group_size;i+=32){float v=static_cast<float>(x[start+i]);lo=fminf(lo,v);hi=fmaxf(hi,v);}
    lo=__shfl_sync(0xffffffffu,warp_reduce_min(lo),0);
    hi=__shfl_sync(0xffffffffu,warp_reduce_max(hi),0);
    constexpr uint32_t mask=(1u<<bits)-1;
    const float range=hi-lo;
    const float scale=fabsf(range)<1e-12f?1.0f:range/float(mask);
    if(lane==0){scales[warp]=static_cast<T>(scale);biases[warp]=static_cast<T>(lo);}
    uint32_t *dst=weight+row*(uint64_t(cols)*bits/32);
    for(int i=lane;i<group_size;i+=32){
        const int col=start+i;
        const float qf=roundf((static_cast<float>(x[col])-lo)/scale);
        const uint32_t v=uint32_t(min(max(int(qf),0),int(mask)));
        const uint64_t offset=uint64_t(col)*bits;
        const unsigned shift=offset%32;
        atomicOr(dst+offset/32,v<<shift);
        if(shift+bits>32)atomicOr(dst+offset/32+1,v>>(32-shift));
    }
}

// One warp per routed output, same fused affine F32 accumulation as QMV.
template<typename T,int bits,int group_size>
__device__ void afq_routed(const T *input,const uint32_t *weight,const T *scales,const T *biases,
    const uint32_t *ids,T *output,uint32_t tokens,uint32_t topk,uint32_t input_routes,
    uint32_t experts,uint32_t n,uint32_t k){
    const uint64_t warp=(uint64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    const unsigned lane=threadIdx.x&31;
    if(warp>=uint64_t(tokens)*topk*n)return;
    const uint64_t route=warp/n,token=route/topk,slot=route%topk;
    const uint32_t expert=ids[route],column=warp%n;
    if(expert>=experts){if(lane==0)output[warp]=static_cast<T>(0.0f);return;}
    const uint64_t wrow=uint64_t(expert)*n+column;
    const uint32_t *w=weight+wrow*(uint64_t(k)*bits/32);
    const T *s=scales+wrow*(k/group_size),*b=biases+wrow*(k/group_size);
    const T *x=input+(token*input_routes+(input_routes==1?0:slot))*k;
    float acc=0;
    for(uint32_t d=lane;d<k;d+=32){
        uint32_t code;
        if constexpr(bits==3)code=extract_3bit(reinterpret_cast<const uint8_t*>(w),d);
        else if constexpr(bits==6)code=extract_6bit(reinterpret_cast<const uint8_t*>(w),d);
        else code=extract_bits<bits>(w[d/(32/bits)],d%(32/bits));
        const float value=float(code)*static_cast<float>(s[d/group_size])+static_cast<float>(b[d/group_size]);
        acc=fmaf(static_cast<float>(x[d]),value,acc);
    }
    acc=warp_reduce_sum(acc);
    if(lane==0)output[warp]=static_cast<T>(acc);
}

extern "C" __global__ void dkr_afq_dequant_f32(const uint32_t *weight,const float *scales,const float *biases,float *output,uint32_t rows,uint32_t cols,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_dequantize_kernel<float,2,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<float,2,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<float,2,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_dequantize_3bit_kernel<float,32>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_3bit_kernel<float,64>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_3bit_kernel<float,128>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_dequantize_kernel<float,4,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<float,4,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<float,4,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_dequantize_6bit_kernel<float,32>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_6bit_kernel<float,64>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_6bit_kernel<float,128>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_dequantize_kernel<float,8,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<float,8,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<float,8,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_quant_f32(const float *input,uint32_t *weight,float *scales,float *biases,uint32_t rows,uint32_t cols,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 3: switch(group){
    case 32: afq_quantize_cross_word<float,3,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_cross_word<float,3,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_cross_word<float,3,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_quantize_cross_word<float,6,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_cross_word<float,6,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_cross_word<float,6,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 2: switch(group){
    case 32: afq_quantize_kernel<float,2,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<float,2,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<float,2,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_quantize_kernel<float,4,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<float,4,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<float,4,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_quantize_kernel<float,8,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<float,8,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<float,8,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_qmv_f32(const float *input,const uint32_t *weight,const float *scales,const float *biases,float *output,uint32_t m,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_qmv_kernel<float,2,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<float,2,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<float,2,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_qmv_3bit_kernel<float,32>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 64: afq_qmv_3bit_kernel<float,64>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 128: afq_qmv_3bit_kernel<float,128>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_qmv_kernel<float,4,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<float,4,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<float,4,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_qmv_6bit_kernel<float,32>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 64: afq_qmv_6bit_kernel<float,64>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 128: afq_qmv_6bit_kernel<float,128>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_qmv_kernel<float,8,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<float,8,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<float,8,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_qmm_f32(const float *input,const uint32_t *weight,const float *scales,const float *biases,float *output,uint32_t m,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  // CTA-uniform dispatch: all nine specializations reuse one tile pair.
  // Allocating inside each specialization multiplies static shared memory
  // to 72 KiB, which cannot be assembled for Pascal (48 KiB limit).
  __shared__ float x_tile[32][32];
  __shared__ float w_tile[32][32];
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_qmm_kernel<float,2,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<float,2,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<float,2,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_qmm_kernel<float,4,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<float,4,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<float,4,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_qmm_kernel<float,8,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<float,8,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<float,8,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_dequant_f16(const uint32_t *weight,const __half *scales,const __half *biases,__half *output,uint32_t rows,uint32_t cols,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_dequantize_kernel<__half,2,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<__half,2,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<__half,2,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_dequantize_3bit_kernel<__half,32>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_3bit_kernel<__half,64>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_3bit_kernel<__half,128>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_dequantize_kernel<__half,4,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<__half,4,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<__half,4,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_dequantize_6bit_kernel<__half,32>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_6bit_kernel<__half,64>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_6bit_kernel<__half,128>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_dequantize_kernel<__half,8,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<__half,8,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<__half,8,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_quant_f16(const __half *input,uint32_t *weight,__half *scales,__half *biases,uint32_t rows,uint32_t cols,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 3: switch(group){
    case 32: afq_quantize_cross_word<__half,3,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_cross_word<__half,3,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_cross_word<__half,3,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_quantize_cross_word<__half,6,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_cross_word<__half,6,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_cross_word<__half,6,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 2: switch(group){
    case 32: afq_quantize_kernel<__half,2,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<__half,2,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<__half,2,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_quantize_kernel<__half,4,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<__half,4,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<__half,4,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_quantize_kernel<__half,8,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<__half,8,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<__half,8,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_qmv_f16(const __half *input,const uint32_t *weight,const __half *scales,const __half *biases,__half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_qmv_kernel<__half,2,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<__half,2,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<__half,2,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_qmv_3bit_kernel<__half,32>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 64: afq_qmv_3bit_kernel<__half,64>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 128: afq_qmv_3bit_kernel<__half,128>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_qmv_kernel<__half,4,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<__half,4,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<__half,4,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_qmv_6bit_kernel<__half,32>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 64: afq_qmv_6bit_kernel<__half,64>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 128: afq_qmv_6bit_kernel<__half,128>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_qmv_kernel<__half,8,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<__half,8,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<__half,8,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_qmm_f16(const __half *input,const uint32_t *weight,const __half *scales,const __half *biases,__half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  // CTA-uniform dispatch: all nine specializations reuse one tile pair.
  // Allocating inside each specialization multiplies static shared memory
  // to 72 KiB, which cannot be assembled for Pascal (48 KiB limit).
  __shared__ float x_tile[32][32];
  __shared__ float w_tile[32][32];
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_qmm_kernel<__half,2,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<__half,2,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<__half,2,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_qmm_kernel<__half,4,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<__half,4,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<__half,4,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_qmm_kernel<__half,8,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<__half,8,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<__half,8,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_dequant_bf16(const uint32_t *weight,const __nv_bfloat16 *scales,const __nv_bfloat16 *biases,__nv_bfloat16 *output,uint32_t rows,uint32_t cols,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_dequantize_kernel<__nv_bfloat16,2,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<__nv_bfloat16,2,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<__nv_bfloat16,2,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_dequantize_3bit_kernel<__nv_bfloat16,32>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_3bit_kernel<__nv_bfloat16,64>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_3bit_kernel<__nv_bfloat16,128>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_dequantize_kernel<__nv_bfloat16,4,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<__nv_bfloat16,4,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<__nv_bfloat16,4,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_dequantize_6bit_kernel<__nv_bfloat16,32>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_6bit_kernel<__nv_bfloat16,64>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_6bit_kernel<__nv_bfloat16,128>(reinterpret_cast<const uint8_t *>(weight),scales,biases,output,rows,cols); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_dequantize_kernel<__nv_bfloat16,8,32>(weight,scales,biases,output,rows,cols); return;
    case 64: afq_dequantize_kernel<__nv_bfloat16,8,64>(weight,scales,biases,output,rows,cols); return;
    case 128: afq_dequantize_kernel<__nv_bfloat16,8,128>(weight,scales,biases,output,rows,cols); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_quant_bf16(const __nv_bfloat16 *input,uint32_t *weight,__nv_bfloat16 *scales,__nv_bfloat16 *biases,uint32_t rows,uint32_t cols,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 3: switch(group){
    case 32: afq_quantize_cross_word<__nv_bfloat16,3,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_cross_word<__nv_bfloat16,3,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_cross_word<__nv_bfloat16,3,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_quantize_cross_word<__nv_bfloat16,6,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_cross_word<__nv_bfloat16,6,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_cross_word<__nv_bfloat16,6,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 2: switch(group){
    case 32: afq_quantize_kernel<__nv_bfloat16,2,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<__nv_bfloat16,2,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<__nv_bfloat16,2,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_quantize_kernel<__nv_bfloat16,4,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<__nv_bfloat16,4,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<__nv_bfloat16,4,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_quantize_kernel<__nv_bfloat16,8,32>(input,weight,scales,biases,rows,cols); return;
    case 64: afq_quantize_kernel<__nv_bfloat16,8,64>(input,weight,scales,biases,rows,cols); return;
    case 128: afq_quantize_kernel<__nv_bfloat16,8,128>(input,weight,scales,biases,rows,cols); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_qmv_bf16(const __nv_bfloat16 *input,const uint32_t *weight,const __nv_bfloat16 *scales,const __nv_bfloat16 *biases,__nv_bfloat16 *output,uint32_t m,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_qmv_kernel<__nv_bfloat16,2,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<__nv_bfloat16,2,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<__nv_bfloat16,2,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_qmv_3bit_kernel<__nv_bfloat16,32>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 64: afq_qmv_3bit_kernel<__nv_bfloat16,64>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 128: afq_qmv_3bit_kernel<__nv_bfloat16,128>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_qmv_kernel<__nv_bfloat16,4,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<__nv_bfloat16,4,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<__nv_bfloat16,4,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_qmv_6bit_kernel<__nv_bfloat16,32>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 64: afq_qmv_6bit_kernel<__nv_bfloat16,64>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    case 128: afq_qmv_6bit_kernel<__nv_bfloat16,128>(input,reinterpret_cast<const uint8_t *>(weight),scales,biases,output,m,n,k); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_qmv_kernel<__nv_bfloat16,8,32>(input,weight,scales,biases,output,m,n,k); return;
    case 64: afq_qmv_kernel<__nv_bfloat16,8,64>(input,weight,scales,biases,output,m,n,k); return;
    case 128: afq_qmv_kernel<__nv_bfloat16,8,128>(input,weight,scales,biases,output,m,n,k); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_qmm_bf16(const __nv_bfloat16 *input,const uint32_t *weight,const __nv_bfloat16 *scales,const __nv_bfloat16 *biases,__nv_bfloat16 *output,uint32_t m,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  // CTA-uniform dispatch: all nine specializations reuse one tile pair.
  // Allocating inside each specialization multiplies static shared memory
  // to 72 KiB, which cannot be assembled for Pascal (48 KiB limit).
  __shared__ float x_tile[32][32];
  __shared__ float w_tile[32][32];
  // All threads in a CTA select the same specialization; never branch per element.
  switch(bits){
  case 2: switch(group){
    case 32: afq_qmm_kernel<__nv_bfloat16,2,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<__nv_bfloat16,2,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<__nv_bfloat16,2,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_qmm_kernel<__nv_bfloat16,4,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<__nv_bfloat16,4,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<__nv_bfloat16,4,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_qmm_kernel<__nv_bfloat16,8,32>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 64: afq_qmm_kernel<__nv_bfloat16,8,64>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    case 128: afq_qmm_kernel<__nv_bfloat16,8,128>(input,weight,scales,biases,output,m,n,k,x_tile,w_tile); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_routed_f32(const float *input,const uint32_t *weight,const float *scales,const float *biases,const uint32_t *ids,float *output,uint32_t tokens,uint32_t topk,uint32_t input_routes,uint32_t experts,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  switch(bits){
  case 2: switch(group){
    case 32: afq_routed<float,2,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<float,2,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<float,2,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_routed<float,3,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<float,3,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<float,3,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_routed<float,4,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<float,4,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<float,4,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_routed<float,6,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<float,6,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<float,6,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_routed<float,8,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<float,8,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<float,8,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_routed_f16(const __half *input,const uint32_t *weight,const __half *scales,const __half *biases,const uint32_t *ids,__half *output,uint32_t tokens,uint32_t topk,uint32_t input_routes,uint32_t experts,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  switch(bits){
  case 2: switch(group){
    case 32: afq_routed<__half,2,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__half,2,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__half,2,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_routed<__half,3,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__half,3,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__half,3,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_routed<__half,4,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__half,4,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__half,4,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_routed<__half,6,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__half,6,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__half,6,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_routed<__half,8,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__half,8,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__half,8,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  default: return;
  }
}

extern "C" __global__ void dkr_afq_routed_bf16(const __nv_bfloat16 *input,const uint32_t *weight,const __nv_bfloat16 *scales,const __nv_bfloat16 *biases,const uint32_t *ids,__nv_bfloat16 *output,uint32_t tokens,uint32_t topk,uint32_t input_routes,uint32_t experts,uint32_t n,uint32_t k,uint32_t bits,uint32_t group){
  switch(bits){
  case 2: switch(group){
    case 32: afq_routed<__nv_bfloat16,2,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__nv_bfloat16,2,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__nv_bfloat16,2,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 3: switch(group){
    case 32: afq_routed<__nv_bfloat16,3,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__nv_bfloat16,3,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__nv_bfloat16,3,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 4: switch(group){
    case 32: afq_routed<__nv_bfloat16,4,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__nv_bfloat16,4,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__nv_bfloat16,4,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 6: switch(group){
    case 32: afq_routed<__nv_bfloat16,6,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__nv_bfloat16,6,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__nv_bfloat16,6,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  case 8: switch(group){
    case 32: afq_routed<__nv_bfloat16,8,32>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 64: afq_routed<__nv_bfloat16,8,64>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    case 128: afq_routed<__nv_bfloat16,8,128>(input,weight,scales,biases,ids,output,tokens,topk,input_routes,experts,n,k); return;
    default: return;
  }
  default: return;
  }
}
