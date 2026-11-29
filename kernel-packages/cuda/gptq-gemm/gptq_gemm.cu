/*
Adapted from https://github.com/turboderp/exllamav2 and
https://github.com/qwopqwop200/GPTQ-for-LLaMa
*/

#include <cstdint>
#include <cstdio>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../../../mistralrs-quant/kernels/gptq/compat.cuh"
#include "../../../mistralrs-quant/kernels/gptq/matrix_view.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_2.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_3.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_4.cuh"
#include "../../../mistralrs-quant/kernels/gptq/qdq_8.cuh"

#define BLOCK_KN_SIZE 128
#define BLOCK_M_SIZE_MAX 8
#define MAX_GROUPS_IN_BLOCK (BLOCK_KN_SIZE / 32)
#define MAX_Q_GEMM_ROWS 50
#define MAX_Q_GEMM_ROWS_8BIT 24
#define MAX_ALT_GEMM_ROWS 8
#define THREADS_X 32
#define THREADS_Y 32
#define DIVIDE(x, size) (((x) + (size) - 1) / (size))

__forceinline__ __device__ half2 dot22_8(half2 (&dq)[4], const half *a_ptr,
                                         const half2 g_result) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 4; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  return __hadd2(result, g_result);
}

__forceinline__ __device__ float dot22_8_f(half2 (&dq)[4], const half *a_ptr) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 4; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  return __half2float(__low2half(result)) + __half2float(__high2half(result));
}

__forceinline__ __device__ half2 dot22_8(half2 (&dq)[4], const half *a_ptr,
                                         const half2 g_result,
                                         const half qs_h) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 4; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  return __hfma2(result, __halves2half2(qs_h, qs_h), g_result);
}

__forceinline__ __device__ half2 dot22_16(half2 (&dq)[8], const half *a_ptr,
                                          const half2 g_result,
                                          const half qs_h) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 8; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  return __hfma2(result, __halves2half2(qs_h, qs_h), g_result);
}

__forceinline__ __device__ half2 dot22_32(half2 (&dq)[16], const half *a_ptr,
                                          const half2 g_result,
                                          const half qs_h) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 16; i += 1)
    result = __hfma2(dq[i], *a2_ptr++, result);
  return __hfma2(result, __halves2half2(qs_h, qs_h), g_result);
}

__forceinline__ __device__ float dot22_8_f(half2 (&dq)[4], const half *a_ptr,
                                           const float g_result,
                                           const float qs_f) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 4; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  float result_f =
      __half2float(__low2half(result)) + __half2float(__high2half(result));
  return fma(result_f, qs_f, g_result);
}

__forceinline__ __device__ float dot22_16_f(half2 (&dq)[8], const half *a_ptr,
                                            const float g_result,
                                            const float qs_f) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 8; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  float result_f =
      __half2float(__low2half(result)) + __half2float(__high2half(result));
  return fma(result_f, qs_f, g_result);
}

__forceinline__ __device__ float dot22_32_f(half2 (&dq)[16], const half *a_ptr,
                                            const float g_result,
                                            const float qs_f) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 16; i += 1)
    result = __hfma2(dq[i], *a2_ptr++, result);
  float result_f =
      __half2float(__low2half(result)) + __half2float(__high2half(result));
  return fma(result_f, qs_f, g_result);
}

__forceinline__ __device__ half dot22_8_h(half2 (&dq)[4], const half *a_ptr,
                                          const half g_result,
                                          const half qs_h) {
  // Use FP32 accumulator to avoid potential overflow since unscaled weights are
  // in the range -128..127

  float result = {};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    half2 w01 = dq[i];
    float w0 = __low2float(w01);
    float w1 = __high2float(w01);
    float x0 = __half2float(*a_ptr++);
    float x1 = __half2float(*a_ptr++);
    result = fma(w0, x0, result);
    result = fma(w1, x1, result);
  }
  float qs = __half2float(qs_h);
  result *= qs;
  half result_h = __float2half_rn(result);
  return __hadd(result_h, g_result);
}

__forceinline__ __device__ half dot22_16_h(half2 (&dq)[8], const half *a_ptr,
                                           const half g_result,
                                           const half qs_h) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 8; i++)
    result = __hfma2(dq[i], *a2_ptr++, result);
  half result_h = __hadd(__low2half(result), __high2half(result));
  return __hfma(result_h, qs_h, g_result);
}

__forceinline__ __device__ half dot22_32_h(half2 (&dq)[16], const half *a_ptr,
                                           const half g_result,
                                           const half qs_h) {
  half2 result = {};
  const half2 *a2_ptr = (const half2 *)a_ptr;
#pragma unroll
  for (int i = 0; i < 16; i += 1)
    result = __hfma2(dq[i], *a2_ptr++, result);
  half result_h = __hadd(__low2half(result), __high2half(result));
  return __hfma(result_h, qs_h, g_result);
}

template <int m_count>
__device__ __forceinline__ void gemm_half_q_half_gptq_4bit_kernel(
    const half *__restrict__ a, const uint32_t *__restrict__ b_q_weight,
    const uint32_t *__restrict__ b_gptq_qzeros,
    const half *__restrict__ b_gptq_scales, half *__restrict__ c,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int *__restrict__ b_q_perm, half (*block_a)[BLOCK_KN_SIZE]) {
  MatrixView_half a_(a, size_m, size_k);
  MatrixView_half_rw c_(c, size_m, size_n);
  MatrixView_q4_row b_gptq_qzeros_(b_gptq_qzeros, groups, size_n);
  MatrixView_half b_gptq_scales_(b_gptq_scales, groups, size_n);

  int t = threadIdx.x;

  // Block
  int offset_n = blockIdx.x * BLOCK_KN_SIZE * 4;
  int offset_m = blockIdx.y * BLOCK_M_SIZE_MAX;
  int offset_k = blockIdx.z * BLOCK_KN_SIZE;

  int end_n = min(offset_n + BLOCK_KN_SIZE * 4, size_n);
  int end_m = min(offset_m + m_count, size_m);
  int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);

  int n = offset_n + t * 4;

  // Preload block_a

  if (offset_k + t < end_k) {
    for (int m = 0; m < m_count; ++m) {
      const half *a_ptr = a_.item_ptr(offset_m + m, 0);
      half *block_a_ptr = block_a[m];

      half a0;
      if (b_q_perm)
        a0 = a_ptr[b_q_perm[offset_k + t]];
      else
        a0 = a_ptr[offset_k + t];
      block_a_ptr[t] = a0;
    }
  }

  // All CTA threads preload activations before the column-tail exit.
  // Output is zeroed on the launch stream before any split-K block.
  __syncthreads();
  if (n >= size_n)
    return;

  // Find initial group
  int groupsize = size_k / groups;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;

  // a, b offset
  int qk = offset_k / (32 / 4);

  const uint32_t *b_ptr = b_q_weight + qk * size_n + n;
  const half *a_ptr = &block_a[0][0];
  int a_stride = BLOCK_KN_SIZE;

  // Initial group
  int zeros[4];
  float scales[4];
  half2 z1z16[4][2];
  half2 y1y16[4][2];
  b_gptq_qzeros_.item4(zeros, group, n);
  b_gptq_scales_.item4_f(scales, group, n);
  dequant_4bit_8_prep_zero(zeros[0] + 1, z1z16[0], y1y16[0]);
  dequant_4bit_8_prep_zero(zeros[1] + 1, z1z16[1], y1y16[1]);
  dequant_4bit_8_prep_zero(zeros[2] + 1, z1z16[2], y1y16[2]);
  dequant_4bit_8_prep_zero(zeros[3] + 1, z1z16[3], y1y16[3]);

  // Column result
  float block_c[m_count][4] = {};

  // Dequantize and multiply
  int k = offset_k;
  while (k < end_k) {
    if (k == nextgroup) {
      group++;
      nextgroup += groupsize;
      b_gptq_qzeros_.item4(zeros, group, n);
      b_gptq_scales_.item4_f(scales, group, n);
      dequant_4bit_8_prep_zero(zeros[0] + 1, z1z16[0], y1y16[0]);
      dequant_4bit_8_prep_zero(zeros[1] + 1, z1z16[1], y1y16[1]);
      dequant_4bit_8_prep_zero(zeros[2] + 1, z1z16[2], y1y16[2]);
      dequant_4bit_8_prep_zero(zeros[3] + 1, z1z16[3], y1y16[3]);
    }

#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int4 *b_ptr4 = (int4 *)b_ptr;
      int4 load_int4 = *b_ptr4;

      half2 dq[4][4];
      dequant_4bit_8_gptq(load_int4.x, dq[0], z1z16[0], y1y16[0], size_n,
                          false);
      dequant_4bit_8_gptq(load_int4.y, dq[1], z1z16[1], y1y16[1], size_n,
                          false);
      dequant_4bit_8_gptq(load_int4.z, dq[2], z1z16[2], y1y16[2], size_n,
                          false);
      dequant_4bit_8_gptq(load_int4.w, dq[3], z1z16[3], y1y16[3], size_n,
                          false);

#pragma unroll
      for (int m = 0; m < m_count; m++) {
        block_c[m][0] = fma(dot22_8_f(dq[0], a_ptr + m * a_stride), scales[0],
                            block_c[m][0]);
        block_c[m][1] = fma(dot22_8_f(dq[1], a_ptr + m * a_stride), scales[1],
                            block_c[m][1]);
        block_c[m][2] = fma(dot22_8_f(dq[2], a_ptr + m * a_stride), scales[2],
                            block_c[m][2]);
        block_c[m][3] = fma(dot22_8_f(dq[3], a_ptr + m * a_stride), scales[3],
                            block_c[m][3]);
      }

      b_ptr += size_n;
      a_ptr += 8;
    }

    k += 32;
  }

  for (int m = 0; m < m_count; m++) {
    half2 *out = (half2 *)c_.item_ptr(offset_m + m, n);
    half2 result01 = __halves2half2(__float2half_rn(block_c[m][0]),
                                    __float2half_rn(block_c[m][1]));
    half2 result23 = __halves2half2(__float2half_rn(block_c[m][2]),
                                    __float2half_rn(block_c[m][3]));
    atomicAdd(out, result01);
    atomicAdd(out + 1, result23);
  }
}

template <int m_count>
__device__ __forceinline__ void gemm_half_q_half_gptq_2bit_kernel(
    const half *__restrict__ a, const uint32_t *__restrict__ b_q_weight,
    const uint32_t *__restrict__ b_gptq_qzeros,
    const half *__restrict__ b_gptq_scales, half *__restrict__ c,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int *__restrict__ b_q_perm, half (*block_a)[BLOCK_KN_SIZE]) {
  MatrixView_half a_(a, size_m, size_k);
  MatrixView_half_rw c_(c, size_m, size_n);
  MatrixView_q2_row b_gptq_qzeros_(b_gptq_qzeros, groups, size_n);
  MatrixView_half b_gptq_scales_(b_gptq_scales, groups, size_n);

  int t = threadIdx.x;

  // Block
  int offset_n = blockIdx.x * BLOCK_KN_SIZE * 4;
  int offset_m = blockIdx.y * BLOCK_M_SIZE_MAX;
  int offset_k = blockIdx.z * BLOCK_KN_SIZE;

  int end_n = min(offset_n + BLOCK_KN_SIZE * 4, size_n);
  int end_m = min(offset_m + m_count, size_m);
  int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);

  int n = offset_n + t * 4;

  // Preload block_a

  if (offset_k + t < end_k) {
    for (int m = 0; m < m_count; ++m) {
      const half *a_ptr = a_.item_ptr(offset_m + m, 0);
      half *block_a_ptr = block_a[m];

      half a0;
      if (b_q_perm)
        a0 = a_ptr[b_q_perm[offset_k + t]];
      else
        a0 = a_ptr[offset_k + t];
      block_a_ptr[t] = a0;
    }
  }

  // All CTA threads preload activations before the column-tail exit.
  // Output is zeroed on the launch stream before any split-K block.
  __syncthreads();
  if (n >= size_n)
    return;

  // Find initial group
  int groupsize = size_k / groups;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;

  // a, b offset
  int qk = offset_k / (32 / 2);

  const uint32_t *b_ptr = b_q_weight + qk * size_n + n;
  const half *a_ptr = &block_a[0][0];
  int a_stride = BLOCK_KN_SIZE;

  // Initial group
  int zeros[4];
  half scales[4];
  b_gptq_qzeros_.item4(zeros, group, n);
  b_gptq_scales_.item4(scales, group, n);
  // Column result
  half block_c[m_count][4] = {};

  // Dequantize and multiply
  int k = offset_k;
  while (k < end_k) {
    if (k == nextgroup) {
      group++;
      nextgroup += groupsize;
      b_gptq_qzeros_.item4(zeros, group, n);
      b_gptq_scales_.item4(scales, group, n);
    }

#pragma unroll
    for (int j = 0; j < 1; j++) {
      const int4 *b_ptr4 = (int4 *)b_ptr;
      int4 load_int4 = *b_ptr4;

      half2 dq[4][8];
      dequant_2bit_16(load_int4.x, dq[0], size_n, zeros[0] + 1);
      dequant_2bit_16(load_int4.y, dq[1], size_n, zeros[1] + 1);
      dequant_2bit_16(load_int4.z, dq[2], size_n, zeros[2] + 1);
      dequant_2bit_16(load_int4.w, dq[3], size_n, zeros[3] + 1);

#pragma unroll
      for (int m = 0; m < m_count; m++) {
        block_c[m][0] =
            dot22_16_h(dq[0], a_ptr + m * a_stride, block_c[m][0], scales[0]);
        block_c[m][1] =
            dot22_16_h(dq[1], a_ptr + m * a_stride, block_c[m][1], scales[1]);
        block_c[m][2] =
            dot22_16_h(dq[2], a_ptr + m * a_stride, block_c[m][2], scales[2]);
        block_c[m][3] =
            dot22_16_h(dq[3], a_ptr + m * a_stride, block_c[m][3], scales[3]);
      }

      b_ptr += size_n;
      a_ptr += 16;
    }

    k += 16;
  }

  for (int m = 0; m < m_count; m++) {
    half2 *out = (half2 *)c_.item_ptr(offset_m + m, n);
    half2 result01 = __halves2half2(block_c[m][0], block_c[m][1]);
    half2 result23 = __halves2half2(block_c[m][2], block_c[m][3]);
    atomicAdd(out, result01);
    atomicAdd(out + 1, result23);
  }
}

template <int m_count>
__device__ __forceinline__ void gemm_half_q_half_gptq_3bit_kernel(
    const half *__restrict__ a, const uint32_t *__restrict__ b_q_weight,
    const uint32_t *__restrict__ b_gptq_qzeros,
    const half *__restrict__ b_gptq_scales, half *__restrict__ c,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int *__restrict__ b_q_perm, half (*block_a)[BLOCK_KN_SIZE]) {
  MatrixView_half a_(a, size_m, size_k);
  MatrixView_half_rw c_(c, size_m, size_n);
  MatrixView_q3_row b_gptq_qzeros_(b_gptq_qzeros, groups, size_n);
  MatrixView_half b_gptq_scales_(b_gptq_scales, groups, size_n);

  int t = threadIdx.x;

  // Block
  int offset_n = blockIdx.x * BLOCK_KN_SIZE * 4;
  int offset_m = blockIdx.y * BLOCK_M_SIZE_MAX;
  int offset_k = blockIdx.z * BLOCK_KN_SIZE;

  int end_n = min(offset_n + BLOCK_KN_SIZE * 4, size_n);
  int end_m = min(offset_m + m_count, size_m);
  int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);

  int n = offset_n + t * 4;

  // Preload block_a

  if (offset_k + t < end_k) {
    for (int m = 0; m < m_count; ++m) {
      const half *a_ptr = a_.item_ptr(offset_m + m, 0);
      half *block_a_ptr = block_a[m];

      half a0;
      if (b_q_perm)
        a0 = a_ptr[b_q_perm[offset_k + t]];
      else
        a0 = a_ptr[offset_k + t];
      block_a_ptr[t] = a0;
    }
  }

  // All CTA threads preload activations before the column-tail exit.
  // Output is zeroed on the launch stream before any split-K block.
  __syncthreads();
  if (n >= size_n)
    return;

  // Find initial group
  int groupsize = size_k / groups;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;

  // a, b offset
  int qk = offset_k / 32 * 3;

  const uint32_t *b_ptr = b_q_weight + qk * size_n + n;
  const half *a_ptr = &block_a[0][0];
  int a_stride = BLOCK_KN_SIZE;

  // Initial group
  int zeros[4];
  half scales[4];
  b_gptq_qzeros_.item4(zeros, group, n);
  b_gptq_scales_.item4(scales, group, n);
  // Column result
  half block_c[m_count][4] = {};

  // Dequantize and multiply
  int k = offset_k;
  while (k < end_k) {
    if (k == nextgroup) {
      group++;
      nextgroup += groupsize;
      b_gptq_qzeros_.item4(zeros, group, n);
      b_gptq_scales_.item4(scales, group, n);
    }

#pragma unroll
    for (int j = 0; j < 1; j++) {
      int4 load_int4[3];
      load_int4[0] = *((int4 *)b_ptr);
      b_ptr += size_n;
      load_int4[1] = *((int4 *)b_ptr);
      b_ptr += size_n;
      load_int4[2] = *((int4 *)b_ptr);
      b_ptr += size_n;

      half2 dq[4][16];
      dequant_3bit_32(load_int4[0].x, load_int4[1].x, load_int4[2].x, dq[0],
                      size_n, zeros[0] + 1);
      dequant_3bit_32(load_int4[0].y, load_int4[1].y, load_int4[2].y, dq[1],
                      size_n, zeros[1] + 1);
      dequant_3bit_32(load_int4[0].z, load_int4[1].z, load_int4[2].z, dq[2],
                      size_n, zeros[2] + 1);
      dequant_3bit_32(load_int4[0].w, load_int4[1].w, load_int4[2].w, dq[3],
                      size_n, zeros[3] + 1);

#pragma unroll
      for (int m = 0; m < m_count; m++) {
        block_c[m][0] =
            dot22_32_h(dq[0], a_ptr + m * a_stride, block_c[m][0], scales[0]);
        block_c[m][1] =
            dot22_32_h(dq[1], a_ptr + m * a_stride, block_c[m][1], scales[1]);
        block_c[m][2] =
            dot22_32_h(dq[2], a_ptr + m * a_stride, block_c[m][2], scales[2]);
        block_c[m][3] =
            dot22_32_h(dq[3], a_ptr + m * a_stride, block_c[m][3], scales[3]);
      }
      a_ptr += 32;
    }

    k += 32;
  }

  for (int m = 0; m < m_count; m++) {
    half2 *out = (half2 *)c_.item_ptr(offset_m + m, n);
    half2 result01 = __halves2half2(block_c[m][0], block_c[m][1]);
    half2 result23 = __halves2half2(block_c[m][2], block_c[m][3]);
    atomicAdd(out, result01);
    atomicAdd(out + 1, result23);
  }
}

template <int m_count>
__device__ __forceinline__ void gemm_half_q_half_gptq_8bit_kernel(
    const half *__restrict__ a, const uint32_t *__restrict__ b_q_weight,
    const uint32_t *__restrict__ b_gptq_qzeros,
    const half *__restrict__ b_gptq_scales, half *__restrict__ c,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int *__restrict__ b_q_perm, half (*block_a)[BLOCK_KN_SIZE]) {
  MatrixView_half a_(a, size_m, size_k);
  MatrixView_half_rw c_(c, size_m, size_n);
  MatrixView_q8_row b_gptq_qzeros_(b_gptq_qzeros, groups, size_n);
  MatrixView_half b_gptq_scales_(b_gptq_scales, groups, size_n);

  int t = threadIdx.x;

  // Block
  int offset_n = blockIdx.x * BLOCK_KN_SIZE * 4;
  int offset_m = blockIdx.y * BLOCK_M_SIZE_MAX;
  int offset_k = blockIdx.z * BLOCK_KN_SIZE;

  int end_n = min(offset_n + BLOCK_KN_SIZE * 4, size_n);
  int end_m = min(offset_m + m_count, size_m);
  int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);

  int n = offset_n + t * 4;

  // Preload block_a

  if (offset_k + t < end_k) {
    for (int m = 0; m < m_count; ++m) {
      const half *a_ptr = a_.item_ptr(offset_m + m, 0);
      half *block_a_ptr = block_a[m];

      half a0;
      if (b_q_perm)
        a0 = a_ptr[b_q_perm[offset_k + t]];
      else
        a0 = a_ptr[offset_k + t];
      block_a_ptr[t] = a0;
    }
  }

  // All CTA threads preload activations before the column-tail exit.
  // Output is zeroed on the launch stream before any split-K block.
  __syncthreads();
  if (n >= size_n)
    return;

  // Find initial group
  int groupsize = size_k / groups;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;

  // a, b offset
  int qk = offset_k / (32 / 8);

  const uint32_t *b_ptr = b_q_weight + qk * size_n + n;
  const half *a_ptr = &block_a[0][0];
  int a_stride = BLOCK_KN_SIZE;

  // Initial group
  int zeros[4];
  half scales[4];
  b_gptq_qzeros_.item4(zeros, group, n);
  b_gptq_scales_.item4(scales, group, n);
  // Column result
  half block_c[m_count][4] = {};

  // Dequantize and multiply
  int k = offset_k;
  while (k < end_k) {
    if (k == nextgroup) {
      group++;
      nextgroup += groupsize;
      b_gptq_qzeros_.item4(zeros, group, n);
      b_gptq_scales_.item4(scales, group, n);
    }

#pragma unroll
    for (int j = 0; j < 4; j++) {
      int4 load_int4[2];
      load_int4[0] = *((int4 *)b_ptr);
      b_ptr += size_n;
      load_int4[1] = *((int4 *)b_ptr);
      b_ptr += size_n;

      half2 dq[4][4];
      dequant_8bit_8(load_int4[0].x, load_int4[1].x, dq[0], size_n,
                     zeros[0] + 1);
      dequant_8bit_8(load_int4[0].y, load_int4[1].y, dq[1], size_n,
                     zeros[1] + 1);
      dequant_8bit_8(load_int4[0].z, load_int4[1].z, dq[2], size_n,
                     zeros[2] + 1);
      dequant_8bit_8(load_int4[0].w, load_int4[1].w, dq[3], size_n,
                     zeros[3] + 1);

      for (int m = 0; m < m_count; m++) {
        block_c[m][0] =
            dot22_8_h(dq[0], a_ptr + m * a_stride, block_c[m][0], scales[0]);
        block_c[m][1] =
            dot22_8_h(dq[1], a_ptr + m * a_stride, block_c[m][1], scales[1]);
        block_c[m][2] =
            dot22_8_h(dq[2], a_ptr + m * a_stride, block_c[m][2], scales[2]);
        block_c[m][3] =
            dot22_8_h(dq[3], a_ptr + m * a_stride, block_c[m][3], scales[3]);
      }
      a_ptr += 8;
    }
    k += 32;
  }

  for (int m = 0; m < m_count; m++) {
    half2 *out = (half2 *)c_.item_ptr(offset_m + m, n);
    half2 result01 = __halves2half2(block_c[m][0], block_c[m][1]);
    half2 result23 = __halves2half2(block_c[m][2], block_c[m][3]);
    atomicAdd(out, result01);
    atomicAdd(out + 1, result23);
  }
}

extern "C" __global__ void dkr_gptq_gemm_gptq4_f16(const half *activation,const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
  const half2 *vec=reinterpret_cast<const half2 *>(activation);
  const uint32_t *mat=reinterpret_cast<const uint32_t *>(weight);
  const uint32_t *packed_zeros=reinterpret_cast<const uint32_t *>(zeros);
  const int *g_idx=index;
  half *mul=output;
  const int batch=int(m), height=int(uint64_t(k)*4/32), width=int(n);
  (void)groups;
  int zero_width = width / 8;
  int vec_height = height * 4;
  const int blockwidth2 = BLOCK_KN_SIZE / 2;
  int b = blockIdx.y * BLOCK_M_SIZE_MAX;
  int b_end = min(BLOCK_M_SIZE_MAX, batch - b);
  int h = BLOCK_KN_SIZE * blockIdx.z / 8;
  int h_end = min(BLOCK_KN_SIZE / 8, height - h) * 4;
  int w = BLOCK_KN_SIZE * blockIdx.x + threadIdx.x;

  __shared__ half2 blockvec[BLOCK_M_SIZE_MAX][blockwidth2];
  if (threadIdx.x < h_end) {
    for (int m = 0; m < b_end; ++m) {
      blockvec[m][threadIdx.x] =
          vec[(m + b) * vec_height + blockIdx.z * BLOCK_KN_SIZE / 2 +
              threadIdx.x];
    }
  }

  __shared__ half2 deq2[256][8];
  int val = threadIdx.x / 8;
  int off = threadIdx.x % 8;
  for (; val < 256; val += BLOCK_KN_SIZE / 8) {
    deq2[val][off] =
        __halves2half2(__int2half_rn(val & 0xF), __int2half_rn(val >> 4));
  }

  __syncthreads();
  if (w >= width)
    return;

  int i = width * h + w;
  int g_h = h * 8;
  int cursor = 0;
  int z_w = w / 8;
  int z_mod = (w % 8) * 4;
  half2 res2;
  half res[BLOCK_M_SIZE_MAX] = {};

  unsigned int tmp;
  while (cursor < h_end) {
    tmp = mat[i];
    half2 scales_tmp[4];
    half2 zeros_tmp[4];
    for (int tmp_k = 0; tmp_k < 4; tmp_k++) {
      int g = g_idx[g_h + (cursor + tmp_k) * 2];
      int g2 = g_idx[g_h + (cursor + tmp_k) * 2 + 1];
      half scale_f = scales[g * width + w];
      half scale_f2 = scales[g2 * width + w];
      half2 scale = __halves2half2(scale_f, scale_f2);
      half2 zero = __halves2half2(
          __hmul(scale_f,
                 __int2half_rn(-((packed_zeros[g * zero_width + z_w] >> z_mod) & 0xF) -
                               1)),
          __hmul(scale_f2,
                 __int2half_rn(
                     -((packed_zeros[g2 * zero_width + z_w] >> z_mod) & 0xF) - 1)));
      scales_tmp[tmp_k] = scale;
      zeros_tmp[tmp_k] = zero;
    }
    for (int m = 0; m < b_end; m++) {
#ifndef USE_ROCM
      res2 = {};
#else
      res2.x = __half_as_ushort(__float2half(0));
      res2.y = __half_as_ushort(__float2half(0));
#endif
      res2 = __hfma2(
          __hfma2(deq2[(tmp >> 0) & 0xff][off], scales_tmp[0], zeros_tmp[0]),
          blockvec[m][cursor + 0], res2);
      res2 = __hfma2(
          __hfma2(deq2[(tmp >> 8) & 0xff][off], scales_tmp[1], zeros_tmp[1]),
          blockvec[m][cursor + 1], res2);
      res2 = __hfma2(
          __hfma2(deq2[(tmp >> 16) & 0xff][off], scales_tmp[2], zeros_tmp[2]),
          blockvec[m][cursor + 2], res2);
      res2 = __hfma2(
          __hfma2(deq2[(tmp >> 24) & 0xff][off], scales_tmp[3], zeros_tmp[3]),
          blockvec[m][cursor + 3], res2);
#ifndef USE_ROCM
      res[m] = __hadd(res[m], __hadd(res2.x, res2.y));
#else
      res[m] = __hadd(
          res[m], __hadd(__ushort_as_half(res2.x), __ushort_as_half(res2.y)));
#endif
    }
    i += width;
    cursor += 4;
  }
  for (int m = 0; m < b_end; m++) {
    atomicAdd(&mul[(b + m) * width + w], res[m]);
  }
}

extern "C" __global__ void dkr_gptq_gemm_gptq8_f16(const half *activation,const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
  const half2 *vec=reinterpret_cast<const half2 *>(activation);
  const uint32_t *mat=reinterpret_cast<const uint32_t *>(weight);
  const uint32_t *packed_zeros=reinterpret_cast<const uint32_t *>(zeros);
  const int *g_idx=index;
  half *mul=output;
  const int batch=int(m), height=int(uint64_t(k)*8/32), width=int(n);
  (void)groups;
  int zero_width = width / 4;
  int vec_height = height * 2;
  const int blockwidth2 = BLOCK_KN_SIZE / 2;
  int b = blockIdx.y * BLOCK_M_SIZE_MAX;
  int b_end = min(BLOCK_M_SIZE_MAX, batch - b);
  int h = BLOCK_KN_SIZE * blockIdx.z / 4;
  int h_end = min(BLOCK_KN_SIZE / 4, height - h) * 2;
  int w = BLOCK_KN_SIZE * blockIdx.x + threadIdx.x;

  __shared__ half2 blockvec[BLOCK_M_SIZE_MAX][blockwidth2];
  if (threadIdx.x < h_end) {
    for (int m = 0; m < b_end; ++m) {
      blockvec[m][threadIdx.x] =
          vec[(m + b) * vec_height + blockIdx.z * BLOCK_KN_SIZE / 2 +
              threadIdx.x];
    }
  }

  __syncthreads();
  if (w >= width)
    return;

  int i = width * h + w;
  int g_h = h * 4;
  int cursor = 0;
  int z_w = w / 4;
  int z_mod = (w % 4) * 8;
  half2 res2;
  half res[BLOCK_M_SIZE_MAX] = {};

  unsigned int tmp;
  while (cursor < h_end) {
    tmp = mat[i];
    half2 scales_tmp[2];
    half2 zeros_tmp[2];
    for (int tmp_k = 0; tmp_k < 2; tmp_k++) {
      int g = g_idx[g_h + (cursor + tmp_k) * 2];
      int g2 = g_idx[g_h + (cursor + tmp_k) * 2 + 1];
      half scale_f = scales[g * width + w];
      half scale_f2 = scales[g2 * width + w];
      half2 scale = __halves2half2(scale_f, scale_f2);
      half2 zero = __halves2half2(
          __hmul(scale_f,
                 __int2half_rn(
                     -((packed_zeros[g * zero_width + z_w] >> z_mod) & 0xff) - 1)),
          __hmul(scale_f2,
                 __int2half_rn(
                     -((packed_zeros[g2 * zero_width + z_w] >> z_mod) & 0xff) - 1)));
      scales_tmp[tmp_k] = scale;
      zeros_tmp[tmp_k] = zero;
    }
    for (int m = 0; m < b_end; m++) {
#ifndef USE_ROCM
      res2 = {};
#else
      res2.x = __half_as_ushort(__float2half(0));
      res2.y = __half_as_ushort(__float2half(0));
#endif
      half2 v12 = __halves2half2(__int2half_rn(tmp & 0xFF),
                                 __int2half_rn((tmp >> 8) & 0xFF));
      res2 = __hfma2(__hfma2(v12, scales_tmp[0], zeros_tmp[0]),
                     blockvec[m][cursor + 0], res2);
      half2 v34 = __halves2half2(__int2half_rn((tmp >> 16) & 0xFF),
                                 __int2half_rn((tmp >> 24) & 0xFF));
      res2 = __hfma2(__hfma2(v34, scales_tmp[1], zeros_tmp[1]),
                     blockvec[m][cursor + 1], res2);
#ifndef USE_ROCM
      res[m] = __hadd(res[m], __hadd(res2.x, res2.y));
#else
      res[m] = __hadd(
          res[m], __hadd(__ushort_as_half(res2.x), __ushort_as_half(res2.y)));
#endif
    }
    i += width;
    cursor += 2;
  }
  for (int m = 0; m < b_end; m++) {
    atomicAdd(&mul[(b + m) * width + w], res[m]);
  }
}


extern "C" __global__ void dkr_gptq_gemm_exllama2_f16(const half *activation,const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
  __shared__ __align__(4) half block_a[BLOCK_M_SIZE_MAX][BLOCK_KN_SIZE];
  const int remaining=int(m)-int(blockIdx.y)*BLOCK_M_SIZE_MAX;
  const int count=min(BLOCK_M_SIZE_MAX,remaining);
  // CTA-uniform dispatch, with every historical M_COUNT specialization.
  switch(count) {
    case 1: gemm_half_q_half_gptq_2bit_kernel<1>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 2: gemm_half_q_half_gptq_2bit_kernel<2>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 3: gemm_half_q_half_gptq_2bit_kernel<3>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 4: gemm_half_q_half_gptq_2bit_kernel<4>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 5: gemm_half_q_half_gptq_2bit_kernel<5>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 6: gemm_half_q_half_gptq_2bit_kernel<6>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 7: gemm_half_q_half_gptq_2bit_kernel<7>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 8: gemm_half_q_half_gptq_2bit_kernel<8>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    default: break;
  }
}

extern "C" __global__ void dkr_gptq_gemm_exllama3_f16(const half *activation,const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
  __shared__ __align__(4) half block_a[BLOCK_M_SIZE_MAX][BLOCK_KN_SIZE];
  const int remaining=int(m)-int(blockIdx.y)*BLOCK_M_SIZE_MAX;
  const int count=min(BLOCK_M_SIZE_MAX,remaining);
  // CTA-uniform dispatch, with every historical M_COUNT specialization.
  switch(count) {
    case 1: gemm_half_q_half_gptq_3bit_kernel<1>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 2: gemm_half_q_half_gptq_3bit_kernel<2>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 3: gemm_half_q_half_gptq_3bit_kernel<3>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 4: gemm_half_q_half_gptq_3bit_kernel<4>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 5: gemm_half_q_half_gptq_3bit_kernel<5>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 6: gemm_half_q_half_gptq_3bit_kernel<6>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 7: gemm_half_q_half_gptq_3bit_kernel<7>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 8: gemm_half_q_half_gptq_3bit_kernel<8>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    default: break;
  }
}

extern "C" __global__ void dkr_gptq_gemm_exllama4_f16(const half *activation,const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
  __shared__ __align__(4) half block_a[BLOCK_M_SIZE_MAX][BLOCK_KN_SIZE];
  const int remaining=int(m)-int(blockIdx.y)*BLOCK_M_SIZE_MAX;
  const int count=min(BLOCK_M_SIZE_MAX,remaining);
  // CTA-uniform dispatch, with every historical M_COUNT specialization.
  switch(count) {
    case 1: gemm_half_q_half_gptq_4bit_kernel<1>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 2: gemm_half_q_half_gptq_4bit_kernel<2>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 3: gemm_half_q_half_gptq_4bit_kernel<3>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 4: gemm_half_q_half_gptq_4bit_kernel<4>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 5: gemm_half_q_half_gptq_4bit_kernel<5>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 6: gemm_half_q_half_gptq_4bit_kernel<6>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 7: gemm_half_q_half_gptq_4bit_kernel<7>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 8: gemm_half_q_half_gptq_4bit_kernel<8>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    default: break;
  }
}

extern "C" __global__ void dkr_gptq_gemm_exllama8_f16(const half *activation,const int32_t *weight,const int32_t *zeros,const half *scales,const int32_t *index,half *output,uint32_t m,uint32_t n,uint32_t k,uint32_t groups) {
  __shared__ __align__(4) half block_a[BLOCK_M_SIZE_MAX][BLOCK_KN_SIZE];
  const int remaining=int(m)-int(blockIdx.y)*BLOCK_M_SIZE_MAX;
  const int count=min(BLOCK_M_SIZE_MAX,remaining);
  // CTA-uniform dispatch, with every historical M_COUNT specialization.
  switch(count) {
    case 1: gemm_half_q_half_gptq_8bit_kernel<1>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 2: gemm_half_q_half_gptq_8bit_kernel<2>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 3: gemm_half_q_half_gptq_8bit_kernel<3>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 4: gemm_half_q_half_gptq_8bit_kernel<4>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 5: gemm_half_q_half_gptq_8bit_kernel<5>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 6: gemm_half_q_half_gptq_8bit_kernel<6>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 7: gemm_half_q_half_gptq_8bit_kernel<7>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    case 8: gemm_half_q_half_gptq_8bit_kernel<8>(activation,reinterpret_cast<const uint32_t *>(weight),reinterpret_cast<const uint32_t *>(zeros),scales,output,int(m),int(n),int(k),int(groups),index,block_a); break;
    default: break;
  }
}
