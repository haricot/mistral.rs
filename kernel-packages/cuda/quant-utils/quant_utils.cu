#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// Signed integer operands use their corresponding unsigned object representation.
// No signed shift or overflow; Rust validates shift < width before launch.
__device__ __forceinline__ uint32_t element_index() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

extern "C" __global__ void dkr_quant_utils_and_u8(const uint8_t *lhs, const uint8_t *rhs, uint8_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint8_t>(lhs[i] & rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_or_u8(const uint8_t *lhs, const uint8_t *rhs, uint8_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint8_t>(lhs[i] | rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_xor_u8(const uint8_t *lhs, const uint8_t *rhs, uint8_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint8_t>(lhs[i] ^ rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_leftshift_u8(const uint8_t *input, uint8_t *output, uint32_t elements, uint32_t shift) {
    const uint32_t i = element_index();
    if (i < elements && shift < sizeof(uint8_t) * 8u)
        output[i] = static_cast<uint8_t>(input[i] << shift);
}

extern "C" __global__ void dkr_quant_utils_and_u32(const uint32_t *lhs, const uint32_t *rhs, uint32_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint32_t>(lhs[i] & rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_or_u32(const uint32_t *lhs, const uint32_t *rhs, uint32_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint32_t>(lhs[i] | rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_xor_u32(const uint32_t *lhs, const uint32_t *rhs, uint32_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint32_t>(lhs[i] ^ rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_leftshift_u32(const uint32_t *input, uint32_t *output, uint32_t elements, uint32_t shift) {
    const uint32_t i = element_index();
    if (i < elements && shift < sizeof(uint32_t) * 8u)
        output[i] = static_cast<uint32_t>(input[i] << shift);
}

extern "C" __global__ void dkr_quant_utils_and_i32(const uint32_t *lhs, const uint32_t *rhs, uint32_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint32_t>(lhs[i] & rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_or_i32(const uint32_t *lhs, const uint32_t *rhs, uint32_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint32_t>(lhs[i] | rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_xor_i32(const uint32_t *lhs, const uint32_t *rhs, uint32_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint32_t>(lhs[i] ^ rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_leftshift_i32(const uint32_t *input, uint32_t *output, uint32_t elements, uint32_t shift) {
    const uint32_t i = element_index();
    if (i < elements && shift < sizeof(uint32_t) * 8u)
        output[i] = static_cast<uint32_t>(input[i] << shift);
}

extern "C" __global__ void dkr_quant_utils_and_i64(const uint64_t *lhs, const uint64_t *rhs, uint64_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint64_t>(lhs[i] & rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_or_i64(const uint64_t *lhs, const uint64_t *rhs, uint64_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint64_t>(lhs[i] | rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_xor_i64(const uint64_t *lhs, const uint64_t *rhs, uint64_t *output, uint32_t elements) {
    const uint32_t i = element_index();
    if (i < elements) output[i] = static_cast<uint64_t>(lhs[i] ^ rhs[i]);
}

extern "C" __global__ void dkr_quant_utils_leftshift_i64(const uint64_t *input, uint64_t *output, uint32_t elements, uint32_t shift) {
    const uint32_t i = element_index();
    if (i < elements && shift < sizeof(uint64_t) * 8u)
        output[i] = static_cast<uint64_t>(input[i] << shift);
}

extern "C" __global__ void dkr_quant_utils_softcap_f32(const float *input, float *output, uint32_t elements, float cap) {
    const uint32_t i = element_index();
    if (i < elements) {
        const float x = input[i];
        output[i] = tanhf(x / cap) * cap;
    }
}

extern "C" __global__ void dkr_quant_utils_softcap_f16(const __half *input, float *output, uint32_t elements, float cap) {
    const uint32_t i = element_index();
    if (i < elements) {
        const float x = __half2float(input[i]);
        output[i] = tanhf(x / cap) * cap;
    }
}

extern "C" __global__ void dkr_quant_utils_softcap_bf16(const uint16_t *input, float *output, uint32_t elements, float cap) {
    const uint32_t i = element_index();
    if (i < elements) {
        const float x = __uint_as_float(static_cast<uint32_t>(input[i]) << 16);
        output[i] = tanhf(x / cap) * cap;
    }
}
