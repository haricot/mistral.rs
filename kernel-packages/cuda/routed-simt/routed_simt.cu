#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mistralrs_routed_lora {

constexpr uint32_t kInvalidId = UINT32_MAX;
constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;
constexpr int kGroupedRouteTile = 2;
constexpr int kGroupedRankTile = 4;
constexpr int kGroupedOutputTile = 64;
constexpr int kMaxRank = 512;
constexpr int kWmmaTile = 16;
constexpr int kWmmaRankCap = 128;

static_assert(kWmmaRankCap == kWarps * kWmmaTile);

struct alignas(8) AdapterWeight {
  uint64_t a;
  uint64_t b;
  uint64_t scales;
  uint32_t rank;
  uint32_t rank_stride;
  float scale;
  uint32_t flags;
};

static_assert(sizeof(AdapterWeight) == 40);
static_assert(offsetof(AdapterWeight, rank) == 24);
static_assert(offsetof(AdapterWeight, scale) == 32);

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__device__ __forceinline__ int rank_subgroup_width(int rank) {
  return rank <= 8 ? 8 : (rank <= 16 ? 16 : 32);
}

__device__ __forceinline__ float subgroup_sum(float value, int width,
                                              uint32_t mask) {
  for (int offset = width / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(mask, value, offset, width);
  }
  return value;
}

template <typename T> struct ElementOps;

template <> struct ElementOps<float> {
  using Pair = float2;

  __device__ __forceinline__ static float to_float(float value) {
    return value;
  }

  __device__ __forceinline__ static float from_float(float value) {
    return value;
  }

  __device__ __forceinline__ static float pair_dot(Pair lhs, Pair rhs) {
    return lhs.x * rhs.x + lhs.y * rhs.y;
  }
};

template <> struct ElementOps<__half> {
  using Pair = half2;

  __device__ __forceinline__ static float to_float(__half value) {
    return __half2float(value);
  }

  __device__ __forceinline__ static __half from_float(float value) {
    return __float2half_rn(value);
  }

  __device__ __forceinline__ static float pair_dot(Pair lhs, Pair rhs) {
    const float2 lhs_f = __half22float2(lhs);
    const float2 rhs_f = __half22float2(rhs);
    return lhs_f.x * rhs_f.x + lhs_f.y * rhs_f.y;
  }
};

template <> struct ElementOps<__nv_bfloat16> {
  using Pair = __nv_bfloat162;

  __device__ __forceinline__ static float to_float(__nv_bfloat16 value) {
    return __bfloat162float(value);
  }

  __device__ __forceinline__ static __nv_bfloat16 from_float(float value) {
    return __float2bfloat16(value);
  }

  __device__ __forceinline__ static float pair_dot(Pair lhs, Pair rhs) {
    return __bfloat162float(lhs.x) * __bfloat162float(rhs.x) +
           __bfloat162float(lhs.y) * __bfloat162float(rhs.y);
  }
};

template <typename T>
__device__ __forceinline__ float warp_dot(const T *lhs, const T *rhs,
                                          int length) {
  const int lane = threadIdx.x % kWarpSize;
  float sum = 0.0f;
  using Pair = typename ElementOps<T>::Pair;
  const uintptr_t alignment =
      reinterpret_cast<uintptr_t>(lhs) | reinterpret_cast<uintptr_t>(rhs);
  if ((length & 1) == 0 && (alignment & (alignof(Pair) - 1)) == 0) {
    const Pair *lhs_pairs = reinterpret_cast<const Pair *>(lhs);
    const Pair *rhs_pairs = reinterpret_cast<const Pair *>(rhs);
    const int pair_count = length / 2;
    for (int index = lane; index < pair_count; index += kWarpSize) {
      sum += ElementOps<T>::pair_dot(lhs_pairs[index], rhs_pairs[index]);
    }
  } else {
    for (int index = lane; index < length; index += kWarpSize) {
      sum += ElementOps<T>::to_float(lhs[index]) *
             ElementOps<T>::to_float(rhs[index]);
    }
  }
  return warp_sum(sum);
}

struct WeightView {
  const AdapterWeight *descriptor;
  uint32_t expert;
};

__device__ __forceinline__ WeightView weight_view(const AdapterWeight *weights,
                                                  uint32_t pair_id, int slice,
                                                  int num_experts,
                                                  int num_adapter_slots) {
  if (pair_id == kInvalidId || num_experts <= 0) {
    return {nullptr, 0};
  }
  const uint32_t slot = pair_id / static_cast<uint32_t>(num_experts);
  const uint32_t expert = pair_id - slot * static_cast<uint32_t>(num_experts);
  if (slot >= static_cast<uint32_t>(num_adapter_slots) ||
      expert >= static_cast<uint32_t>(num_experts)) {
    return {nullptr, 0};
  }
  const AdapterWeight *descriptor =
      weights + static_cast<size_t>(slice) * num_adapter_slots + slot;
  if (descriptor->a == 0 || descriptor->b == 0 || descriptor->rank == 0 ||
      descriptor->rank > descriptor->rank_stride ||
      descriptor->rank > kMaxRank) {
    return {nullptr, 0};
  }
  return {descriptor, expert};
}

__device__ __forceinline__ uint32_t pair_for_route(
    const uint32_t *token_adapter_slots, const uint32_t *topk_expert_ids,
    uint32_t route, int top_k, int num_experts, int num_adapter_slots) {
  const uint32_t slot =
      token_adapter_slots == nullptr ? 0 : token_adapter_slots[route / top_k];
  const uint32_t expert = topk_expert_ids[route];
  if (slot == kInvalidId || slot >= static_cast<uint32_t>(num_adapter_slots) ||
      expert >= static_cast<uint32_t>(num_experts)) {
    return kInvalidId;
  }
  return slot * static_cast<uint32_t>(num_experts) + expert;
}

__device__ __forceinline__ uint32_t
input_row_for_route(uint32_t route, const uint32_t *route_input_rows,
                    int input_mode, int top_k) {
  if (route_input_rows != nullptr) {
    return route_input_rows[route];
  }
  return input_mode == 1 ? route / static_cast<uint32_t>(top_k) : route;
}

__device__ __forceinline__ uint32_t
output_row_for_route(uint32_t route, const uint32_t *route_output_rows) {
  return route_output_rows == nullptr ? route : route_output_rows[route];
}

template <typename T>
__device__ __forceinline__ void
fused_direct(const T *__restrict__ input, T *__restrict__ output,
             const AdapterWeight *__restrict__ weights,
             const uint32_t *__restrict__ token_adapter_slots,
             const uint32_t *__restrict__ topk_expert_ids,
             const uint32_t *__restrict__ route_input_rows,
             const uint32_t *__restrict__ route_output_rows,
             const float *__restrict__ route_output_scales, int num_routes,
             int top_k, int num_experts, int num_adapter_slots, int num_slices,
             int input_features, int output_features, int output_row_stride,
             int output_slice_stride, int input_mode, int output_splits, float *hidden, uint32_t input_rows) {
  const uint32_t route = static_cast<uint32_t>(blockIdx.x);
  const int slice = static_cast<int>(blockIdx.y);
  const int output_split = static_cast<int>(blockIdx.z);
  if (route >= static_cast<uint32_t>(num_routes) || slice >= num_slices ||
      output_split >= output_splits) {
    return;
  }
  const uint32_t pair =
      pair_for_route(token_adapter_slots, topk_expert_ids, route, top_k,
                     num_experts, num_adapter_slots);
  const WeightView view =
      weight_view(weights, pair, slice, num_experts, num_adapter_slots);
  if (view.descriptor == nullptr) {
    return;
  }

  const AdapterWeight descriptor = *view.descriptor;
  const T *a = reinterpret_cast<const T *>(descriptor.a) +
               static_cast<size_t>(view.expert) * descriptor.rank_stride *
                   input_features;
  const T *b = reinterpret_cast<const T *>(descriptor.b) +
               static_cast<size_t>(view.expert) * output_features *
                   descriptor.rank_stride;
  const float scale =
      descriptor.scales == 0
          ? descriptor.scale
          : reinterpret_cast<const float *>(descriptor.scales)[view.expert];
  if (scale == 0.0f) {
    return;
  }
  const uint32_t input_row_index =
      input_row_for_route(route, route_input_rows, input_mode, top_k);
  if (input_row_index >= input_rows) return;
  const T *input_row =
      input + static_cast<size_t>(input_row_index) * input_features;

  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  for (int rank_row = warp; rank_row < static_cast<int>(descriptor.rank);
       rank_row += kWarps) {
    const float value =
        warp_dot(input_row, a + static_cast<size_t>(rank_row) * input_features,
                 input_features);
    if (lane == 0) {
      hidden[rank_row] = value;
    }
  }
  __syncthreads();

  float routed_scale = scale;
  if (route_output_scales != nullptr) {
    routed_scale *= route_output_scales[route];
  }
  const uint32_t output_row = output_row_for_route(route, route_output_rows);
  if (output_row >= static_cast<uint32_t>(num_routes)) return;
  T *output_row_ptr = output +
                      static_cast<size_t>(output_row) * output_row_stride +
                      static_cast<size_t>(slice) * output_slice_stride;
  const int columns_per_split =
      (output_features + output_splits - 1) / output_splits;
  const int output_begin = output_split * columns_per_split;
  const int output_end = min(output_features, output_begin + columns_per_split);
  const int subgroup_width = rank_subgroup_width(descriptor.rank);
  const int subgroup_lane = threadIdx.x % subgroup_width;
  const int subgroup = threadIdx.x / subgroup_width;
  const int subgroups_per_block = blockDim.x / subgroup_width;
  const int subgroup_in_warp = (threadIdx.x % kWarpSize) / subgroup_width;
  const uint32_t subgroup_mask =
      subgroup_width == kWarpSize ? 0xffffffffU
                                  : ((1U << subgroup_width) - 1U)
                                        << (subgroup_in_warp * subgroup_width);
  for (int output_col = output_begin + subgroup; output_col < output_end;
       output_col += subgroups_per_block) {
    const T *b_row =
        b + static_cast<size_t>(output_col) * descriptor.rank_stride;
    float sum = 0.0f;
    for (uint32_t rank_col = subgroup_lane; rank_col < descriptor.rank;
         rank_col += subgroup_width) {
      sum += ElementOps<T>::to_float(b_row[rank_col]) * hidden[rank_col];
    }
    sum = subgroup_sum(sum, subgroup_width, subgroup_mask);
    if (subgroup_lane == 0) {
      const float base = ElementOps<T>::to_float(output_row_ptr[output_col]);
      output_row_ptr[output_col] =
          ElementOps<T>::from_float(base + routed_scale * sum);
    }
  }
}

template <typename T>
__device__ __forceinline__ void grouped_shrink(const T *__restrict__ input,
                               const AdapterWeight *__restrict__ weights,
                               const uint32_t *__restrict__ sorted_route_ids,
                               const uint32_t *__restrict__ block_pair_ids,
                               const uint32_t *__restrict__ route_input_rows,
                               float *__restrict__ hidden, int num_routes,
                               int max_blocks, int block_size, int top_k,
                               int num_experts, int num_adapter_slots,
                               int num_slices, int input_features, int max_rank,
                               int input_mode, int rank_tiles, uint32_t input_rows) {
  const int block = static_cast<int>(blockIdx.x);
  const int slice = static_cast<int>(blockIdx.z);
  if (block >= max_blocks || slice >= num_slices) {
    return;
  }
  const uint32_t pair = block_pair_ids[block];
  const WeightView view =
      weight_view(weights, pair, slice, num_experts, num_adapter_slots);
  if (view.descriptor == nullptr) {
    return;
  }
  const AdapterWeight descriptor = *view.descriptor;
  if (descriptor.rank > static_cast<uint32_t>(max_rank)) {
    return;
  }
  const float adapter_scale =
      descriptor.scales == 0
          ? descriptor.scale
          : reinterpret_cast<const float *>(descriptor.scales)[view.expert];
  if (adapter_scale == 0.0f) {
    return;
  }

  const int tile = static_cast<int>(blockIdx.y);
  const int route_tile = tile / rank_tiles;
  const int rank_tile = tile - route_tile * rank_tiles;
  const int warp = threadIdx.x / kWarpSize;
  const int route_in_tile = warp / kGroupedRankTile;
  const int rank_in_tile = warp - route_in_tile * kGroupedRankTile;
  const int sorted_index =
      block * block_size + route_tile * kGroupedRouteTile + route_in_tile;
  const uint32_t route = sorted_route_ids[sorted_index];
  const int rank_row = rank_tile * kGroupedRankTile + rank_in_tile;
  if (route == kInvalidId || route >= static_cast<uint32_t>(num_routes) ||
      rank_row >= static_cast<int>(descriptor.rank)) {
    return;
  }

  const uint32_t input_row_index =
      input_row_for_route(route, route_input_rows, input_mode, top_k);
  if (input_row_index >= input_rows) {
    if (threadIdx.x % kWarpSize == 0) {
      hidden[(static_cast<size_t>(slice) * num_routes + route) * max_rank + rank_row] = 0.0f;
    }
    return;
  }
  const T *input_row =
      input + static_cast<size_t>(input_row_index) * input_features;
  const T *a = reinterpret_cast<const T *>(descriptor.a) +
               static_cast<size_t>(view.expert) * descriptor.rank_stride *
                   input_features;
  const float value =
      warp_dot(input_row, a + static_cast<size_t>(rank_row) * input_features,
               input_features);
  if (threadIdx.x % kWarpSize == 0) {
    const size_t hidden_index =
        (static_cast<size_t>(slice) * num_routes + route) * max_rank + rank_row;
    hidden[hidden_index] = value;
  }
}

template <typename T>
__device__ __forceinline__ void
grouped_expand_add(const float *__restrict__ hidden, T *__restrict__ output,
                   const AdapterWeight *__restrict__ weights,
                   const uint32_t *__restrict__ sorted_route_ids,
                   const uint32_t *__restrict__ block_pair_ids,
                   const uint32_t *__restrict__ route_output_rows,
                   const float *__restrict__ route_output_scales,
                   int num_routes, int max_blocks, int block_size,
                   int num_experts, int num_adapter_slots, int num_slices,
                   int output_features, int output_row_stride,
                   int output_slice_stride, int max_rank) {
  const int block = static_cast<int>(blockIdx.x);
  const int slice = static_cast<int>(blockIdx.z);
  if (block >= max_blocks || slice >= num_slices) {
    return;
  }
  const uint32_t pair = block_pair_ids[block];
  const WeightView view =
      weight_view(weights, pair, slice, num_experts, num_adapter_slots);
  if (view.descriptor == nullptr) {
    return;
  }
  const AdapterWeight descriptor = *view.descriptor;
  if (descriptor.rank > static_cast<uint32_t>(max_rank)) {
    return;
  }

  const int output_base = static_cast<int>(blockIdx.y) * kGroupedOutputTile;
  const int cells = block_size * kGroupedOutputTile;
  const T *b = reinterpret_cast<const T *>(descriptor.b) +
               static_cast<size_t>(view.expert) * output_features *
                   descriptor.rank_stride;
  float routed_scale =
      descriptor.scales == 0
          ? descriptor.scale
          : reinterpret_cast<const float *>(descriptor.scales)[view.expert];
  if (routed_scale == 0.0f) {
    return;
  }

  const int subgroup_width = rank_subgroup_width(descriptor.rank);
  const int subgroup_lane = threadIdx.x % subgroup_width;
  const int subgroup = threadIdx.x / subgroup_width;
  const int subgroups_per_block = blockDim.x / subgroup_width;
  const int subgroup_in_warp = (threadIdx.x % kWarpSize) / subgroup_width;
  const uint32_t subgroup_mask =
      subgroup_width == kWarpSize ? 0xffffffffU
                                  : ((1U << subgroup_width) - 1U)
                                        << (subgroup_in_warp * subgroup_width);
  for (int cell = subgroup; cell < cells; cell += subgroups_per_block) {
    const int route_in_block = cell / kGroupedOutputTile;
    const int output_col =
        output_base + cell - route_in_block * kGroupedOutputTile;
    if (output_col >= output_features) {
      continue;
    }
    const uint32_t route =
        sorted_route_ids[block * block_size + route_in_block];
    if (route == kInvalidId || route >= static_cast<uint32_t>(num_routes)) {
      continue;
    }
    const float *hidden_row =
        hidden + (static_cast<size_t>(slice) * num_routes + route) * max_rank;
    const T *b_row =
        b + static_cast<size_t>(output_col) * descriptor.rank_stride;
    float scale = routed_scale;
    if (route_output_scales != nullptr) {
      scale *= route_output_scales[route];
    }
    float sum = 0.0f;
    for (uint32_t rank_col = subgroup_lane; rank_col < descriptor.rank;
         rank_col += subgroup_width) {
      sum += hidden_row[rank_col] * ElementOps<T>::to_float(b_row[rank_col]);
    }
    sum = subgroup_sum(sum, subgroup_width, subgroup_mask);
    if (subgroup_lane != 0) {
      continue;
    }
    const uint32_t output_row = output_row_for_route(route, route_output_rows);
  if (output_row >= static_cast<uint32_t>(num_routes)) return;
    T *output_ptr =
        output + static_cast<size_t>(output_row) * output_row_stride +
        static_cast<size_t>(slice) * output_slice_stride + output_col;
    const float base = ElementOps<T>::to_float(*output_ptr);
    *output_ptr = ElementOps<T>::from_float(base + scale * sum);
  }
}

} // namespace mistralrs_routed_lora

extern "C" __global__ void dkr_routed_simt_direct_f32(const float *input,float *output,const uint8_t *weights,const uint32_t *token_adapter_slots,const uint32_t *topk_expert_ids,const uint32_t *route_input_rows,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t input_mode,uint32_t output_splits,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    extern __shared__ float hidden[];
    fused_direct(input,output,desc, presence&1?token_adapter_slots:nullptr,topk_expert_ids,presence&2?route_input_rows:nullptr,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(output_features),int(output_row_stride),int(output_slice_stride),int(input_mode),int(output_splits),hidden,input_rows);
}

extern "C" __global__ void dkr_routed_simt_grouped_shrink_f32(const float *input,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_input_rows,float *hidden,uint32_t num_routes,uint32_t max_blocks,uint32_t block_size,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t max_rank,uint32_t input_mode,uint32_t rank_tiles,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    grouped_shrink(input,desc,sorted_route_ids,block_pair_ids,presence&2?route_input_rows:nullptr,hidden,int(num_routes),int(max_blocks),int(block_size),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(max_rank),int(input_mode),int(rank_tiles),input_rows);
}

extern "C" __global__ void dkr_routed_simt_grouped_expand_f32(const float *hidden,float *output,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t max_blocks,uint32_t block_size,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t max_rank,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    grouped_expand_add(hidden,output,desc,sorted_route_ids,block_pair_ids,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(max_blocks),int(block_size),int(num_experts),int(num_adapter_slots),int(num_slices),int(output_features),int(output_row_stride),int(output_slice_stride),int(max_rank));
}

extern "C" __global__ void dkr_routed_simt_direct_f16(const __half *input,__half *output,const uint8_t *weights,const uint32_t *token_adapter_slots,const uint32_t *topk_expert_ids,const uint32_t *route_input_rows,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t input_mode,uint32_t output_splits,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    extern __shared__ float hidden[];
    fused_direct(input,output,desc, presence&1?token_adapter_slots:nullptr,topk_expert_ids,presence&2?route_input_rows:nullptr,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(output_features),int(output_row_stride),int(output_slice_stride),int(input_mode),int(output_splits),hidden,input_rows);
}

extern "C" __global__ void dkr_routed_simt_grouped_shrink_f16(const __half *input,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_input_rows,float *hidden,uint32_t num_routes,uint32_t max_blocks,uint32_t block_size,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t max_rank,uint32_t input_mode,uint32_t rank_tiles,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    grouped_shrink(input,desc,sorted_route_ids,block_pair_ids,presence&2?route_input_rows:nullptr,hidden,int(num_routes),int(max_blocks),int(block_size),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(max_rank),int(input_mode),int(rank_tiles),input_rows);
}

extern "C" __global__ void dkr_routed_simt_grouped_expand_f16(const float *hidden,__half *output,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t max_blocks,uint32_t block_size,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t max_rank,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    grouped_expand_add(hidden,output,desc,sorted_route_ids,block_pair_ids,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(max_blocks),int(block_size),int(num_experts),int(num_adapter_slots),int(num_slices),int(output_features),int(output_row_stride),int(output_slice_stride),int(max_rank));
}

extern "C" __global__ void dkr_routed_simt_direct_bf16(const __nv_bfloat16 *input,__nv_bfloat16 *output,const uint8_t *weights,const uint32_t *token_adapter_slots,const uint32_t *topk_expert_ids,const uint32_t *route_input_rows,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t input_mode,uint32_t output_splits,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    extern __shared__ float hidden[];
    fused_direct(input,output,desc, presence&1?token_adapter_slots:nullptr,topk_expert_ids,presence&2?route_input_rows:nullptr,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(output_features),int(output_row_stride),int(output_slice_stride),int(input_mode),int(output_splits),hidden,input_rows);
}

extern "C" __global__ void dkr_routed_simt_grouped_shrink_bf16(const __nv_bfloat16 *input,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_input_rows,float *hidden,uint32_t num_routes,uint32_t max_blocks,uint32_t block_size,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t max_rank,uint32_t input_mode,uint32_t rank_tiles,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    grouped_shrink(input,desc,sorted_route_ids,block_pair_ids,presence&2?route_input_rows:nullptr,hidden,int(num_routes),int(max_blocks),int(block_size),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(max_rank),int(input_mode),int(rank_tiles),input_rows);
}

extern "C" __global__ void dkr_routed_simt_grouped_expand_bf16(const float *hidden,__nv_bfloat16 *output,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t max_blocks,uint32_t block_size,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t max_rank,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    const auto *desc=reinterpret_cast<const AdapterWeight *>(weights);
    grouped_expand_add(hidden,output,desc,sorted_route_ids,block_pair_ids,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(max_blocks),int(block_size),int(num_experts),int(num_adapter_slots),int(num_slices),int(output_features),int(output_row_stride),int(output_slice_stride),int(max_rank));
}
