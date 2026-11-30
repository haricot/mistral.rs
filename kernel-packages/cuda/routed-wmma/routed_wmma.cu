#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error Routed WMMA requires SM80 or newer
#endif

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

template <typename T> struct WmmaElement;

template <> struct WmmaElement<__half> {
  using Type = __half;
};

template <> struct WmmaElement<__nv_bfloat16> {
  using Type = __nv_bfloat16;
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
grouped_fused_wmma(const T *__restrict__ input, T *__restrict__ output,
                   const AdapterWeight *__restrict__ weights,
                   const uint32_t *__restrict__ sorted_route_ids,
                   const uint32_t *__restrict__ block_pair_ids,
                   const uint32_t *__restrict__ route_input_rows,
                   const uint32_t *__restrict__ route_output_rows,
                   const float *__restrict__ route_output_scales,
                   int num_routes, int max_blocks, int top_k, int num_experts,
                   int num_adapter_slots, int num_slices, int input_features,
                   int output_features, int output_row_stride,
                   int output_slice_stride, int input_mode, int output_splits, unsigned char *shared_raw, uint32_t input_rows) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  using WmmaT = typename WmmaElement<T>::Type;

  const int block = static_cast<int>(blockIdx.x);
  const int slice = static_cast<int>(blockIdx.y);
  const int output_split = static_cast<int>(blockIdx.z);
  if (block >= max_blocks || slice >= num_slices ||
      output_split >= output_splits) {
    return;
  }
  const uint32_t pair = block_pair_ids[block];
  const WeightView view =
      weight_view(weights, pair, slice, num_experts, num_adapter_slots);
  if (view.descriptor == nullptr || view.descriptor->rank > kWmmaRankCap) {
    return;
  }
  const AdapterWeight descriptor = *view.descriptor;
  const float adapter_scale =
      descriptor.scales == 0
          ? descriptor.scale
          : reinterpret_cast<const float *>(descriptor.scales)[view.expert];
  if (adapter_scale == 0.0f) {
    return;
  }
  const int rank_padded = (static_cast<int>(descriptor.rank) + kWmmaTile - 1) /
                          kWmmaTile * kWmmaTile;
  const int rank_tiles = rank_padded / kWmmaTile;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const T *a = reinterpret_cast<const T *>(descriptor.a) +
               static_cast<size_t>(view.expert) * descriptor.rank_stride *
                   input_features;
  const T *b = reinterpret_cast<const T *>(descriptor.b) +
               static_cast<size_t>(view.expert) * output_features *
                   descriptor.rank_stride;

  T *x_tile = reinterpret_cast<T *>(shared_raw);
  T *weight_tiles = x_tile + kWmmaTile * kWmmaTile;
  float *hidden_float =
      reinterpret_cast<float *>(weight_tiles + kWarps * kWmmaTile * kWmmaTile);

  wmma::fragment<wmma::matrix_a, kWmmaTile, kWmmaTile, kWmmaTile, WmmaT,
                 wmma::row_major>
      x_fragment;
  wmma::fragment<wmma::matrix_b, kWmmaTile, kWmmaTile, kWmmaTile, WmmaT,
                 wmma::col_major>
      weight_fragment;
  wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float>
      hidden_fragment;
  wmma::fill_fragment(hidden_fragment, 0.0f);

  const int input_tiles = (input_features + kWmmaTile - 1) / kWmmaTile;
  for (int input_tile = 0; input_tile < input_tiles; ++input_tile) {
    const int input_base = input_tile * kWmmaTile;
    for (int index = threadIdx.x; index < kWmmaTile * kWmmaTile;
         index += blockDim.x) {
      const int route_in_block = index / kWmmaTile;
      const int input_col = input_base + index % kWmmaTile;
      const uint32_t route =
          sorted_route_ids[block * kWmmaTile + route_in_block];
      T value = ElementOps<T>::from_float(0.0f);
      if (route != kInvalidId && route < static_cast<uint32_t>(num_routes) &&
          input_col < input_features) {
        const uint32_t input_row =
            input_row_for_route(route, route_input_rows, input_mode, top_k);
        if (input_row < input_rows) {
          value = input[static_cast<size_t>(input_row) * input_features + input_col];
        }
      }
      x_tile[index] = value;
    }
    T *warp_weight_tile = weight_tiles + warp * kWmmaTile * kWmmaTile;
    for (int index = lane; index < kWmmaTile * kWmmaTile; index += kWarpSize) {
      const int rank_col = warp * kWmmaTile + index / kWmmaTile;
      const int input_col = input_base + index % kWmmaTile;
      T value = ElementOps<T>::from_float(0.0f);
      if (warp < rank_tiles && rank_col < static_cast<int>(descriptor.rank) &&
          input_col < input_features) {
        value = a[static_cast<size_t>(rank_col) * input_features + input_col];
      }
      warp_weight_tile[index] = value;
    }
    __syncthreads();
    if (warp < rank_tiles) {
      wmma::load_matrix_sync(
          x_fragment, reinterpret_cast<const WmmaT *>(x_tile), kWmmaTile);
      wmma::load_matrix_sync(weight_fragment,
                             reinterpret_cast<const WmmaT *>(warp_weight_tile),
                             kWmmaTile);
      wmma::mma_sync(hidden_fragment, x_fragment, weight_fragment,
                     hidden_fragment);
    }
    __syncthreads();
  }

  if (warp < rank_tiles) {
    wmma::store_matrix_sync(hidden_float + warp * kWmmaTile, hidden_fragment,
                            rank_padded, wmma::mem_row_major);
  }
  __syncthreads();

  T *hidden = reinterpret_cast<T *>(shared_raw);
  for (int index = threadIdx.x; index < kWmmaTile * rank_padded;
       index += blockDim.x) {
    hidden[index] = ElementOps<T>::from_float(hidden_float[index]);
  }
  __syncthreads();

  T *expand_weight_tiles = hidden + kWmmaTile * kWmmaRankCap;
  float *output_tiles = reinterpret_cast<float *>(
      expand_weight_tiles + kWarps * kWmmaTile * kWmmaTile);
  T *warp_weight_tile = expand_weight_tiles + warp * kWmmaTile * kWmmaTile;
  float *warp_output_tile = output_tiles + warp * kWmmaTile * kWmmaTile;
  for (int output_base = (output_split * kWarps + warp) * kWmmaTile;
       output_base < output_features;
       output_base += output_splits * kWarps * kWmmaTile) {
    wmma::fragment<wmma::accumulator, kWmmaTile, kWmmaTile, kWmmaTile, float>
        output_fragment;
    wmma::fill_fragment(output_fragment, 0.0f);
    for (int rank_tile = 0; rank_tile < rank_tiles; ++rank_tile) {
      const int rank_base = rank_tile * kWmmaTile;
      for (int index = lane; index < kWmmaTile * kWmmaTile;
           index += kWarpSize) {
        const int output_col = output_base + index / kWmmaTile;
        const int rank_col = rank_base + index % kWmmaTile;
        T value = ElementOps<T>::from_float(0.0f);
        if (output_col < output_features &&
            rank_col < static_cast<int>(descriptor.rank)) {
          value = b[static_cast<size_t>(output_col) * descriptor.rank_stride +
                    rank_col];
        }
        warp_weight_tile[index] = value;
      }
      __syncwarp();
      wmma::fragment<wmma::matrix_a, kWmmaTile, kWmmaTile, kWmmaTile, WmmaT,
                     wmma::row_major>
          hidden_fragment_t;
      wmma::fragment<wmma::matrix_b, kWmmaTile, kWmmaTile, kWmmaTile, WmmaT,
                     wmma::col_major>
          expand_weight_fragment;
      wmma::load_matrix_sync(
          hidden_fragment_t,
          reinterpret_cast<const WmmaT *>(hidden + rank_base), rank_padded);
      wmma::load_matrix_sync(expand_weight_fragment,
                             reinterpret_cast<const WmmaT *>(warp_weight_tile),
                             kWmmaTile);
      wmma::mma_sync(output_fragment, hidden_fragment_t, expand_weight_fragment,
                     output_fragment);
    }
    wmma::store_matrix_sync(warp_output_tile, output_fragment, kWmmaTile,
                            wmma::mem_row_major);
    __syncwarp();

    for (int index = lane; index < kWmmaTile * kWmmaTile; index += kWarpSize) {
      const int route_in_block = index / kWmmaTile;
      const int output_col = output_base + index % kWmmaTile;
      const uint32_t route =
          sorted_route_ids[block * kWmmaTile + route_in_block];
      if (route == kInvalidId || route >= static_cast<uint32_t>(num_routes) ||
          output_col >= output_features) {
        continue;
      }
      float scale = adapter_scale;
      if (route_output_scales != nullptr) {
        scale *= route_output_scales[route];
      }
      const uint32_t output_row =
          output_row_for_route(route, route_output_rows);
      if (output_row >= static_cast<uint32_t>(num_routes)) continue;
      T *output_ptr =
          output + static_cast<size_t>(output_row) * output_row_stride +
          static_cast<size_t>(slice) * output_slice_stride + output_col;
      const float base = ElementOps<T>::to_float(*output_ptr);
      *output_ptr =
          ElementOps<T>::from_float(base + scale * warp_output_tile[index]);
    }
    __syncwarp();
  }
#endif
}

} // namespace mistralrs_routed_lora

extern "C" __global__ void dkr_routed_wmma_grouped_f16(const __half *input,__half *output,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_input_rows,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t max_blocks,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t input_mode,uint32_t output_splits,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    extern __shared__ __align__(32) unsigned char shared_raw[];
    grouped_fused_wmma(input,output,reinterpret_cast<const AdapterWeight *>(weights),sorted_route_ids,block_pair_ids,presence&2?route_input_rows:nullptr,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(max_blocks),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(output_features),int(output_row_stride),int(output_slice_stride),int(input_mode),int(output_splits),shared_raw,input_rows);
}

extern "C" __global__ void dkr_routed_wmma_grouped_bf16(const __nv_bfloat16 *input,__nv_bfloat16 *output,const uint8_t *weights,const uint32_t *sorted_route_ids,const uint32_t *block_pair_ids,const uint32_t *route_input_rows,const uint32_t *route_output_rows,const float *route_output_scales,uint32_t num_routes,uint32_t max_blocks,uint32_t top_k,uint32_t num_experts,uint32_t num_adapter_slots,uint32_t num_slices,uint32_t input_features,uint32_t output_features,uint32_t output_row_stride,uint32_t output_slice_stride,uint32_t input_mode,uint32_t output_splits,uint32_t input_rows,uint32_t presence) {
    using namespace mistralrs_routed_lora;
    extern __shared__ __align__(32) unsigned char shared_raw[];
    grouped_fused_wmma(input,output,reinterpret_cast<const AdapterWeight *>(weights),sorted_route_ids,block_pair_ids,presence&2?route_input_rows:nullptr,presence&4?route_output_rows:nullptr,presence&8?route_output_scales:nullptr,int(num_routes),int(max_blocks),int(top_k),int(num_experts),int(num_adapter_slots),int(num_slices),int(input_features),int(output_features),int(output_row_stride),int(output_slice_stride),int(input_mode),int(output_splits),shared_raw,input_rows);
}
