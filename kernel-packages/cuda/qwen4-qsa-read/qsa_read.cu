// DKR S9C.3A.1B.3D producer candidate. Legacy QSA arithmetic retained;
// all public entries have flat, typed, non-null tensor arguments.
// No launchers, no host pointers, no CC-dependent source dispatch.
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#define Q4_QSA_MAX_INDEX_HEADS 8
#define Q4_QSA_HEAD_DIM 128
#define Q4_QSA_SCORE_KEYS 16
#define Q4_QSA_SCORE_THREADS 128
#define Q4_QSA_KEY_PADDING 2
#define Q4_QSA_TOPK_THREADS 1024
#define Q4_QSA_RADIX_BINS 256
#define Q4_QSA_RADIX_WARPS (Q4_QSA_RADIX_BINS / 32)
#define Q4_QSA_RADIX_MASK (Q4_QSA_RADIX_BINS - 1)
#define Q4_ATTN_HEAD_DIM 256
#define Q4_ATTN_WARPS 4
#define Q4_ATTN_MAX_HEADS_PER_WARP 4
#define Q4_ATTN_ITEMS 4
template <typename T> __device__ __forceinline__ float q4_f(T v) {
  return (float)v;
}
template <typename T> __device__ __forceinline__ T q4_t(float v);
template <> __device__ __forceinline__ float q4_t<float>(float v) { return v; }
template <> __device__ __forceinline__ __half q4_t<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 q4_t<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <typename T> struct Q4Vec8 {
  T v[8];
};

template <typename T>
__device__ __forceinline__ void q4_load8(const T *__restrict__ p, float *out) {
  const Q4Vec8<T> vec = *reinterpret_cast<const Q4Vec8<T> *>(p);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = q4_f(vec.v[i]);
  }
}


template<bool Ragged>
__device__ void resolve(const uint32_t *tables,const uint32_t *kv,
    const int32_t *seq,const int32_t *local,const int32_t *starts,const int32_t *lengths,
    int64_t *routes,uint32_t tokens,uint32_t seqs,uint32_t qlen,uint32_t table_width,
    uint32_t page_size){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=tokens)return;
    routes[i]=-1;
    if(!qlen||!page_size||!table_width)return;
    uint32_t s,l,start,n;
    if(Ragged){
        if(seq[i]<0||local[i]<0)return;
        s=uint32_t(seq[i]);l=uint32_t(local[i]);
        if(s>=seqs||starts[s]<0||lengths[s]<0)return;
        start=uint32_t(starts[s]);n=uint32_t(lengths[s]);
    }else{
        s=uint32_t(i)/qlen;l=uint32_t(i)%qlen;
        if(s>=seqs)return;
        start=s*qlen;n=qlen;
    }
    if(start>tokens||n>tokens-start||l>=n||uint64_t(start)+l!=i||
       kv[s]<n||kv[s]>0x7fffffffu||uint64_t(kv[s])>uint64_t(table_width)*page_size)return;
    const uint32_t pos=kv[s]-n+l;
    // The page table is read by each consumer with its own allocation bound.
    (void)tables;
    routes[i]=int64_t((uint64_t(s)<<32)|pos);
}
extern "C" __global__ void dkr_qsa_read_resolve_rect(const uint32_t *tables,const uint32_t *kv,int64_t *routes,
    uint32_t tokens,uint32_t seqs,uint32_t qlen,uint32_t table_width,uint32_t page_size){
    resolve<false>(tables,kv,nullptr,nullptr,nullptr,nullptr,routes,tokens,seqs,qlen,table_width,page_size);
}
extern "C" __global__ void dkr_qsa_read_resolve_ragged(const uint32_t *tables,const uint32_t *kv,
    const int32_t *seq,const int32_t *local,const int32_t *starts,const int32_t *lengths,int64_t *routes,
    uint32_t tokens,uint32_t seqs,uint32_t qlen,uint32_t table_width,uint32_t page_size){
    resolve<true>(tables,kv,seq,local,starts,lengths,routes,tokens,seqs,qlen,table_width,page_size);
}
__device__ __forceinline__ int pos_of(const int64_t *routes,int t,int &seq){
    const int64_t r=routes[t];if(r<0){seq=-1;return -1;}
    seq=int(uint64_t(r)>>32);return int(uint32_t(r));
}
__device__ __forceinline__ int64_t key_row(const uint32_t *tables,int seq,int p,
    uint32_t table_width,uint32_t page_size,uint32_t ratio,uint32_t key_rows){
    if(seq<0||p<0||!page_size||!ratio||page_size%ratio)return -1;
    const uint32_t page=uint32_t(p)/page_size,off=uint32_t(p)%page_size;
    if(page>=table_width||off+ratio>page_size)return -1;
    const uint32_t physical=tables[uint64_t(seq)*table_width+page];
    const uint64_t row=(uint64_t(physical)*page_size+off)/ratio;
    return row<key_rows?int64_t(row):-1;
}
template <typename T>
__device__ __forceinline__ float q4_qsa_score_key(const T *key, const float *qs,
                                                  int n_heads) {
  float dots[Q4_QSA_MAX_INDEX_HEADS];
#pragma unroll
  for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
    dots[h] = 0.0f;
  }
  for (int d = 0; d < Q4_QSA_HEAD_DIM; d += 8) {
    float k[8];
    q4_load8(key + d, k);
#pragma unroll
    for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
      if (h < n_heads) {
        const float *qh = qs + h * Q4_QSA_HEAD_DIM + d;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dots[h] = fmaf(qh[i], k[i], dots[h]);
        }
      }
    }
  }
  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
    if (h < n_heads) {
      total += fmaxf(dots[h], 0.0f);
    }
  }
  return total * rsqrtf((float)Q4_QSA_HEAD_DIM);
}

template <typename T>
__device__ void
score_direct(const T *__restrict__ q, const T *__restrict__ block_keys,
                    const int64_t *routes, const uint32_t *tables, float *__restrict__ scores,
                    int score_stride, int n_heads, int ratio, int topk,
                    uint32_t table_width, uint32_t page_size, uint32_t key_rows) {
  __shared__ float qs[Q4_QSA_MAX_INDEX_HEADS * Q4_QSA_HEAD_DIM];
  const int t = blockIdx.y;
  int seq;
  const int pos = pos_of(routes, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  if (nb > score_stride || nb <= topk || (int)(blockIdx.x * blockDim.x) >= nb) {
    return;
  }
  for (int i = threadIdx.x; i < n_heads * Q4_QSA_HEAD_DIM; i += blockDim.x) {
    qs[i] = q4_f(q[(size_t)t * n_heads * Q4_QSA_HEAD_DIM + i]);
  }
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= nb) {
    return;
  }
  const int64_t r=key_row(tables,seq,j*ratio,table_width,page_size,ratio,key_rows);
  scores[(size_t)t * score_stride + j] = r<0?0.0f:q4_qsa_score_key(block_keys+uint64_t(r)*128, qs, n_heads);
}

template <typename T>
__device__ void score_staged(const T *__restrict__ q,
                                           const T *__restrict__ block_keys,
                                           const int64_t *routes, const uint32_t *tables,
                                           float *__restrict__ scores,
                                           int score_stride, int n_heads,
                                           int ratio, int topk, uint32_t table_width, uint32_t page_size, uint32_t key_rows) {
  __shared__ float qs[Q4_QSA_MAX_INDEX_HEADS * Q4_QSA_HEAD_DIM];
  // An odd packed-pair row stride avoids bank conflicts in the per-key dot products.
  __shared__ __align__(16)
      T keys[Q4_QSA_SCORE_KEYS][Q4_QSA_HEAD_DIM + Q4_QSA_KEY_PADDING];
  const int t = blockIdx.y;
  int seq;
  const int pos = pos_of(routes, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  const int first = blockIdx.x * Q4_QSA_SCORE_KEYS;
  if (nb > score_stride || nb <= topk || first >= nb) {
    return;
  }
  for (int i = threadIdx.x; i < n_heads * Q4_QSA_HEAD_DIM; i += blockDim.x) {
    qs[i] = q4_f(q[(size_t)t * n_heads * Q4_QSA_HEAD_DIM + i]);
  }
  for (int index = threadIdx.x;
       index < Q4_QSA_SCORE_KEYS * (Q4_QSA_HEAD_DIM / 2); index += blockDim.x) {
    const int row = index / (Q4_QSA_HEAD_DIM / 2);
    const int col = (index % (Q4_QSA_HEAD_DIM / 2)) * 2;
    if (first + row < nb) {
      const int64_t r=key_row(tables,seq,(first+row)*ratio,table_width,page_size,ratio,key_rows);
      // Scalar copies avoid assuming 4-byte alignment of a Candle view.
      keys[row][col]=r<0?q4_t<T>(0.0f):block_keys[uint64_t(r)*128+col];
      keys[row][col+1]=r<0?q4_t<T>(0.0f):block_keys[uint64_t(r)*128+col+1];
    }
  }
  __syncthreads();
  const int row = threadIdx.x;
  const int j = first + row;
  if (row >= Q4_QSA_SCORE_KEYS || j >= nb) {
    return;
  }
  scores[(size_t)t * score_stride + j] =
      q4_qsa_score_key(&keys[row][0], qs, n_heads);
}


extern "C" __global__ void dkr_qsa_read_score_direct_f16(const __half *q,const __half *keys,
    const int64_t *routes,const uint32_t *tables,float *scores,uint32_t score_stride,uint32_t n_heads,
    uint32_t ratio,uint32_t topk,uint32_t table_width,uint32_t page_size,uint32_t key_rows){
    score_direct(q,keys,routes,tables,scores,score_stride,n_heads,ratio,topk,table_width,page_size,key_rows);
}

extern "C" __global__ void dkr_qsa_read_score_staged_f16(const __half *q,const __half *keys,
    const int64_t *routes,const uint32_t *tables,float *scores,uint32_t score_stride,uint32_t n_heads,
    uint32_t ratio,uint32_t topk,uint32_t table_width,uint32_t page_size,uint32_t key_rows){
    score_staged(q,keys,routes,tables,scores,score_stride,n_heads,ratio,topk,table_width,page_size,key_rows);
}

extern "C" __global__ void dkr_qsa_read_score_direct_bf16(const __nv_bfloat16 *q,const __nv_bfloat16 *keys,
    const int64_t *routes,const uint32_t *tables,float *scores,uint32_t score_stride,uint32_t n_heads,
    uint32_t ratio,uint32_t topk,uint32_t table_width,uint32_t page_size,uint32_t key_rows){
    score_direct(q,keys,routes,tables,scores,score_stride,n_heads,ratio,topk,table_width,page_size,key_rows);
}

extern "C" __global__ void dkr_qsa_read_score_staged_bf16(const __nv_bfloat16 *q,const __nv_bfloat16 *keys,
    const int64_t *routes,const uint32_t *tables,float *scores,uint32_t score_stride,uint32_t n_heads,
    uint32_t ratio,uint32_t topk,uint32_t table_width,uint32_t page_size,uint32_t key_rows){
    score_staged(q,keys,routes,tables,scores,score_stride,n_heads,ratio,topk,table_width,page_size,key_rows);
}
__device__ __forceinline__ unsigned int q4_ordered(float v) {
  if (v != v) {
    return 0u;
  }
  const unsigned int bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

extern "C" __global__ __launch_bounds__(Q4_QSA_TOPK_THREADS) void dkr_qsa_read_topk(
    const float *__restrict__ scores,const int64_t *routes,const uint32_t *tables,
    int32_t *packed,uint32_t tokens,uint32_t score_stride,uint32_t ratio,uint32_t topk,
    uint32_t table_width,uint32_t page_size,uint32_t key_rows) {
  int32_t *selected=packed;
  int32_t *n_selected=packed+uint64_t(tokens)*topk;
  __shared__ int bad;
  __shared__ unsigned int hist[Q4_QSA_RADIX_BINS];
  __shared__ unsigned int s_prefix, s_mask, s_remaining;
  using Scan = cub::BlockScan<unsigned long long, Q4_QSA_TOPK_THREADS>;
  __shared__ typename Scan::TempStorage scan_storage;
  __shared__ unsigned int s_gt, s_eq;
  __shared__ unsigned int warp_totals[Q4_QSA_RADIX_WARPS], winner_digit,
      winner_above;
  const int t = blockIdx.x;
  int seq;
  const int pos = pos_of(routes, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  int *out = selected + (size_t)t * topk;
  for(uint32_t j=threadIdx.x;j<topk;j+=blockDim.x)out[j]=-1;
  if(threadIdx.x==0)bad=(uint32_t(nb)>score_stride);
  __syncthreads();
  if(bad){if(threadIdx.x==0)n_selected[t]=0;return;}
  // Check every completed compressed group, including identity selection.
  for(uint64_t j=threadIdx.x;j<uint32_t(nb);j+=blockDim.x)
      if(key_row(tables,seq,int(j*ratio),table_width,page_size,ratio,key_rows)<0)
          atomicExch(&bad,1);
  __syncthreads();
  if(bad){if(threadIdx.x==0)n_selected[t]=0;return;}
  if (uint32_t(nb) <= topk) {
    for (int64_t i = threadIdx.x; i < nb; i += blockDim.x) {
      out[i] = i;
    }
    if (threadIdx.x == 0) {
      n_selected[t] = nb;
    }
    return;
  }
  const float *row = scores + (size_t)t * score_stride;
  if (threadIdx.x == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = topk;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < Q4_QSA_RADIX_BINS; i += blockDim.x) {
      hist[i] = 0u;
    }
    __syncthreads();
    const unsigned int prefix = s_prefix;
    const unsigned int mask = s_mask;
    for (int64_t j = threadIdx.x; j < nb; j += blockDim.x) {
      const unsigned int key = q4_ordered(row[j]);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & Q4_QSA_RADIX_MASK], 1u);
      }
    }
    __syncthreads();
    unsigned int inclusive = 0, count = 0;
    if (threadIdx.x < Q4_QSA_RADIX_BINS) {
      count = hist[Q4_QSA_RADIX_MASK - threadIdx.x];
      inclusive = count;
      const int lane = threadIdx.x & 31;
      for (int offset = 1; offset < 32; offset *= 2) {
        const unsigned int value =
            __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) {
          inclusive += value;
        }
      }
      if (lane == 31) {
        warp_totals[threadIdx.x / 32] = inclusive;
      }
    }
    __syncthreads();
    if (threadIdx.x < Q4_QSA_RADIX_BINS) {
      unsigned int above = inclusive - count;
      for (int warp = 0; warp < threadIdx.x / 32; ++warp) {
        above += warp_totals[warp];
      }
      if (above < s_remaining && above + count >= s_remaining) {
        winner_digit = Q4_QSA_RADIX_MASK - threadIdx.x;
        winner_above = above;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      s_remaining -= winner_above;
      s_prefix = prefix | (winner_digit << shift);
      s_mask = mask | ((unsigned int)Q4_QSA_RADIX_MASK << shift);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_gt = 0u;
    s_eq = 0u;
  }
  __syncthreads();
  const unsigned int threshold = s_prefix;
  const unsigned int want_eq = s_remaining;
  // Atomic compaction changes the attention reduction order between identical
  // requests.
  for (int64_t base = 0; base < nb; base += blockDim.x) {
    const int64_t j = base + threadIdx.x;
    const unsigned int key = j < nb ? q4_ordered(row[j]) : 0u;
    const bool greater = j < nb && key > threshold;
    const bool equal = j < nb && key == threshold;
    const unsigned long long flags =
        (static_cast<unsigned long long>(equal) << 32) | greater;
    unsigned long long prefix, total;
    Scan(scan_storage).ExclusiveSum(flags, prefix, total);
    const unsigned int above = s_gt + static_cast<unsigned int>(prefix);
    const unsigned int ties = s_eq + static_cast<unsigned int>(prefix >> 32);
    if (greater || (equal && ties < want_eq)) {
      out[above + min(ties, want_eq)] = j;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      s_gt += static_cast<unsigned int>(total);
      s_eq += static_cast<unsigned int>(total >> 32);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    n_selected[t] = topk;
  }
}

template <typename T>
__device__ void attention(
    const T *__restrict__ q, const T *__restrict__ k_cache,
    const T *__restrict__ v_cache, const int64_t *routes,const uint32_t *tables,
    const int *__restrict__ selected, const int *__restrict__ n_selected,
    int topk, int ratio, int n_q_heads, int n_kv_heads, int items_per_split,
    float scale, int flashinfer_layout, uint32_t table_width,uint32_t page_size,uint32_t pages,T *__restrict__ out,
    float *__restrict__ part_acc, float *__restrict__ part_ml) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = n_q_heads / n_kv_heads;

  int seq;
  const int pos = pos_of(routes, t, seq);
  int n_block_items = 0;
  int n_items = 0;
  int tail_start = 0;
  if (pos >= 0) {
    if (selected == nullptr) {
      n_items = pos + 1;
    } else {
      const int nb = (pos + 1) / ratio;
      const int count=n_selected[t];
      if(count>=0&&count<=topk&&count<=nb){
          n_block_items=count*ratio;
          tail_start=nb*ratio;
          n_items=n_block_items+(pos+1-tail_start);
      }
    }
  }
  const int64_t begin64=int64_t(split)*items_per_split;
  const int64_t begin=begin64<n_items?begin64:n_items;
  const int64_t end64=begin+items_per_split;
  const int64_t end=end64<n_items?end64:n_items;

  float qv[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float acc[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float m[Q4_ATTN_MAX_HEADS_PER_WARP];
  float s[Q4_ATTN_MAX_HEADS_PER_WARP];
  int n_heads_here = 0;
#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    const int h = warp + hh * Q4_ATTN_WARPS;
    m[hh] = -FLT_MAX;
    s[hh] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[hh][i] = 0.0f;
      qv[hh][i] = 0.0f;
    }
    if (h < group) {
      n_heads_here = hh + 1;
      const int qh = g * group + h;
      q4_load8(q + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8,
               qv[hh]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qv[hh][i] *= scale;
      }
    }
  }

  const size_t head_stride_fi = (size_t)page_size * Q4_ATTN_HEAD_DIM;
  for (int64_t it0 = begin; it0 < end; it0 += Q4_ATTN_ITEMS) {
    // Resolve and load a batch of items up front so the dependent loads overlap
    const T *kp[Q4_ATTN_ITEMS];
    const T *vp[Q4_ATTN_ITEMS];
    bool valid[Q4_ATTN_ITEMS];
#pragma unroll
    for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
      const int64_t it=it0+j<end?it0+j:end-1;
      int64_t p;
      if(it<n_block_items){
        const int32_t b=selected[uint64_t(t)*topk+it/ratio];
        p=b>=0&&b<(pos+1)/ratio?int64_t(b)*ratio+it%ratio:-1;
      }else p=tail_start+(it-n_block_items);
      valid[j]=it0+j<end&&p>=0&&p<=pos&&uint64_t(p)/page_size<table_width;
      uint32_t blk=pages;
      if(valid[j])blk=tables[uint64_t(seq)*table_width+uint64_t(p)/page_size];
      valid[j]=valid[j]&&blk<pages;
      if(!valid[j]){kp[j]=nullptr;vp[j]=nullptr;continue;}
      const int off = p % page_size;
      const size_t head_base = (size_t)blk * n_kv_heads + g;
      if (flashinfer_layout) {
        const size_t base = head_base * head_stride_fi +
                            (size_t)off * Q4_ATTN_HEAD_DIM + lane * 8;
        kp[j] = k_cache + base;
        vp[j] = v_cache + base;
      } else {
        kp[j] =
            k_cache +
            (head_base * (Q4_ATTN_HEAD_DIM / 8) + lane) * page_size * 8 +
            (size_t)off * 8;
        vp[j] = v_cache +
                (head_base * Q4_ATTN_HEAD_DIM + lane * 8) * page_size + off;
      }
    }
    float kf[Q4_ATTN_ITEMS][8];
    float vf[Q4_ATTN_ITEMS][8];
#pragma unroll
    for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
      if(!valid[j]){
#pragma unroll
        for(int i=0;i<8;++i){kf[j][i]=0.0f;vf[j][i]=0.0f;}
        continue;
      }
      q4_load8(kp[j], kf[j]);
      if (flashinfer_layout) {
        q4_load8(vp[j], vf[j]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          vf[j][i] = q4_f(vp[j][(size_t)i * page_size]);
        }
      }
    }
#pragma unroll
    for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
      if (hh < n_heads_here) {
        float dot[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          dot[j] = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot[j] = fmaf(qv[hh][i], kf[j][i], dot[j]);
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            dot[j] += __shfl_xor_sync(0xffffffff, dot[j], o);
          }
        }
        float m_new = m[hh];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          if (valid[j]) {
            m_new = fmaxf(m_new, dot[j]);
          }
        }
        const float corr = __expf(m[hh] - m_new);
        float psum = 0.0f;
        float pj[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          pj[j] = valid[j] ? __expf(dot[j] - m_new) : 0.0f;
          psum += pj[j];
        }
        s[hh] = s[hh] * corr + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float a = acc[hh][i] * corr;
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            a = fmaf(pj[j], vf[j][i], a);
          }
          acc[hh][i] = a;
        }
        m[hh] = m_new;
      }
    }
  }

#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    if (hh >= n_heads_here) {
      continue;
    }
    const int qh = g * (n_q_heads / n_kv_heads) + warp + hh * Q4_ATTN_WARPS;
    if (splits == 1) {
      const float inv = s[hh] > 0.0f ? 1.0f / s[hh] : 0.0f;
      T *o = out + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i] = q4_t<T>(acc[hh][i] * inv);
      }
    } else {
      const size_t row = ((size_t)t * n_q_heads + qh) * splits + split;
      float *a = part_acc + row * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[i] = acc[hh][i];
      }
      if (lane == 0) {
        part_ml[row * 2] = m[hh];
        part_ml[row * 2 + 1] = s[hh];
      }
    }
  }
}

template <typename T>
__device__ void reduce(const float *__restrict__ partial,uint32_t rows,uint32_t splits,
                               T *__restrict__ out) {
  const float *part_acc=partial;
  const float *part_ml=partial+uint64_t(rows)*splits*Q4_ATTN_HEAD_DIM;
  const size_t row = blockIdx.x;
  const int d = threadIdx.x;
  float m = -FLT_MAX;
  for (int sp = 0; sp < splits; ++sp) {
    const float ms = part_ml[(row * splits + sp) * 2];
    if (part_ml[(row * splits + sp) * 2 + 1] > 0.0f) {
      m = fmaxf(m, ms);
    }
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const float ss = part_ml[(row * splits + sp) * 2 + 1];
    if (ss <= 0.0f) {
      continue;
    }
    const float w = __expf(part_ml[(row * splits + sp) * 2] - m);
    total = fmaf(ss, w, total);
    acc = fmaf(part_acc[(row * splits + sp) * Q4_ATTN_HEAD_DIM + d], w, acc);
  }
  out[row * Q4_ATTN_HEAD_DIM + d] = q4_t<T>(total > 0.0f ? acc / total : 0.0f);
}


extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_dense_direct_f16(
    const __half *q,const __half *k,const __half *v,const int64_t *routes,const uint32_t *tables,
    
    __half *out,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    (void)tokens;
    attention<__half>(q,k,v,routes,tables,nullptr,nullptr,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      out,nullptr,nullptr);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_dense_split_f16(
    const __half *q,const __half *k,const __half *v,const int64_t *routes,const uint32_t *tables,
    
    float *partial,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    float *ml=partial+uint64_t(tokens)*n_q_heads*gridDim.z*256;
    attention<__half>(q,k,v,routes,tables,nullptr,nullptr,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      nullptr,partial,ml);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_sparse_direct_f16(
    const __half *q,const __half *k,const __half *v,const int64_t *routes,const uint32_t *tables,
    const int32_t *selected,const int32_t *n_selected,
    __half *out,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    (void)tokens;
    attention<__half>(q,k,v,routes,tables,selected,n_selected,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      out,nullptr,nullptr);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_sparse_split_f16(
    const __half *q,const __half *k,const __half *v,const int64_t *routes,const uint32_t *tables,
    const int32_t *selected,const int32_t *n_selected,
    float *partial,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    float *ml=partial+uint64_t(tokens)*n_q_heads*gridDim.z*256;
    attention<__half>(q,k,v,routes,tables,selected,n_selected,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      nullptr,partial,ml);
}

extern "C" __global__ void dkr_qsa_read_reduce_f16(const float *partial,__half *out,uint32_t rows,uint32_t splits){
    reduce(partial,rows,splits,out);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_dense_direct_bf16(
    const __nv_bfloat16 *q,const __nv_bfloat16 *k,const __nv_bfloat16 *v,const int64_t *routes,const uint32_t *tables,
    
    __nv_bfloat16 *out,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    (void)tokens;
    attention<__nv_bfloat16>(q,k,v,routes,tables,nullptr,nullptr,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      out,nullptr,nullptr);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_dense_split_bf16(
    const __nv_bfloat16 *q,const __nv_bfloat16 *k,const __nv_bfloat16 *v,const int64_t *routes,const uint32_t *tables,
    
    float *partial,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    float *ml=partial+uint64_t(tokens)*n_q_heads*gridDim.z*256;
    attention<__nv_bfloat16>(q,k,v,routes,tables,nullptr,nullptr,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      nullptr,partial,ml);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_sparse_direct_bf16(
    const __nv_bfloat16 *q,const __nv_bfloat16 *k,const __nv_bfloat16 *v,const int64_t *routes,const uint32_t *tables,
    const int32_t *selected,const int32_t *n_selected,
    __nv_bfloat16 *out,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    (void)tokens;
    attention<__nv_bfloat16>(q,k,v,routes,tables,selected,n_selected,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      out,nullptr,nullptr);
}

extern "C" __global__ __launch_bounds__(128) void dkr_qsa_read_attention_sparse_split_bf16(
    const __nv_bfloat16 *q,const __nv_bfloat16 *k,const __nv_bfloat16 *v,const int64_t *routes,const uint32_t *tables,
    const int32_t *selected,const int32_t *n_selected,
    float *partial,uint32_t tokens,uint32_t topk,uint32_t ratio,uint32_t n_q_heads,
    uint32_t n_kv_heads,uint32_t items_per_split,float scale,uint32_t flashinfer_layout,
    uint32_t table_width,uint32_t page_size,uint32_t pages){
    float *ml=partial+uint64_t(tokens)*n_q_heads*gridDim.z*256;
    attention<__nv_bfloat16>(q,k,v,routes,tables,selected,n_selected,
      topk,ratio,n_q_heads,n_kv_heads,items_per_split,scale,flashinfer_layout,table_width,page_size,pages,
      nullptr,partial,ml);
}

extern "C" __global__ void dkr_qsa_read_reduce_bf16(const float *partial,__nv_bfloat16 *out,uint32_t rows,uint32_t splits){
    reduce(partial,rows,splits,out);
}
