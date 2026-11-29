#include <stdint.h>
#include <cuda_runtime.h>

// Fixed tile of 1024 consecutive elements. Each thread owns four adjacent
// elements; local exclusive prefix + tile prefix preserve row-major ordering.
constexpr uint32_t BLOCK=256, ITEMS=4, TILE=BLOCK*ITEMS;

template<typename T, typename Pred>
__device__ uint32_t local_count(const T *input, uint32_t n, uint32_t start, Pred pred) {
    uint32_t count=0;
    #pragma unroll
    for (uint32_t j=0;j<ITEMS;++j) {
        const uint64_t i=uint64_t(start)+j;
        if (i<n && pred(input[i])) ++count;
    }
    return count;
}

__device__ uint32_t inclusive_scan(uint32_t value, uint32_t *shared) {
    const uint32_t tid=threadIdx.x;
    shared[tid]=value;
    __syncthreads();
    for (uint32_t step=1;step<BLOCK;step*=2) {
        const uint32_t add=tid>=step ? shared[tid-step] : 0;
        __syncthreads();
        shared[tid]+=add;
        __syncthreads();
    }
    return shared[tid];
}

template<typename T,typename Pred>
__device__ void count_tile(const T *input,uint32_t *counts,uint32_t n,Pred pred) {
    __shared__ uint32_t shared[BLOCK];
    const uint32_t start=blockIdx.x*TILE+threadIdx.x*ITEMS;
    const uint32_t c=local_count(input,n,start,pred);
    shared[threadIdx.x]=c;
    __syncthreads();
    for(uint32_t step=BLOCK/2;step>0;step/=2){
        if(threadIdx.x<step)shared[threadIdx.x]+=shared[threadIdx.x+step];
        __syncthreads();
    }
    if(threadIdx.x==0)counts[blockIdx.x]=shared[0];
}

// One CTA scans the much smaller tile-count array in chunks. No atomics,
// cross-block spin or cooperative launch. In-place exclusive prefix.
extern "C" __global__ void dkr_nonzero_prefix(uint32_t *offsets,uint32_t *total,uint32_t tiles) {
    __shared__ uint32_t shared[BLOCK];
    const uint32_t tid=threadIdx.x;
    uint32_t carry=0;
    for(uint32_t base=0;base<tiles;base+=BLOCK){
        const uint32_t i=base+tid;
        const uint32_t v=i<tiles?offsets[i]:0;
        const uint32_t inc=inclusive_scan(v,shared);
        const uint32_t chunk=shared[BLOCK-1];
        __syncthreads();
        if(i<tiles)offsets[i]=carry+inc-v;
        carry+=chunk;
    }
    if(tid==0)total[0]=carry;
}

template<typename T,typename Pred>
__device__ void emit_tile(const T *input,const uint32_t *offsets,const uint32_t *dims,
                          uint32_t *output,uint32_t n,uint32_t rank,uint32_t count,Pred pred) {
    __shared__ uint32_t shared[BLOCK];
    const uint32_t start=blockIdx.x*TILE+threadIdx.x*ITEMS;
    const uint32_t local=local_count(input,n,start,pred);
    uint32_t row=offsets[blockIdx.x]+inclusive_scan(local,shared)-local;
    #pragma unroll
    for(uint32_t j=0;j<ITEMS;++j){
        const uint64_t i=uint64_t(start)+j;
        if(i>=n || !pred(input[i]))continue;
        if(row<count){
            uint32_t flat=static_cast<uint32_t>(i);
            for(uint32_t d=rank;d>0;--d){
                output[uint64_t(row)*rank+d-1]=flat%dims[d-1];
                flat/=dims[d-1];
            }
        }
        ++row;
    }
}

struct Pred_u8 {
    __device__ bool operator()(uint8_t v) const { return v != 0; }
};
extern "C" __global__ void dkr_nonzero_count_u8(const uint8_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_u8{});
}
extern "C" __global__ void dkr_nonzero_emit_u8(const uint8_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_u8{});
}

struct Pred_u32 {
    __device__ bool operator()(uint32_t v) const { return v != 0; }
};
extern "C" __global__ void dkr_nonzero_count_u32(const uint32_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_u32{});
}
extern "C" __global__ void dkr_nonzero_emit_u32(const uint32_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_u32{});
}

struct Pred_i16 {
    __device__ bool operator()(int16_t v) const { return v != 0; }
};
extern "C" __global__ void dkr_nonzero_count_i16(const int16_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_i16{});
}
extern "C" __global__ void dkr_nonzero_emit_i16(const int16_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_i16{});
}

struct Pred_i32 {
    __device__ bool operator()(int32_t v) const { return v != 0; }
};
extern "C" __global__ void dkr_nonzero_count_i32(const int32_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_i32{});
}
extern "C" __global__ void dkr_nonzero_emit_i32(const int32_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_i32{});
}

struct Pred_i64 {
    __device__ bool operator()(int64_t v) const { return v != 0; }
};
extern "C" __global__ void dkr_nonzero_count_i64(const int64_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_i64{});
}
extern "C" __global__ void dkr_nonzero_emit_i64(const int64_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_i64{});
}

struct Pred_f16 {
    __device__ bool operator()(uint16_t v) const { return (v & 0x7fffu) != 0; }
};
extern "C" __global__ void dkr_nonzero_count_f16(const uint16_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_f16{});
}
extern "C" __global__ void dkr_nonzero_emit_f16(const uint16_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_f16{});
}

struct Pred_bf16 {
    __device__ bool operator()(uint16_t v) const { return (v & 0x7fffu) != 0; }
};
extern "C" __global__ void dkr_nonzero_count_bf16(const uint16_t *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_bf16{});
}
extern "C" __global__ void dkr_nonzero_emit_bf16(const uint16_t *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_bf16{});
}

struct Pred_f32 {
    __device__ bool operator()(float v) const { return v != 0.0f; }
};
extern "C" __global__ void dkr_nonzero_count_f32(const float *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_f32{});
}
extern "C" __global__ void dkr_nonzero_emit_f32(const float *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_f32{});
}

struct Pred_f64 {
    __device__ bool operator()(double v) const { return v != 0.0; }
};
extern "C" __global__ void dkr_nonzero_count_f64(const double *input,uint32_t *counts,uint32_t elements) {
    count_tile(input,counts,elements,Pred_f64{});
}
extern "C" __global__ void dkr_nonzero_emit_f64(const double *input,const uint32_t *offsets,const uint32_t *dims,uint32_t *output,uint32_t elements,uint32_t rank,uint32_t count) {
    emit_tile(input,offsets,dims,output,elements,rank,count,Pred_f64{});
}
