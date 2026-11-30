#include <cstdint>
#include <cuda_runtime.h>

// Contract: block size 256, routing padding 16, all lengths checked by Rust.
constexpr uint32_t INVALID = UINT32_MAX;
constexpr uint32_t TILE = 256;
constexpr uint32_t ROUTE_BLOCK = 16;

extern "C" __global__ void dkr_routed_metadata_reset_u32(uint32_t *pair_counts,uint32_t *sorted_route_ids,uint32_t *block_pair_ids,uint32_t *num_active_routes,uint32_t *num_padded_routes,uint32_t pairs,uint32_t padded,uint32_t blocks) {
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<pairs)pair_counts[i]=0;
    if(i<padded)sorted_route_ids[i]=INVALID;
    if(i<blocks)block_pair_ids[i]=INVALID;
    if(i==0){*num_active_routes=0;*num_padded_routes=0;}
}

extern "C" __global__ void dkr_routed_metadata_count_u32(const uint32_t *token_adapter_slots,const uint32_t *topk_expert_ids,uint32_t *route_pair_ids,uint32_t *pair_counts,uint32_t *num_active_routes,uint32_t routes,uint32_t top_k,uint32_t experts,uint32_t slots) {
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    uint32_t active=0;
    if(i<routes){
        const uint32_t slot=token_adapter_slots[i/top_k],expert=topk_expert_ids[i];
        const uint32_t pair=slot<slots&&expert<experts?slot*experts+expert:INVALID;
        route_pair_ids[i]=pair;
        if(pair!=INVALID){atomicAdd(pair_counts+pair,1u);active=1;}
    }
    __shared__ uint32_t counts[TILE];
    counts[threadIdx.x]=active;
    __syncthreads();
    for(unsigned s=TILE/2;s;s/=2){
        if(threadIdx.x<s)counts[threadIdx.x]+=counts[threadIdx.x+s];
        __syncthreads();
    }
    if(threadIdx.x==0&&counts[0])atomicAdd(num_active_routes,counts[0]);
}

// Work-efficient exclusive Blelloch scan. All threads enter every barrier.
__device__ __forceinline__ uint32_t exclusive(uint32_t value,uint32_t *scratch) {
    const unsigned lane=threadIdx.x;
    scratch[lane]=value;__syncthreads();
    for(unsigned s=1;s<TILE;s*=2){
        const unsigned j=(lane+1)*s*2-1;
        if(j<TILE)scratch[j]+=scratch[j-s];
        __syncthreads();
    }
    if(lane==0)scratch[TILE-1]=0;
    __syncthreads();
    for(unsigned s=TILE/2;s;s/=2){
        const unsigned j=(lane+1)*s*2-1;
        if(j<TILE){const uint32_t v=scratch[j-s];scratch[j-s]=scratch[j];scratch[j]+=v;}
        __syncthreads();
    }
    return scratch[lane];
}

extern "C" __global__ void dkr_routed_metadata_scan_tiles_u32(const uint32_t *pair_counts,uint32_t *pair_offsets,uint32_t *tile_sums,uint32_t pairs) {
    const uint64_t i=uint64_t(blockIdx.x)*TILE+threadIdx.x;
    const uint32_t count=i<pairs?pair_counts[i]:0;
    const uint32_t value=(count+ROUTE_BLOCK-1)/ROUTE_BLOCK;
    __shared__ uint32_t scratch[TILE];
    const uint32_t prefix=exclusive(value,scratch);
    if(i<pairs)pair_offsets[i]=prefix;
    if(threadIdx.x==TILE-1)tile_sums[blockIdx.x]=prefix+value;
}

// One CTA scans tile totals in consecutive 256-element chunks. No spin
// waits, no CUB host launcher, and no grid-wide barrier assumption.
extern "C" __global__ void dkr_routed_metadata_scan_sums_u32(uint32_t *tile_sums,uint32_t tiles) {
    __shared__ uint32_t scratch[TILE];
    __shared__ uint32_t carry;
    if(threadIdx.x==0)carry=0;
    __syncthreads();
    for(uint64_t base=0;base<tiles;base+=TILE){
        const uint64_t i=base+threadIdx.x;
        const uint32_t value=i<tiles?tile_sums[i]:0;
        const uint32_t prefix=exclusive(value,scratch);
        const uint32_t prior=carry;
        if(i<tiles)tile_sums[i]=prior+prefix;
        __syncthreads();
        if(threadIdx.x==TILE-1)carry=prior+prefix+value;
        __syncthreads();
    }
}

extern "C" __global__ void dkr_routed_metadata_finalize_u32(const uint32_t *pair_counts,const uint32_t *tile_sums,uint32_t *pair_offsets,uint32_t *pair_cursors,uint32_t *block_pair_ids,uint32_t *num_padded_routes,uint32_t pairs,uint32_t blocks) {
    const uint64_t i=uint64_t(blockIdx.x)*TILE+threadIdx.x;
    if(i>=pairs)return;
    const uint32_t begin=pair_offsets[i]+tile_sums[i/TILE];
    const uint32_t count=(pair_counts[i]+ROUTE_BLOCK-1)/ROUTE_BLOCK;
    pair_offsets[i]=begin*ROUTE_BLOCK;
    pair_cursors[i]=0;
    for(uint32_t j=0;j<count&&uint64_t(begin)+j<blocks;++j)block_pair_ids[begin+j]=uint32_t(i);
    if(i+1==pairs){
        const uint32_t total=(begin+count)*ROUTE_BLOCK;
        pair_offsets[pairs]=total;
        *num_padded_routes=total;
    }
}

extern "C" __global__ void dkr_routed_metadata_scatter_u32(const uint32_t *route_pair_ids,const uint32_t *pair_offsets,uint32_t *pair_cursors,uint32_t *sorted_route_ids,uint32_t routes,uint32_t padded) {
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=routes)return;
    const uint32_t pair=route_pair_ids[i];
    if(pair==INVALID)return;
    const uint32_t pos=pair_offsets[pair]+atomicAdd(pair_cursors+pair,1u);
    if(pos<padded)sorted_route_ids[pos]=uint32_t(i);
}
