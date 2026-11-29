#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// Ordered launches on one stream. Invalid unsigned expert IDs are ignored.
// Only the order within each expert's real route segment is unspecified.
extern "C" __global__ void dkr_quant_moe_align_init(int32_t *cursors,int32_t *sorted,
    uint32_t experts,uint32_t routes,uint32_t em){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<=experts)cursors[i]=0;
    if(i<em)sorted[i]=static_cast<int32_t>(routes);
}
extern "C" __global__ void dkr_quant_moe_align_count(const uint32_t *ids,int32_t *cursors,
    uint32_t experts,uint32_t routes){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<routes&&ids[i]<experts)atomicAdd(cursors+ids[i],1);
}
extern "C" __global__ void dkr_quant_moe_align_prefix(int32_t *cursors,int32_t *expert_ids,
    int32_t *total,uint32_t experts,uint32_t block,uint32_t em,uint32_t blocks){
    __shared__ uint32_t valid;
    if(threadIdx.x==0){
        uint64_t end=0;
        for(uint32_t e=0;e<experts;++e){
            const uint32_t count=static_cast<uint32_t>(cursors[e]);
            cursors[e]=static_cast<int32_t>(end);
            end+=((uint64_t(count)+block-1)/block)*block;
        }
        // Host proves the capacity bound before launch.
        valid=end<=em?static_cast<uint32_t>(end):0;
        cursors[experts]=static_cast<int32_t>(valid);
        total[0]=static_cast<int32_t>(valid);
    }
    __syncthreads();
    for(uint32_t b=threadIdx.x;b<blocks;b+=blockDim.x){
        const uint64_t pos=uint64_t(b)*block;
        int32_t e=-1;
        if(pos<valid){
            // Upper bound: empty expert segments may share an offset.
            uint32_t lo=0,hi=experts;
            while(lo<hi){
                const uint32_t mid=lo+(hi-lo)/2;
                if(static_cast<uint32_t>(cursors[mid+1])<=pos)lo=mid+1;
                else hi=mid;
            }
            e=static_cast<int32_t>(lo);
        }
        expert_ids[b]=e;
    }
}
extern "C" __global__ void dkr_quant_moe_align_scatter(const uint32_t *ids,int32_t *cursors,
    int32_t *sorted,uint32_t experts,uint32_t routes,uint32_t em){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<routes&&ids[i]<experts){
        const int32_t p=atomicAdd(cursors+ids[i],1);
        if(p>=0&&static_cast<uint32_t>(p)<em)sorted[p]=static_cast<int32_t>(i);
    }
}

// This MoE activation contract is NOT the double-rounded general GLU.
extern "C" __global__ void dkr_quant_moe_act_bf16(const __nv_bfloat16 *input,
    __nv_bfloat16 *out,uint32_t tokens,uint32_t hidden,uint32_t act){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=uint64_t(tokens)*hidden)return;
    const uint64_t r=i/hidden,c=i%hidden;
    const float g=__bfloat162float(input[r*2*hidden+c]);
    const float u=__bfloat162float(input[r*2*hidden+hidden+c]);
    const float a=act==0?0.5f*g*(1.f+tanhf(0.7978845608f*(g+0.044715f*(g*g*g)))):g/(1.f+expf(-g));
    out[i]=__float2bfloat16_rn(a*u);
}
extern "C" __global__ void dkr_quant_moe_sum_bf16(const __nv_bfloat16 *input,
    __nv_bfloat16 *out,uint32_t tokens,uint32_t hidden,uint32_t topk){
    const uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=uint64_t(tokens)*hidden)return;
    const uint64_t r=i/hidden,c=i%hidden;
    float sum=0.f;
    for(uint32_t slot=0;slot<topk;++slot)
        sum=__fadd_rn(sum,__bfloat162float(input[(r*topk+slot)*hidden+c]));
    out[i]=__float2bfloat16_rn(sum);
}

// HunYuan: rank slots first, token order second. One CTA per expert,
// stable prefix within each 256-token tile; no cross-CTA ordering or spin.
// Output is initialized to zero by the caller before launch.
extern "C" __global__ void dkr_quant_moe_capacity(const uint32_t *ids,const float *weights,
    float *out,uint32_t tokens,uint32_t experts,uint32_t topk,uint32_t capacity){
    const uint32_t expert=blockIdx.x,tid=threadIdx.x;
    if(expert>=experts)return;
    __shared__ uint32_t scan[256];
    uint32_t accepted=0;
    for(uint32_t priority=0;priority<topk&&accepted<capacity;++priority){
        for(uint32_t base=0;base<tokens&&accepted<capacity;base+=256){
            const uint32_t token=base+tid;
            const uint64_t route=uint64_t(token)*topk+priority;
            const uint32_t match=token<tokens&&ids[route]==expert?1:0;
            scan[tid]=match;
            __syncthreads();
            for(uint32_t s=1;s<256;s*=2){
                const uint32_t v=tid>=s?scan[tid-s]:0;
                __syncthreads();
                scan[tid]+=v;
                __syncthreads();
            }
            const uint32_t rank=accepted+scan[tid];
            const uint32_t total=scan[255];
            __syncthreads();
            if(match&&rank<=capacity)out[route]=weights[route];
            accepted+=total;
        }
    }
}
