// Read-only page touching for borrowed ATS host memory. No migration policy.
#include <cstdint>
#include <cuda_runtime.h>

constexpr uint64_t kStride=4096;
extern "C" __global__ void dkr_mapped_memory_touch_pages(const uint8_t *data,uint32_t bytes){
    const uint64_t thread=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const uint64_t step=uint64_t(blockDim.x)*gridDim.x*kStride;
    for(uint64_t offset=thread*kStride;offset<bytes;offset+=step){
        const volatile uint8_t *address=data+offset;
        (void)*address;
    }
    if(thread==0 && bytes!=0){
        const volatile uint8_t *last=data+bytes-1;
        (void)*last;
    }
}
