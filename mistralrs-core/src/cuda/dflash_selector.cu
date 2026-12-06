#include "mistralrs_core_abi.h"
#include "dflash_selector_device.cuh"

extern "C" void dflash_greedy_select(
    const float *packed_topk, const void *projected_hidden,
    const void *predecessor_codebook, const void *successor_codebook,
    const uint32_t *anchors, uint32_t *selected, int batch, int positions,
    int rank, int vocab, int k, int packed_width, int hidden_dtype,
    int predecessor_dtype, int successor_dtype, int64_t stream) {
  const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  dflash_greedy_select_kernel<<<batch, DFLASH_SELECTOR_BLOCK_SIZE, 0,
                                cuda_stream>>>(
      packed_topk, projected_hidden, predecessor_codebook, successor_codebook,
      anchors, selected, batch, positions, rank, vocab, k, packed_width,
      hidden_dtype, predecessor_dtype, successor_dtype);
}

extern "C" int dflash_sample_select(const DFlashSampleSelectParams *p) {
  const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(p->stream);
  dflash_sample_select_kernel<<<p->batch, DFLASH_SELECTOR_BLOCK_SIZE, 0,
                                cuda_stream>>>(
      p->packed_topk, p->projected_hidden, p->predecessor_codebook, p->successor_codebook,
      p->anchors, p->inverse_temperatures, p->uniforms, p->selected, p->candidate_ids,
      p->candidate_probs, p->batch, p->positions, p->rank, p->vocab, p->k, p->packed_width,
      p->hidden_dtype, p->predecessor_dtype, p->successor_dtype);
  return static_cast<int>(cudaGetLastError());
}
