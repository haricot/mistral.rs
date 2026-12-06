mod cache;
#[cfg(feature = "dkr-paged-catalog-only")]
mod catalog_only_unsupported;
#[cfg(all(feature = "dkr-paged-catalog-only", not(feature = "dkr-mla-cache-io")))]
use catalog_only_unsupported as context_attention_mla;
#[cfg(all(feature = "dkr-paged-catalog-only", not(feature = "dkr-prefill-sinks")))]
use catalog_only_unsupported as flash_attn_sinks;
#[cfg(feature = "dkr-paged-catalog-only")]
use catalog_only_unsupported as flashinfer;
#[cfg(feature = "dkr-paged-catalog-only")]
use catalog_only_unsupported as mla;
#[cfg(any(not(feature = "dkr-paged-catalog-only"), feature = "dkr-mla-cache-io"))]
mod context_attention_mla;
mod fa3;
#[cfg(all(
    not(feature = "dkr-paged-catalog-only"),
    not(feature = "dkr-prefill-sinks")
))]
mod flash_attn_sinks;
#[cfg(feature = "dkr-mla-cache-io")]
mod mla_cache_io_dynamic;
#[cfg(feature = "dkr-prefill-sinks")]
mod prefill_sinks_dynamic;
#[cfg(feature = "dkr-prefill-sinks")]
use prefill_sinks_dynamic as flash_attn_sinks;
#[cfg(not(feature = "dkr-paged-catalog-only"))]
mod flashinfer;
mod gather_kv;
#[cfg(feature = "dkr-kv-fp8-io")]
mod kv_fp8_gather_dynamic;
#[cfg(feature = "dkr-kv-fp8-io")]
mod kv_fp8_write_dynamic;
#[cfg(feature = "dkr-kv-fp8-io")]
mod kv_strided_store_dynamic;
#[cfg(feature = "dkr-kv-fp8-io")]
fn kv_fp8_scales_valid(
    k: &candle_core::Tensor,
    v: &candle_core::Tensor,
    device: &candle_core::Device,
) -> bool {
    [k, v].iter().all(|t| {
        t.dtype() == candle_core::DType::F32
            && t.elem_count() == 1
            && t.is_contiguous()
            && device.same_device(t.device())
    })
}

#[cfg(feature = "dkr-kv-cache-ops")]
mod kv_cache_ops_dynamic;
#[cfg(feature = "dkr-kv-gather")]
mod kv_gather_dynamic;
#[cfg(feature = "dkr-kv-scales")]
mod kv_scales_dynamic;
#[cfg(not(feature = "dkr-paged-catalog-only"))]
mod mla;
mod paged_attention;
#[cfg(feature = "dkr-paged-decode")]
mod paged_decode_dynamic;
#[cfg(feature = "dkr-paged-fp8")]
mod paged_fp8_dynamic;
#[cfg(feature = "dkr-paged-options")]
mod paged_options_dynamic;
#[cfg(feature = "dkr-paged-v2")]
mod paged_v2_dynamic;
mod scale_update;
pub use cache::{copy_blocks, swap_blocks};
use candle_core::cuda::cudarc::{
    self,
    driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr},
};
use candle_core::{Layout, Result};
pub use context_attention_mla::context_attention_fwd_mla;
pub use fa3::{
    fa3_fp8_decode, fa3_prepare_decode_metadata, fa3_prepare_paged_metadata, Fa3DecodeMetadata,
    Fa3DecodeParams, Fa3DecodeSchedule, Fa3PagedMetadataLayout, FA3_DECODE_MAX_QUERY_LEN,
    USE_FA3_FP8_PAGED,
};
pub use flash_attn_sinks::{
    flash_attn_sinks, flash_attn_sinks_varlen, flash_attn_sinks_varlen_packed,
};
#[cfg(not(feature = "dkr-flashinfer-decode"))]
pub use flashinfer::flashinfer_decode;
pub use flashinfer::{is_flashinfer_cache, FlashInferDecodeScratch};
#[cfg(feature = "dkr-flashinfer-decode")]
mod flashinfer_decode_dynamic;
#[cfg(not(feature = "dkr-flashinfer-hnd-io"))]
pub use flashinfer::{gather_kv_cache_flashinfer, reshape_and_cache_flashinfer};
#[cfg(feature = "dkr-flashinfer-decode")]
pub use flashinfer_decode_dynamic::flashinfer_decode;
#[cfg(feature = "dkr-flashinfer-hnd-io")]
mod flashinfer_hnd_io_dynamic;
#[cfg(feature = "dkr-flashinfer-hnd-io")]
pub use flashinfer_hnd_io_dynamic::{gather_kv_cache_flashinfer, reshape_and_cache_flashinfer};
pub use gather_kv::gather_kv_cache;
#[cfg(not(feature = "dkr-mla-decode"))]
pub use mla::flashinfer_mla_decode;
#[cfg(any(feature = "dkr-mla-decode", feature = "dkr-flashinfer-decode"))]
mod flashinfer_fastdiv;
#[cfg(feature = "dkr-mla-decode")]
mod mla_decode_dynamic;
#[cfg(not(feature = "dkr-mla-cache-io"))]
pub use mla::{concat_and_cache_mla, gather_mla_cache};
#[cfg(feature = "dkr-mla-cache-io")]
pub use mla_cache_io_dynamic::{concat_and_cache_mla, gather_mla_cache};
#[cfg(feature = "dkr-mla-decode")]
pub use mla_decode_dynamic::flashinfer_mla_decode;
pub use paged_attention::{paged_attention, paged_attention_with_window, reshape_and_cache};
pub use scale_update::kv_scale_update;

fn cache_input_layout(
    layout: &Layout,
    name: &str,
    op: &str,
) -> Result<(usize, usize, usize, usize)> {
    let (num_tokens, num_heads, head_size, row_stride) = match *layout.dims() {
        [num_tokens, num_heads, head_size] => {
            (num_tokens, num_heads, head_size, layout.stride()[0])
        }
        [batch, seq_len, num_heads, head_size] => {
            let num_tokens = batch
                .checked_mul(seq_len)
                .ok_or_else(|| candle_core::Error::msg("cache input token count overflow"))?;
            let row_stride = if seq_len == 1 {
                layout.stride()[0]
            } else {
                layout.stride()[1]
            };
            if batch > 1 && seq_len > 1 && layout.stride()[0] != seq_len.saturating_mul(row_stride)
            {
                candle_core::bail!("{op} cannot flatten {name} batch/sequence strides: {layout:?}");
            }
            (num_tokens, num_heads, head_size, row_stride)
        }
        _ => candle_core::bail!("{op} expects rank-3 or rank-4 {name} input, got {layout:?}"),
    };
    if layout.stride()[layout.stride().len() - 1] != 1
        || layout.stride()[layout.stride().len() - 2] != head_size
        || row_stride < num_heads.saturating_mul(head_size)
    {
        candle_core::bail!("{op} expects dense {name} heads, got {layout:?}");
    }
    Ok((num_tokens, num_heads, head_size, row_stride))
}

pub fn slice_ptr<T: DeviceRepr>(
    v: &CudaSlice<T>,
    lo: usize,
) -> (u64, cudarc::driver::SyncOnDrop<'_>) {
    slice_ptr_on_stream(v, lo, v.stream())
}

pub fn slice_ptr_on_stream<'a, T: DeviceRepr>(
    v: &'a CudaSlice<T>,
    lo: usize,
    stream: &'a CudaStream,
) -> (u64, cudarc::driver::SyncOnDrop<'a>) {
    let (ptr, guard) = v.device_ptr(stream);
    (ptr + (lo * std::mem::size_of::<T>()) as u64, guard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_input_layout_flattens_uniform_rank_four_rows() -> Result<()> {
        let prefill = Layout::new((2, 3, 2, 4).into(), vec![48, 16, 4, 1], 7);
        assert_eq!(cache_input_layout(&prefill, "key", "test")?, (6, 2, 4, 16));

        let decode = Layout::new((8, 1, 2, 4).into(), vec![24, 8, 4, 1], 5);
        assert_eq!(cache_input_layout(&decode, "value", "test")?, (8, 2, 4, 24));
        Ok(())
    }
}
