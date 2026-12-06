pub(crate) mod abi;
#[cfg(feature = "dkr-add-rms-norm")]
pub(crate) mod add_rms_norm_dynamic;
#[cfg(feature = "dkr-static-closure-probe")]
pub(crate) mod argsort_dynamic;
#[cfg(feature = "dkr-static-closure-probe")]
pub(crate) mod attention_prep_dynamic;
#[cfg(feature = "dkr-causal-mask")]
pub(crate) mod causal_mask_dynamic;
#[cfg(all(feature = "cuda", not(feature = "dkr-static-closure-probe")))]
pub(crate) mod dflash_context;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
#[path = "dflash_context_dynamic.rs"]
pub(crate) mod dflash_context;
#[cfg(feature = "cuda")]
pub(crate) mod dynamic_conv;
pub mod ffi;
#[cfg(feature = "cuda")]
pub(crate) mod gated_add;
pub mod gdn;
#[cfg(all(
    feature = "cuda",
    any(
        test,
        feature = "dkr-static-closure-probe",
        all(feature = "flash-attn", target_family = "unix")
    )
))]
pub mod graph;
#[cfg(all(feature = "cuda", not(feature = "dkr-static-closure-probe")))]
pub(crate) mod hyper_connection;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
#[path = "hyper_connection_dynamic.rs"]
pub(crate) mod hyper_connection;
#[cfg(feature = "cuda")]
pub(crate) mod indexed_copy;
#[cfg(feature = "cuda")]
pub(crate) mod input_packing;
#[cfg(feature = "dkr-input-pad")]
pub(crate) mod input_pad_dynamic;
#[cfg(any(
    feature = "dkr-moe",
    feature = "dkr-indexed-copy",
    feature = "dkr-gated-add",
    feature = "dkr-add-rms-norm",
    feature = "dkr-causal-mask",
    feature = "dkr-logits",
    feature = "dkr-rms-variants",
    feature = "dkr-input-pad",
    feature = "dkr-ssm",
    feature = "dkr-rounded-rope"
))]
pub(crate) mod kernel_runtime;
#[cfg(feature = "dkr-static-closure-probe")]
pub(crate) mod large_topk_dynamic;
#[cfg(feature = "dkr-logits")]
pub(crate) mod logits_dynamic;
pub mod moe;
#[cfg(feature = "cuda")]
pub(crate) mod preload;
#[cfg(feature = "cuda")]
pub(crate) mod qwen4_exp;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod qwen4_ple_gate_dynamic;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod qwen4_ple_state_dynamic;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod qwen4_qsa_cache_dynamic;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod qwen4_qsa_read_dynamic;
#[cfg(feature = "dkr-rms-variants")]
pub(crate) mod rms_variants_dynamic;
#[cfg(feature = "cuda")]
pub(crate) mod rounded_rope;
#[cfg(feature = "dkr-rounded-rope")]
pub(crate) mod rounded_rope_dynamic;
#[cfg(feature = "dkr-static-closure-probe")]
pub(crate) mod router_topk_dynamic;
#[cfg(feature = "dkr-static-closure-probe")]
pub(crate) mod sampling_dynamic;
#[cfg(feature = "cuda")]
pub(crate) mod speculative_rejection;
pub mod ssm;
#[cfg(feature = "dkr-ssm")]
pub(crate) mod ssm_dynamic;

#[cfg(feature = "cuda")]
pub(crate) fn check_launch(kernel: &'static str, status: i32) -> candle_core::Result<()> {
    if status != 0 {
        candle_core::bail!("{kernel} failed with status {status}");
    }
    Ok(())
}
