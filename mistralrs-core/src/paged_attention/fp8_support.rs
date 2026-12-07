#[cfg(any(test, all(cuda_unix, feature = "dkr-static-closure-probe")))]
use crate::paged_attention::PrefixPrefillAttentionFeatures;

#[cfg(all(cuda_unix, feature = "dkr-static-closure-probe"))]
const SM61_CATALOG_MAX_CONTEXT: usize = 32_768;

pub(super) fn supports_arch(major: i32, minor: i32, fp8: bool, legacy_sm61: bool) -> bool {
    fp8 && (major >= 8 || (legacy_sm61 && (major, minor) == (6, 1)))
}

#[cfg(any(test, all(cuda_unix, feature = "dkr-static-closure-probe")))]
fn sm61_catalog_profiles(
    dtype: &str,
    options: PrefixPrefillAttentionFeatures,
) -> Vec<(&'static str, String)> {
    let mut profiles = vec![
        (
            "kv_cache.fp8_store.vllm.b256.v1",
            format!("cuda.kv_fp8_io.store.{dtype}.b256.v1"),
        ),
        (
            "kv_cache.fp8_store_strided.vllm.b256.v1",
            format!("cuda.kv_fp8_io.fp8_store_strided.{dtype}.b256.v1"),
        ),
        (
            "kv_cache.fp8_gather.vllm.b256.v1",
            format!("cuda.kv_fp8_io.gather.{dtype}.b256.v1"),
        ),
        (
            "kv_cache.copy_blocks.bytes.b256.v1",
            "cuda.kv_cache_ops.copy.bytes.b256.v1".into(),
        ),
    ];
    if options == PrefixPrefillAttentionFeatures::default() {
        profiles.extend([
            (
                "attention.paged.fp8_decode.online.v1",
                format!("cuda.paged_fp8.{dtype}.online128.v1"),
            ),
            (
                "attention.paged.fp8_v2.partition.p256.v1",
                format!("cuda.paged_fp8_v2.partition.{dtype}.p256.b128.v1"),
            ),
        ]);
    } else {
        let (operation, mode) = if options.has_alibi {
            ("attention.paged.options.fp8_alibi.p256.v1", "fp8_alibi")
        } else {
            ("attention.paged.options.fp8_noalibi.p256.v1", "fp8_noalibi")
        };
        profiles.push((
            operation,
            format!("cuda.paged_options.{mode}.{dtype}.p256.b128.v1"),
        ));
    }
    profiles.push(if options.has_sinks {
        (
            "attention.paged.options.sink_merge.p256.v1",
            format!("cuda.paged_options.sink_merge.{dtype}.p256.b128.v1"),
        )
    } else {
        (
            "attention.paged.v2.merge.p256.v1",
            format!("cuda.paged_v2.merge.{dtype}.p256.b128.v1"),
        )
    });
    profiles
}

#[cfg(all(cuda_unix, feature = "dkr-static-closure-probe"))]
pub(super) fn validate_sm61_catalog_layer(
    dtype: candle_core::DType,
    model: &dyn super::ModelConfigLike,
    layer: usize,
    cache: Option<&super::CacheConfig>,
) -> Result<(), String> {
    use super::KvCacheLayout;
    use mistralrs_kernel_runtime::{embedded, universal_cuda::KernelExecutionCache};
    use std::path::Path;

    if !matches!(
        model.kv_cache_layout_for_layer(layer),
        KvCacheLayout::Standard | KvCacheLayout::StandardNoFlashInfer
    ) || model.custom_attention_paths(layer).is_some()
    {
        return Err(format!(
            "Embedded SM61 FP8 KV requires the standard paged layout (layer {layer})"
        ));
    }
    let spec = model.attention_layer_spec(layer);
    if !matches!(spec.k_head_dim, 64 | 80 | 96 | 112 | 128 | 192 | 256 | 512)
        || spec.k_head_dim != spec.v_head_dim
        || spec.kv_heads == 0
        || spec.q_heads == 0
        || !spec.q_heads.is_multiple_of(spec.kv_heads)
    {
        return Err(format!(
            "Unsupported attention shape for embedded SM61 FP8 KV at layer {layer}: {spec:?}"
        ));
    }
    if cache.is_some_and(|cache| {
        model.max_seq_len().min(cache.usable_tokens()) > SM61_CATALOG_MAX_CONTEXT
    }) {
        return Err(format!(
            "Embedded SM61 FP8 KV supports a context of at most {SM61_CATALOG_MAX_CONTEXT} tokens"
        ));
    }
    let source = std::env::var("MISTRALRS_DKR_ARTIFACT_SOURCE").ok();
    if !matches!(source.as_deref(), None | Some("embedded"))
        || !embedded::ROOT.is_some_and(|root| {
            KernelExecutionCache::package_root().as_deref() == Some(Path::new(root))
        })
    {
        return Err(
            "SM61 FP8 KV requires the embedded typed catalogue as its active source".into(),
        );
    }

    let catalog = embedded::catalog()
        .map_err(|error| format!("Cannot verify the embedded SM61 FP8 KV catalogue: {error}"))?;
    let mut options = model
        .prefix_prefill_attention_features(layer)
        .unwrap_or_default();
    options.has_sliding_window |= model.sliding_window_for_layer(layer).is_some();
    let missing: Vec<_> = sm61_catalog_profiles(dtype.as_str(), options)
        .into_iter()
        .filter_map(|(operation, implementation_id)| {
            let present = catalog.verified_modules().any(|module| {
                let manifest = &module.manifest;
                manifest.operation == operation
                    && manifest.implementation_id == implementation_id
                    && manifest.target_cc == 61
                    && (manifest.min_cc..=manifest.max_cc).contains(&61)
                    && module.cubin.is_some()
            });
            (!present).then_some(implementation_id)
        })
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "Embedded SM61 FP8 KV layer {layer} is missing paired PTX/CUBIN profiles: {}",
            missing.join(", ")
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm61_catalog_routes_match_model_options() {
        let entries = |options| {
            sm61_catalog_profiles("f16", options)
                .into_iter()
                .map(|(operation, _)| operation)
                .collect::<Vec<_>>()
        };
        let plain = entries(PrefixPrefillAttentionFeatures::default());
        let windowed = entries(PrefixPrefillAttentionFeatures {
            has_sliding_window: true,
            ..Default::default()
        });
        let alibi_sinks = entries(PrefixPrefillAttentionFeatures {
            has_alibi: true,
            has_sinks: true,
            ..Default::default()
        });
        for routes in [&plain, &windowed, &alibi_sinks] {
            assert!(routes.contains(&"kv_cache.fp8_store.vllm.b256.v1"));
            assert!(routes.contains(&"kv_cache.fp8_store_strided.vllm.b256.v1"));
            assert!(routes.contains(&"kv_cache.fp8_gather.vllm.b256.v1"));
            assert!(routes.contains(&"kv_cache.copy_blocks.bytes.b256.v1"));
        }
        assert!(plain.contains(&"attention.paged.fp8_decode.online.v1"));
        assert!(plain.contains(&"attention.paged.fp8_v2.partition.p256.v1"));
        assert!(plain.contains(&"attention.paged.v2.merge.p256.v1"));
        assert!(windowed.contains(&"attention.paged.options.fp8_noalibi.p256.v1"));
        assert!(windowed.contains(&"attention.paged.v2.merge.p256.v1"));
        assert!(!windowed.contains(&"attention.paged.fp8_decode.online.v1"));
        assert!(alibi_sinks.contains(&"attention.paged.options.fp8_alibi.p256.v1"));
        assert!(alibi_sinks.contains(&"attention.paged.options.sink_merge.p256.v1"));
        assert!(!alibi_sinks.contains(&"attention.paged.v2.merge.p256.v1"));
    }

    #[test]
    fn campaign_cpu_fp8_kv_capability_matrix() {
        for (major, minor, native, legacy) in [
            (6, 0, false, false),
            (6, 1, false, true),
            (7, 0, false, false),
            (7, 5, false, false),
            (8, 0, true, true),
            (8, 9, true, true),
            (9, 0, true, true),
        ] {
            assert_eq!(supports_arch(major, minor, true, false), native);
            assert_eq!(supports_arch(major, minor, true, true), legacy);
            for opt_in in [false, true] {
                assert!(!supports_arch(major, minor, false, opt_in));
            }
        }
        assert!(!supports_arch(-1, -1, true, true));
    }
}
