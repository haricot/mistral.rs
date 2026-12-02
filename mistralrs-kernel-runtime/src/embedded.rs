use crate::universal::KernelCatalog;
use anyhow::{anyhow, Result};
use std::sync::{Arc, OnceLock};

include!(concat!(env!("OUT_DIR"), "/dkr_typed_embedded.rs"));

pub fn catalog() -> Result<Arc<KernelCatalog>> {
    static CATALOG: OnceLock<Result<Arc<KernelCatalog>, String>> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            let result = load().and_then(|catalog| {
                if let Some(raw) = MATH_POLICY_RECEIPT {
                    let receipt: crate::math_policy::MathPolicyReceipt = serde_json::from_str(raw)?;
                    receipt.verify_catalog(&catalog)?;
                    let hash = crate::digest(raw.as_bytes());
                    anyhow::ensure!(MATH_POLICY_RECEIPT_SHA256 == Some(hash.as_str()),
                        "embedded math policy receipt hash mismatch");
                    if std::env::var_os("CANDLE_DKR_TRACE").is_some() {
                        eprintln!("MISTRAL_DKR_MATH_POLICY=VERIFIED images={} receipt_sha256={hash}", receipt.images.len());
                    }
                }
                Ok(catalog)
            }).map(Arc::new).map_err(|error| error.to_string());
            if let Ok(catalog) = &result {
                if std::env::var_os("CANDLE_DKR_TRACE").is_some() {
                    eprintln!("MISTRAL_DKR_CATALOG_EMBEDDED manifests={}", catalog.len());
                }
            }
            result
        })
        .as_ref()
        .map(Arc::clone)
        .map_err(|error| anyhow!("{error}"))
}
