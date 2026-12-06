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
                match (NUMERICAL_QUALIFICATION_RECEIPT, NUMERICAL_QUALIFICATION_RECEIPT_SHA256) {
                    (None, None) => {},
                    (Some(raw), Some(expected)) => {
                        let receipt = crate::numerical_qualification::QualificationReceipt::parse(raw.as_bytes(), expected)?;
                        let scope: crate::model_scope::ScopeReceipt = serde_json::from_str(
                            SCOPE_RECEIPT.ok_or_else(|| anyhow!("qualification requires embedded scope"))?)?;
                        let math_raw = MATH_POLICY_RECEIPT.ok_or_else(|| anyhow!("qualification requires embedded MathPolicy"))?;
                        let math: crate::math_policy::MathPolicyReceipt = serde_json::from_str(math_raw)?;
                        receipt.verify_catalog(&catalog, &scope, &math, &crate::digest(math_raw.as_bytes()))?;
                        if std::env::var_os("CANDLE_DKR_TRACE").is_some() {
                            eprintln!("MISTRAL_DKR_NUMERICAL_QUALIFICATION=VERIFIED profiles={} receipt_sha256={} candidate_sha256={}",
                                receipt.profile_count(), expected, receipt.candidate_sha256());
                        }
                    },
                    _ => return Err(anyhow!("incomplete embedded qualification seal")),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_qualification_admission() {
        if std::env::var_os("DKR_EMBED_QUALIFICATION_FILE").is_some() {
            assert!(
                NUMERICAL_QUALIFICATION_RECEIPT.is_some(),
                "qualification build input was not embedded"
            );
        }
        match (
            NUMERICAL_QUALIFICATION_RECEIPT,
            NUMERICAL_QUALIFICATION_RECEIPT_SHA256,
        ) {
            (Some(raw), Some(hash)) => {
                let first = catalog().expect("embedded qualification admission");
                let second = catalog().expect("cached qualification admission");
                assert!(Arc::ptr_eq(&first, &second));
                let receipt = crate::numerical_qualification::QualificationReceipt::parse(
                    raw.as_bytes(),
                    hash,
                )
                .expect("embedded qualification seal");
                assert_eq!(receipt.profile_count(), first.len());
                eprintln!("DKR_TYPED_NUMERICAL_QUALIFICATION_ADMISSION=PASS profiles={} receipt_sha256={hash}",
                    first.len());
            }
            (None, None) => eprintln!("DKR_TYPED_NUMERICAL_QUALIFICATION_ADMISSION=UNRECORDED"),
            _ => panic!("incomplete embedded qualification seal"),
        }
    }
}
