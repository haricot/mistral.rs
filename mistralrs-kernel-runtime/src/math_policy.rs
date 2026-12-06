//! Build metadata: explicit NVCC math policy bound to paired image identities.
//! This is not a signature, a numerical qualification, or a runtime dispatch key.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

pub const FILENAME: &str = "dkr-math-policy.json";
pub const SCHEMA: &str = "DKR-CUDA-MATH-POLICY-V1";
pub const MAX_BYTES: u64 = 16 * 1024 * 1024;
pub type ImagePair = (String, String);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MathPolicy {
    pub fast_math: bool,
    pub fmad: bool,
    pub ftz: bool,
    pub prec_div: bool,
    pub prec_sqrt: bool,
}

impl MathPolicy {
    pub fn new(fast_math: bool) -> Self {
        Self {
            fast_math,
            fmad: true,
            ftz: fast_math,
            prec_div: !fast_math,
            prec_sqrt: !fast_math,
        }
    }

    pub fn flags(self) -> Vec<String> {
        let mut flags = Vec::new();
        if self.fast_math {
            flags.push("--use_fast_math".into());
        }
        flags.extend([
            format!("--fmad={}", self.fmad),
            format!("--ftz={}", self.ftz),
            format!("--prec-div={}", self.prec_div),
            format!("--prec-sqrt={}", self.prec_sqrt),
        ]);
        flags
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePolicy {
    pub ptx_sha256: String,
    pub cubin_sha256: String,
    pub math_policy: MathPolicy,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MathPolicyReceipt {
    pub schema: String,
    pub target_cc: u32,
    pub producer: String,
    pub images: Vec<ImagePolicy>,
}

fn valid_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl MathPolicyReceipt {
    pub fn verify_catalog(&self, catalog: &crate::universal::KernelCatalog) -> Result<()> {
        let mut pairs = BTreeSet::new();
        for module in catalog.verified_modules() {
            let m = &module.manifest;
            ensure!(
                m.target_cc == self.target_cc,
                "math receipt catalogue target mismatch"
            );
            let cubin = m
                .cubin_sha256
                .as_ref()
                .context("math receipt requires paired CUBIN")?;
            ensure!(
                module.cubin.is_some(),
                "math receipt requires admitted CUBIN"
            );
            pairs.insert((m.sha256.to_ascii_lowercase(), cubin.to_ascii_lowercase()));
        }
        self.verify(self.target_cc, &pairs)
    }

    pub fn verify(&self, cc: u32, expected: &BTreeSet<ImagePair>) -> Result<()> {
        ensure!(
            self.schema == SCHEMA && self.producer == "cudaforge" && self.target_cc == cc,
            "math receipt schema, producer or target mismatch"
        );
        ensure!(
            !self.images.is_empty() && self.images.len() <= 16384,
            "math receipt image count"
        );
        let mut pairs = BTreeSet::new();
        let mut per_ptx = BTreeMap::new();
        for row in &self.images {
            ensure!(
                valid_digest(&row.ptx_sha256) && valid_digest(&row.cubin_sha256),
                "invalid math receipt image digest"
            );
            ensure!(
                row.math_policy == MathPolicy::new(row.math_policy.fast_math),
                "inconsistent math policy flags"
            );
            ensure!(
                pairs.insert((row.ptx_sha256.clone(), row.cubin_sha256.clone())),
                "duplicate math receipt image pair"
            );
            if let Some(old) = per_ptx.insert(&row.ptx_sha256, row.math_policy) {
                ensure!(
                    old == row.math_policy,
                    "conflicting math policy for same PTX"
                );
            }
        }
        ensure!(&pairs == expected, "math receipt image coverage mismatch");
        Ok(())
    }
}

pub fn read(root: &Path) -> Result<Option<(MathPolicyReceipt, Vec<u8>)>> {
    let path = root.join(FILENAME);
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    ensure!(
        meta.is_file() && !meta.file_type().is_symlink() && meta.len() <= MAX_BYTES,
        "invalid math receipt file"
    );
    let mut raw = Vec::new();
    std::fs::File::open(&path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut raw)?;
    ensure!(raw.len() as u64 <= MAX_BYTES, "math receipt too large");
    let receipt = serde_json::from_slice(&raw).context("invalid math receipt JSON")?;
    Ok(Some((receipt, raw)))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (MathPolicyReceipt, BTreeSet<ImagePair>) {
        let pair = ("1".repeat(64), "2".repeat(64));
        (
            MathPolicyReceipt {
                schema: SCHEMA.into(),
                target_cc: 61,
                producer: "cudaforge".into(),
                images: vec![ImagePolicy {
                    ptx_sha256: pair.0.clone(),
                    cubin_sha256: pair.1.clone(),
                    math_policy: MathPolicy::new(false),
                }],
            },
            BTreeSet::from([pair]),
        )
    }

    #[test]
    fn exact_pair_coverage_and_policy() {
        let (r, pairs) = fixture();
        r.verify(61, &pairs).unwrap();
        assert!(r.verify(80, &pairs).is_err());
        assert!(r.verify(61, &BTreeSet::new()).is_err());
        let mut bad = r.clone();
        bad.images[0].math_policy.ftz = true;
        assert!(bad.verify(61, &pairs).is_err());
        let mut bad = r.clone();
        bad.images.push(bad.images[0].clone());
        assert!(bad.verify(61, &pairs).is_err());
        let mut bad = r;
        bad.images[0].cubin_sha256 = "3".repeat(64);
        assert!(bad.verify(61, &pairs).is_err());
    }
}
