//! Optional numerical evidence, bound to an immutable typed catalogue.
//! Never a dispatch key, policy override, or model qualification.
use crate::{
    digest,
    math_policy::{MathPolicy, MathPolicyReceipt},
    model_scope::ScopeReceipt,
    universal::{KernelCatalog, MAX_CATALOG_PROFILES},
};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    path::Path,
};

pub const SCHEMA: &str = "DKR-CUDA-NUMERICAL-QUALIFICATION-EMBEDDED-V1";
pub const FILENAME: &str = "dkr-numerical-qualification.json";
pub const MAX_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum State {
    ProvenanceOnly,
    OperatorEvidence,
    HistoricalException,
    ReviewRequired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum EvidenceStatus {
    Pinned,
    NewlySealedReviewRequired,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    sha256: String,
    status: EvidenceStatus,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Claim {
    evidence_sha256: String,
    state: State,
    exact_source_reconstruction: Option<bool>,
    reason: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    operation: String,
    implementation_id: String,
    target_cc: u32,
    entry: String,
    ptx_sha256: String,
    cubin_sha256: String,
    math_policy: MathPolicy,
    state: State,
    evidence: Vec<Claim>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualificationReceipt {
    schema: String,
    target_cc: u32,
    scope_id: String,
    math_policy_receipt_sha256: String,
    candidate_sha256: String,
    profiles: Vec<Profile>,
    evidence: Vec<Evidence>,
    alternate_policy_allowed: bool,
    production_dispatch_qualified: bool,
}

fn valid_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl QualificationReceipt {
    pub fn parse(raw: &[u8], expected: &str) -> Result<Self> {
        ensure!(
            raw.len() as u64 <= MAX_BYTES && valid_digest(expected),
            "qualification receipt budget or digest"
        );
        ensure!(
            digest(raw) == expected,
            "qualification receipt hash mismatch"
        );
        serde_json::from_slice(raw).context("invalid qualification receipt JSON")
    }

    pub fn profile_count(&self) -> usize {
        self.profiles.len()
    }

    pub fn candidate_sha256(&self) -> &str {
        &self.candidate_sha256
    }

    pub fn verify_catalog(
        &self,
        catalog: &KernelCatalog,
        scope: &ScopeReceipt,
        math: &MathPolicyReceipt,
        math_sha256: &str,
    ) -> Result<()> {
        ensure!(
            self.schema == SCHEMA
                && (50..=255).contains(&self.target_cc)
                && self.target_cc == scope.device_cc
                && self.target_cc == math.target_cc
                && self.scope_id == scope.scope_id
                && valid_digest(&self.scope_id)
                && valid_digest(&self.candidate_sha256)
                && valid_digest(math_sha256)
                && self.math_policy_receipt_sha256 == math_sha256
                && !self.alternate_policy_allowed
                && !self.production_dispatch_qualified,
            "qualification header, scope, math receipt or promotion mismatch"
        );
        // Semantic scope hash binds every ABI/geometry field, independent of
        // JSON formatting or producer-specific manifest serialization.
        scope.verify(catalog)?;
        math.verify_catalog(catalog)?;
        ensure!(
            !self.profiles.is_empty()
                && self.profiles.len() <= MAX_CATALOG_PROFILES
                && self.profiles.len() == catalog.len()
                && self.evidence.len() <= MAX_CATALOG_PROFILES,
            "qualification coverage or budget"
        );
        let mut evidence = BTreeMap::new();
        for row in &self.evidence {
            ensure!(
                valid_digest(&row.sha256)
                    && evidence.insert(row.sha256.as_str(), row.status).is_none(),
                "invalid or duplicate qualification evidence digest"
            );
        }
        let policies: BTreeMap<_, _> = math
            .images
            .iter()
            .map(|p| {
                (
                    (p.ptx_sha256.as_str(), p.cubin_sha256.as_str()),
                    p.math_policy,
                )
            })
            .collect();
        let modules: BTreeMap<_, _> = catalog
            .verified_modules()
            .map(|m| {
                let r = &m.manifest;
                (
                    (
                        r.operation.as_str(),
                        r.implementation_id.as_str(),
                        r.target_cc,
                    ),
                    r,
                )
            })
            .collect();
        let mut seen = BTreeSet::new();
        let mut used = BTreeSet::new();
        for row in &self.profiles {
            let key = (
                row.operation.as_str(),
                row.implementation_id.as_str(),
                row.target_cc,
            );
            let manifest = modules.get(&key).context("unknown qualification profile")?;
            let cubin = manifest
                .cubin_sha256
                .as_deref()
                .context("qualification needs CUBIN")?;
            ensure!(
                seen.insert(key)
                    && row.target_cc == self.target_cc
                    && row.entry == manifest.entry
                    && row.ptx_sha256 == manifest.sha256.to_ascii_lowercase()
                    && row.cubin_sha256 == cubin.to_ascii_lowercase()
                    && policies.get(&(row.ptx_sha256.as_str(), row.cubin_sha256.as_str()))
                        == Some(&row.math_policy),
                "duplicate profile or qualification image/policy mismatch"
            );
            ensure!(
                row.evidence.len() <= evidence.len(),
                "qualification claim budget"
            );
            let mut refs = BTreeSet::new();
            let mut historical = false;
            let mut operator = false;
            let mut review = false;
            for claim in &row.evidence {
                let key = claim.evidence_sha256.as_str();
                let status = evidence
                    .get(key)
                    .context("unknown qualification evidence")?;
                ensure!(
                    refs.insert(key) && !claim.reason.is_empty() && claim.reason.len() <= 1024,
                    "duplicate or invalid qualification claim"
                );
                used.insert(key);
                match (claim.state, *status) {
                    (State::HistoricalException, EvidenceStatus::Pinned) => historical = true,
                    (State::OperatorEvidence, EvidenceStatus::Pinned) => operator = true,
                    (State::ReviewRequired, EvidenceStatus::NewlySealedReviewRequired) => {
                        review = true
                    }
                    _ => anyhow::bail!("qualification evidence state promotion"),
                }
                // A missing exact reconstruction is intentionally retained.
                // Neither true nor false authorizes any image replacement.
                let _ = claim.exact_source_reconstruction;
            }
            let state = if historical {
                State::HistoricalException
            } else if operator {
                State::OperatorEvidence
            } else if review {
                State::ReviewRequired
            } else {
                State::ProvenanceOnly
            };
            ensure!(row.state == state, "qualification profile state mismatch");
        }
        ensure!(
            seen.len() == modules.len() && used.len() == evidence.len(),
            "qualification profile/evidence coverage mismatch"
        );
        Ok(())
    }
}

pub fn read(path: &Path, expected: &str) -> Result<(QualificationReceipt, Vec<u8>)> {
    let meta = std::fs::symlink_metadata(path)?;
    ensure!(
        meta.is_file() && !meta.file_type().is_symlink() && meta.len() <= MAX_BYTES,
        "invalid qualification receipt file"
    );
    let mut raw = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut raw)?;
    let receipt = QualificationReceipt::parse(&raw, expected)?;
    Ok((receipt, raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        math_policy::{ImagePolicy, SCHEMA as MATH_SCHEMA},
        model_scope::{verified_scope_id, SCOPE_SCHEMA},
        universal::{KernelManifest, SharedImage, VerifiedKernel},
    };
    use serde_json::{json, Value};

    fn fixture() -> (
        KernelCatalog,
        ScopeReceipt,
        MathPolicyReceipt,
        String,
        Value,
    ) {
        let cc = 80;
        let ptx = "a".repeat(64);
        let cubin = "b".repeat(64);
        let math_policy = MathPolicy::new(false);
        let mut modules = Vec::new();
        let mut profiles = Vec::new();
        for name in ["a", "b"] {
            let operation = format!("op.{name}");
            let implementation_id = format!("impl.{name}");
            let m: KernelManifest = serde_json::from_value(json!({
                "schema":"DKR-KERNEL-MODULE-V1","abi":"dkr.typed.v1",
                "operation":operation,"implementation_id":implementation_id,"entry":name,
                "artifact":"test.ptx","sha256":ptx,"cubin_artifact":"test.cubin","cubin_sha256":cubin,
                "target_cc":cc,"min_cc":cc,"max_cc":cc,"block":[32,1,1],"shared_mem_bytes":0,
                "arguments":[{"kind":"scalar","name":"n","dtype":"u32"}]
            })).unwrap();
            profiles.push(json!({
                "operation":m.operation,"implementation_id":m.implementation_id,"target_cc":cc,
                "entry":m.entry,"ptx_sha256":ptx,"cubin_sha256":cubin,"math_policy":math_policy,
                "state":"PROVENANCE_ONLY","evidence":[]
            }));
            modules.push(VerifiedKernel {
                manifest: m,
                manifest_sha256: "d".repeat(64),
                ptx: SharedImage::Embedded("synthetic"),
                cubin: Some(SharedImage::Embedded(b"synthetic")),
            });
        }
        let catalog = KernelCatalog::from_build_verified(modules).unwrap();
        let scope = ScopeReceipt {
            schema: SCOPE_SCHEMA.into(),
            device_cc: cc,
            scope_id: verified_scope_id(&catalog, cc).unwrap(),
            profile_count: 2,
        };
        let math = MathPolicyReceipt {
            schema: MATH_SCHEMA.into(),
            target_cc: cc,
            producer: "cudaforge".into(),
            images: vec![ImagePolicy {
                ptx_sha256: ptx,
                cubin_sha256: cubin,
                math_policy,
            }],
        };
        let math_sha = digest(&serde_json::to_vec(&math).unwrap());
        let hash = "c".repeat(64);
        profiles[0]["state"] = json!("OPERATOR_EVIDENCE");
        profiles[0]["evidence"] = json!([{
            "evidence_sha256":hash,"state":"OPERATOR_EVIDENCE",
            "exact_source_reconstruction":false,"reason":"synthetic evidence"
        }]);
        let doc = json!({
            "schema":SCHEMA,"target_cc":cc,"scope_id":scope.scope_id,
            "math_policy_receipt_sha256":math_sha,"candidate_sha256":"e".repeat(64),
            "profiles":profiles,"evidence":[{"sha256":hash,"status":"PINNED"}],
            "alternate_policy_allowed":false,"production_dispatch_qualified":false
        });
        (catalog, scope, math, math_sha, doc)
    }

    #[test]
    fn exact_binding_and_refusals() {
        let (catalog, scope, math, hash, doc) = fixture();
        let verify = |d: &Value| -> Result<()> {
            let raw = serde_json::to_vec(d)?;
            QualificationReceipt::parse(&raw, &digest(&raw))?
                .verify_catalog(&catalog, &scope, &math, &hash)
        };
        verify(&doc).unwrap();
        let mut bad = doc.clone();
        bad["profiles"][1]["state"] = json!("OPERATOR_EVIDENCE");
        assert!(verify(&bad).is_err()); // No neighbour inheritance.
        let mut bad = doc.clone();
        bad["profiles"][0]["cubin_sha256"] = json!("9".repeat(64));
        assert!(verify(&bad).is_err());
        let mut bad = doc.clone();
        bad["profiles"][0]["math_policy"] = json!(MathPolicy::new(true));
        assert!(verify(&bad).is_err());
        let mut bad = doc.clone();
        bad["evidence"][0]["status"] = json!("NEWLY_SEALED_REVIEW_REQUIRED");
        assert!(verify(&bad).is_err());
        let mut bad = doc.clone();
        bad["profiles"][0]["evidence"][0]["state"] = json!("HISTORICAL_EXCEPTION");
        assert!(verify(&bad).is_err()); // Exception cannot be masked.
        let mut bad = doc.clone();
        bad["profiles"].as_array_mut().unwrap().pop();
        assert!(verify(&bad).is_err());
        let mut bad = doc.clone();
        bad["production_dispatch_qualified"] = json!(true);
        assert!(verify(&bad).is_err());
        let mut bad = doc.clone();
        bad["scope_id"] = json!("0".repeat(64));
        assert!(verify(&bad).is_err());
        assert!(
            QualificationReceipt::parse(&serde_json::to_vec(&doc).unwrap(), &"0".repeat(64))
                .is_err()
        );
    }
}
