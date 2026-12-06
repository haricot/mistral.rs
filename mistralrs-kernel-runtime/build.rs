use anyhow::Result;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

#[allow(dead_code)]
#[path = "src/universal.rs"]
mod universal;
use std::collections::BTreeMap;
use universal::KernelCatalog;
#[allow(dead_code)]
#[path = "src/math_policy.rs"]
mod math_policy;
#[allow(dead_code)]
#[path = "src/model_scope.rs"]
mod model_scope;
#[allow(dead_code)]
#[path = "src/numerical_qualification.rs"]
mod numerical_qualification;

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> Result<()> {
    const EMBED_ENV: &str = "DKR_EMBED_TYPED_DIR";
    println!("cargo:rerun-if-env-changed={EMBED_ENV}");
    println!("cargo:rerun-if-changed=src/universal.rs");
    println!("cargo:rerun-if-changed=src/model_scope.rs");
    println!("cargo:rerun-if-changed=src/math_policy.rs");
    println!("cargo:rerun-if-changed=src/numerical_qualification.rs");
    const QUALIFICATION_ENV: &str = "DKR_EMBED_QUALIFICATION_FILE";
    const QUALIFICATION_HASH_ENV: &str = "DKR_EMBED_QUALIFICATION_SHA256";
    println!("cargo:rerun-if-env-changed={QUALIFICATION_ENV}");
    println!("cargo:rerun-if-env-changed={QUALIFICATION_HASH_ENV}");
    let qualification_input = match (
        env::var_os(QUALIFICATION_ENV),
        env::var(QUALIFICATION_HASH_ENV),
    ) {
        (None, Err(env::VarError::NotPresent)) => None,
        (Some(path), Ok(hash)) => Some((PathBuf::from(path), hash)),
        _ => anyhow::bail!("qualification file and expected SHA-256 must be supplied together"),
    };
    const REQUIRE_POLICY: &str = "DKR_REQUIRE_MATH_POLICY_BUILD";
    println!("cargo:rerun-if-env-changed={REQUIRE_POLICY}");
    let require_policy = match env::var(REQUIRE_POLICY) {
        Ok(v) if v == "1" => true,
        Ok(v) if v == "0" => false,
        Err(env::VarError::NotPresent) => false,
        _ => anyhow::bail!("DKR_REQUIRE_MATH_POLICY_BUILD must be 0 or 1"),
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut rows = Vec::new();
    let mut ptx_images = BTreeMap::<String, PathBuf>::new();
    let mut cubin_images = BTreeMap::<String, PathBuf>::new();
    let mut root_literal = "None".into();
    let mut scope_literal = "None".into();
    let mut policy_literal = String::from("None");
    let mut policy_digest_literal = String::from("None");
    let mut qualification_literal = String::from("None");
    let mut qualification_digest_literal = String::from("None");
    if let Some(root) = env::var_os(EMBED_ENV) {
        let root = PathBuf::from(root).canonicalize()?;
        root_literal = format!("Some({:?})", root.to_str().unwrap());
        let catalog = KernelCatalog::discover(&root)?;
        let mut verified_math = None;
        let mut verified_scope = None;
        if let Some((receipt, raw)) = math_policy::read(&root)? {
            receipt.verify_catalog(&catalog)?;
            println!(
                "cargo:rerun-if-changed={}",
                root.join(math_policy::FILENAME).display()
            );
            let path = out.join(math_policy::FILENAME);
            fs::write(&path, &raw)?;
            policy_literal = format!("Some(include_str!({path:?}))");
            let hash = digest(&raw);
            policy_digest_literal = format!("Some({hash:?})");
            println!(
                "cargo:warning=DKR_TYPED_MATH_POLICY=VERIFIED images={} receipt_sha256={hash}",
                receipt.images.len()
            );
            verified_math = Some((receipt, hash));
        } else {
            anyhow::ensure!(!require_policy, "required math policy receipt missing");
            println!("cargo:warning=DKR_TYPED_MATH_POLICY=UNRECORDED");
        }
        let scope_path = root.join(model_scope::SCOPE_FILENAME);
        if let Some(receipt) = model_scope::read_scope_receipt(&root)? {
            println!("cargo:rerun-if-changed={}", scope_path.display());
            receipt.verify(&catalog)?;
            scope_literal = format!("Some({:?})", serde_json::to_string(&receipt)?);
            verified_scope = Some(receipt);
        }
        if let Some((path, expected)) = &qualification_input {
            println!("cargo:rerun-if-changed={}", path.display());
            let (receipt, raw) = numerical_qualification::read(path, expected)?;
            let scope = verified_scope
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("qualification requires active scope receipt"))?;
            let (math, math_hash) = verified_math
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("qualification requires MathPolicy receipt"))?;
            receipt.verify_catalog(&catalog, scope, math, math_hash)?;
            let copy = out.join(numerical_qualification::FILENAME);
            fs::write(&copy, &raw)?;
            qualification_literal = format!("Some(include_str!({copy:?}))");
            qualification_digest_literal = format!("Some({expected:?})");
            println!("cargo:warning=DKR_TYPED_NUMERICAL_QUALIFICATION=VERIFIED profiles={} receipt_sha256={} candidate_sha256={}", receipt.profile_count(), expected, receipt.candidate_sha256());
        }
        let mut modules = catalog.verified_modules().collect::<Vec<_>>();
        modules.sort_by_key(|m| {
            (
                &m.manifest.operation,
                &m.manifest.implementation_id,
                m.manifest.target_cc,
            )
        });
        let mut pending = vec![root.clone()];
        while let Some(dir) = pending.pop() {
            println!("cargo:rerun-if-changed={}", dir.display());
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                if entry.file_type()?.is_dir() {
                    pending.push(entry.path());
                }
            }
        }
        for module in modules {
            let m = &module.manifest;
            let hash = m.sha256.to_ascii_lowercase();
            if let std::collections::btree_map::Entry::Vacant(entry) = ptx_images.entry(hash) {
                let copy = out.join(format!("dkr-typed-{}.ptx", entry.key()));
                fs::write(&copy, module.ptx.as_bytes())?;
                entry.insert(copy);
            }
            if let Some(image) = &module.cubin {
                let hash = m
                    .cubin_sha256
                    .as_ref()
                    .expect("validated paired CUBIN hash")
                    .to_ascii_lowercase();
                if let std::collections::btree_map::Entry::Vacant(entry) = cubin_images.entry(hash)
                {
                    let copy = out.join(format!("dkr-typed-{}.cubin", entry.key()));
                    fs::write(&copy, image.as_ref())?;
                    entry.insert(copy);
                }
            }
            rows.push(serde_json::json!({
                "manifest": m,
                "manifest_sha256": module.manifest_sha256,
            }));
        }
    }
    anyhow::ensure!(
        !require_policy || policy_literal != "None",
        "required math policy needs an embedded catalogue"
    );
    anyhow::ensure!(
        qualification_input.is_none() || qualification_literal != "None",
        "qualification receipt needs an embedded catalogue"
    );
    // One include per unique image, not per logical profile. Keep the
    // metadata in a compact data file instead of a giant constructor MIR.
    // The build verifier above still checks all images, ABI and scope receipt.
    let source = if rows.is_empty() {
        "fn load() -> Result<KernelCatalog> { Err(anyhow!(\"typed artifacts were not embedded\")) }"
            .into()
    } else {
        let metadata = out.join("dkr-typed-metadata.json");
        fs::write(&metadata, serde_json::to_vec(&rows)?)?;
        let ptx = ptx_images
            .iter()
            .map(|(hash, path)| format!("({hash:?}, include_str!({path:?}))"))
            .collect::<Vec<_>>()
            .join(",\n");
        let cubin = cubin_images
            .iter()
            .map(|(hash, path)| format!("({hash:?}, include_bytes!({path:?}))"))
            .collect::<Vec<_>>()
            .join(",\n");
        println!("cargo:warning=DKR_TYPED_EMBED_LAYOUT profiles={} unique_ptx={} unique_cubin={} metadata_bytes={}",
            rows.len(), ptx_images.len(), cubin_images.len(), fs::metadata(&metadata)?.len());
        format!(
            r#"
static PTX_IMAGES: &[(&str, &str)] = &[{ptx}];
static CUBIN_IMAGES: &[(&str, &[u8])] = &[{cubin}];
static METADATA: &str = include_str!({metadata:?});

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddedProfile {{
    manifest: crate::universal::KernelManifest,
    manifest_sha256: String,
}}

fn load() -> Result<KernelCatalog> {{
    use crate::universal::{{SharedImage, VerifiedKernel}};
    let profiles: Vec<EmbeddedProfile> = serde_json::from_str(METADATA)?;
    anyhow::ensure!(profiles.len() <= crate::universal::MAX_CATALOG_PROFILES,
        "embedded logical profile count exceeded");
    let mut modules = Vec::with_capacity(profiles.len());
    for row in profiles {{
        let hash = row.manifest.sha256.to_ascii_lowercase();
        let p = PTX_IMAGES.binary_search_by_key(&hash.as_str(), |(key, _)| *key)
            .map_err(|_| anyhow!("embedded PTX image missing"))?;
        let cubin = if let Some(hash) = &row.manifest.cubin_sha256 {{
            let hash = hash.to_ascii_lowercase();
            let c = CUBIN_IMAGES.binary_search_by_key(&hash.as_str(), |(key, _)| *key)
                .map_err(|_| anyhow!("embedded CUBIN image missing"))?;
            Some(SharedImage::Embedded(CUBIN_IMAGES[c].1))
        }} else {{
            None
        }};
        modules.push(VerifiedKernel {{
            manifest: row.manifest,
            manifest_sha256: row.manifest_sha256,
            ptx: SharedImage::Embedded(PTX_IMAGES[p].1),
            cubin,
        }});
    }}
    KernelCatalog::from_build_verified(modules)
}}
"#
        )
    };
    fs::write(out.join("dkr_typed_embedded.rs"), format!(
        "pub const ROOT: Option<&str> = {root_literal};\npub const SCOPE_RECEIPT: Option<&str> = {scope_literal};\npub const MATH_POLICY_RECEIPT: Option<&str> = {policy_literal};\npub const MATH_POLICY_RECEIPT_SHA256: Option<&str> = {policy_digest_literal};\npub const NUMERICAL_QUALIFICATION_RECEIPT: Option<&str> = {qualification_literal};\npub const NUMERICAL_QUALIFICATION_RECEIPT_SHA256: Option<&str> = {qualification_digest_literal};\n{source}\n"
    ))?;
    Ok(())
}
