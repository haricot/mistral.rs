use anyhow::Result;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

#[allow(dead_code)]
#[path = "src/universal.rs"]
mod universal;
use universal::KernelCatalog;
use std::collections::BTreeMap;
#[allow(dead_code)]
#[path = "src/model_scope.rs"]
mod model_scope;

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn main() -> Result<()> {
    const EMBED_ENV: &str = "DKR_EMBED_TYPED_DIR";
    println!("cargo:rerun-if-env-changed={EMBED_ENV}");
    println!("cargo:rerun-if-changed=src/universal.rs");
    println!("cargo:rerun-if-changed=src/model_scope.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut rows = Vec::new();
    let mut ptx_images = BTreeMap::<String, PathBuf>::new();
    let mut cubin_images = BTreeMap::<String, PathBuf>::new();
    let mut root_literal = "None".into();
    let mut scope_literal = "None".into();
    if let Some(root) = env::var_os(EMBED_ENV) {
        let root = PathBuf::from(root).canonicalize()?;
        root_literal = format!("Some({:?})", root.to_str().unwrap());
        let catalog = KernelCatalog::discover(&root)?;
        let scope_path = root.join(model_scope::SCOPE_FILENAME);
        if let Some(receipt) = model_scope::read_scope_receipt(&root)? {
            println!("cargo:rerun-if-changed={}", scope_path.display());
            receipt.verify(&catalog)?;
            scope_literal = format!("Some({:?})", serde_json::to_string(&receipt)?);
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
            if !ptx_images.contains_key(&hash) {
                let copy = out.join(format!("dkr-typed-{hash}.ptx"));
                fs::write(&copy, module.ptx.as_bytes())?;
                ptx_images.insert(hash, copy);
            }
            if let Some(image) = &module.cubin {
                let hash = m.cubin_sha256.as_ref().expect("validated paired CUBIN hash")
                    .to_ascii_lowercase();
                if !cubin_images.contains_key(&hash) {
                    let copy = out.join(format!("dkr-typed-{hash}.cubin"));
                    fs::write(&copy, image.as_ref())?;
                    cubin_images.insert(hash, copy);
                }
            }
            rows.push(serde_json::json!({
                "manifest": m,
                "manifest_sha256": module.manifest_sha256,
            }));
        }
    }
    // One include per unique image, not per logical profile. Keep the
    // metadata in a compact data file instead of a giant constructor MIR.
    // The build verifier above still checks all images, ABI and scope receipt.
    let source = if rows.is_empty() {
        "fn load() -> Result<KernelCatalog> { Err(anyhow!(\"typed artifacts were not embedded\")) }".into()
    } else {
        let metadata = out.join("dkr-typed-metadata.json");
        fs::write(&metadata, serde_json::to_vec(&rows)?)?;
        let ptx = ptx_images.iter().map(|(hash, path)|
            format!("({hash:?}, include_str!({path:?}))"))
            .collect::<Vec<_>>().join(",\n");
        let cubin = cubin_images.iter().map(|(hash, path)|
            format!("({hash:?}, &include_bytes!({path:?})[..])"))
            .collect::<Vec<_>>().join(",\n");
        println!("cargo:warning=DKR_TYPED_EMBED_LAYOUT profiles={} unique_ptx={} unique_cubin={} metadata_bytes={}",
            rows.len(), ptx_images.len(), cubin_images.len(), fs::metadata(&metadata)?.len());
        format!(r#"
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
"#)
    };
    fs::write(out.join("dkr_typed_embedded.rs"), format!(
        "pub const ROOT: Option<&str> = {root_literal};\npub const SCOPE_RECEIPT: Option<&str> = {scope_literal};\n{source}\n"
    ))?;
    Ok(())
}
