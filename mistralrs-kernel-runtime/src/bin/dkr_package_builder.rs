//! Build all external DKR PTX modules with cudaforge for one target GPU.
//!
//! Unlike the historical Python builders, NVCC compilation is owned by the
//! pinned cudaforge crate. Existing Python emitters only package and fingerprint
//! already compiled PTX; this preserves the versioned typed manifests.

use mistralrs_kernel_runtime::universal::VerifiedKernel;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use mistralrs_kernel_runtime::math_policy::{MathPolicy, FILENAME as MATH_RECEIPT};

struct Package {
    name: &'static str,
    source: &'static str,
    fast_math: bool,
}

const PACKAGES: &[Package] = &[
    Package {
        name: "add-rms-norm",
        source: "add_rms_norm.cu",
        fast_math: true,
    },
    Package {
        name: "causal-mask",
        source: "causal_mask.cu",
        fast_math: true,
    },
    Package {
        name: "gated-add",
        source: "gated_add.cu",
        fast_math: true,
    },
    Package {
        name: "indexed-copy",
        source: "indexed_copy.cu",
        fast_math: false,
    },
    Package {
        name: "input-pad",
        source: "input_pad.cu",
        fast_math: false,
    },
    Package {
        name: "logits",
        source: "logits.cu",
        fast_math: false,
    },
    Package {
        name: "moe",
        source: "moe.cu",
        fast_math: false,
    },
    Package {
        name: "reduce-norm",
        source: "reduce_norm.cu",
        fast_math: true,
    },
    Package {
        name: "large-topk",
        source: "large_topk.cu",
        fast_math: true,
    },
    Package {
        name: "sampling",
        source: "sampling.cu",
        fast_math: true,
    },
    Package {
        name: "argsort",
        source: "argsort.cu",
        fast_math: false,
    },
    Package {
        name: "quant-utils",
        source: "quant_utils.cu",
        fast_math: false,
    },
    Package {
        name: "nonzero",
        source: "nonzero.cu",
        fast_math: false,
    },
    Package {
        name: "fused-glu",
        source: "fused_glu.cu",
        fast_math: false,
    },
    Package {
        name: "quant-moe",
        source: "quant_moe.cu",
        fast_math: false,
    },
    Package {
        name: "dflash-context",
        source: "dflash_context.cu",
        fast_math: false,
    },
    Package {
        name: "hyper-connection",
        source: "hyper_connection.cu",
        fast_math: false,
    },
    Package {
        name: "qwen4-ple-gate",
        source: "ple_gate.cu",
        fast_math: false,
    },
    Package {
        name: "qwen4-ple-state",
        source: "ple_state.cu",
        fast_math: false,
    },
    Package {
        name: "qwen4-qsa-cache",
        source: "qsa_cache.cu",
        fast_math: false,
    },
    Package {
        name: "qwen4-qsa-read",
        source: "qsa_read.cu",
        fast_math: false,
    },
    Package {
        name: "marlin",
        source: "marlin.cu",
        fast_math: false,
    },
    Package {
        name: "routed-wmma",
        source: "routed_wmma.cu",
        fast_math: false,
    },
    Package {
        name: "routed-simt",
        source: "routed_simt.cu",
        fast_math: false,
    },
    Package {
        name: "routed-metadata",
        source: "routed_metadata.cu",
        fast_math: false,
    },
    Package {
        name: "dense-lora",
        source: "dense_lora.cu",
        fast_math: false,
    },
    Package {
        name: "gptq-gemm",
        source: "gptq_gemm.cu",
        fast_math: false,
    },
    Package {
        name: "gptq-reconstruct",
        source: "gptq_reconstruct.cu",
        fast_math: false,
    },
    Package {
        name: "mapped-memory",
        source: "mapped_memory.cu",
        fast_math: false,
    },
    Package {
        name: "embedding-pack",
        source: "embedding_pack.cu",
        fast_math: false,
    },
    Package {
        name: "embedding-gather",
        source: "embedding_gather.cu",
        fast_math: false,
    },
    Package {
        name: "hqq",
        source: "hqq.cu",
        fast_math: false,
    },
    Package {
        name: "bitsandbytes",
        source: "bnb.cu",
        fast_math: false,
    },
    Package {
        name: "afq-dense",
        source: "afq_dense.cu",
        fast_math: false,
    },
    Package {
        name: "mxfp8-dense",
        source: "mxfp8_dense.cu",
        fast_math: false,
    },
    Package {
        name: "router-topk",
        source: "router_topk.cu",
        fast_math: true,
    },
    Package {
        name: "rms-variants",
        source: "rms_variants.cu",
        fast_math: true,
    },
    Package {
        name: "ssm",
        source: "ssm.cu",
        fast_math: true,
    },
    Package {
        name: "gdn-recurrence",
        source: "gdn_recurrence.cu",
        fast_math: true,
    },
    Package {
        name: "gdn-preparation",
        source: "gdn_preparation.cu",
        fast_math: true,
    },
    Package {
        name: "gdn-decode",
        source: "gdn_decode.cu",
        fast_math: true,
    },
    Package {
        name: "gdn-transaction",
        source: "gdn_transaction.cu",
        fast_math: true,
    },
    Package {
        name: "gdn-checkpoint",
        source: "gdn_checkpoint.cu",
        fast_math: true,
    },
    Package {
        name: "gdn-speculative",
        source: "gdn_speculative.cu",
        fast_math: true,
    },
    Package {
        name: "dynamic-conv",
        source: "dynamic_conv.cu",
        fast_math: false,
    },
    Package {
        name: "lfm3-conv",
        source: "lfm3_conv.cu",
        fast_math: true,
    },
    Package {
        name: "rounded-rope",
        source: "rounded_rope.cu",
        fast_math: true,
    },
    Package {
        name: "dense-gemv",
        source: "dense_gemv.cu",
        fast_math: false,
    },
    Package {
        name: "kv-scales",
        source: "kv_scales.cu",
        fast_math: false,
    },
    Package {
        name: "fp8-cast",
        source: "fp8_cast.cu",
        fast_math: false,
    },
    Package {
        name: "kv-gather",
        source: "kv_gather.cu",
        fast_math: false,
    },
    Package {
        name: "dense-gemm",
        source: "dense_gemm.cu",
        fast_math: false,
    },
    Package {
        name: "fp4-dequant",
        source: "fp4_dequant.cu",
        fast_math: false,
    },
    Package {
        name: "quant-gemv",
        source: "quant_gemv.cu",
        fast_math: false,
    },
    Package {
        name: "paged-decode",
        source: "paged_decode.cu",
        fast_math: false,
    },
    Package {
        name: "nvfp4-gemv",
        source: "nvfp4_gemv.cu",
        fast_math: false,
    },
    Package {
        name: "nvfp4-gemm",
        source: "nvfp4_gemm.cu",
        fast_math: false,
    },
    Package {
        name: "quant-gemm",
        source: "quant_gemm.cu",
        fast_math: false,
    },
    Package {
        name: "paged-fp8",
        source: "paged_fp8.cu",
        fast_math: false,
    },
    Package {
        name: "paged-v2",
        source: "paged_v2.cu",
        fast_math: false,
    },
    Package {
        name: "paged-fp8-v2",
        source: "paged_fp8_v2.cu",
        fast_math: false,
    },
    Package {
        name: "paged-options",
        source: "paged_options.cu",
        fast_math: false,
    },
    Package {
        name: "prefill-sinks",
        source: "prefill_sinks.cu",
        fast_math: false,
    },
    Package {
        name: "mla-cache-io",
        source: "mla_cache_io.cu",
        fast_math: false,
    },
    Package {
        name: "mla-decode",
        source: "mla_decode.cu",
        fast_math: true,
    },
    Package {
        name: "flashinfer-merge",
        source: "flashinfer_merge.cu",
        fast_math: true,
    },
    Package {
        name: "flashinfer-decode",
        source: "flashinfer_decode.cu",
        fast_math: true,
    },
    Package {
        name: "flashinfer-hnd-io",
        source: "flashinfer_hnd_io.cu",
        fast_math: false,
    },
    Package {
        name: "kv-cache-ops",
        source: "kv_cache_ops.cu",
        fast_math: false,
    },
    Package {
        name: "kv-fp8-io",
        source: "kv_fp8_io.cu",
        fast_math: false,
    },
    Package {
        name: "routed-quant",
        source: "routed_quant.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-mmvq",
        source: "gguf_mmvq.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-mmq",
        source: "gguf_mmq.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-moe-compact",
        source: "gguf_moe_compact.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-glu-encode",
        source: "gguf_glu_encode.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-gated-mix",
        source: "gguf_gated_mix.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-mmvq-fused",
        source: "gguf_mmvq_fused.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-moe-glu-encode",
        source: "gguf_moe_glu_encode.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-moe-decode",
        source: "gguf_moe_decode.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-residual",
        source: "gguf_residual.cu",
        fast_math: false,
    },
    Package {
        name: "gguf-grouped-row",
        source: "gguf_grouped_row.cu",
        fast_math: false,
    },
    Package {
        name: "attention-prep",
        source: "attention_prep.cu",
        fast_math: false,
    },
];

fn parse_args() -> Result<
    (
        usize,
        PathBuf,
        String,
        bool,
        bool,
        Option<String>,
        Option<PathBuf>,
        bool,
    ),
    Box<dyn std::error::Error>,
> {
    let mut cc: Option<usize> = None;
    let mut output = PathBuf::from("kernel-packages/build/cuda");
    let mut python = String::from("python3");
    let mut cubin = false;
    let mut pair_existing = false;
    let mut record_math_policy = false;
    let mut family: Option<String> = None;
    let mut consolidate_to: Option<PathBuf> = None;
    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--record-math-policy" {
            record_math_policy = true;
            continue;
        }
        if flag == "--cubin" {
            cubin = true;
            continue;
        }
        if flag == "--pair-existing" {
            cubin = true;
            pair_existing = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing argument for {flag}"))?;
        match flag.as_str() {
            "--cc" => cc = Some(value.parse()?),
            "--output" => output = PathBuf::from(value),
            "--python" => python = value,
            "--family" => family = Some(value),
            "--consolidate-to" => consolidate_to = Some(PathBuf::from(value)),
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    let cc = cc.ok_or("usage: --cc 61 [--output DIR] [--python python3]")?;
    if !(50..=120).contains(&cc) {
        return Err(format!("unsupported compute capability {cc}").into());
    }
    if family
        .as_ref()
        .is_some_and(|name| !PACKAGES.iter().any(|p| p.name == name.as_str()))
    {
        return Err("unknown DKR package family".into());
    }
    if pair_existing && family.is_some() {
        return Err(
            "--family cannot be combined with --pair-existing; use an isolated output root".into(),
        );
    }
    if family.is_some() && consolidate_to.is_some() {
        return Err("--consolidate-to requires a full master staging tree".into());
    }
    if record_math_policy && (!cubin || pair_existing) {
        return Err(
            "--record-math-policy requires fresh --cubin compilation, not --pair-existing".into(),
        );
    }
    Ok((
        cc,
        output,
        python,
        cubin,
        pair_existing,
        family,
        consolidate_to,
        record_math_policy,
    ))
}

fn compile_ptx(
    source: &Path,
    out_dir: &Path,
    cc: usize,
    fast_math: bool,
    mode: Option<&str>,
    header_dependencies: &[PathBuf],
    explicit_policy: bool,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let mut builder = cudaforge::KernelBuilder::new()
        .source_files([source])
        .watch(header_dependencies)
        .out_dir(out_dir)
        .compute_cap(cc)
        .arg("-std=c++17")
        .arg("-O3")
        .arg("--expt-relaxed-constexpr")
        .arg("-U__CUDA_NO_HALF_OPERATORS__")
        .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
        .arg("-U__CUDA_NO_HALF2_OPERATORS__")
        .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__");
    if explicit_policy {
        for flag in MathPolicy::new(fast_math).flags() {
            builder = builder.arg(&flag);
        }
    } else if fast_math {
        builder = builder.arg("--use_fast_math");
    }
    if !header_dependencies.is_empty() {
        builder = builder.arg("-DALLOW_LEGACY_BF16");
    }
    if source
        .file_stem()
        .is_some_and(|s| s == "mla_decode" || s == "flashinfer_merge" || s == "flashinfer_decode")
    {
        builder = builder.arg("--expt-extended-lambda");
    }
    if let Some(mode) = mode {
        builder = builder.arg(mode);
    }
    builder.build_ptx()?;
    let name = source.file_stem().ok_or("CUDA source missing stem")?;
    let ptx = out_dir.join(name).with_extension("ptx");
    if !ptx.is_file() {
        return Err(format!("cudaforge did not generate {}", ptx.display()).into());
    }
    // Prevent mislabeling a PTX module for another architecture.
    let source_text = fs::read_to_string(&ptx)?;
    if !source_text.contains(&format!(".target sm_{cc}")) {
        return Err(format!("PTX target does not match sm_{cc}: {}", ptx.display()).into());
    }
    Ok(ptx)
}

fn package(
    python: &str,
    script: &Path,
    cc: usize,
    output: &Path,
    precompiled: &Path,
    moe: bool,
    root: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut command = Command::new(python);
    command
        .arg(script)
        .args(["--cc", &cc.to_string()])
        .arg("--output")
        .arg(output)
        .arg(if moe { "--ptx-dir" } else { "--ptx-file" })
        .arg(precompiled)
        .current_dir(root);
    let status = command.status()?;
    if !status.success() {
        return Err(format!("DKR manifest packaging failed: {}", script.display()).into());
    }
    Ok(())
}

// Assemble the exact PTX produced by cudaforge. ptxas is the CUDA toolchain's
// PTX-to-SASS stage: no second nvcc C++ compilation or Python device build.
fn stage_cubins(root: &Path, cc: usize) -> Result<usize, Box<dyn std::error::Error>> {
    let ptxas = env::var("PTXAS").unwrap_or_else(|_| "ptxas".into());
    let version = Command::new(&ptxas).arg("--version").output()?;
    if !version.status.success() {
        return Err(format!("ptxas --version failed: {}", version.status).into());
    }
    let mut paths = Vec::<PathBuf>::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() && entry.file_name() == "manifest.json" {
                paths.push(entry.path());
            }
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err("no typed manifests found for CUBIN pairing".into());
    }
    let image_cache = root.join("_cudaforge_cache/cubin");
    fs::create_dir_all(&image_cache)?;
    let mut compiled = HashMap::<String, PathBuf>::new();
    for manifest_path in paths {
        // Validate every entry before assembling any physical image in this package.
        let verified_profiles = VerifiedKernel::read_package(&manifest_path)?;
        let mut manifest: serde_json::Value = serde_json::from_slice(&fs::read(&manifest_path)?)?;
        let is_shard =
            manifest["schema"].as_str() == Some(mistralrs_kernel_runtime::universal::SHARD_SCHEMA);
        let mut destinations = HashMap::<PathBuf, (String, String)>::new();
        for (index, verified) in verified_profiles.iter().enumerate() {
            if verified.manifest.target_cc as usize != cc {
                return Err(format!("wrong target in {}", manifest_path.display()).into());
            }
            let mut cache_key = Sha256::new();
            cache_key.update(verified.ptx.as_bytes());
            cache_key.update(&version.stdout);
            cache_key.update(&version.stderr);
            cache_key.update(cc.to_le_bytes());
            let identity = format!("{:x}", cache_key.finalize());
            let binary = if let Some(previous) = compiled.get(&identity) {
                previous.clone()
            } else {
                let binary = image_cache.join(format!("{identity}.cubin"));
                if !binary.is_file() {
                    let source = manifest_path
                        .parent()
                        .ok_or("manifest missing directory")?
                        .join(&verified.manifest.artifact);
                    let partial = image_cache.join(format!("{identity}.tmp.cubin"));
                    let status = Command::new(&ptxas)
                        .arg(format!("-arch=sm_{cc}"))
                        .arg("-o")
                        .arg(&partial)
                        .arg(&source)
                        .status()?;
                    if !status.success() {
                        let _ = fs::remove_file(&partial);
                        return Err(
                            format!("ptxas failed for {}: {status}", source.display()).into()
                        );
                    }
                    fs::rename(&partial, &binary)?;
                }
                compiled.insert(identity.clone(), binary.clone());
                binary
            };
            let destination = verified.manifest.artifact.with_extension("cubin");
            let dest_path = manifest_path
                .parent()
                .ok_or("manifest missing directory")?
                .join(&destination);
            let sha = if let Some((previous_identity, sha)) = destinations.get(&dest_path) {
                if previous_identity != &identity {
                    return Err(
                        format!("CUBIN destination collision: {}", dest_path.display()).into(),
                    );
                }
                sha.clone()
            } else {
                fs::copy(&binary, &dest_path)?;
                let sha = format!("{:x}", Sha256::digest(&fs::read(&dest_path)?));
                destinations.insert(dest_path, (identity, sha.clone()));
                sha
            };
            let row = if is_shard {
                &mut manifest["profiles"][index]
            } else {
                &mut manifest
            };
            row["cubin_artifact"] = destination.to_string_lossy().into_owned().into();
            row["cubin_sha256"] = sha.into();
        }
        let encoded = serde_json::to_vec_pretty(&manifest)?;
        if encoded.len() as u64 > mistralrs_kernel_runtime::universal::MAX_MANIFEST_BYTES {
            return Err("paired manifest budget exceeded".into());
        }
        fs::write(&manifest_path, encoded)?;
        // Validate all paired entries, not only the first one.
        let validated = VerifiedKernel::read_package(&manifest_path)?;
        if validated.iter().any(|profile| profile.cubin.is_none()) {
            return Err("CUBIN pairing did not validate".into());
        }
    }
    Ok(compiled.len())
}

// Master inspection deliberately does not call KernelCatalog::discover:
// it can exceed the active logical and pre-consolidation physical limits.
type MasterRows = BTreeMap<(String, String, u32), serde_json::Value>;

fn verified_master_rows(
    root: &Path,
    cc: usize,
) -> Result<(usize, MasterRows), Box<dyn std::error::Error>> {
    use mistralrs_kernel_runtime::universal::MAX_DISCOVERY_DEPTH;
    let mut pending = vec![(root.to_path_buf(), 0usize)];
    let mut rows = MasterRows::new();
    let mut physical = 0usize;
    while let Some((dir, depth)) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_symlink() {
                return Err("symlink in master staging tree".into());
            }
            if depth == 0 && entry.file_name() == "_cudaforge_cache" {
                if !kind.is_dir() {
                    return Err("invalid Cudaforge cache".into());
                }
                continue;
            }
            if entry.file_name() == "dkr-active-scope.json" {
                return Err("active scope is not a master staging tree".into());
            }
            if kind.is_dir() {
                if depth >= MAX_DISCOVERY_DEPTH {
                    return Err("master discovery depth exceeded".into());
                }
                pending.push((entry.path(), depth + 1));
            } else if kind.is_file() && entry.file_name() == "manifest.json" {
                physical += 1;
                for profile in VerifiedKernel::read_package(&entry.path())? {
                    let m = &profile.manifest;
                    if m.target_cc as usize != cc {
                        return Err("master target mismatch".into());
                    }
                    let key = (
                        m.operation.clone(),
                        m.implementation_id.clone(),
                        m.target_cc,
                    );
                    if rows.insert(key, serde_json::to_value(m)?).is_some() {
                        return Err("duplicate master profile identity".into());
                    }
                    if rows.len() > 262144 {
                        return Err("master metadata bound exceeded".into());
                    }
                }
            }
        }
    }
    if rows.is_empty() {
        return Err("empty master staging tree".into());
    }
    Ok((physical, rows))
}

// Sidecar is keyed by exact PTX/CUBIN digests, not paths or logical IDs.
// No retrospective inference from the current source tree is permitted.
fn write_math_receipt(
    root: &Path,
    cc: usize,
    policies: &BTreeMap<String, MathPolicy>,
) -> Result<(), Box<dyn std::error::Error>> {
    let (_, rows) = verified_master_rows(root, cc)?;
    let mut images = BTreeMap::new();
    for row in rows.values() {
        let ptx = row["sha256"].as_str().ok_or("missing PTX digest")?;
        let cubin = row["cubin_sha256"]
            .as_str()
            .ok_or("missing paired CUBIN digest")?;
        let policy = policies
            .get(ptx)
            .ok_or("PTX not recorded by this compilation")?;
        images.insert(
            (ptx.to_owned(), cubin.to_owned()),
            serde_json::json!({
                "ptx_sha256": ptx, "cubin_sha256": cubin, "math_policy": policy,
            }),
        );
    }
    let used: std::collections::BTreeSet<_> = images.keys().map(|(p, _)| p.clone()).collect();
    if used != policies.keys().cloned().collect() {
        return Err("compiled PTX set differs from packaged images".into());
    }
    let receipt = serde_json::json!({
        "schema": "DKR-CUDA-MATH-POLICY-V1", "target_cc": cc,
        "producer": "cudaforge", "images": images.values().collect::<Vec<_>>(),
    });
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(root.join(MATH_RECEIPT))?;
    file.write_all(&serde_json::to_vec_pretty(&receipt)?)?;
    file.write_all(b"\n")?;
    println!(
        "DKR_CUDAFORGE_MATH_POLICY=RECORDED target_cc={cc} images={}",
        images.len()
    );
    Ok(())
}

fn consolidate_master(
    python: &str,
    repo: &Path,
    raw: &Path,
    destination: &Path,
    cc: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use mistralrs_kernel_runtime::universal::MAX_DISCOVERED_PACKAGES;
    if destination.exists() || destination.symlink_metadata().is_ok() {
        return Err("consolidated output must be fresh".into());
    }
    let raw = raw.canonicalize()?;
    let parent = destination
        .parent()
        .ok_or("no consolidation output parent")?;
    // Check ancestry before creating directories in the raw tree.
    let mut ancestor = parent;
    while !ancestor.exists() {
        ancestor = ancestor.parent().ok_or("no existing output ancestor")?;
    }
    let candidate = ancestor
        .canonicalize()?
        .join(destination.strip_prefix(ancestor)?);
    if candidate.starts_with(&raw) || raw.starts_with(&candidate) {
        return Err("consolidation output overlaps raw staging tree".into());
    }
    fs::create_dir_all(parent)?;
    let parent = parent.canonicalize()?;
    let destination = parent.join(destination.file_name().ok_or("no output filename")?);
    if destination.starts_with(&raw) || raw.starts_with(&destination) {
        return Err("consolidation output overlaps raw staging tree".into());
    }
    let (before_count, before) = verified_master_rows(&raw, cc)?;
    let pending = parent.join(format!(".dkr-consolidate-{}-sm{cc}", std::process::id()));
    fs::create_dir(&pending)?;
    let staged = pending.join("catalogue");
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let status = Command::new(python)
            .arg(repo.join("tools/dkr_r126_s9c3a2b_consolidate.py"))
            .arg("--input")
            .arg(&raw)
            .arg("--output")
            .arg(&staged)
            .args(["--cc", &cc.to_string()])
            .current_dir(repo)
            .status()?;
        if !status.success() {
            return Err(format!("physical consolidation failed: {status}").into());
        }
        let (after_count, after) = verified_master_rows(&staged, cc)?;
        if before != after || after_count > MAX_DISCOVERED_PACKAGES || after_count > before_count {
            return Err(
                "consolidation changed verified profiles or exceeded physical budget".into(),
            );
        }
        if raw.join(MATH_RECEIPT).is_file() {
            let status = Command::new(python)
                .arg(repo.join("tools/dkr_r126_math_policy.py"))
                .arg("--root")
                .arg(&raw)
                .arg("--project-to")
                .arg(&staged)
                .arg("--exact")
                .current_dir(repo)
                .status()?;
            if !status.success() {
                return Err("math policy consolidation refused".into());
            }
        }
        if destination.exists() || destination.symlink_metadata().is_ok() {
            return Err("consolidated output already exists".into());
        }
        fs::rename(&staged, &destination)?;
        println!("DKR_CUDAFORGE_MASTER_CONSOLIDATED=STAGED target_cc={cc} logical={} physical_before={before_count} physical_after={after_count} native_packages_verified=true active_scope_qualified=false", after.len());
        Ok(())
    })();
    let _ = fs::remove_dir_all(&pending);
    result
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let (
        cc,
        requested_output,
        python,
        cubin,
        pair_existing,
        family,
        consolidate_to,
        record_math_policy,
    ) = parse_args()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("no repository root")?;
    let output = if requested_output.is_absolute() {
        requested_output
    } else {
        root.join(requested_output)
    };
    let target_root = output.join(format!("sm{cc}"));
    if record_math_policy {
        if target_root.exists() || target_root.symlink_metadata().is_ok() {
            return Err(
                "recorded math policy requires a fresh target root (including cache)".into(),
            );
        }
        for var in ["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"] {
            if env::var_os(var).is_some_and(|v| !v.is_empty()) {
                return Err(format!("external NVCC flag injection refused: {var}").into());
            }
        }
    } else if target_root.join(MATH_RECEIPT).exists() {
        return Err("recorded catalogue is immutable; use a fresh target root".into());
    }
    let mut policies = BTreeMap::<String, MathPolicy>::new();
    let mut compile_ptx = |source: &Path,
                           work: &Path,
                           cc: usize,
                           fast: bool,
                           mode: Option<&str>,
                           headers: &[PathBuf]|
     -> Result<PathBuf, Box<dyn std::error::Error>> {
        let ptx = self::compile_ptx(source, work, cc, fast, mode, headers, record_math_policy)?;
        if record_math_policy {
            let digest = format!("{:x}", Sha256::digest(&fs::read(&ptx)?));
            let policy = MathPolicy::new(fast);
            if policies
                .insert(digest, policy)
                .is_some_and(|old| old != policy)
            {
                return Err("same PTX digest generated by conflicting math policies".into());
            }
        }
        Ok(ptx)
    };
    let sources = root.join("kernel-packages/cuda");
    let vllm = root.join("mistralrs-paged-attn/src/cuda");
    let paged_headers = [
        sources.join("paged_vllm_compat.cuh"),
        vllm.join("pagedattention.cuh"),
        vllm.join("cuda_compat.h"),
        vllm.join("attention"),
        vllm.join("quantization/fp8/nvidia"),
    ];
    // Track every vendored FlashInfer header explicitly for cache invalidation.
    let mut flashinfer_headers = Vec::new();
    let mut dirs = vec![vllm.join("flashinfer")];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                dirs.push(entry.path());
            } else if entry.file_type()?.is_file() {
                flashinfer_headers.push(entry.path());
            }
        }
    }
    flashinfer_headers.sort();
    let work = output.join(format!("sm{cc}/_cudaforge_cache"));
    if !pair_existing {
        for pkg in PACKAGES
            .iter()
            .filter(|p| family.as_ref().is_none_or(|name| p.name == name.as_str()))
        {
            if matches!(
                pkg.name,
                "gguf-mmq"
                    | "gguf-moe-compact"
                    | "gguf-glu-encode"
                    | "gguf-gated-mix"
                    | "gguf-moe-glu-encode"
                    | "gguf-moe-decode"
                    | "gguf-residual"
                    | "gguf-grouped-row"
            ) && cc != 61
            {
                if family.is_some() {
                    return Err(
                        "GGUF MMQ typed package is qualified for source target SM61 only".into(),
                    );
                }
                println!("DKR_GGUF_MMQ_SKIPPED target_cc={cc} reason=sm61_source_only");
                continue;
            }
            if pkg.name == "routed-wmma" && cc < 80 {
                if family.is_some() {
                    return Err("Routed WMMA typed package requires SM80+".into());
                }
                println!("DKR_ROUTED_WMMA_SKIPPED target_cc={cc} reason=sm80_required");
                continue;
            }
            if pkg.name == "marlin" && cc < 80 {
                if family.is_some() {
                    return Err("Marlin typed package requires SM80+".into());
                }
                println!("DKR_MARLIN_SKIPPED target_cc={cc} reason=sm80_required");
                continue;
            }
            let dir = sources.join(pkg.name);
            let source = dir.join(pkg.source);
            if !source.is_file() {
                return Err(format!("missing DKR CUDA source: {}", source.display()).into());
            }
            let script = dir.join("build.py");
            if pkg.name == "flashinfer-decode" {
                // Python emits only the bounded source plan and stamps verified PTX.
                // Cudaforge owns every device compilation, cached per image identity.
                let planned = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--list-images"])
                    .current_dir(root)
                    .output()?;
                if !planned.status.success() {
                    return Err(format!(
                        "FlashInfer image plan failed: {}",
                        String::from_utf8_lossy(&planned.stderr)
                    )
                    .into());
                }
                let ids = String::from_utf8(planned.stdout)?;
                let mut seen = std::collections::BTreeSet::new();
                for line in ids.lines() {
                    let id: u32 = line.parse()?;
                    if id == 0 || id >= (1 << 14) || !seen.insert(id) {
                        return Err("invalid or duplicate FlashInfer image identity".into());
                    }
                    let define = format!("-DDKR_FLASHINFER_IMAGE={id}");
                    let mut watched = flashinfer_headers.clone();
                    watched.push(dir.join("safe_decode.cuh"));
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("safe2-image-{id:05}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!(
                            "FlashInfer shard packaging failed for {id}: {status}"
                        )
                        .into());
                    }
                }
                if seen.is_empty() {
                    return Err("empty FlashInfer image plan".into());
                }
            } else if pkg.name == "gguf-gated-mix" {
                let kernels = root.join("mistralrs-quant/kernels");
                let watched = ["gguf/gated_mix.cu", "gguf/vecdot.cuh", "gemv/row.cuh"]
                    .map(|n| kernels.join(n));
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("GGUF gated mix packaging failed: {status}").into());
                }
            } else if matches!(pkg.name, "gguf-glu-encode" | "gguf-moe-glu-encode") {
                let kernels = root.join("mistralrs-quant/kernels/mmq_gguf");
                let watched = [
                    "mmq_common.cuh",
                    "mmq_gguf.cuh",
                    "mmq_vecdotq.cuh",
                    "mmq_mma.cuh",
                    "mmq_quantize.cu",
                ]
                .map(|n| kernels.join(n));
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("GGUF GLU packaging failed: {status}").into());
                }
            } else if matches!(pkg.name, "gguf-mmq" | "gguf-moe-compact") {
                let kernels = root.join("mistralrs-quant/kernels/mmq_gguf");
                let watched = [
                    "mmq_common.cuh",
                    "mmq_gguf.cuh",
                    "mmq_vecdotq.cuh",
                    "mmq_mma.cuh",
                    "mmq_quantize.cu",
                ]
                .map(|name| kernels.join(name));
                for id in 1..=11 {
                    let define = if pkg.name == "gguf-mmq" {
                        format!("-DDKR_GGUF_MMQ_IMAGE={id}")
                    } else {
                        format!("-DDKR_GGUF_MOE_IMAGE={id}")
                    };
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(
                            format!("GGUF MMQ shard packaging failed for {id}: {status}").into(),
                        );
                    }
                }
            } else if pkg.name == "attention-prep" {
                let watched = [
                    root.join("mistralrs-core/src/cuda/attention_prep.cu"),
                    root.join("mistralrs-quant/kernels/rotary/rotary.cu"),
                    root.join("mistralrs-quant/kernels/rotary/cuda_compat.h"),
                    root.join("mistralrs-core/src/cuda/gdn_norm_device.cuh"),
                ];
                for id in 1..=3 {
                    let define = format!("-DDKR_AP_DTYPE={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("dtype-{id}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("attention prep packaging failed: {status}").into());
                    }
                }
            } else if pkg.name == "gguf-grouped-row" {
                let watched = [root.join("mistralrs-quant/kernels/moe_grouped/moe_grouped.cu")];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("GGUF grouped row packaging failed: {status}").into());
                }
            } else if matches!(pkg.name, "gguf-moe-decode" | "gguf-residual") {
                let kernels = root.join("mistralrs-quant/kernels");
                let watched = [
                    "indexed_moe/indexed_moe.cu",
                    "indexed_moe/moe_decode_prefetch.cu",
                    "gguf/vecdot.cuh",
                    "mmvq_gguf/mmvq_gguf.cu",
                    "mmvq_gguf/prefetch_row.cuh",
                    "gemv/row.cuh",
                ]
                .map(|n| kernels.join(n));
                let residual = pkg.name == "gguf-residual";
                for id in 1..=if residual { 3 } else { 2 } {
                    let define = if residual {
                        format!("-DDKR_GGUF_RESIDUAL_IMAGE={id}")
                    } else {
                        format!("-DDKR_GGUF_MOE_DECODE_IMAGE={id}")
                    };
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("GGUF MoE decode shard {id}: {status}").into());
                    }
                }
            } else if matches!(pkg.name, "gguf-mmvq" | "gguf-mmvq-fused") {
                let kernels = root.join("mistralrs-quant/kernels");
                let watched = [
                    kernels.join("mmvq_gguf/mmvq_gguf.cu"),
                    kernels.join("mmvq_gguf/prefetch_row.cuh"),
                    kernels.join("gguf/vecdot.cuh"),
                    kernels.join("gemv/row.cuh"),
                ];
                let fused = pkg.name == "gguf-mmvq-fused";
                let mut watched = watched.to_vec();
                if fused {
                    watched.push(kernels.join("indexed_moe/indexed_moe.cu"));
                }
                for id in 1..=if fused { 10 } else { 11 } {
                    let define = if fused {
                        format!("-DDKR_GGUF_MMVQ_FUSED_IMAGE={id}")
                    } else {
                        format!("-DDKR_GGUF_MMVQ_IMAGE={id}")
                    };
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(
                            format!("GGUF MMVQ shard packaging failed for {id}: {status}").into(),
                        );
                    }
                }
            } else if pkg.name == "gdn-speculative" {
                let watched = [
                    "gdn_speculative_device.cuh",
                    "gdn_checkpoint_device.cuh",
                    "gdn_recurrence_conv_device.cuh",
                    "gdn_decode_device.cuh",
                    "gdn_norm_device.cuh",
                    "gdn_preparation_device.cuh",
                ]
                .map(|name| root.join("mistralrs-core/src/cuda").join(name));
                let ids = if cc >= 80 {
                    &[1, 2, 3][..]
                } else {
                    &[1, 2][..]
                };
                for id in ids {
                    let define = format!("-DDKR_GDN_SPEC_IMAGE_ID={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(
                            format!("GDN speculative shard packaging failed: {status}").into()
                        );
                    }
                }
            } else if pkg.name == "gdn-checkpoint" {
                let watched = [
                    root.join("mistralrs-core/src/cuda/gdn_checkpoint_device.cuh"),
                    root.join("mistralrs-core/src/cuda/gdn_recurrence_conv_device.cuh"),
                ];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            } else if pkg.name == "gdn-transaction" {
                let watched = [root.join("mistralrs-core/src/cuda/gdn_transition_device.cuh")];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            } else if pkg.name == "gdn-decode" {
                let watched = [
                    root.join("mistralrs-core/src/cuda/gdn_decode_device.cuh"),
                    root.join("mistralrs-core/src/cuda/gdn_recurrence_conv_device.cuh"),
                ];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            } else if pkg.name == "gdn-preparation" {
                let watched = [
                    root.join("mistralrs-core/src/cuda/gdn_preparation_device.cuh"),
                    root.join("mistralrs-core/src/cuda/gdn_norm_device.cuh"),
                ];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            } else if pkg.name == "gdn-recurrence" {
                let watched = [root.join("mistralrs-core/src/cuda/gdn_recurrence_conv_device.cuh")];
                for id in 1..=3 {
                    let define = format!("-DDKR_GDN_DTYPE={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("dtype-{id}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("GDN recurrence packaging failed: {status}").into());
                    }
                }
            } else if matches!(pkg.name, "afq-dense" | "mxfp8-dense" | "embedding-gather") {
                let watched = [root.join(if pkg.name == "afq-dense" {
                    "mistralrs-quant/kernels/afq/afq_utils.cuh"
                } else {
                    "mistralrs-quant/kernels/common/fp_codecs.cuh"
                })];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("{} shard packaging failed: {status}", pkg.name).into());
                }
            } else if pkg.name == "marlin" {
                let watched = [
                    root.join("kernel-packages/cuda/marlin/marlin_device.cuh"),
                    root.join("kernel-packages/cuda/marlin/marlin_repack_device.cuh"),
                    root.join("mistralrs-quant/kernels/marlin/marlin/marlin.cuh"),
                    root.join("mistralrs-quant/kernels/marlin/marlin/marlin_dtypes.cuh"),
                ];
                for id in 1..=5 {
                    let define = format!("-DDKR_MARLIN_IMAGE={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("Marlin shard packaging failed: {status}").into());
                    }
                }
            } else if pkg.name == "gptq-reconstruct" || pkg.name == "gptq-gemm" {
                let watched = [
                    "qdq_2.cuh",
                    "qdq_3.cuh",
                    "qdq_4.cuh",
                    "qdq_8.cuh",
                    "qdq_util.cuh",
                    "compat.cuh",
                    "matrix_view.cuh",
                ]
                .map(|name| root.join("mistralrs-quant/kernels/gptq").join(name));
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("{} shard packaging failed: {status}", pkg.name).into());
                }
            } else if pkg.name == "routed-wmma"
                || pkg.name == "routed-simt"
                || pkg.name == "routed-metadata"
                || pkg.name == "dense-lora"
                || pkg.name == "mapped-memory"
                || pkg.name == "embedding-pack"
                || pkg.name == "hqq"
                || pkg.name == "bitsandbytes"
                || pkg.name == "quant-utils"
                || pkg.name == "nonzero"
                || pkg.name == "fused-glu"
                || pkg.name == "quant-moe"
                || pkg.name == "dflash-context"
                || pkg.name == "hyper-connection"
                || pkg.name == "qwen4-ple-gate"
                || pkg.name == "qwen4-ple-state"
                || pkg.name == "qwen4-qsa-cache"
                || pkg.name == "qwen4-qsa-read"
            {
                let compiled =
                    compile_ptx(&source, &work.join(pkg.name), cc, pkg.fast_math, None, &[])?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("{} shard packaging failed: {status}", pkg.name).into());
                }
            } else if pkg.name == "argsort" {
                let watched = [root.join("mistralrs-core/src/cuda/argsort_device.cuh")];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                let status = Command::new(&python)
                    .arg(&script)
                    .args(["--cc", &cc.to_string(), "--image", "1"])
                    .arg("--output")
                    .arg(&output)
                    .arg("--ptx-file")
                    .arg(&compiled)
                    .current_dir(root)
                    .status()?;
                if !status.success() {
                    return Err(format!("argsort shard packaging failed: {status}").into());
                }
            } else if pkg.name == "sampling" {
                let watched = [
                    "sampling_device.cuh",
                    "large_topk_device.cuh",
                    "router_topk_device.cuh",
                    "dflash_selector_device.cuh",
                    "speculative_rejection_device.cuh",
                ]
                .map(|name| root.join("mistralrs-core/src/cuda").join(name));
                for id in [1, 2, 3] {
                    let define = format!("-DDKR_SAMPLING_IMAGE={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("sampling shard packaging failed: {status}").into());
                    }
                }
            } else if pkg.name == "large-topk" {
                let watched = [
                    "large_topk_device.cuh",
                    "router_topk_device.cuh",
                    "radix_topk.cuh",
                ]
                .map(|name| root.join("mistralrs-core/src/cuda").join(name));
                for id in [1, 2] {
                    let define = format!("-DDKR_LARGE_TOPK_IMAGE={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:02}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("large top-k shard packaging failed: {status}").into());
                    }
                }
            } else if pkg.name == "router-topk" {
                let watched = [root.join("mistralrs-core/src/cuda/router_topk_device.cuh")];
                for id in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 576] {
                    let define = format!("-DDKR_ROUTER_TOPK_IMAGE={id}");
                    let compiled = compile_ptx(
                        &source,
                        &work.join(pkg.name).join(format!("image-{id:03}")),
                        cc,
                        pkg.fast_math,
                        Some(&define),
                        &watched,
                    )?;
                    let status = Command::new(&python)
                        .arg(&script)
                        .args(["--cc", &cc.to_string(), "--image", &id.to_string()])
                        .arg("--output")
                        .arg(&output)
                        .arg("--ptx-file")
                        .arg(&compiled)
                        .current_dir(root)
                        .status()?;
                    if !status.success() {
                        return Err(format!("router/top-k shard packaging failed: {status}").into());
                    }
                }
            } else if pkg.name == "lfm3-conv" {
                let watched = ["lfm3_conv_device.cuh", "lfm3_spatial_conv_device.cuh"]
                    .map(|name| root.join("mistralrs-quant/kernels/ops").join(name));
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            } else if pkg.name == "dynamic-conv" {
                let watched = [root.join("mistralrs-core/src/cuda/dynamic_conv_device.cuh")];
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    &watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            } else if pkg.name == "moe" {
                let moe_dir = work.join("moe");
                for (variant, define) in [("f16", "-UDKR_BF16_MODE"), ("bf16", "-DDKR_BF16_MODE=1")]
                {
                    compile_ptx(
                        &source,
                        &moe_dir.join(variant),
                        cc,
                        pkg.fast_math,
                        Some(define),
                        &[],
                    )?;
                }
                package(&python, &script, cc, &output, &moe_dir, true, root)?;
            } else {
                let watched = if matches!(pkg.name, "mla-decode" | "flashinfer-merge") {
                    flashinfer_headers.as_slice()
                } else if cc == 61 && matches!(pkg.name, "paged-decode" | "paged-v2") {
                    paged_headers.as_slice()
                } else {
                    &[]
                };
                let compiled = compile_ptx(
                    &source,
                    &work.join(pkg.name),
                    cc,
                    pkg.fast_math,
                    None,
                    watched,
                )?;
                package(&python, &script, cc, &output, &compiled, false, root)?;
            }
        }
    }
    if cubin {
        let images = stage_cubins(&output.join(format!("sm{cc}")), cc)?;
        println!("DKR_CUDAFORGE_CUBIN_PAIRED=STAGED target_cc={cc} images={images}");
    }
    if record_math_policy {
        write_math_receipt(&target_root, cc, &policies)?;
    }
    if let Some(requested) = consolidate_to {
        let destination = if requested.is_absolute() {
            requested
        } else {
            root.join(requested)
        };
        consolidate_master(
            &python,
            root,
            &output.join(format!("sm{cc}")),
            &destination.join(format!("sm{cc}")),
            cc,
        )?;
    }
    println!(
        "DKR_CUDAFORGE_PACKAGES=STAGED target_cc={cc} families={}",
        if pair_existing {
            0
        } else if family.is_some() {
            1
        } else {
            PACKAGES.len()
        }
    );
    Ok(())
}

#[cfg(test)]
mod consolidation_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn math_policy_flags_are_explicit() {
        assert_eq!(
            MathPolicy::new(false).flags(),
            vec![
                "--fmad=true",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true"
            ]
        );
        assert_eq!(
            MathPolicy::new(true).flags(),
            vec![
                "--use_fast_math",
                "--fmad=true",
                "--ftz=true",
                "--prec-div=false",
                "--prec-sqrt=false"
            ]
        );
    }

    #[test]
    fn verifies_before_publish_and_preserves_raw_tree() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempfile::tempdir()?;
        let raw = temp.path().join("raw");
        let ptx = b".version 8.0\n.target sm_61\n.address_size 64\n.visible .entry fixture(.param .u32 n) { ret; }\n";
        // A synthetic header exercises the runtime header verifier only.
        // Neither the PTX nor the CUBIN is executed.
        let mut cubin = [0u8; 64];
        cubin[..4].copy_from_slice(b"\x7fELF");
        cubin[4] = 2;
        cubin[5] = 1;
        cubin[18..20].copy_from_slice(&190u16.to_le_bytes());
        cubin[48..52].copy_from_slice(&61u32.to_le_bytes());
        for i in 0..2 {
            let folder = raw.join("fixture").join(format!("legacy-{i}"));
            fs::create_dir_all(&folder)?;
            fs::write(folder.join("fixture.ptx"), ptx)?;
            fs::write(folder.join("fixture.cubin"), cubin)?;
            let row = json!({
                "schema":"DKR-KERNEL-MODULE-V1", "abi":"dkr.typed.v1",
                "operation":"fixture.op.v1", "implementation_id":format!("cuda.fixture.{i}.v1"),
                "artifact":"fixture.ptx", "sha256":format!("{:x}", Sha256::digest(ptx)),
                "cubin_artifact":"fixture.cubin", "cubin_sha256":format!("{:x}", Sha256::digest(cubin)),
                "entry":"fixture", "target_cc":61, "min_cc":61, "max_cc":61,
                "block":[32,1,1], "shared_mem_bytes":0,
                "arguments":[{"kind":"scalar","name":"n","dtype":"u32"}]
            });
            fs::write(
                folder.join("manifest.json"),
                serde_json::to_vec_pretty(&row)?,
            )?;
        }
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .ok_or("no repo")?;
        let before = verified_master_rows(&raw, 61)?;
        let dest = temp.path().join("consolidated");
        consolidate_master("python3", repo, &raw, &dest, 61)?;
        let after = verified_master_rows(&dest, 61)?;
        assert_eq!(before.0, 2);
        assert_eq!(after.0, 1);
        assert_eq!(before.1, after.1);
        assert_eq!(before, verified_master_rows(&raw, 61)?);
        assert!(consolidate_master("python3", repo, &raw, &dest, 61).is_err());
        let corrupted = raw.join("fixture/legacy-0/fixture.cubin");
        fs::write(corrupted, b"tampered")?;
        let refused = temp.path().join("refused");
        assert!(consolidate_master("python3", repo, &raw, &refused, 61).is_err());
        assert!(!refused.exists());
        Ok(())
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("DKR cudaforge package build failed: {error}");
        std::process::exit(1);
    }
}
