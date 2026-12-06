//! Resolve a metadata-only descriptor to an exact offline catalogue selection.
use anyhow::{ensure, Context, Result};
use mistralrs_kernel_runtime::model_scope::{
    resolve_model_scope, ModelCapabilityDescriptor, ProfileDependency, ProfileMetadata,
};
use mistralrs_kernel_runtime::model_scope::{
    CapabilityComponent, Coverage, OperationRequirement, ProfileIdentity, CAPABILITY_SCHEMA,
};
use mistralrs_kernel_runtime::universal::{
    KernelManifest, Parameter, VerifiedKernel, MANIFEST_FILENAME, MAX_CATALOG_PROFILES,
    MAX_DISCOVERED_PACKAGES, MAX_DISCOVERY_DEPTH,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct MasterInventory {
    schema: String,
    profiles: Vec<ProfileMetadata>,
    #[serde(default)]
    catalog_revision: Option<String>,
    #[serde(default)]
    device_cc: Option<u32>,
}
fn read_json<T: serde::de::DeserializeOwned>(path: &Path, max: u64) -> Result<T> {
    let mut bytes = Vec::new();
    File::open(path)?.take(max + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= max,
        "input budget exceeded: {}",
        path.display()
    );
    serde_json::from_slice(&bytes).with_context(|| format!("invalid JSON: {}", path.display()))
}
fn validate_bound(
    descriptor: &ModelCapabilityDescriptor,
    inventory: &MasterInventory,
) -> Result<()> {
    let revision = inventory
        .catalog_revision
        .as_deref()
        .context("missing bound master revision")?;
    ensure!(
        revision.len() == 64 && revision.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid bound master revision"
    );
    ensure!(
        descriptor.catalog_revision == revision
            && inventory.device_cc == Some(descriptor.device_cc),
        "descriptor does not match bound master revision or device"
    );
    ensure!(
        inventory
            .profiles
            .iter()
            .all(|p| p.target_cc == descriptor.device_cc),
        "bound master has mixed target architectures"
    );
    Ok(())
}

type IdentitySet = BTreeSet<ProfileIdentity>;

fn array<'a>(v: &'a Value, field: &str) -> Result<&'a Vec<Value>> {
    v[field]
        .as_array()
        .with_context(|| format!("missing array {field}"))
}

fn string<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v[field]
        .as_str()
        .with_context(|| format!("missing string {field}"))
}

fn identity(row: &Value) -> Result<ProfileIdentity> {
    Ok(serde_json::from_value(serde_json::json!({
        "operation": string(row,"operation")?,
        "implementation_id": string(row,"implementation_id")?,
        "target_cc": row["target_cc"],
    }))?)
}

// The reviewed D.4A/D.4B reports use sorted-key compact ASCII JSON. Their
// profile and graph records consist of ASCII strings, integers, arrays and
// objects. Reject non-ASCII input rather than silently hashing a different
// encoding from the Python oracle.
fn source_digest(row: &Value) -> Result<String> {
    let mut row = row.clone();
    row.sort_all_objects();
    let data = serde_json::to_vec(&row)?;
    ensure!(data.is_ascii(), "non-ASCII source record");
    Ok(mistralrs_kernel_runtime::digest(&data))
}

fn project_selectors(
    rows: &BTreeMap<ProfileIdentity, &Value>,
    cc: u32,
    selectors: &[Value],
) -> Result<Vec<OperationRequirement>> {
    ensure!(!selectors.is_empty(), "empty source selectors");
    let mut grouped: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for sel in selectors {
        let mode = string(sel, "mode")?;
        let family = string(sel, "family")?;
        let operation = string(sel, "operation")?;
        let fields = sel.as_object().context("selector must be an object")?;
        let ids = grouped.entry(operation.into()).or_default();
        match mode {
            "exact_identity" => {
                ensure!(fields.len() == 4, "invalid exact selector fields");
                let id = ProfileIdentity {
                    operation: operation.into(),
                    implementation_id: string(sel, "implementation_id")?.into(),
                    target_cc: cc,
                };
                let row = rows.get(&id).context("exact selector unavailable")?;
                ensure!(
                    row["family"] == family && row["classification"] == mode,
                    "exact selector not admitted"
                );
                ids.insert(id.implementation_id);
            }
            "conservative_envelope" => {
                ensure!(fields.len() == 3, "invalid envelope selector fields");
                let mut found = false;
                for (id, row) in rows {
                    if id.target_cc == cc
                        && id.operation == operation
                        && row["family"] == family
                        && row["classification"] == mode
                    {
                        found = true;
                        ids.insert(id.implementation_id.clone());
                    }
                }
                ensure!(found, "empty conservative selector");
            }
            _ => anyhow::bail!("unsupported source selector mode"),
        }
    }
    Ok(grouped
        .into_iter()
        .map(|(operation, ids)| OperationRequirement {
            operation,
            implementations: Some(ids.into_iter().collect()),
        })
        .collect())
}

fn requirement_ids(reqs: &[OperationRequirement], cc: u32) -> Result<IdentitySet> {
    let mut out = IdentitySet::new();
    for r in reqs {
        let ids = r
            .implementations
            .as_ref()
            .context("source preview forbids wildcard requirements")?;
        ensure!(!ids.is_empty(), "empty source requirement");
        for i in ids {
            out.insert(ProfileIdentity {
                operation: r.operation.clone(),
                implementation_id: i.clone(),
                target_cc: cc,
            });
        }
    }
    Ok(out)
}

// The physical preview is deliberately read-only. It reuses the runtime's
// package verifier, not KernelCatalog::discover (which applies active limits
// to the entire master). No descriptor or deployment selection is published.
struct PhysicalRow {
    package: PathBuf,
    manifest: KernelManifest,
    ptx_bytes: usize,
    cubin_bytes: Option<usize>,
}
struct PhysicalInventory {
    rows: BTreeMap<ProfileIdentity, PhysicalRow>,
    packages: usize,
}
fn physical_inventory(root: &Path, cc: u32) -> Result<PhysicalInventory> {
    ensure!(
        fs::symlink_metadata(root)?.is_dir(),
        "master root must be a real directory"
    );
    let root = root.canonicalize()?;
    let mut pending = vec![(root.clone(), 0usize)];
    let mut rows = BTreeMap::new();
    let mut packages = 0usize;
    while let Some((dir, depth)) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let ty = entry.file_type()?;
            ensure!(
                !ty.is_symlink(),
                "symlink in staging tree: {}",
                entry.path().display()
            );
            if depth == 0 && entry.file_name() == "_cudaforge_cache" {
                ensure!(ty.is_dir(), "invalid compiler cache");
                continue;
            }
            ensure!(
                entry.file_name() != "dkr-active-scope.json",
                "active scope is not a master staging tree"
            );
            if ty.is_dir() {
                ensure!(
                    depth < MAX_DISCOVERY_DEPTH,
                    "master discovery depth exceeded"
                );
                pending.push((entry.path(), depth + 1));
            } else if entry.file_name() == MANIFEST_FILENAME {
                ensure!(ty.is_file(), "invalid manifest file");
                packages += 1;
                ensure!(packages <= 16384, "master package bound");
                let path = entry.path();
                for module in VerifiedKernel::read_package(&path)
                    .with_context(|| format!("verify package {}", path.display()))?
                {
                    let id = ProfileIdentity::from(&module.manifest);
                    ensure!(id.target_cc == cc, "physical master target mismatch");
                    let row = PhysicalRow {
                        package: path.clone(),
                        ptx_bytes: module.ptx.len(),
                        cubin_bytes: module.cubin.as_ref().map(|b| b.len()),
                        manifest: module.manifest,
                    };
                    ensure!(
                        rows.insert(id, row).is_none(),
                        "duplicate physical identity"
                    );
                    ensure!(rows.len() <= 262144, "master metadata bound");
                }
            }
        }
    }
    ensure!(!rows.is_empty(), "no verified profiles in master");
    Ok(PhysicalInventory { rows, packages })
}

fn semantic_match(row: &Value, manifest: &KernelManifest) -> Result<bool> {
    let args: Vec<Parameter> = serde_json::from_value(row["arguments"].clone())?;
    let block: [u32; 3] = serde_json::from_value(row["block"].clone())?;
    Ok(row["entry"] == manifest.entry.as_str()
        && row["min_cc"] == manifest.min_cc
        && row["max_cc"] == manifest.max_cc
        && row["shared_mem_bytes"] == manifest.shared_mem_bytes
        && block == manifest.block
        && args == manifest.arguments)
}

fn check_physical_budget(packages: usize) -> Result<()> {
    ensure!(
        (1..=MAX_DISCOVERED_PACKAGES).contains(&packages),
        "active physical manifest bound"
    );
    Ok(())
}

fn add_image(
    images: &mut BTreeMap<PathBuf, (String, usize)>,
    path: PathBuf,
    hash: &str,
    bytes: usize,
) -> Result<()> {
    let item = (hash.to_ascii_lowercase(), bytes);
    if let Some(old) = images.get(&path) {
        ensure!(old == &item, "conflicting physical image identity");
    } else {
        images.insert(path, item);
    }
    Ok(())
}

fn physical_preview(
    physical: &PhysicalInventory,
    rows: &BTreeMap<ProfileIdentity, &Value>,
    selected: &IdentitySet,
    cc: u32,
) -> Result<()> {
    let mut packages = BTreeSet::new();
    let mut ptx = BTreeMap::new();
    let mut cubin = BTreeMap::new();
    let mut missing = 0usize;
    let mut mismatched = 0usize;
    let mut unpaired = 0usize;
    let mut matched = 0usize;
    let mut master_matches = 0usize;
    for (id, item) in &physical.rows {
        if let Some(row) = rows.get(id) {
            if semantic_match(row, &item.manifest)? {
                master_matches += 1;
            }
        }
    }
    for id in selected {
        let row = rows
            .get(id)
            .context("selected identity missing from source index")?;
        let family = string(row, "family")?;
        let Some(item) = physical.rows.get(id) else {
            missing += 1;
            println!("DKR_R126_D4D_ARTIFACT_GAP cc={cc} family={family} operation={} implementation={} reason=missing",
                id.operation,id.implementation_id);
            continue;
        };
        let m = &item.manifest;
        if !semantic_match(row, m)? {
            mismatched += 1;
            println!("DKR_R126_D4D_ARTIFACT_GAP cc={cc} family={family} operation={} implementation={} reason=semantic_mismatch",
                id.operation,id.implementation_id);
            continue;
        }
        matched += 1;
        packages.insert(item.package.clone());
        let parent = item.package.parent().context("package without directory")?;
        add_image(
            &mut ptx,
            parent.join(&m.artifact).canonicalize()?,
            &m.sha256,
            item.ptx_bytes,
        )?;
        if let (Some(name), Some(hash), Some(bytes)) =
            (&m.cubin_artifact, &m.cubin_sha256, item.cubin_bytes)
        {
            add_image(&mut cubin, parent.join(name).canonicalize()?, hash, bytes)?;
        } else {
            unpaired += 1;
            println!("DKR_R126_D4D_ARTIFACT_GAP cc={cc} family={family} operation={} implementation={} reason=cubin_missing",
                id.operation,id.implementation_id);
        }
    }
    let complete = missing == 0 && mismatched == 0;
    let budget_fit = complete && check_physical_budget(packages.len()).is_ok();
    let master_complete = master_matches == rows.len() && physical.rows.len() == rows.len();
    let master_consolidated = physical.packages <= MAX_DISCOVERED_PACKAGES;
    let status = if !complete || unpaired != 0 || !budget_fit {
        "BLOCKED"
    } else {
        "FIT"
    };
    println!("DKR_R126_D4D_PHYSICAL_PREVIEW={status} cc={cc} master_profiles={} master_manifests={} master_semantic_matches={master_matches} master_complete={master_complete} master_consolidated={master_consolidated} requested={} matched={matched} missing={missing} semantic_mismatch={mismatched} cubin_missing={unpaired} active_manifests={} physical_limit={} ptx_images={} cubin_images={} ptx_bytes={} cubin_bytes={} partial_budget_fit={budget_fit} source_build_provenance_verified=false gpu_link_verified=false deployable=false",
        physical.rows.len(),physical.packages,selected.len(),packages.len(),MAX_DISCOVERED_PACKAGES,
        ptx.len(),cubin.len(),ptx.values().map(|x|x.1 as u64).sum::<u64>(),
        cubin.values().map(|x|x.1 as u64).sum::<u64>());
    ensure!(
        complete && budget_fit && unpaired == 0,
        "physical preview incomplete; see artifact gaps"
    );
    Ok(())
}

fn logical_budget_preview(
    descriptor: &ModelCapabilityDescriptor,
    master: &[ProfileMetadata],
    rows: &BTreeMap<ProfileIdentity, &Value>,
    cc: u32,
) -> Result<()> {
    // Budget-only witness: the entire selectable union, not a model.
    // No dependencies are required because every selectable profile is
    // already a root. Keep the producer-only entries out of the union.
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (id, row) in rows {
        if row["classification"] != "producer_only" {
            grouped
                .entry(id.operation.clone())
                .or_default()
                .push(id.implementation_id.clone());
        }
    }
    let total: usize = grouped.values().map(Vec::len).sum();
    ensure!(
        total == if cc == 61 { 4539 } else { 3832 },
        "selectable union drift"
    );
    let mut d = descriptor.clone();
    d.model = "selectable-union-budget-witness".into();
    d.components[0].requirements = grouped
        .into_iter()
        .map(|(operation, ids)| OperationRequirement {
            operation,
            implementations: Some(ids),
        })
        .collect();
    let result = resolve_model_scope(&d, master, &[]);
    let status = if total > MAX_CATALOG_PROFILES {
        let err = result
            .err()
            .context("oversized union unexpectedly admitted")?;
        ensure!(
            format!("{err:#}").contains("active logical profile bound"),
            "unexpected logical budget error: {err:#}"
        );
        "REJECT"
    } else {
        let plan = result?;
        ensure!(
            plan.selection.profiles.len() == total && plan.materialization_selection().is_err(),
            "selectable union witness mismatch"
        );
        "FIT"
    };
    println!("DKR_R126_D4D_LOGICAL_UNION={status} cc={cc} selectable={total} logical_limit={} model_coverage=false deployable=false",MAX_CATALOG_PROFILES);
    Ok(())
}

fn source_preview(
    index_report: &Value,
    graph_report: &Value,
    projection: &Value,
    cc: u32,
    budget: bool,
    physical_root: Option<&Path>,
) -> Result<()> {
    ensure!(matches!(cc, 61 | 80), "unreviewed preview target");
    ensure!(
        index_report["schema"] == "dkr.r126.s9c3a2d4a.semantic.v1"
            && graph_report["schema"] == "dkr.r126.s9c3a2d4b4.conditional.v1"
            && projection["schema"] == "dkr.r126.s9c3a2d4c2.dense.v1",
        "invalid source report schema"
    );
    ensure!(
        index_report["semantic_contract_complete"] == true
            && graph_report["source_dependency_rules"] == 4064
            && projection["source_dependency_rules"] == 4064
            && projection["coverage"] == "partial"
            && projection["effective_loader_observed"] == false
            && projection["deployable_descriptor_emitted"] == false,
        "source report gate incomplete or not a partial projection"
    );
    let lock = string(index_report, "cargo_lock_sha256")?;
    ensure!(
        graph_report["cargo_lock_sha256"] == lock && projection["cargo_lock_sha256"] == lock,
        "source reports disagree on Cargo.lock"
    );
    let key = cc.to_string();
    let i = &index_report["targets"][key.as_str()];
    let g = &graph_report["targets"][key.as_str()];
    let p = &projection["source_indices"][key.as_str()];
    let revision = source_digest(&i["profiles"])?;
    let graph_hash = source_digest(&g["graph"])?;
    ensure!(
        i["profile_index_sha256"] == revision
            && g["profile_index_sha256"] == revision
            && p["profile_index_sha256"] == revision
            && g["graph_sha256"] == graph_hash
            && p["graph_sha256"] == graph_hash,
        "source report identity mismatch"
    );
    ensure!(
        g["graph"]["schema"] == "dkr.semantic.dependency.graph.v1" && g["graph"]["target_cc"] == cc,
        "invalid graph target"
    );
    let mut rows = BTreeMap::new();
    let mut master = Vec::new();
    for row in array(i, "profiles")? {
        let id = identity(row)?;
        ensure!(
            id.target_cc == cc && rows.insert(id, row).is_none(),
            "mixed or duplicate source identity"
        );
        master.push(serde_json::from_value::<ProfileMetadata>(row.clone())?);
    }
    ensure!(
        master.len() == if cc == 61 { 4542 } else { 3835 },
        "source master count drift"
    );
    let mut dependencies = Vec::new();
    let mut owners = IdentitySet::new();
    let mut conditional = IdentitySet::new();
    for rule in array(&g["graph"], "rules")? {
        let id = identity(&rule["owner"])?;
        ensure!(
            rows.contains_key(&id) && owners.insert(id.clone()),
            "invalid graph owner"
        );
        if !array(rule, "choices")?.is_empty() {
            conditional.insert(id);
            continue;
        }
        let requires = project_selectors(&rows, cc, array(rule, "requires")?)?;
        dependencies.push(ProfileDependency {
            profile: id,
            requires,
        });
    }
    ensure!(
        owners.len() == if cc == 61 { 2427 } else { 1637 },
        "source graph owner count drift"
    );
    let physical = physical_root
        .map(|root| physical_inventory(root, cc))
        .transpose()?;
    let models = array(projection, "models")?;
    ensure!(!models.is_empty(), "no model projection");
    for model in models {
        let report = &model["projections"][key.as_str()];
        ensure!(
            report["coverage"] == "partial"
                && report["scenario"]["hypothetical"] == true
                && report["deployable_descriptor_emitted"] == false,
            "not a partial model projection"
        );
        let roots = project_selectors(&rows, cc, array(report, "selectors")?)?;
        let seeds = requirement_ids(&roots, cc)?;
        let expected = requirement_ids(
            &serde_json::from_value::<Vec<OperationRequirement>>(report["requirements"].clone())?,
            cc,
        )?;
        ensure!(
            report["seed_profiles"].as_u64() == Some(seeds.len() as u64)
                && report["selected_profiles"].as_u64() == Some(expected.len() as u64)
                && seeds.is_subset(&expected),
            "projection count or root mismatch"
        );
        let descriptor = ModelCapabilityDescriptor {
            schema: CAPABILITY_SCHEMA.into(),
            model: string(&model["geometry"], "architecture")?.into(),
            device_cc: cc,
            catalog_revision: revision.clone(),
            components: vec![CapabilityComponent {
                id: "target".into(),
                role: "target".into(),
                metadata_sha256: string(model, "config_sha256")?.into(),
                facts: BTreeMap::new(),
                requirements: roots,
                unresolved: vec!["effective_model_not_observed".into()],
            }],
            request_modes: vec!["source_preview".into()],
            request_requirements: vec![],
            unresolved: vec!["partial_source_projection".into()],
            coverage: Coverage::Partial,
        };
        let plan = resolve_model_scope(&descriptor, &master, &dependencies)?;
        let selected: IdentitySet = plan.selection.profiles.iter().cloned().collect();
        ensure!(
            selected.is_disjoint(&conditional),
            "conditional dependency reached: explicit invocation facts required"
        );
        ensure!(
            selected.iter().all(|id| rows
                .get(id)
                .is_some_and(|r| r["classification"] != "producer_only")),
            "producer-only profile reached"
        );
        ensure!(
            selected == expected,
            "Rust resolver differs from D.4C.2 oracle"
        );
        ensure!(
            plan.materialization_selection().is_err(),
            "partial preview became deployable"
        );
        // Exercise the real resolver's missing-required-implementation refusal
        // using a profile added by the dependency closure, not a seed.
        let mut missing_dependency_rejected = false;
        if let Some(missing) = selected.difference(&seeds).next() {
            let reduced: Vec<_> = master
                .iter()
                .filter(|r| {
                    !(r.operation == missing.operation
                        && r.implementation_id == missing.implementation_id
                        && r.target_cc == missing.target_cc)
                })
                .cloned()
                .collect();
            // The test must remove any dependency owned by the removed row,
            // so that rejection comes from a missing required destination.
            let reduced_deps: Vec<_> = dependencies
                .iter()
                .filter(|r| &r.profile != missing)
                .cloned()
                .collect();
            let err = resolve_model_scope(&descriptor, &reduced, &reduced_deps)
                .err()
                .context("missing dependency unexpectedly admitted")?;
            let message = format!("{err:#}");
            ensure!(
                message.contains("no compatible profile")
                    || message.contains("required implementation unavailable")
                    || message.contains("requirement selected no compatible profile"),
                "unexpected missing dependency refusal: {message}"
            );
            missing_dependency_rejected = true;
        }
        println!("DKR_R126_D4D0_SOURCE_PREVIEW=PASS architecture={} cc={} master={} seeds={} selected={} added={} conditional_reached=false missing_dependency_rejected={} coverage=partial deployable=false",
            descriptor.model,cc,master.len(),seeds.len(),selected.len(),selected.len()-seeds.len(),missing_dependency_rejected);
        if budget {
            logical_budget_preview(&descriptor, &master, &rows, cc)?;
            println!("DKR_R126_D4D_MODEL_LOGICAL=FIT cc={cc} selected={} logical_limit={} coverage=partial deployable=false",
                selected.len(),MAX_CATALOG_PROFILES);
            if let Some(ref physical) = physical {
                physical_preview(physical, &rows, &selected, cc)?;
            } else {
                println!("DKR_R126_D4D_PHYSICAL_PREVIEW=PENDING cc={cc} reason=no_master_root deployable=false");
            }
        }
    }
    Ok(())
}

// Explicit diagnostic catalogue policy, not a deployment descriptor.
// Retain every selectable profile except paged FlashInfer decode, which
// is outside the first contiguous-cache test. Close all recorded conditional
// dependencies conservatively; do not infer model coverage from this set.
fn contiguous_qualification_selection(
    index: &Value,
    graph: &Value,
    projection: &Value,
    out: &Path,
) -> Result<()> {
    let cc = 61;
    source_preview(index, graph, projection, cc, false, None)?;
    let i = &index["targets"]["61"];
    let g = &graph["targets"]["61"]["graph"];
    let mut rows = BTreeMap::new();
    let mut master = Vec::new();
    let mut allowed = IdentitySet::new();
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut excluded = 0usize;
    for row in array(i, "profiles")? {
        let id = identity(row)?;
        ensure!(
            rows.insert(id.clone(), row).is_none(),
            "duplicate source identity"
        );
        master.push(serde_json::from_value::<ProfileMetadata>(row.clone())?);
        match string(row, "classification")? {
            "producer_only" => {
                excluded += 1;
                continue;
            }
            "exact_identity" | "conservative_envelope" => {}
            _ => anyhow::bail!("unknown profile classification"),
        }
        if string(row, "family")? == "flashinfer-decode" {
            excluded += 1;
            continue;
        }
        grouped
            .entry(id.operation.clone())
            .or_default()
            .push(id.implementation_id.clone());
        allowed.insert(id);
    }
    ensure!(
        allowed.len() + excluded == 4542 && allowed.len() <= MAX_CATALOG_PROFILES,
        "contiguous qualification exceeds budget or index drift"
    );
    let mut deps = Vec::new();
    for rule in array(g, "rules")? {
        let owner = identity(&rule["owner"])?;
        if !allowed.contains(&owner) {
            continue;
        }
        let mut selectors = array(rule, "requires")?.clone();
        for choice in array(rule, "choices")? {
            let cases = choice["cases"]
                .as_object()
                .context("missing conditional cases")?;
            let fact = string(choice, "fact")?;
            let domains = g["fact_domains"][fact]
                .as_array()
                .context("missing fact domain")?;
            ensure!(cases.len() == domains.len(), "incomplete conditional cases");
            for val in domains {
                let name = val.as_str().context("invalid fact value")?;
                let branch = cases
                    .get(name)
                    .and_then(Value::as_array)
                    .context("missing conditional branch")?;
                selectors.extend(branch.iter().cloned());
            }
        }
        if !selectors.is_empty() {
            let requires = project_selectors(&rows, cc, &selectors)?;
            ensure!(
                requirement_ids(&requires, cc)?.is_subset(&allowed),
                "contiguous qualification excludes required dependency of {}",
                owner.implementation_id
            );
            deps.push(ProfileDependency {
                profile: owner,
                requires,
            });
        }
    }
    let descriptor = ModelCapabilityDescriptor {
        schema: CAPABILITY_SCHEMA.into(),
        model: "contiguous-qualification-only".into(),
        device_cc: cc,
        catalog_revision: string(i, "profile_index_sha256")?.into(),
        components: vec![CapabilityComponent {
            id: "target".into(),
            role: "target".into(),
            metadata_sha256: string(i, "profile_index_sha256")?.into(),
            facts: BTreeMap::new(),
            requirements: grouped
                .into_iter()
                .map(|(operation, ids)| OperationRequirement {
                    operation,
                    implementations: Some(ids),
                })
                .collect(),
            unresolved: vec!["effective_model_coverage_unproven".into()],
        }],
        request_modes: vec!["contiguous_qualification".into()],
        request_requirements: vec![],
        unresolved: vec!["qualification_only".into()],
        coverage: Coverage::Partial,
    };
    let plan = resolve_model_scope(&descriptor, &master, &deps)?;
    ensure!(
        plan.selection
            .profiles
            .iter()
            .cloned()
            .collect::<IdentitySet>()
            == allowed,
        "Rust dependency union differs from explicit qualification policy"
    );
    ensure!(
        plan.materialization_selection().is_err(),
        "partial deployment guard changed"
    );
    // This is the independent explicit test allowlist accepted by the existing
    // offline materializer, never the materialization of a partial descriptor.
    let spec = mistralrs_kernel_runtime::model_scope::ModelSelection {
        schema: plan.selection.schema.clone(),
        model: "contiguous-qualification-only".into(),
        device_cc: cc,
        profiles: allowed.into_iter().collect(),
    };
    let mut file = OpenOptions::new().write(true).create_new(true).open(out)?;
    serde_json::to_writer_pretty(&mut file, &spec)?;
    file.write_all(b"\n")?;
    println!("DKR_R126_S3B1_SELECTION=COMPLETE cc=61 profiles={} excluded={} reviewed_dependency_union=true qualification_only=true model_coverage=UNPROVEN deployable=false",
        spec.profiles.len(),excluded);
    Ok(())
}

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    if args
        .first()
        .is_some_and(|x| x == "--contiguous-qualification")
    {
        ensure!(args.len()==5,"usage: dkr_model_scope_resolve --contiguous-qualification D4A_JSON D4B4_JSON D4C2_JSON SELECTION_OUT");
        let index: Value = read_json(Path::new(&args[1]), 256 * 1024 * 1024)?;
        let graph: Value = read_json(Path::new(&args[2]), 256 * 1024 * 1024)?;
        let projection: Value = read_json(Path::new(&args[3]), 32 * 1024 * 1024)?;
        return contiguous_qualification_selection(
            &index,
            &graph,
            &projection,
            Path::new(&args[4]),
        );
    }
    let budget = args.first().is_some_and(|x| x == "--budget-preview");
    if budget || args.first().is_some_and(|x| x == "--source-preview") {
        ensure!(args.len()==5 || (budget && args.len()==6),
            "usage: dkr_model_scope_resolve --source-preview|--budget-preview D4A_JSON D4B4_JSON D4C2_JSON CC [MASTER_ROOT for budget only]");
        let index: Value = read_json(Path::new(&args[1]), 256 * 1024 * 1024)?;
        let graph: Value = read_json(Path::new(&args[2]), 256 * 1024 * 1024)?;
        let projection: Value = read_json(Path::new(&args[3]), 32 * 1024 * 1024)?;
        let cc: u32 = args[4].to_str().context("invalid target")?.parse()?;
        let physical_root = args.get(5).map(Path::new);
        return source_preview(&index, &graph, &projection, cc, budget, physical_root);
    }
    let bound = args.first().is_some_and(|x| x == "--bound");
    if bound {
        args.remove(0);
    }
    ensure!(
        args.len() == 4,
        "usage: dkr_model_scope_resolve [--bound] DESCRIPTOR INVENTORY DEPENDENCIES SELECTION_OUT"
    );
    let descriptor: ModelCapabilityDescriptor = read_json(Path::new(&args[0]), 8 * 1024 * 1024)?;
    let inventory: MasterInventory = read_json(Path::new(&args[1]), 256 * 1024 * 1024)?;
    ensure!(
        inventory.schema == "DKR-MASTER-INVENTORY-V1",
        "invalid inventory schema"
    );
    if bound || inventory.catalog_revision.is_some() || inventory.device_cc.is_some() {
        validate_bound(&descriptor, &inventory)?;
    }
    let dependencies: Vec<ProfileDependency> = read_json(Path::new(&args[2]), 32 * 1024 * 1024)?;
    let plan = resolve_model_scope(&descriptor, &inventory.profiles, &dependencies)?;
    let selection = plan.materialization_selection()?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(Path::new(&args[3]))?;
    serde_json::to_writer_pretty(&mut file, selection)?;
    file.write_all(b"\n")?;
    println!("DKR_R126_CAPABILITY_RESOLUTION=COMPLETE profiles={} producer_coverage=DECLARED model_coverage=UNPROVEN bound={}",selection.profiles.len(),bound || inventory.catalog_revision.is_some());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn d4d_physical_budget_boundaries() {
        assert!(check_physical_budget(0).is_err());
        assert!(check_physical_budget(1).is_ok());
        assert!(check_physical_budget(MAX_DISCOVERED_PACKAGES).is_ok());
        assert!(check_physical_budget(MAX_DISCOVERED_PACKAGES + 1).is_err());
        let mut images = BTreeMap::new();
        let path = PathBuf::from("fixture.ptx");
        assert!(add_image(&mut images, path.clone(), "aa", 16).is_ok());
        assert!(add_image(&mut images, path.clone(), "AA", 16).is_ok());
        assert_eq!(images.len(), 1);
        assert!(add_image(&mut images, path.clone(), "bb", 16).is_err());
        assert!(add_image(&mut images, path, "aa", 17).is_err());
    }
    #[test]
    fn d4d_physical_verifier_and_semantic_drift() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let pkg = temp.path().join("family/fixture");
        fs::create_dir_all(&pkg)?;
        let ptx = b".version 8.0\n.target sm_61\n.address_size 64\n.visible .entry fixture(.param .u32 n) { ret; }\n";
        fs::write(pkg.join("fixture.ptx"), ptx)?;
        let mut row = serde_json::json!({
            "schema":"DKR-KERNEL-MODULE-V1","abi":"dkr.typed.v1",
            "operation":"fixture.op.v1","implementation_id":"cuda.fixture.v1",
            "artifact":"fixture.ptx","sha256":mistralrs_kernel_runtime::digest(ptx),
            "entry":"fixture","target_cc":61,"min_cc":61,"max_cc":61,
            "block":[32,1,1],"shared_mem_bytes":0,
            "arguments":[{"kind":"scalar","name":"n","dtype":"u32"}]
        });
        fs::write(pkg.join("manifest.json"), serde_json::to_vec(&row)?)?;
        let physical = physical_inventory(temp.path(), 61)?;
        assert_eq!(physical.packages, 1);
        assert_eq!(physical.rows.len(), 1);
        let item = physical.rows.values().next().unwrap();
        assert!(semantic_match(&row, &item.manifest)?);
        assert_eq!(item.cubin_bytes, None);
        row["block"] = serde_json::json!([64, 1, 1]);
        assert!(!semantic_match(&row, &item.manifest)?);
        assert!(physical_inventory(temp.path(), 80).is_err());
        fs::write(pkg.join("fixture.ptx"), b"tampered")?;
        assert!(physical_inventory(temp.path(), 61).is_err());
        Ok(())
    }
    #[test]
    fn bound_master_rejects_stale_revision_and_mixed_target() -> Result<()> {
        let d: ModelCapabilityDescriptor = serde_json::from_value(serde_json::json!({
            "schema":"DKR-MODEL-CAPABILITIES-V1","model":"fixture","device_cc":61,
            "catalog_revision":"a".repeat(64),"components":[],"request_modes":[],
            "request_requirements":[],"unresolved":[],"coverage":"partial"
        }))?;
        let mut inventory = MasterInventory {
            schema: "DKR-MASTER-INVENTORY-V1".into(),
            profiles: vec![ProfileMetadata {
                operation: "op".into(),
                implementation_id: "impl".into(),
                target_cc: 61,
                min_cc: 61,
                max_cc: 61,
            }],
            catalog_revision: Some("a".repeat(64)),
            device_cc: Some(61),
        };
        validate_bound(&d, &inventory)?;
        inventory.catalog_revision = Some("b".repeat(64));
        assert!(validate_bound(&d, &inventory).is_err());
        inventory.catalog_revision = Some("a".repeat(64));
        inventory.profiles[0].target_cc = 80;
        assert!(validate_bound(&d, &inventory).is_err());
        inventory.profiles[0].target_cc = 61;
        inventory.device_cc = None;
        assert!(validate_bound(&d, &inventory).is_err());
        Ok(())
    }
}
