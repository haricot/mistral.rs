//! Resolve a metadata-only descriptor to an exact offline catalogue selection.
use anyhow::{ensure, Context, Result};
use mistralrs_kernel_runtime::model_scope::{resolve_model_scope, ModelCapabilityDescriptor, ProfileDependency, ProfileMetadata};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use mistralrs_kernel_runtime::model_scope::{CapabilityComponent, Coverage, OperationRequirement, ProfileIdentity, CAPABILITY_SCHEMA};
use std::{fs::{File, OpenOptions}, io::{Read, Write}, path::Path};

#[derive(Deserialize)]
struct MasterInventory {
    schema: String,
    profiles: Vec<ProfileMetadata>,
    #[serde(default)]
    catalog_revision: Option<String>,
    #[serde(default)]
    device_cc: Option<u32>,
}
fn read_json<T: serde::de::DeserializeOwned>(path:&Path, max:u64)->Result<T>{
    let mut bytes=Vec::new();
    File::open(path)?.take(max+1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64<=max,"input budget exceeded: {}",path.display());
    serde_json::from_slice(&bytes).with_context(||format!("invalid JSON: {}",path.display()))
}
fn validate_bound(descriptor:&ModelCapabilityDescriptor, inventory:&MasterInventory)->Result<()> {
    let revision=inventory.catalog_revision.as_deref().context("missing bound master revision")?;
    ensure!(revision.len()==64 && revision.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid bound master revision");
    ensure!(descriptor.catalog_revision==revision && inventory.device_cc==Some(descriptor.device_cc),
        "descriptor does not match bound master revision or device");
    ensure!(inventory.profiles.iter().all(|p| p.target_cc==descriptor.device_cc),
        "bound master has mixed target architectures");
    Ok(())
}

type IdentitySet = BTreeSet<ProfileIdentity>;

fn array<'a>(v: &'a Value, field: &str) -> Result<&'a Vec<Value>> {
    v[field].as_array().with_context(|| format!("missing array {field}"))
}

fn string<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v[field].as_str().with_context(|| format!("missing string {field}"))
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
    rows: &BTreeMap<ProfileIdentity, &Value>, cc: u32, selectors: &[Value],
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
                let id = ProfileIdentity { operation: operation.into(),
                    implementation_id: string(sel,"implementation_id")?.into(), target_cc: cc };
                let row = rows.get(&id).context("exact selector unavailable")?;
                ensure!(row["family"] == family && row["classification"] == mode,
                        "exact selector not admitted");
                ids.insert(id.implementation_id);
            }
            "conservative_envelope" => {
                ensure!(fields.len() == 3, "invalid envelope selector fields");
                let mut found = false;
                for (id,row) in rows {
                    if id.target_cc == cc && id.operation == operation &&
                       row["family"] == family && row["classification"] == mode {
                        found = true;
                        ids.insert(id.implementation_id.clone());
                    }
                }
                ensure!(found, "empty conservative selector");
            }
            _ => anyhow::bail!("unsupported source selector mode"),
        }
    }
    Ok(grouped.into_iter().map(|(operation,ids)| OperationRequirement {
        operation, implementations: Some(ids.into_iter().collect()),
    }).collect())
}

fn requirement_ids(reqs: &[OperationRequirement], cc: u32) -> Result<IdentitySet> {
    let mut out = IdentitySet::new();
    for r in reqs {
        let ids = r.implementations.as_ref().context("source preview forbids wildcard requirements")?;
        ensure!(!ids.is_empty(), "empty source requirement");
        for i in ids {
            out.insert(ProfileIdentity { operation: r.operation.clone(), implementation_id: i.clone(), target_cc: cc });
        }
    }
    Ok(out)
}

fn source_preview(index_report: &Value, graph_report: &Value, projection: &Value, cc: u32) -> Result<()> {
    ensure!(matches!(cc, 61 | 80), "unreviewed preview target");
    ensure!(index_report["schema"] == "dkr.r126.s9c3a2d4a.semantic.v1"
        && graph_report["schema"] == "dkr.r126.s9c3a2d4b4.conditional.v1"
        && projection["schema"] == "dkr.r126.s9c3a2d4c2.dense.v1", "invalid source report schema");
    ensure!(index_report["semantic_contract_complete"] == true
        && graph_report["source_dependency_rules"] == 4064
        && projection["source_dependency_rules"] == 4064
        && projection["coverage"] == "partial"
        && projection["effective_loader_observed"] == false
        && projection["deployable_descriptor_emitted"] == false,
        "source report gate incomplete or not a partial projection");
    let lock = string(index_report, "cargo_lock_sha256")?;
    ensure!(graph_report["cargo_lock_sha256"] == lock && projection["cargo_lock_sha256"] == lock,
        "source reports disagree on Cargo.lock");
    let key = cc.to_string();
    let i = &index_report["targets"][key.as_str()];
    let g = &graph_report["targets"][key.as_str()];
    let p = &projection["source_indices"][key.as_str()];
    let revision = source_digest(&i["profiles"])?;
    let graph_hash = source_digest(&g["graph"])?;
    ensure!(i["profile_index_sha256"] == revision && g["profile_index_sha256"] == revision
        && p["profile_index_sha256"] == revision && g["graph_sha256"] == graph_hash
        && p["graph_sha256"] == graph_hash, "source report identity mismatch");
    ensure!(g["graph"]["schema"] == "dkr.semantic.dependency.graph.v1"
        && g["graph"]["target_cc"] == cc, "invalid graph target");
    let mut rows = BTreeMap::new();
    let mut master = Vec::new();
    for row in array(i,"profiles")? {
        let id = identity(row)?;
        ensure!(id.target_cc == cc && rows.insert(id,row).is_none(), "mixed or duplicate source identity");
        master.push(serde_json::from_value::<ProfileMetadata>(row.clone())?);
    }
    ensure!(master.len() == if cc == 61 {4542} else {3835}, "source master count drift");
    let mut dependencies = Vec::new();
    let mut owners = IdentitySet::new();
    let mut conditional = IdentitySet::new();
    for rule in array(&g["graph"],"rules")? {
        let id = identity(&rule["owner"])?;
        ensure!(rows.contains_key(&id) && owners.insert(id.clone()), "invalid graph owner");
        if !array(rule,"choices")?.is_empty() {
            conditional.insert(id);
            continue;
        }
        let requires = project_selectors(&rows,cc,array(rule,"requires")?)?;
        dependencies.push(ProfileDependency { profile:id, requires });
    }
    ensure!(owners.len() == if cc == 61 {2427} else {1637}, "source graph owner count drift");
    let models = array(projection,"models")?;
    ensure!(!models.is_empty(), "no model projection");
    for model in models {
        let report = &model["projections"][key.as_str()];
        ensure!(report["coverage"] == "partial" && report["scenario"]["hypothetical"] == true
            && report["deployable_descriptor_emitted"] == false, "not a partial model projection");
        let roots = project_selectors(&rows, cc, array(report,"selectors")?)?;
        let seeds = requirement_ids(&roots,cc)?;
        let expected = requirement_ids(&serde_json::from_value::<Vec<OperationRequirement>>(report["requirements"].clone())?,cc)?;
        ensure!(report["seed_profiles"].as_u64() == Some(seeds.len() as u64)
            && report["selected_profiles"].as_u64() == Some(expected.len() as u64)
            && seeds.is_subset(&expected), "projection count or root mismatch");
        let descriptor = ModelCapabilityDescriptor {
            schema: CAPABILITY_SCHEMA.into(), model: string(&model["geometry"],"architecture")?.into(),
            device_cc: cc, catalog_revision: revision.clone(),
            components: vec![CapabilityComponent { id:"target".into(), role:"target".into(),
                metadata_sha256:string(model,"config_sha256")?.into(), facts:BTreeMap::new(),
                requirements:roots, unresolved:vec!["effective_model_not_observed".into()] }],
            request_modes:vec!["source_preview".into()], request_requirements:vec![],
            unresolved:vec!["partial_source_projection".into()], coverage:Coverage::Partial,
        };
        let plan = resolve_model_scope(&descriptor,&master,&dependencies)?;
        let selected: IdentitySet = plan.selection.profiles.iter().cloned().collect();
        ensure!(selected.is_disjoint(&conditional),"conditional dependency reached: explicit invocation facts required");
        ensure!(selected.iter().all(|id| rows.get(id).is_some_and(|r| r["classification"] != "producer_only")),
            "producer-only profile reached");
        ensure!(selected == expected, "Rust resolver differs from D.4C.2 oracle");
        ensure!(plan.materialization_selection().is_err(), "partial preview became deployable");
        // Exercise the real resolver's missing-required-implementation refusal
        // using a profile added by the dependency closure, not a seed.
        let mut missing_dependency_rejected = false;
        if let Some(missing) = selected.difference(&seeds).next() {
            let reduced: Vec<_> = master.iter().filter(|r| !(r.operation == missing.operation &&
                r.implementation_id == missing.implementation_id && r.target_cc == missing.target_cc)).cloned().collect();
            // The test must remove any dependency owned by the removed row,
            // so that rejection comes from a missing required destination.
            let reduced_deps: Vec<_> = dependencies.iter().filter(|r| &r.profile != missing).cloned().collect();
            let err = resolve_model_scope(&descriptor,&reduced,&reduced_deps)
                .err().context("missing dependency unexpectedly admitted")?;
            let message = format!("{err:#}");
            ensure!(message.contains("no compatible profile") || message.contains("required implementation unavailable")
                || message.contains("requirement selected no compatible profile"), "unexpected missing dependency refusal: {message}");
            missing_dependency_rejected = true;
        }
        println!("DKR_R126_D4D0_SOURCE_PREVIEW=PASS architecture={} cc={} master={} seeds={} selected={} added={} conditional_reached=false missing_dependency_rejected={} coverage=partial deployable=false",
            descriptor.model,cc,master.len(),seeds.len(),selected.len(),selected.len()-seeds.len(),missing_dependency_rejected);
    }
    Ok(())
}

fn main()->Result<()>{
    let mut args:Vec<_>=std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|x| x == "--source-preview") {
        ensure!(args.len()==5,"usage: dkr_model_scope_resolve --source-preview D4A_JSON D4B4_JSON D4C2_JSON CC");
        let index:Value=read_json(Path::new(&args[1]),256*1024*1024)?;
        let graph:Value=read_json(Path::new(&args[2]),256*1024*1024)?;
        let projection:Value=read_json(Path::new(&args[3]),32*1024*1024)?;
        let cc:u32=args[4].to_str().context("invalid target")?.parse()?;
        return source_preview(&index,&graph,&projection,cc);
    }
    let bound=args.first().is_some_and(|x| x == "--bound");
    if bound { args.remove(0); }
    ensure!(args.len()==4,"usage: dkr_model_scope_resolve [--bound] DESCRIPTOR INVENTORY DEPENDENCIES SELECTION_OUT");
    let descriptor:ModelCapabilityDescriptor=read_json(Path::new(&args[0]),8*1024*1024)?;
    let inventory:MasterInventory=read_json(Path::new(&args[1]),256*1024*1024)?;
    ensure!(inventory.schema=="DKR-MASTER-INVENTORY-V1","invalid inventory schema");
    if bound || inventory.catalog_revision.is_some() || inventory.device_cc.is_some() {
        validate_bound(&descriptor,&inventory)?;
    }
    let dependencies:Vec<ProfileDependency>=read_json(Path::new(&args[2]),32*1024*1024)?;
    let plan=resolve_model_scope(&descriptor,&inventory.profiles,&dependencies)?;
    let selection=plan.materialization_selection()?;
    let mut file=OpenOptions::new().write(true).create_new(true).open(Path::new(&args[3]))?;
    serde_json::to_writer_pretty(&mut file,selection)?;
    file.write_all(b"\n")?;
    println!("DKR_R126_CAPABILITY_RESOLUTION=COMPLETE profiles={} producer_coverage=DECLARED model_coverage=UNPROVEN bound={}",selection.profiles.len(),bound || inventory.catalog_revision.is_some());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bound_master_rejects_stale_revision_and_mixed_target() -> Result<()> {
        let d:ModelCapabilityDescriptor=serde_json::from_value(serde_json::json!({
            "schema":"DKR-MODEL-CAPABILITIES-V1","model":"fixture","device_cc":61,
            "catalog_revision":"a".repeat(64),"components":[],"request_modes":[],
            "request_requirements":[],"unresolved":[],"coverage":"partial"
        }))?;
        let mut inventory=MasterInventory{schema:"DKR-MASTER-INVENTORY-V1".into(),
            profiles:vec![ProfileMetadata{operation:"op".into(),implementation_id:"impl".into(),
                target_cc:61,min_cc:61,max_cc:61}],
            catalog_revision:Some("a".repeat(64)),device_cc:Some(61)};
        validate_bound(&d,&inventory)?;
        inventory.catalog_revision=Some("b".repeat(64));
        assert!(validate_bound(&d,&inventory).is_err());
        inventory.catalog_revision=Some("a".repeat(64));
        inventory.profiles[0].target_cc=80;
        assert!(validate_bound(&d,&inventory).is_err());
        inventory.profiles[0].target_cc=61;
        inventory.device_cc=None;
        assert!(validate_bound(&d,&inventory).is_err());
        Ok(())
    }
}
