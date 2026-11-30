//! Resolve a metadata-only descriptor to an exact offline catalogue selection.
use anyhow::{ensure, Context, Result};
use mistralrs_kernel_runtime::model_scope::{resolve_model_scope, ModelCapabilityDescriptor, ProfileDependency, ProfileMetadata};
use serde::Deserialize;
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
fn main()->Result<()>{
    let mut args:Vec<_>=std::env::args_os().skip(1).collect();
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
