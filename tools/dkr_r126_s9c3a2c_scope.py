#!/usr/bin/env python3
"""Bind a consolidated master to the existing Rust resolver and scope packager.

The source gate exercises real inventory identities with synthetic images and
explicit fixture requirements. It never asserts model reachability.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile
import dkr_r126_model_catalog_scope as scope
import dkr_r126_s9c3a2b_consolidate as physical
from dkr_r126_s9c3a2a_audit import audit as previous, limits, source_snapshot, git

ROOT=Path(__file__).resolve().parents[1]
CAP="DKR-MODEL-CAPABILITIES-V1"
BOUND="DKR-MASTER-INVENTORY-V1"
FIELDS=("operation","implementation_id","target_cc")
def require(ok,msg):
    if not ok:
        raise ValueError(msg)
def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def ident(key):
    return dict(zip(FIELDS,key))
def req(op,ids=None):
    return dict(operation=op,implementations=ids)

def master(root,cc,lim):
    # All images (including unselected ones) must match their manifest hashes.
    # This is not native ABI or link qualification.
    physical.scan(root,cc,lim)
    base,records,manifests=scope.inventory(root)
    require(len(manifests)<=lim["physical"],"master must be physically consolidated")
    require(not (base/scope.SCOPE_FILENAME).exists(),"active scope cannot be a master")
    rows=[dict(**ident(k),min_cc=v[1]["min_cc"],max_cc=v[1]["max_cc"])
          for k,v in sorted(records.items())]
    # Bind to complete semantic rows and physical manifest bytes, not a label.
    fingerprint=dict(schema="DKR-MASTER-CONTENT-V1",device_cc=cc,
        manifests=[[p.relative_to(base).as_posix(),scope.sha(v[0])] for p,v in sorted(manifests.items())],
        rows=[scope.manifest_row(v[1]) for k,v in sorted(records.items())])
    revision=scope.sha(canonical(fingerprint))
    inventory=dict(schema=BOUND,catalog_revision=revision,device_cc=cc,profiles=rows,
                   manifest_count=len(manifests),runtime_verified=False)
    return base,records,manifests,inventory

def oracle(descriptor,dependencies,inventory,limit=4096):
    """Independent set fixed point; Rust queue resolver remains authoritative."""
    require(descriptor["schema"]==CAP and descriptor["catalog_revision"]==inventory["catalog_revision"],
            "descriptor master revision mismatch")
    cc=descriptor["device_cc"]
    require(type(cc) is int and cc==inventory["device_cc"],"descriptor target mismatch")
    require(descriptor["coverage"]=="declared_complete" and not descriptor["unresolved"]
            and descriptor["request_modes"] and descriptor["components"]
            and any(c["role"]=="target" for c in descriptor["components"])
            and all(not c["unresolved"] for c in descriptor["components"]),
            "partial or unresolved descriptor")
    all_rows={scope.identity(p):p for p in inventory["profiles"]}
    require(len(all_rows)==len(inventory["profiles"]),"duplicate master identity")
    compatible={k for k,p in all_rows.items() if p["min_cc"]<=cc<=p["max_cc"]}
    by_op=defaultdict(set)
    for k in compatible:
        by_op[k[0]].add(k)
    deps={}
    for rule in dependencies:
        key=scope.identity(rule["profile"])
        require(key in all_rows and key not in deps,"invalid dependency owner")
        deps[key]=rule["requires"]
    def expand(r):
        require(set(r)=={"operation","implementations"},"invalid requirement fields")
        pool=by_op[r["operation"]]
        ids=r["implementations"]
        if ids is not None:
            require(isinstance(ids,list) and ids and len(ids)==len(set(ids)),"invalid exact requirement")
            pool={k for k in pool if k[1] in ids}
            require({k[1] for k in pool}==set(ids),"required implementation unavailable")
        require(bool(pool),"required operation unavailable")
        return pool
    selected=set()
    for r in descriptor["request_requirements"]+[r for c in descriptor["components"] for r in c["requirements"]]:
        selected.update(expand(r))
    while True:
        closure=selected.union(*(expand(r) for k in selected for r in deps.get(k,[])))
        require(0<len(closure)<=limit,"active logical profile bound")
        if closure==selected:
            break
        selected=closure
    return dict(schema=scope.SELECTION,model=descriptor["model"],device_cc=cc,
                profiles=[ident(k) for k in sorted(selected)])

def materialize(base,records,manifests,inventory,descriptor,dependencies,spec,destination,lim):
    require(not destination.exists() and not destination.is_symlink(),"active destination must be fresh")
    expected=oracle(descriptor,dependencies,inventory,lim["logical"])
    require(spec==expected,"resolver differs from independent oracle")
    grouped=scope.selection(spec,records,manifests,(lim["logical"],lim["physical"]))
    result,images=scope.report(base,records,manifests,spec,grouped)
    destination=destination.resolve()
    require(not destination.is_relative_to(base) and not base.is_relative_to(destination),"active output overlaps master")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dkr-bound-scope-",dir=destination.parent) as tmp:
        stage=Path(tmp)/"active"
        scope.materialize(base,stage,grouped,manifests,images,spec["device_cc"])
        _,active,active_manifests=scope.inventory(stage)
        keys=set().union(*grouped.values())
        require(set(active)==keys and len(active_manifests)==len(grouped),"active identity set mismatch")
        require(all(active[k][1]==records[k][1] for k in keys),"materialized ABI row drift")
        for path,selected in grouped.items():
            data,_=scope.selected_bytes(path,selected,manifests)
            require(scope.read(stage/path.relative_to(base),scope.MAX_MANIFEST)==data,"active manifest bytes mismatch")
        receipt=scope.decode(scope.read(stage/scope.SCOPE_FILENAME,16384))
        regrouped=scope.selection(spec,active,active_manifests)
        actual,_=scope.report(stage,active,active_manifests,spec,regrouped)
        require(actual["scope_receipt"]==receipt==result["scope_receipt"],"active canonical receipt mismatch")
        # Detect master drift even in an unselected row prior to publication.
        require(master(base,spec["device_cc"],lim)[3]==inventory,"master changed during materialization")
        require(not destination.exists() and not destination.is_symlink(),"active output appeared")
        stage.rename(destination)
    return dict(**result,catalog_revision=inventory["catalog_revision"],
                descriptor_sha256=scope.sha(canonical(descriptor)),
                dependencies_sha256=scope.sha(canonical(dependencies)),
                independent_oracle_match=True,coverage_qualified=False)

def descriptor_for(inventory,requirements,label,request=None):
    return dict(schema=CAP,model=label,device_cc=inventory["device_cc"],
        catalog_revision=inventory["catalog_revision"],
        components=[dict(id="target",role="target",metadata_sha256=scope.sha(canonical(requirements)),
                         facts={"fixture":True},requirements=requirements,unresolved=[])],
        request_modes=["fixture"],request_requirements=request or [],unresolved=[],coverage="declared_complete")

def scenarios(inventory):
    # Deterministically distribute whole operations across two fixture scopes.
    # These are not Qwen/LFM3/MoE descriptors or a runtime policy.
    by_op=defaultdict(list)
    for p in inventory["profiles"]:
        by_op[p["operation"]].append(scope.identity(p))
    bins=[[],[]]
    counts=[0,0]
    for op,keys in sorted(by_op.items(),key=lambda x:(-len(x[1]),x[0])):
        i=min(range(2),key=lambda j:counts[j])
        bins[i].append(req(op))
        counts[i]+=len(keys)
    require(all(bins),"fixture needs at least two operations")
    a=sorted(by_op[bins[0][0]["operation"]])[0]
    b=sorted(by_op[bins[1][0]["operation"]])[0]
    deps=[dict(profile=ident(a),requires=[req(b[0],[b[1]])]),
          dict(profile=ident(b),requires=[req(a[0],[a[1]])])]
    cases=[(descriptor_for(inventory,rs,f"fixture-partition-{i}"),deps)
           for i,rs in enumerate(bins)]
    # An explicit target/draft/request union with exact implementation filters
    # crosses both partitions through a dependency cycle.
    d=descriptor_for(inventory,[req(a[0],[a[1]])],"fixture-union",[req(b[0],[b[1]])])
    d["components"].append(dict(id="draft",role="draft",metadata_sha256="1"*64,
        facts={"fixture":True},requirements=[req(b[0],[b[1]])],unresolved=[]))
    cases.append((d,deps))
    return cases

def native_resolve(resolver,descriptor,dependencies,inventory,expected):
    with tempfile.TemporaryDirectory(prefix="dkr-bound-resolver-") as tmp:
        tmp=Path(tmp)
        for name,obj in (("inventory",inventory),("descriptor",descriptor),("dependencies",dependencies)):
            (tmp/(name+".json")).write_bytes(canonical(obj))
        subprocess.run([str(resolver.resolve(strict=True)),"--bound",str(tmp/"descriptor.json"),
            str(tmp/"inventory.json"),str(tmp/"dependencies.json"),str(tmp/"selection.json")],check=True)
        spec=scope.decode(scope.read(tmp/"selection.json",scope.MAX_SELECTION_BYTES))
        require(spec==expected,"Rust selection differs from oracle")
        return spec

def source_audit(root,resolver=None,prior=None):
    snap=source_snapshot(root)
    head=git(root,"rev-parse","HEAD")
    if prior is None:
        prior=previous(root)
    require(prior["source_head"]==head and all(prior[k]==v for k,v in snap.items())
            and prior["limits"]==limits(root) and prior["compilation"] is False
            and prior["registered_families"]==82 and not prior["unregistered_tracked_stampers"],
            "prior source mismatch")
    lim=prior["limits"]
    reports={}
    for cc,want in physical.BASELINE.items():
        target=prior["targets"][str(cc)]
        with tempfile.TemporaryDirectory(prefix="dkr-bound-scope-source-") as tmp:
            tmp=Path(tmp)
            raw=tmp/"raw"
            consolidated=tmp/"master"
            physical.synthetic_tree(target,raw,cc,lim,True)
            result=physical.consolidate(raw,consolidated,cc,lim)
            require((result["logical"],result["physical_before"],result["physical_after"])==want,"physical baseline drift")
            base,records,manifests,inventory=master(consolidated,cc,lim)
            covered=set()
            cases=[]
            for i,(descriptor,deps) in enumerate(scenarios(inventory)):
                spec=oracle(descriptor,deps,inventory,lim["logical"])
                if resolver is not None:
                    spec=native_resolve(resolver,descriptor,deps,inventory,spec)
                r=materialize(base,records,manifests,inventory,descriptor,deps,spec,tmp/f"active-{i}",lim)
                covered.update(scope.identity(p) for p in spec["profiles"])
                cases.append(dict(**r,selected_identities=spec["profiles"]))
            require(covered==set(records),"fixture union does not cover master")
            failures=0
            d,deps=scenarios(inventory)[0]
            def reject(fn):
                nonlocal failures
                try:
                    fn()
                except ValueError:
                    failures+=1
                else:
                    raise AssertionError("invalid scope accepted")
            reject(lambda:oracle(dict(d,catalog_revision="0"*64),deps,inventory))
            reject(lambda:oracle(dict(d,coverage="partial"),deps,inventory))
            reject(lambda:oracle(dict(d,device_cc=75),deps,inventory))
            reject(lambda:oracle(dict(d,request_requirements=[req("missing.operation")]),deps,inventory))
            reject(lambda:oracle(d,deps+[deps[0]],inventory))
            reject(lambda:oracle(d,deps,inventory,1))
            real_op=inventory["profiles"][0]["operation"]
            reject(lambda:oracle(dict(d,request_requirements=[req(real_op,["missing.impl"])]),deps,inventory))
            reject(lambda:oracle(d,deps+[dict(profile=ident(("missing.op","missing.impl",cc)),requires=[])],inventory))
            reject(lambda:oracle(dict(d,unresolved=["unknown.quantization"]),deps,inventory))
            spec=oracle(d,deps,inventory)
            reject(lambda:materialize(base,records,manifests,inventory,d,deps,
                    dict(spec,profiles=spec["profiles"][:-1]),tmp/"bad-selection",lim))
            require(not (tmp/"bad-selection").exists(),"bad selection published")
            # Modify an unselected manifest row with a valid alternative block.
            # The old descriptor must not bind to the new revision even when the
            # modified row would never be copied into this active scope.
            unselected=set(records)-{scope.identity(p) for p in spec["profiles"]}
            require(unselected,"fixture has no excluded profiles")
            key=min(unselected)
            path=records[key][0]
            raw_manifest=path.read_bytes()
            value=scope.decode(raw_manifest)
            rows=value["profiles"] if value["schema"]==scope.SHARD else [value]
            row=next(r for r in rows if scope.identity(r)==key)
            row["block"]=[64,1,1] if row["block"]!=[64,1,1] else [32,1,1]
            path.write_bytes(canonical(value))
            try:
                changed=master(base,cc,lim)[3]
                require(changed["catalog_revision"]!=inventory["catalog_revision"],"master revision failed to detect drift")
                reject(lambda:oracle(d,deps,changed))
                reject(lambda:materialize(base,records,manifests,inventory,d,deps,spec,tmp/"stale",lim))
                require(not (tmp/"stale").exists(),"stale scope published")
            finally:
                path.write_bytes(raw_manifest)
            all_ops=sorted({p["operation"] for p in inventory["profiles"]})
            full=descriptor_for(inventory,[req(op) for op in all_ops],"fixture-full")
            if want[0]>lim["logical"]:
                reject(lambda:oracle(full,[],inventory,lim["logical"]))
            else:
                require(len(oracle(full,[],inventory,lim["logical"])["profiles"])==want[0],"full scope fit")
            reports[str(cc)]=dict(master_revision=inventory["catalog_revision"],master_profiles=want[0],
                master_manifests=want[2],covered_profiles=len(covered),cases=cases,negative_cases=failures)
            print(f"DKR_R126_S9C3A2C_TARGET cc={cc} master={want[0]} manifests={want[2]} fixture_scopes={len(cases)} union={len(covered)} max_active={max(r['active_profiles'] for r in cases)} negative_cases={failures} native_resolver_executed={str(resolver is not None).lower()}",flush=True)
    require(head==git(root,"rev-parse","HEAD") and snap==source_snapshot(root),"source changed during scope audit")
    return dict(schema="dkr.r126.s9c3a2c.source.v1",source_head=head,**snap,targets=reports,
                compilation=False,synthetic_artifacts=True,native_resolver_executed=resolver is not None,
                real_model_coverage_proven=False,link_qualified=False,full_closure=False)

def self_test():
    lim=limits(ROOT)
    def row(op,impl):
        return dict(schema=scope.MODULE,abi="dkr.typed.v1",operation=op,implementation_id=impl,
            target_cc=61,min_cc=61,max_cc=61,artifact="a.ptx",entry="fixture",block=[32,1,1],
            shared_mem_bytes=0,arguments=[dict(kind="scalar",name="n",dtype="u32")])
    target=dict(inventory=[dict(family="demo",image="one",rows=[row(op,impl)],
                           mode="synthetic_legacy_stamper")
                           for op,impl in (("fixture.a","a1"),("fixture.a","a2"),("fixture.b","b1"),("fixture.c","c1"))])
    with tempfile.TemporaryDirectory(prefix="dkr-scope-self-test-") as tmp:
        tmp=Path(tmp)
        raw=tmp/"raw"
        physical.synthetic_tree(target,raw,61,lim,True)
        physical.consolidate(raw,tmp/"master",61,lim)
        base,records,manifests,inventory=master(tmp/"master",61,lim)
        d=descriptor_for(inventory,[req("fixture.a",["a1"])],"fixture")
        deps=[dict(profile=ident(("fixture.a","a1",61)),requires=[req("fixture.b")]),
              dict(profile=ident(("fixture.b","b1",61)),requires=[req("fixture.a",["a1"])])]
        spec=oracle(d,deps,inventory)
        require({scope.identity(p) for p in spec["profiles"]}==
                {("fixture.a","a1",61),("fixture.b","b1",61)},"dependency closure/filter mismatch")
        result=materialize(base,records,manifests,inventory,d,deps,spec,tmp/"active",lim)
        require(result["active_profiles"]==2 and result["active_manifests"]==1,"partial shard fixture")
        failures=0
        for bad in (dict(d,coverage="partial"),dict(d,catalog_revision="0"*64),
                    dict(d,request_requirements=[req("fixture.a",["missing"])])):
            try:
                oracle(bad,deps,inventory)
            except ValueError:
                failures+=1
            else:
                raise AssertionError("invalid scope accepted")
        require(failures==3,"negative fixture count")
    print("DKR_R126_S9C3A2C_SELF_TEST=PASS negative_cases=3 dependency_cycle=true partial_shard=true")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--source-audit",action="store_true")
    modes.add_argument("--master-root",type=Path)
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--cc",type=int)
    p.add_argument("--inventory-out",type=Path)
    p.add_argument("--descriptor",type=Path)
    p.add_argument("--dependencies",type=Path)
    p.add_argument("--resolver",type=Path)
    p.add_argument("--materialize",type=Path)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.source_audit:
        result=source_audit(a.source_root.resolve(),a.resolver)
        print(f"DKR_R126_S9C3A2C_SOURCE=COMPLETE synthetic_artifacts=true compilation=false native_resolver_executed={str(a.resolver is not None).lower()} real_model_coverage_proven=false full_closure=false")
    else:
        require(a.cc is not None,"--cc required")
        lim=limits(a.source_root.resolve())
        base,records,manifests,inventory=master(a.master_root,a.cc,lim)
        if a.inventory_out:
            with a.inventory_out.open("x") as f:
                json.dump(inventory,f,indent=2);f.write("\n")
        if not a.materialize:
            require(a.inventory_out is not None,"inventory or materialization required")
            print("DKR_R126_BOUND_MASTER=COMPLETE revision="+inventory["catalog_revision"])
            return
        require(all((a.descriptor,a.dependencies,a.resolver)),"descriptor, dependencies and built Rust resolver required")
        descriptor=scope.decode(scope.read(a.descriptor,8*1024*1024))
        dependencies=scope.decode(scope.read(a.dependencies,32*1024*1024))
        expected=oracle(descriptor,dependencies,inventory,lim["logical"])
        spec=native_resolve(a.resolver,descriptor,dependencies,inventory,expected)
        result=materialize(base,records,manifests,inventory,descriptor,dependencies,spec,a.materialize,lim)
        result["native_resolver_executed"]=True
        print("DKR_R126_BOUND_SCOPE=STAGED real_model_coverage_proven=false")
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":
    main()
