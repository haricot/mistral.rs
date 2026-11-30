#!/usr/bin/env python3
"""Cumulative source budget and exact identity coverage, never native qualification."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2b_consolidate as physical
import dkr_r126_s9c3a2c_scope as scope

ROOT=Path(__file__).resolve().parents[1]
SCHEMA="dkr.r126.s9c3a2d1.source.v1"
LIMITS=dict(logical=4096,physical=512,per_shard=64,manifest_bytes=262144,
            image_bytes=33554432,arguments=32,depth=8,master_metadata=262144)
BASELINE={61:dict(logical=4542,raw=574,consolidated=191,excluded=2,max_active=2272,negative=13),
          80:dict(logical=3835,raw=549,consolidated=166,excluded=8,max_active=1919,negative=12)}
require=inventory.require
identity=inventory.identity

def canonical(x):
    return scope.canonical(x)

def gates(builder):
    # Independently extract the actual early builder exclusions, rather than
    # deriving the exclusion ledger from the source audit's Python constants.
    loop=builder.split("for pkg in PACKAGES.iter().filter",1)[1].split("let dir = sources.join(pkg.name);",1)[0]
    groups=re.findall(r'if matches!\(pkg\.name,\s*(.*?)\)\s*&&\s*cc\s*!=\s*61\s*\{',loop,re.S)
    min80=re.findall(r'if pkg\.name\s*==\s*"([^"]+)"\s*&&\s*cc\s*<\s*80\s*\{',loop)
    require(len(groups)==1 and len(min80)==2 and loop.count("continue;")==3,
            "architecture gate structure changed; review required")
    only61=set(re.findall(r'"([^"]+)"',groups[0]))
    require(only61==inventory.SM61_ONLY and set(min80)==inventory.SM80_MIN,"builder/source gate drift")
    return {61:set(min80),80:only61}

def source_ledger(target,cc,registered,excluded,lim):
    families={f["family"]:f for f in target["families"]}
    require(len(families)==len(target["families"]) and set(families)==registered,"family ledger incomplete")
    rows={}
    owner={}
    manifests=Counter()
    images=defaultdict(set)
    operations=defaultdict(set)
    for record in target["inventory"]:
        name=record["family"]
        require(name in families and name not in excluded,"excluded or unknown family emitted profile")
        manifests[name]+=1
        images[name].add(record["image"])
        inventory.check_rows(record["rows"],cc,lim)
        for row in record["rows"]:
            key=identity(row)
            require(key not in rows,"duplicate source identity")
            rows[key]=row
            owner[key]=name
            operations[name].add(key[0])
    counts=Counter(owner.values())
    for name,f in families.items():
        require(f["logical"]==counts[name] and f["physical"]==manifests[name],"family totals drift: "+name)
        if name in excluded:
            require(f["status"]=="excluded_by_builder_architecture_gate" and not counts[name],"excluded family active")
        else:
            require(f["status"]=="planned" and counts[name]>0 and f["compile_inputs"]==len(images[name]),"planned family missing: "+name)
    require(len(rows)==target["logical_profiles"] and sum(manifests.values())==target["physical_manifests"],
            "master totals drift")
    return families,rows,owner,manifests,images,operations

def semantic_source(row):
    # Only the synthetic image digests and optional pairing fields differ.
    return {k:v for k,v in row.items() if k not in ("sha256","cubin_artifact","cubin_sha256")}

def compare_tree(root,cc,lim,expected,owner,paired):
    records,rows=physical.scan(root,cc,lim)
    require(set(rows)==set(expected),"materialized identity set differs from source plans")
    counts=Counter()
    per_family=Counter()
    sizes=[]
    depths=[]
    max_shard=0
    for item in records:
        name=item["path"].parts[0]
        per_family[name]+=1
        sizes.append(len(item["blob"]))
        depths.append(len(item["path"].parts)-1)
        max_shard=max(max_shard,len(item["rows"]))
        for row in item["rows"]:
            key=identity(row)
            require(owner[key]==name,"profile moved across families")
            require(semantic_source(row)==semantic_source(expected[key]),"source ABI row drift: "+str(key))
            require(bool(row.get("cubin_artifact"))==paired,"image pairing drift")
            counts[name]+=1
    require(max(sizes)<=lim["manifest_bytes"] and max(depths)<=lim["depth"] and max_shard<=lim["per_shard"],
            "physical manifest bounds")
    return dict(rows=rows,physical=len(records),per_family=per_family,counts=counts,
                max_manifest_bytes=max(sizes),max_depth=max(depths),max_profiles_per_manifest=max_shard)

def coverage(cases,expected,owner,lim):
    union=set()
    by_family=defaultdict(set)
    stats=[]
    seen_labels=set()
    for case in cases:
        keys=[identity(r) for r in case["selected_identities"]]
        unique=set(keys)
        require(case["model"] not in seen_labels,"duplicate scope fixture label")
        seen_labels.add(case["model"])
        require(len(unique)==len(keys)==case["active_profiles"] and unique and unique<=set(expected),
                "scope identity evidence mismatch")
        require(len(unique)<=lim["logical"] and 0<case["active_manifests"]<=lim["physical"],
                "scope budget exceeded")
        receipt=case["scope_receipt"]
        require(receipt["profile_count"]==len(keys) and receipt["device_cc"]==case["device_cc"]
                and receipt["schema"]=="DKR-ACTIVE-SCOPE-V1","scope receipt evidence mismatch")
        require(case["independent_oracle_match"] and case["verified_image_hashes"]
                and not case["coverage_qualified"] and not case["selection_complete_for_model"]
                and not case["runtime_abi_qualified"],"scope qualification evidence drift")
        union.update(unique)
        for key in unique:
            by_family[owner[key]].add(key)
        stats.append(dict(model=case["model"],logical=len(keys),physical=case["active_manifests"],
                          logical_headroom=lim["logical"]-len(keys),
                          physical_headroom=lim["physical"]-case["active_manifests"],
                          scope_id=receipt["scope_id"],selection_sha256=case["selection_sha256"]))
    require(union==set(expected),"fixture union incomplete")
    return by_family,stats

def reconcile_target(root,cc,prior,scoped,registered,excluded,lim):
    want=BASELINE[cc]
    target=prior["targets"][str(cc)]
    family,expected,owner,old_counts,images,ops=source_ledger(target,cc,registered,excluded,lim)
    require(len(expected)==want["logical"] and len(excluded)==want["excluded"],"logical/exclusion baseline drift")
    require(target["physical_manifests"]==want["raw"] and target["proposed_physical_manifests"]==want["consolidated"],
            "physical baseline drift")
    savings=Counter()
    for candidate in target["candidates"]:
        name=candidate["family"]
        require(name in registered-excluded and candidate["savings"]>0
                and candidate["savings"]==len(candidate["old_manifests"])-len(candidate["proposed_shards"]),
                "invalid consolidation candidate")
        savings[name]+=candidate["savings"]
    require(sum(savings.values())==383,"projection savings drift")
    modes={}
    with tempfile.TemporaryDirectory(prefix="dkr-cumulative-budget-") as tmp:
        tmp=Path(tmp)
        for paired in (False,True):
            mode="paired" if paired else "ptx_only"
            raw=tmp/(mode+"-raw")
            dest=tmp/(mode+"-master")
            physical.synthetic_tree(target,raw,cc,lim,paired)
            before=compare_tree(raw,cc,lim,expected,owner,paired)
            result=physical.consolidate(raw,dest,cc,lim)
            after=compare_tree(dest,cc,lim,expected,owner,paired)
            require(before["rows"]==after["rows"],"consolidation changed exact rows")
            require(before["per_family"]==old_counts,"raw physical family ledger drift")
            require(all(after["per_family"][name]==old_counts[name]-savings[name] for name in registered),
                    "actual per-family consolidation differs from projection")
            require((before["physical"],after["physical"])==(want["raw"],want["consolidated"])
                    and result["savings"]==383,"consolidation total drift")
            again=physical.consolidate(dest,tmp/(mode+"-again"),cc,lim)
            require(again["savings"]==0 and again["physical_after"]==want["consolidated"],"idempotence drift")
            if paired:
                _,_,_,bound=scope.master(dest,cc,lim)
                require(bound["catalog_revision"]==scoped["master_revision"],"scope audit used different master")
            modes[mode]={k:v for k,v in after.items() if k not in ("rows","per_family","counts")}
            modes[mode].update(physical_before=before["physical"],savings=383,idempotent=True)
    require(all(c["catalog_revision"]==scoped["master_revision"] and c["device_cc"]==cc
                and c["master_profiles"]==len(expected) and c["master_manifests"]==want["consolidated"]
                for c in scoped["cases"]),"scope master binding drift")
    by_family,stats=coverage(scoped["cases"],expected,owner,lim)
    require(len(stats)==3 and scoped["covered_profiles"]==len(expected)
            and max(s["logical"] for s in stats)==want["max_active"]
            and scoped["negative_cases"]==want["negative"],"scope fixture baseline drift")
    logical=Counter(owner.values())
    ledger=[]
    for name in sorted(registered):
        f=family[name]
        require(len(by_family[name])==logical[name],"family fixture coverage incomplete: "+name)
        ledger.append(dict(family=name,status=f["status"],logical=logical[name],physical_before=old_counts[name],
            physical_after=old_counts[name]-savings[name],physical_savings=savings[name],
            source_compile_inputs=len(images[name]),operations=sorted(ops[name]),fixture_covered=len(by_family[name]),
            source_sha256=f["source_sha256"],planner_sha256=f["planner_sha256"]))
    require(sum(x["logical"] for x in ledger)==len(expected)
            and sum(x["physical_after"] for x in ledger)==want["consolidated"],"cumulative ledger mismatch")
    max_args=max(len(r["arguments"]) for r in expected.values())
    require(max_args<=lim["arguments"],"argument bound")
    result=dict(cc=cc,registered_families=len(registered),planned_families=len(registered-excluded),
        excluded_families=sorted(excluded),logical=len(expected),physical_before=want["raw"],
        physical_after=want["consolidated"],physical_savings=383,
        master_metadata_headroom=lim["master_metadata"]-len(expected),
        whole_master_logical_headroom=lim["logical"]-len(expected),
        master_physical_headroom=lim["physical"]-want["consolidated"],
        max_arguments=max_args,operation_count=len({k[0] for k in expected}),
        source_compile_inputs=sum(len(v) for v in images.values()),
        source_profile_rows_sha256=inventory.sha(canonical([semantic_source(expected[k]) for k in sorted(expected)])),
        fixture_covered=len(expected),max_active_logical=max(s["logical"] for s in stats),
        max_active_physical=max(s["physical"] for s in stats),fixture_negative_cases=want["negative"],
        scopes=stats,materialized_modes=modes,families=ledger,
        identity_set_sha256=inventory.sha(canonical(sorted(expected))),
        master_revision=scoped["master_revision"])
    print(f"DKR_R126_S9C3A2D1_TARGET cc={cc} families={result['planned_families']} excluded={len(excluded)} logical={result['logical']} physical={result['physical_after']} savings=383 fixture_covered={result['fixture_covered']} max_active={result['max_active_logical']} max_active_physical={result['max_active_physical']} max_args={max_args}",flush=True)
    return result

def audit(root):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    lim=inventory.limits(root)
    require(lim==LIMITS,"runtime budget constants changed")
    builder=(root/inventory.BUILDER).read_text()
    registered={n for n,_,_ in inventory.registry(builder)}
    require(len(registered)==82,"registry baseline drift")
    excluded=gates(builder)
    prior=inventory.audit(root)
    require(prior["source_head"]==head and all(prior[k]==v for k,v in snap.items())
            and prior["limits"]==lim and prior["registered_families"]==82
            and not prior["unregistered_tracked_stampers"],"inventory provenance mismatch")
    residual=prior["residual_source"]
    require(residual["custom_remaining"]==0 and residual["vendor_pending_link"]==residual["review_remaining"]==2
            and set(residual["symbols"])=={"cudaProfilerStart","cudaProfilerStop"},"residual source drift")
    require(prior["prior_projection"]==dict(logical=4542,physical_upper=574),"cumulative projection drift")
    scoped=scope.source_audit(root,prior=prior)
    require(scoped["source_head"]==head and all(scoped[k]==v for k,v in snap.items())
            and scoped["synthetic_artifacts"] and not scoped["native_resolver_executed"]
            and not scoped["real_model_coverage_proven"],"scope evidence provenance mismatch")
    results={str(cc):reconcile_target(root,cc,prior,scoped["targets"][str(cc)],registered,excluded[cc],lim)
             for cc in (61,80)}
    require((registered-excluded[61])|(registered-excluded[80])==registered,"registered family never planned")
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),
            "source changed during cumulative audit")
    return dict(schema=SCHEMA,source_head=head,**snap,limits=lim,registered_families=82,
        targets=results,residual_source=residual,source_inventory_covered=True,fixture_identity_covered=True,
        compilation=False,synthetic_artifacts=True,native_resolver_executed=False,native_verified=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,link_qualified=False,
        numeric_qualified=False,graph_qualified=False,full_closure=False)

def self_test():
    key=("fixture.op","fixture.impl",61)
    expected={key:{}}
    owner={key:"demo"}
    case=dict(model="fixture",device_cc=61,selected_identities=[scope.ident(key)],
        active_profiles=1,active_manifests=1,scope_receipt=dict(profile_count=1,device_cc=61,
            schema="DKR-ACTIVE-SCOPE-V1",scope_id="a"*64),selection_sha256="b"*64,
        independent_oracle_match=True,verified_image_hashes=True,coverage_qualified=False,
        selection_complete_for_model=False,runtime_abi_qualified=False)
    require(coverage([case],expected,owner,LIMITS)[0]["demo"]=={key},"positive fixture")
    bad=[[],[dict(case,active_profiles=2)],[dict(case,active_manifests=513)],
         [dict(case,selected_identities=[scope.ident(("wrong","impl",61))])],
         [dict(case,coverage_qualified=True)],[case,case]]
    for cases in bad:
        try:
            coverage(cases,expected,owner,LIMITS)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid cumulative evidence accepted")
    print("DKR_R126_S9C3A2D1_SELF_TEST=PASS negative_cases=6")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(r,f,indent=2,sort_keys=True)
            f.write("\n")
    print("DKR_R126_S9C3A2D1_SOURCE=COMPLETE registered_families=82 custom_remaining=0 vendor_pending_link=2 source_inventory_covered=true fixture_identity_covered=true compilation=false native_verified=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")
if __name__=="__main__":
    main()
