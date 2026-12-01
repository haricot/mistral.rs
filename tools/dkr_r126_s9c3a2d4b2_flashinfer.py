#!/usr/bin/env python3
"""D.4B.2: source-reviewed FlashInfer split-KV dependency graph."""
import argparse
from collections import Counter
import copy
import itertools
import json
from pathlib import Path
import re
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b3_attention as attention
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d4a_selection as selection
import dkr_r126_s9c3a2d4b1_closure as closure

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
SCHEMA="dkr.r126.s9c3a2d4b2.flashinfer.v1"
PINS={
    "mistralrs-paged-attn/src/cuda/backend/flashinfer_decode_dynamic.rs":"76cacfacfd136c4565f990d6dd3e941a933752d8",
    "kernel-packages/cuda/flashinfer-decode/build.py":"4239eab685ff253ed642059ae2e91f3449203a72",
    "kernel-packages/cuda/flashinfer-merge/build.py":"305cd17afd267d67242704606efdd778c490e6ea",
}
PATTERN=re.compile(r"cuda\.flashinfer_decode\.(f16|bf16|f32)\.(plain|fp8)\.safe2\.(d(64|128|256|512)\.g(1|2|3|4|5|6|7|8|16)\.w([01])\.s([01])\.(direct|partition)\.v1)")
COUNTS={61:(860,1),80:(836,7)}

def validate_pins(root):
    selection.validate_scope(root)
    for path,sha in PINS.items():
        require(census.blob((root/path).read_bytes())==sha,"reviewed FlashInfer source changed: "+path)

def decode_facts(key):
    o,i=key
    m=PATTERN.fullmatch(i)
    require(m is not None,"invalid FlashInfer decode implementation: "+i)
    dt,cache,suffix,hd,g,w,s,mode=m.groups()
    require(o=="attention.flashinfer.decode."+suffix,"decode operation/implementation mismatch")
    return dt,cache,int(hd),int(g),int(w),int(s),mode

def decode_key(dt,cache,hd,g,w,s,mode):
    suffix=f"d{hd}.g{g}.w{w}.s{s}.{mode}.v1"
    return "attention.flashinfer.decode."+suffix,f"cuda.flashinfer_decode.{dt}.{cache}.safe2.{suffix}"

def merge_key(dt,hd):
    return f"attention.flashinfer.merge.d{hd}.v1",f"cuda.flashinfer_merge.{dt}.d{hd}.v1"

def arguments(row):
    args=row["arguments"]
    by_name={a["name"]:a for a in args}
    require(len(by_name)==len(args),"duplicate ABI argument")
    return by_name

def tensor(args,name,dt,rank,access,representation=None):
    a=args.get(name)
    require(a is not None and a["kind"]=="tensor" and a["dtype"]==dt and a["rank"]==rank
            and a["access"]==access and a.get("representation")==representation,"ABI tensor mismatch: "+name)

def scalar(args,name,dt):
    a=args.get(name)
    require(a is not None and a["kind"]=="scalar" and a["dtype"]==dt,"ABI scalar mismatch: "+name)

def validate_abi(row,dt,mode):
    a=arguments(row)
    tensor(a,"o_indptr","i32",1,"read")
    if mode=="direct":
        tensor(a,"output",dt,3,"write")
        require("partial" not in a and "lse" not in a,"direct route exposes split-KV state")
    elif mode=="partition":
        tensor(a,"partial",dt,3,"write","flashinfer.splitkv.partial.v1")
        tensor(a,"lse","f32",2,"write","flashinfer.splitkv.log2_lse.v1")
        require("output" not in a,"partition route exposes final output")
    else:
        require(mode=="merge" and set(a)=={"partial","lse","o_indptr","output","batch","heads"},"merge ABI shape")
        require([v["name"] for v in row["arguments"]]==["partial","lse","o_indptr","output","batch","heads"],"merge ABI order")
        tensor(a,"partial",dt,3,"read","flashinfer.splitkv.partial.v1")
        tensor(a,"lse","f32",2,"read","flashinfer.splitkv.log2_lse.v1")
        tensor(a,"output",dt,3,"write")
    for n in ("batch","heads"):scalar(a,n,"u32")

def build_graph(index,cc,evidence):
    require(cc in COUNTS,"unsupported target")
    d,m,q=attention.flash_contract(cc)
    dec={k for k,r in index.items() if r["family"]=="flashinfer-decode"}
    merges={k for k,r in index.items() if r["family"]=="flashinfer-merge"}
    require(dec==set(d) and merges==set(m),"FlashInfer identity inventory mismatch")
    require(len(merges)==12,"merge cardinality drift")
    require(evidence["flashinfer_quarantined_geometries"]==q,"quarantine evidence drift")
    for key in dec|merges:
        row=index[key]
        require(row["classification"]==selection.EXACT and row["target_cc"]==cc,"FlashInfer profile not exact or wrong target")
        block,shared=(d if key in dec else m)[key]
        require(row["block"]==block and row["shared_mem_bytes"]==shared,"FlashInfer geometry drift")
    pairs={}
    direct=set()
    for key in sorted(dec):
        dt,cache,hd,g,w,s,mode=decode_facts(key)
        validate_abi(index[key],dt,mode)
        if mode=="direct":
            direct.add(key)
            continue
        counterpart=decode_key(dt,cache,hd,g,w,s,"direct")
        require(counterpart in dec,"missing direct counterpart")
        dest=merge_key(dt,hd)
        require(dest in merges,"missing matching merge")
        validate_abi(index[dest],dt,"merge")
        pairs[key]=dest
    require(set(pairs.values())==merges,"unreferenced merge profile")
    require(len(pairs)==len(direct)==COUNTS[cc][0] and len(q)==COUNTS[cc][1],"safe2 count drift")
    actual={}
    for rel in evidence["flashinfer_partition_merge"]:
        require(set(rel)=={"partition","merge"},"invalid relation evidence")
        k,v=tuple(rel["partition"]),tuple(rel["merge"])
        require(k not in actual,"duplicate partition relation")
        actual[k]=v
    require(actual==pairs,"partition/merge semantic evidence mismatch")
    quarantine=set()
    for row in q:
        for w,s,mode in itertools.product(range(2),range(2),("direct","partition")):
            key=decode_key(row["dtype"],row["cache"],row["head"],row["group"],w,s,mode)
            require(key not in index,"quarantined geometry unexpectedly present")
            quarantine.add(key)
    require(len(quarantine)==8*len(q),"quarantine identity count")
    rules=[dict(owner=closure.identity(k,cc),requires=[closure.exact_selector(index,v)],choices=[])
           for k,v in sorted(pairs.items())]
    return closure.graph(cc,rules=rules),pairs,direct,merges,quarantine

def project_dependencies(oracle,pairs):
    # Only unconditional profile dependencies are exported. No descriptor,
    # active catalogue or runtime policy is installed.
    result=[]
    require(set(oracle.rules)==set(pairs),"dependency owner drift")
    for k,(mandatory,choices) in sorted(oracle.rules.items()):
        require(not choices and mandatory=={pairs[k]},"non-exact FlashInfer dependency")
        result.append(dict(profile=closure.identity(k,oracle.cc),requires=closure.requirements(mandatory)))
    return result

def validate_projection(deps,pairs,cc):
    seen={}
    for row in deps:
        require(set(row)=={"profile","requires"},"invalid Rust dependency shape")
        owner=row["profile"]
        require(set(owner)=={"operation","implementation_id","target_cc"} and owner["target_cc"]==cc,"invalid Rust owner target")
        k=owner["operation"],owner["implementation_id"]
        require(k not in seen and k in pairs,"invalid Rust dependency owner")
        v=pairs[k]
        require(row["requires"]==[dict(operation=v[0],implementations=[v[1]])],"invalid Rust dependency destination")
        seen[k]=v
    require(seen==pairs,"incomplete Rust dependency projection")

def target_report(t,cc,limit):
    index=closure.target_index(t)
    evidence=t["relation_evidence"]
    g,pairs,direct,merges,quarantine=build_graph(index,cc,evidence)
    oracle=closure.Oracle(index,cc,g,limit)
    deps=project_dependencies(oracle,pairs)
    validate_projection(deps,pairs,cc)
    def close(keys):
        out=oracle.close([closure.exact_selector(index,k) for k in sorted(keys)],{})
        return closure.keys_from_requirements(out["requirements"])
    for k in sorted(direct|merges):
        require(close({k})=={k},"direct/merge route acquired extra dependency")
    for k,v in sorted(pairs.items()):
        require(close({k})=={k,v},"partition closure mismatch")
    require(close(set(pairs))==set(pairs)|merges,"partition union mismatch")
    require(close(direct)==direct,"direct union acquired merge")
    all_decode=direct|set(pairs)
    all_flash=all_decode|merges
    require(close(all_decode)==all_flash,"FlashInfer full family closure mismatch")
    fanin=Counter(pairs.values())
    require(sum(fanin.values())==len(pairs) and min(fanin.values())>1,"merge sharing drift")
    # Prove every pair of owners sharing a merge by group-level union, without
    # enumerating quadratic pair combinations.
    for dest in sorted(merges):
        group={k for k,v in pairs.items() if v==dest}
        require(close(group)==group|{dest},"shared merge closure mismatch")
    negatives=0
    def reject(fn,reason=None):
        nonlocal negatives
        try:fn()
        except ValueError as exc:
            if reason:require(reason in str(exc),"wrong negative failure: "+str(exc))
            negatives+=1
        else:raise AssertionError("invalid FlashInfer fixture admitted")
    k=min(pairs);v=pairs[k]
    # Quarantined selectors must fail at the graph oracle, not merely be counted.
    for absent in sorted(quarantine):
        reject(lambda:oracle.close([dict(mode=selection.EXACT,family="flashinfer-decode",
                operation=absent[0],implementation_id=absent[1])],{}),"exact selector not admitted")
    reject(lambda:build_graph({p:r for p,r in index.items() if p!=v},cc,evidence),"identity inventory mismatch")
    reject(lambda:closure.Oracle({p:r for p,r in index.items() if p!=v},cc,g,limit),"exact selector not admitted")
    reject(lambda:closure.Oracle(index,cc,g,1).close([closure.exact_selector(index,k)],{}),"active logical profile bound")
    for field in ("partial","lse","o_indptr"):
        bad=copy.deepcopy(index[v])
        next(a for a in bad["arguments"] if a["name"]==field)["rank"]=99
        reject(lambda:build_graph({**index,v:bad},cc,evidence),"ABI tensor mismatch")
    bad=copy.deepcopy(index[k])
    next(a for a in bad["arguments"] if a["name"]=="partial")["representation"]="wrong"
    reject(lambda:build_graph({**index,k:bad},cc,evidence),"ABI tensor mismatch")
    bad=copy.deepcopy(index[k])
    next(a for a in bad["arguments"] if a["name"]=="lse")["access"]="read"
    reject(lambda:build_graph({**index,k:bad},cc,evidence),"ABI tensor mismatch")
    bad=copy.deepcopy(index[v]);bad["block"]=[1,1,1]
    reject(lambda:build_graph({**index,v:bad},cc,evidence),"geometry drift")
    wrong_dtype=next(m for m in sorted(merges) if m[0]==v[0] and m!=v)
    wrong_head=next(m for m in sorted(merges) if m[0]!=v[0] and m[1].split(".")[2]==v[1].split(".")[2])
    for wrong in (wrong_dtype,wrong_head):
        bad=copy.deepcopy(evidence)
        next(r for r in bad["flashinfer_partition_merge"] if tuple(r["partition"])==k)["merge"]=list(wrong)
        reject(lambda:build_graph(index,cc,bad),"semantic evidence mismatch")
    bad=copy.deepcopy(evidence);bad["flashinfer_partition_merge"].pop()
    reject(lambda:build_graph(index,cc,bad),"semantic evidence mismatch")
    bad=copy.deepcopy(evidence);bad["flashinfer_partition_merge"].append(copy.deepcopy(bad["flashinfer_partition_merge"][0]))
    reject(lambda:build_graph(index,cc,bad),"duplicate partition relation")
    bad=copy.deepcopy(evidence);bad["flashinfer_quarantined_geometries"]=[]
    reject(lambda:build_graph(index,cc,bad),"quarantine evidence drift")
    reject(lambda:validate_projection(deps[:-1],pairs,cc),"incomplete Rust dependency projection")
    bad=copy.deepcopy(deps);bad[0]["requires"][0]["implementations"]=None
    reject(lambda:validate_projection(bad,pairs,cc),"invalid Rust dependency destination")
    bad=copy.deepcopy(deps);bad[0]["profile"]["target_cc"]=80 if cc==61 else 61
    reject(lambda:validate_projection(bad,pairs,cc),"invalid Rust owner target")
    # Partition identities alone need one additional merge; direct identities do not.
    print(f"DKR_R126_S9C3A2D4B2_TARGET cc={cc} direct={len(direct)} partition={len(pairs)} merge={len(merges)} rules={len(deps)} full_flashinfer_union={len(all_flash)} quarantined_geometries={len(quarantine)//8} quarantined_profiles_rejected={len(quarantine)} negative_cases={negatives} rust_projection=true",flush=True)
    return dict(target_cc=cc,profile_index_sha256=t["profile_index_sha256"],
        direct_profiles=len(direct),partition_profiles=len(pairs),merge_profiles=len(merges),
        source_dependency_rules=len(deps),graph=g,profile_dependencies=deps,
        dependency_sha256=selection.digest(deps),full_flashinfer_union_profiles=len(all_flash),
        merge_fan_in=[dict(profile=closure.identity(k,cc),owners=n) for k,n in sorted(fanin.items())],
        quarantined_geometries=evidence["flashinfer_quarantined_geometries"],
        quarantined_profiles_rejected=len(quarantine),negative_cases=negatives,
        source_adapter_local_closure=True,real_model_coverage_proven=False)

def preflight(root,targets):
    limit=inventory.limits(root)["logical"]
    require(set(targets)=={"61","80"},"target set drift")
    reports={cc:target_report(t,int(cc),limit) for cc,t in sorted(targets.items())}
    total=sum(r["negative_cases"] for r in reports.values())
    rules=sum(r["source_dependency_rules"] for r in reports.values())
    require(rules==1696,"source dependency cardinality drift")
    print(f"DKR_R126_S9C3A2D4B2_PREFLIGHT=PASS targets=2 source_dependency_rules={rules} negative_cases={total} independent_fixed_point=true compilation=false",flush=True)
    return reports,total

def audit(root,explicit=None):
    validate_pins(root)
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=selection.audit(root,explicit)
    require(prior["semantic_contract_complete"] and not prior["full_closure"] and
            prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"prior semantic gate")
    # Replay B.1 on the identical semantic index, without repeating D.4A.
    previous,previous_negatives=closure.preflight(root,prior["targets"])
    require(previous_negatives==56 and all(r["source_dependency_rules"]==0 for r in previous.values()),"prior closure gate")
    reports,total=preflight(root,prior["targets"])
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema=SCHEMA,source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_sources=PINS,rust_scope_blob=prior["rust_scope_blob"],targets=reports,
        negative_cases=total,coverage="flashinfer_adapter_local_source_closure",
        dependency_rules_emitted=True,source_dependency_rules=1696,production_rules_installed=False,
        deployable_descriptor_emitted=False,compilation=False,native_verified=False,
        native_resolver_executed=False,consumer_reachability_proven=False,
        real_model_coverage_proven=False,full_closure=False)

def self_test(root):
    validate_pins(root)
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    plans=inventory.audit(root)
    require(plans["source_head"]==head and all(plans[k]==v for k,v in snap.items()),"source provenance")
    targets=selection.source_preflight(root,plans)
    _,total=preflight(root,targets)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during self-test")
    print(f"DKR_R126_S9C3A2D4B2_SELF_TEST=PASS targets=2 negative_cases={total} source_dependency_rules=1696")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--source-root",type=Path,default=ROOT)
    parser.add_argument("--candle-root",type=Path)
    parser.add_argument("--json-out",type=Path)
    a=parser.parse_args()
    root=a.source_root.resolve()
    if a.self_test:self_test(root);return
    r=audit(root,a.candle_root)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4B2_SOURCE=FLASHINFER_CLOSURE_COMPLETE source_dependency_rules=1696 dependency_rules_emitted=true production_rules_installed=false compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
