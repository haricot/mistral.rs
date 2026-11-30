#!/usr/bin/env python3
"""D.3B: global lexical producer census and independently reviewed adapter contracts."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
from collections import Counter
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d2_consumers as consumers
import dkr_r126_s9c3a2d3a_requirements as sampling

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
PREFIX="mistralrs-core/src/cuda/"
REVIEWED={
    PREFIX+"sampling_dynamic.rs":sampling.REVIEWED_BLOB,
    PREFIX+"router_topk_dynamic.rs":"fefbe8ab60a6ca5583abb52d002c438f29e87f6f",
    PREFIX+"argsort_dynamic.rs":"e224ba2014532421a3a394eeb814612786437f96",
    PREFIX+"large_topk_dynamic.rs":"67e730134c08225ff375379b4b95e28ea4654b54",
}
PRODUCERS={
    PREFIX+"sampling_dynamic.rs":{"dkr_sampling_requirements"},
    PREFIX+"router_topk_dynamic.rs":{"dkr_moe_router_requirement","dkr_small_topk_requirement"},
    PREFIX+"argsort_dynamic.rs":{"dkr_argsort_requirements"},
    PREFIX+"large_topk_dynamic.rs":{"dkr_large_topk_requirements"},
}

def blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()

def census(sources):
    rows=[]
    for path,source in sorted(sources.items()):
        if not re.search(r"requirement|capabilit|OperationRequirement|LaunchRequest|prepare_for_device|dkr_",source,re.I):
            continue
        r=consumers.Rust(path,source)
        ts=r.ts
        for start,end,name,i in consumers.function_ranges(ts,r.pairs):
            signature=ts[i:start]
            body=ts[start+1:end]
            # Lexical evidence only: aliases, macros, and trait dispatch are not resolved.
            candidate=("OperationRequirement" in signature or
                       re.search(r"requirement|capabilit",name,re.I) or
                       "OperationRequirement" in body)
            sink=any(t in consumers.SINKS for t in body)
            if not (candidate or sink):
                continue
            attrs=[a for lo,hi,aa,_ in r.attrs if lo<=i<hi for a in aa]
            reviewed=path in REVIEWED and name in PRODUCERS[path] and blob(source.encode())==REVIEWED[path]
            rows.append(dict(path=path,function=name,line=source.count("\n",0,r.tok[i][1])+1,
                signature=" ".join(signature),attributes=attrs,
                returns_requirement_candidate="OperationRequirement" in signature,
                requirement_candidate=bool(candidate),sink_candidate=sink,
                classification="reviewed_adapter_producer" if reviewed else
                    "producer_review_candidate" if candidate else "dispatch_review_candidate",
                reachability_proven=False))
    return rows

def route(group,facts,keys):
    return dict(group=group,facts=facts,requirements=[dict(operation=o,implementations=[i]) for o,i in keys])

def routes(specs):
    out=[]
    def add(group,facts,keys): out.append(route(group,facts,keys))
    def key(op,entry): return (op,"cuda.dkr_"+entry+".v1")
    for facts,ids in sampling.modes():
        add("sampling",facts,[specs[i] for i in ids])
    for dt in ("f32","f16","bf16"):
        for e,b,s in itertools.product((1,2,4,8,16,32,64,128,256,512,576),range(2),range(2)):
            add("router",dict(dtype=dt,experts=e,bias=bool(b),scale=bool(s)),
                [key(f"sampling.moe_router.e{e}.b{b}.s{s}.v1",f"moe_router_e{e}_{dt}_b{b}_s{s}")])
        for block in (64,128,256,512):
            add("small_topk",dict(dtype=dt,block_tier=block),
                [key(f"sampling.small_topk.b{block}.v1",f"small_topk_{dt}_b{block}")])
    for dt,direction,values in itertools.product(("f32","f16","bf16","f64","u8","u32","i64"),("asc","desc"),(False,True)):
        def a(op,entry): return key("tensor.argsort."+op+".v1","argsort_"+entry)
        keys=[a("init","init"),a("compare."+direction,direction+"_"+dt),a("finish","finish")]
        if values: keys.append(a("gather","gather_"+dt))
        add("argsort",dict(dtype=dt,direction=direction,sorted_values=values),keys)
    for dt,mode in itertools.product(("f32","f16","bf16"),("single_split","single_packed","batch_packed","batch_ranked")):
        if mode.startswith("single") and dt!="f32": continue
        first="single_softmax" if mode.startswith("single") else "batch_softmax" if mode=="batch_packed" else "batch_ranked"
        keys=[key(f"sampling.large_topk.stage1.{first}.v1",f"large_topk_stage1_{first}_{dt}"),
              key(f"sampling.large_topk.stage2.{mode}.v1",f"large_topk_stage2_{mode}")]
        if mode=="batch_ranked":
            keys.extend([key("sampling.ranked_radix.stage1.v1","ranked_radix_stage1_"+dt),
                         key("sampling.ranked_radix.stage2.v1","ranked_radix_stage2"),
                         key("sampling.ranked_radix.sort_pack.v1","ranked_cooperative_sort")])
            for v in ((1,2,4) if dt=="f32" else (1,2,4,8)):
                keys.append(key(f"cuda.cooperative.ranked_radix.vec{v}.v1",f"ranked_cooperative_{dt}_v{v}"))
        add("large_topk",dict(dtype=dt,mode=mode,conservative_variants=mode=="batch_ranked"),keys)
    return out

def identities(cases):
    return {(r["operation"],i) for c in cases for r in c["requirements"] for i in r["implementations"]}

def validate(cases,available):
    counts=Counter(c["group"] for c in cases)
    require(counts=={"sampling":35,"router":132,"small_topk":12,"argsort":28,"large_topk":8},"route count drift")
    require(len({json.dumps([c["group"],c["facts"]],sort_keys=True) for c in cases})==len(cases),"duplicate route")
    expected={"sampling":32,"router":132,"small_topk":12,"argsort":23,"large_topk":27}
    for group,n in expected.items():
        keys=identities([c for c in cases if c["group"]==group])
        require(len(keys)==n,"profile count drift: "+group)
        require(keys<=available,"missing exact identities: "+str(sorted(keys-available)))
    require(len(identities(cases))==sum(expected.values()),"unexpected cross-group overlap")
    return expected

def audit(root,explicit=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=consumers.audit(root,explicit)
    plans=inventory.audit(root)
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),"provenance mismatch")
    _,pin=consumers.candle_pin(root)
    require(pin==prior["candle_pin"],"Candle pin drift")
    sources=consumers.read_workspace(root)
    sources.update(consumers.read_candle(consumers.candle_checkout(root,pin,explicit),pin))
    require(inventory.sha(consumers.scope_canonical([[p,inventory.sha(s.encode())] for p,s in sorted(sources.items())]))==prior["source_files_sha256"],"source inventory drift")
    for path,digest in REVIEWED.items():
        require(path in sources and blob(sources[path].encode())==digest,"reviewed adapter changed: "+path)
    rows=census(sources)
    require({(r["path"],r["function"]) for r in rows if r["classification"]=="reviewed_adapter_producer"}==
            {(p,n) for p,ns in PRODUCERS.items() for n in ns},"reviewed producer census drift")
    cases=routes(sampling.reviewed_specs((root/sampling.PATH).read_bytes()))
    reports={}
    for cc,target in plans["targets"].items():
        keys={inventory.identity(row):record["family"] for record in target["inventory"] for row in record["rows"]}
        available={(o,i) for o,i,c in keys if c==int(cc)}
        groups=validate(cases,available)
        covered=identities(cases)
        families=[]
        for f in prior["targets"][cc]:
            name=f["family"]
            own={(o,i) for (o,i,c),owner in keys.items() if owner==name}
            hit=own&covered
            families.append(dict(family=name,status=f["status"],profiles=len(own),
                reviewed_profiles=len(hit),unreviewed_profiles=len(own-hit),
                classification="excluded_by_builder" if not own else "reviewed_adapter_profiles" if own==hit else
                    "partial_adapter_review" if hit else "unreviewed",
                reachability_proven=False))
        require(sum(f["reviewed_profiles"] for f in families)==len(covered),"family reconciliation")
        reports[cc]=dict(groups=groups,families=families,reviewed_profiles=len(covered),routes=len(cases))
        print(f"DKR_R126_S9C3A2D3B_TARGET cc={cc} routes={len(cases)} exact_profiles={len(covered)} families={len(families)}",flush=True)
    counts=Counter(r["classification"] for r in rows)
    print("DKR_R126_S9C3A2D3B_CENSUS "+" ".join(f"{k}={v}" for k,v in sorted(counts.items())),flush=True)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2d3b.source.v1",source_head=head,**snap,candle_pin=pin,
        source_files_sha256=prior["source_files_sha256"],reviewed_blobs=REVIEWED,producer_census=rows,
        census_counts=dict(counts),targets=reports,routes=cases,coverage="partial",compilation=False,
        dependency_rules_emitted=False,native_verified=False,consumer_reachability_proven=False,
        real_model_coverage_proven=False,full_closure=False)

def self_test():
    cases=routes([("fixture.op"+str(i),"fixture.impl"+str(i)) for i in range(32)])
    available=identities(cases)
    validate(cases,available)
    for bad in (available-{min(available)},set()):
        try: validate(cases,bad)
        except ValueError: pass
        else: raise AssertionError("missing profile accepted")
    rows=census({"demo.rs":'''
// fn fake()->OperationRequirement { todo!() }
fn real()->OperationRequirement { todo!() }
fn dispatch(){ cache.prepare_for_device(); }
'''})
    require({r["function"] for r in rows}=={"real","dispatch"},"comment or sink census drift")
    require(all(r["classification"]!="reviewed_adapter_producer" for r in rows),"unreviewed promoted")
    print("DKR_R126_S9C3A2D3B_SELF_TEST=PASS routes=215 exact_profiles=226 negative_cases=2")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    r=audit(a.source_root.resolve(),a.candle_root)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f: json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D3B_SOURCE=CENSUS_COMPLETE coverage=partial compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
