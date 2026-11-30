#!/usr/bin/env python3
"""D.3A: source-reviewed sampling capability pilot; not model reachability."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import dkr_r126_s9c3a2d2_consumers as consumers
import dkr_r126_s9c3a2a_audit as inventory

ROOT=Path(__file__).resolve().parents[1]
PATH="mistralrs-core/src/cuda/sampling_dynamic.rs"
REVIEWED_BLOB="b7792cade27b61dbc3f7b66c8398edc984f5b93a"
require=inventory.require

def reviewed_specs(data):
    digest=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    require(digest==REVIEWED_BLOB,"sampling source changed; semantic review required")
    specs=re.findall(r'Spec \{ entry: "([^"]+)", operation: "([^"]+)", implementation: "([^"]+)"',data.decode())
    require(len(specs)==32 and len({(o,i) for _,o,i in specs})==32,"sampling table drift")
    return [(o,i) for _,o,i in specs]

def modes():
    # Independent finite oracle for the reviewed Rust selector, not runtime policy.
    for dtype,dt in enumerate(("f32","f16","bf16")):
        for batched,packed,tokens,second in ((False,False,True,6),(False,True,True,7),
                (True,False,True,8),(True,True,True,9),(True,True,False,10)):
            yield dict(mode="top1",dtype=dt,batched=batched,packed=packed,tokens=tokens), (dtype*2+int(batched),second)
    yield dict(mode="categorical"),(11,12)
    yield dict(mode="ranked"),(13,)
    for prob,h,p,s in itertools.product(range(2),repeat=4):
        dt=("f32","bf16")
        yield dict(mode="dflash",probabilistic=bool(prob),hidden=dt[h],predecessor=dt[p],successor=dt[s]),(14+prob*8+h*4+p*2+s,)
    for bounded in (False,True):
        yield dict(mode="rejection",bounded=bounded),(30+int(bounded),)

def requirements(specs,available):
    require(len(specs)==32 and len(set(specs))==32,"invalid specs")
    result=[]
    for facts,indices in modes():
        keys=[specs[i] for i in indices]
        require(set(keys)<=available,"required exact sampling identity missing: "+str(facts))
        result.append(dict(facts=facts,requirements=[dict(operation=o,implementations=[i]) for o,i in keys]))
    require(len(result)==35 and {i for _,ids in modes() for i in ids}==set(range(32)),"mode coverage drift")
    return result

def audit(root,candle_root=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    specs=reviewed_specs((root/PATH).read_bytes())
    prior=consumers.audit(root,candle_root)
    plans=inventory.audit(root)
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),"provenance mismatch")
    reports={}
    for cc,target in plans["targets"].items():
        keys={inventory.identity(row) for record in target["inventory"] for row in record["rows"]}
        cases=requirements(specs,{(o,i) for o,i,c in keys if c==int(cc)})
        unresolved={o for f in prior["targets"][cc] for o in f["unresolved_operations"]}
        require(not unresolved.intersection(o for o,i in specs),"sampling literal inventory mismatch")
        reports[cc]=dict(cases=cases,reviewed_exact_profiles=len(specs),unresolved_operations=sorted(unresolved))
        print(f"DKR_R126_S9C3A2D3A_TARGET cc={cc} modes={len(cases)} exact_profiles={len(specs)} unresolved_operations={len(unresolved)}",flush=True)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    require(reviewed_specs((root/PATH).read_bytes())==specs,"reviewed adapter changed")
    common=set(reports["61"]["unresolved_operations"])&set(reports["80"]["unresolved_operations"])
    return dict(schema="dkr.r126.s9c3a2d3a.source.v1",source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_blob=REVIEWED_BLOB,targets=reports,common_unresolved_operations=sorted(common),
        coverage="partial",dependency_rules_emitted=False,compilation=False,native_verified=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test():
    specs=[("fixture.op"+str(i),"fixture.impl"+str(i)) for i in range(32)]
    cases=requirements(specs,set(specs))
    require(len(cases)==35 and len(cases[0]["requirements"])==2,"positive oracle")
    require(sum(len(c["requirements"])==2 for c in cases)==16,"two-stage mode count")
    for bad in (set(specs[:-1]),set()):
        try: requirements(specs,bad)
        except ValueError: pass
        else: raise AssertionError("missing exact identity accepted")
    try: reviewed_specs(b"changed")
    except ValueError: pass
    else: raise AssertionError("source drift accepted")
    print("DKR_R126_S9C3A2D3A_SELF_TEST=PASS modes=35 profiles=32 negative_cases=3")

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
    print("DKR_R126_S9C3A2D3A_SOURCE=PILOT_COMPLETE coverage=partial compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
