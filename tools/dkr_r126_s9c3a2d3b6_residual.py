#!/usr/bin/env python3
"""D.3B.6: finish static classification without promoting producer-only candidates."""
import argparse
import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d3b5_recurrent as previous

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
DT=("f16","bf16","f32")
INT=("u8","u32","i32","i64")
NZ=("u8","u32","i16","i32","i64","f16","bf16","f32","f64")
BLOCKS=(64,128,256,512,1024)
REVIEW={
    "mistralrs-quant/src/utils/typed_elementwise.rs": "28f3cf7fd45702658034bf74cbd5d92aaf11b7df",
    "mistralrs-quant/src/utils/typed_nonzero.rs": "1d8fed4828dd540629dc3ffce3659dd37cbe235e",
    "mistralrs-quant/src/utils/typed_glu.rs": "61541de7a8b3943254438fd9d27b62cd7fce761d",
    "mistralrs-quant/src/utils/ops.rs": "6315f1ce6d34be17565f11be2b25d2ef37746375",
    "mistralrs-quant/src/softmax_sinks_dynamic.rs": "775946cea9bf231bf258371ccd8cb89947581a9b",
    "mistralrs-quant/src/moe/weighted_reduce_dynamic.rs": "1aa8a816e4a5ae68802fd2337da1c565ba30a316",
    "mistralrs-quant/src/afq/dynamic.rs": "111e3978c8222889ea5808474e0e6eb3f5e6f37d",
    "kernel-packages/cuda/afq-dense/build.py": "61d5cb95bd79bab17dc05ae4549c5e64286b124a",
    "kernel-packages/cuda/quant-utils/build.py": "edca7cbe8cf1e673f709415193037dc61926d7fd",
    "kernel-packages/cuda/nonzero/build.py": "b568786bc816e223a024ae8e30eeaf48acf4d029",
    "kernel-packages/cuda/fused-glu/build.py": "39d1a3f3d4e3f26239c9268b7ca958f1a92a6897",
    "kernel-packages/cuda/reduce-norm/build.py": "a48d108b348b3fdab15908ef03bcafb824ad5b43"
}
TOTALS={"61":4542,"80":3835}
PRIOR={"61":(2184,2286),"80":(2284,1479)}

def validate_pins(root,pins=REVIEW):
    require(set(pins)==set(REVIEW),"reviewed source set drift")
    for path,digest in pins.items():
        require(re.fullmatch(r"[0-9a-f]{40}",digest) is not None,"malformed source pin: "+path)
        actual=census.blob((root/path).read_bytes())
        require(actual==digest,"reviewed source changed: "+path+" expected="+digest+" actual="+actual)

def contracts(cc):
    require(cc in (61,80),"unsupported target")
    exact={f:set() for f in ("quant-utils","nonzero","fused-glu")}
    envelope={"reduce-norm":set()}
    producer={"afq-dense":set()}
    def add(dest,f,op,entry):
        dest[f].add((op+".v1","cuda."+entry+".v1"))
    for op,dt in itertools.product(("and","or","xor","leftshift"),INT):
        add(exact,"quant-utils",f"quant.utils.{op}.{dt}",f"dkr_quant_utils_{op}_{dt}")
    for dt in DT:
        add(exact,"quant-utils",f"quant.utils.softcap.{dt}",f"dkr_quant_utils_softcap_{dt}")
    for op,dt in itertools.product(("count","emit"),NZ):
        add(exact,"nonzero",f"tensor.nonzero.{op}.{dt}",f"dkr_nonzero_{op}_{dt}")
    add(exact,"nonzero","tensor.nonzero.prefix","dkr_nonzero_prefix")
    for op,dt in itertools.product(("pair","gptoss"),DT):
        add(exact,"fused-glu",f"quant.glu.{op}.{dt}",f"dkr_fused_glu_{op}_{dt}")
    add(exact,"fused-glu","quant.glu.quant.bf16","dkr_fused_glu_quant_bf16")
    for src,dst in itertools.product(DT,DT):
        add(envelope,"reduce-norm","moe.weighted_reduce",f"reduce_norm.weighted.{src}.{dst}")
    for dt,b in itertools.product(DT,BLOCKS):
        add(envelope,"reduce-norm",f"attention.softmax_sinks.b{b}",f"reduce_norm.softmax.{dt}.b{b}")
    for dt in DT:
        add(producer,"afq-dense",f"quant.afq.qmm.{dt}",f"dkr_afq_qmm_{dt}")
    result={**exact,**envelope,**producer}
    require({f:len(v) for f,v in result.items()}==
        {"quant-utils":19,"nonzero":19,"fused-glu":7,"reduce-norm":24,"afq-dense":3},"contract cardinality")
    require(len(set.union(*result.values()))==72,"overlapping contracts")
    return exact,envelope,producer

def afq_reviewed():
    return {(f"quant.afq.{op}.{dt}.v1",f"cuda.dkr_afq_{op}_{dt}.v1")
        for op,dt in itertools.product(("quant","dequant","qmv","routed"),DT)}

def full_contract(cc):
    e,c,p=contracts(cc)
    return {**e,**c,"afq-dense":p["afq-dense"]|afq_reviewed()}

def check_plans(actual,cc):
    expected=full_contract(cc)
    require(set(actual)==set(expected),"unexpected source family set")
    for f,ids in expected.items():
        require(actual[f]==ids,"producer identity mismatch: "+f+
            " missing="+str(sorted(ids-actual[f]))+" extra="+str(sorted(actual[f]-ids)))

def preflight(root):
    result={}
    # Reuse the guarded inventory worker, including synthetic legacy stamping
    # for reduce-norm. No NVCC, PTX assembly, CUBIN or runtime execution.
    for cc in (61,80):
        families={}
        with tempfile.TemporaryDirectory(prefix="dkr-b6-source-") as tmp:
            for f in sorted(full_contract(cc)):
                script=root/"kernel-packages/cuda"/f/"build.py"
                out=Path(tmp)/(f+".json")
                run=subprocess.run([sys.executable,"-B",str(Path(inventory.__file__).resolve()),
                    "--worker",str(script),f,str(cc),str(out)],cwd=root,capture_output=True,text=True,timeout=180)
                require(run.returncode==0,f+f" SM{cc} source plan failed: "+run.stderr[-4000:])
                records=json.loads(out.read_text())
                ids=set()
                for record in records:
                    for row in record["rows"]:
                        o,i,c=inventory.identity(row)
                        require(c==cc and (o,i) not in ids,"duplicate/wrong target: "+f)
                        ids.add((o,i))
                families[f]=ids
            check_plans(families,cc)
        result[str(cc)]=families
        print(f"DKR_R126_S9C3A2D3B6_PREFLIGHT=PASS cc={cc} families=5 producer_profiles={sum(map(len,families.values()))} residual_contracts=72 compilation=false",flush=True)
    return result

def classify(prior,cc):
    exact,env,producer=contracts(cc)
    expected={**exact,**env,**producer}
    require(len(prior)==82 and len({r["family"] for r in prior})==82,"prior family census drift")
    require({r["family"] for r in prior if r["residual_profiles"]}==set(expected),"unexpected residual family set")
    ledger=[]
    seen=set()
    for r in prior:
        f=r["family"]
        residual=set(map(tuple,r["residual_identities"]))
        require(len(residual)==len(r["residual_identities"])==r["residual_profiles"],"invalid residual cardinality: "+f)
        require(not seen&residual,"duplicate residual identity across families")
        seen.update(residual)
        require(residual==expected.get(f,set()),"prior residual mismatch: "+f)
        x=r["exact_profiles"]
        c=r["conservative_profiles"]
        require(type(x) is int and type(c) is int and min(x,c)>=0,"invalid prior counts: "+f)
        if f in exact or f in env:
            require(x==c==0,"unexpected earlier coverage: "+f)
        if f=="afq-dense":
            require(x==12 and c==0,"AFQ earlier exact coverage drift")
        n=len(residual)
        prod=sorted(residual) if f in producer else []
        xx=x+(n if f in exact else 0)
        ccnt=c+(n if f in env else 0)
        require(xx+ccnt+len(prod)==x+c+n,"family conservation: "+f)
        ledger.append(dict(family=f,status=r["status"],exact_profiles=xx,
            conservative_profiles=ccnt,producer_only_profiles=len(prod),producer_only_identities=prod,
            residual_profiles=0,residual_identities=[],reachability_proven=False))
    key=str(cc)
    require(tuple(sum(r[k] for r in prior) for k in ("exact_profiles","conservative_profiles"))==PRIOR[key],"prior cumulative totals drift")
    require(len(seen)==72,"residual cardinality")
    totals={k:sum(r[k] for r in ledger) for k in ("exact_profiles","conservative_profiles","producer_only_profiles","residual_profiles")}
    require(sum(totals.values())==TOTALS[key],"master conservation")
    return ledger,totals

def relations():
    # Observed local paths, deliberately not unconditional dependencies.
    return [
        dict(route="nonzero",stages=["count.<dtype>","prefix","host_count","emit.<dtype>"],
             operation_namespace="tensor.nonzero",condition="nonempty input outside CUDA Graph capture; emit only when count*rank > 0",
             dependency_rule=False),
        dict(route="quant_utils",alternatives=["and","or","xor","leftshift","softcap"],
             operation_namespace="quant.utils",condition="independent ops; softcap output F32; shift below integer bit width",dependency_rule=False),
        dict(route="fused_glu",alternatives=["pair","gptoss","quant"],
             operation_namespace="quant.glu",condition="quant BF16 input and FP8 E4M3 output plus F32 scales; not a mandatory post-stage",dependency_rule=False),
        dict(route="weighted_reduce",operation="moe.weighted_reduce.v1",
             selection="input/output dtype pair; F32 routing weights",dependency_rule=False),
        dict(route="softmax_sinks",operations=[f"attention.softmax_sinks.b{b}.v1" for b in BLOCKS],
             selection="columns 1..64,65..128,129..256,257..512,513+; logits/sinks/output same dtype",dependency_rule=False),
        dict(route="afq_dense",active_adapter_operation="quant.afq.qmv.<dtype>.v1",
             candidate_operation="quant.afq.qmm.<dtype>.v1",
             condition="QMM not selected by reviewed afq_mm_op; numerical/performance qualification pending",
             dependency_rule=False)]

def audit(root,explicit=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    validate_pins(root)
    plans=preflight(root)
    prior=previous.audit(root,explicit)
    require(prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"provenance mismatch")
    reports={}
    for cc,t in prior["targets"].items():
        check_plans(plans[cc],int(cc))
        ledger,totals=classify(t["families"],int(cc))
        require(all(t[k]==sum(r[k] for r in t["families"]) for k in ("exact_profiles","conservative_profiles","residual_profiles")),"prior report mismatch")
        e,c,p=contracts(int(cc))
        review={f:dict(kind=kind,identities=sorted(ids)) for kind,table in
            (("exact_identity_review",e),("conservative_identity_envelope",c),("producer_only_no_demonstrated_consumer",p))
            for f,ids in table.items()}
        reports[cc]=dict(**totals,families=ledger,reviews=review,local_relation_evidence=relations(),
            classified_profiles=sum(totals.values()),adapter_reviewed_profiles=totals["exact_profiles"]+totals["conservative_profiles"])
        print(f"DKR_R126_S9C3A2D3B6_TARGET cc={cc} "+" ".join(f"{k}={v}" for k,v in totals.items())+
            " families=82 reviewed_residual_families=5",flush=True)
        for o,i in sorted(p["afq-dense"]):
            print(f"DKR_R126_S9C3A2D3B6_PRODUCER_ONLY cc={cc} operation={o} implementation={i}",flush=True)
    require(set(reports)==set(TOTALS),"target set drift")
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2d3b6.source.v1",source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_sources=REVIEW,targets=reports,classification_complete=True,coverage="static_classification_only",
        source_plan_preflight=True,compilation=False,native_verified=False,dependency_rules_emitted=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test(root):
    import copy
    negatives=0
    def reject(fn):
        nonlocal negatives
        try:fn()
        except ValueError:negatives+=1
        else:raise AssertionError("invalid fixture admitted")
    validate_pins(root)
    path=next(iter(REVIEW))
    reject(lambda:validate_pins(root,{**REVIEW,path:REVIEW[path][:-1]}))
    for cc in (61,80):
        e,c,p=contracts(cc)
        all_res={**e,**c,**p}
        fixture=full_contract(cc)
        check_plans(fixture,cc)
        reject(lambda:check_plans({**fixture,"nonzero":fixture["nonzero"]-{min(fixture["nonzero"])}},cc))
        reject(lambda:check_plans({**fixture,"fused-glu":fixture["fused-glu"]|{("quant.glu.quant.f16.v1","cuda.dkr_fused_glu_quant_f16.v1")}},cc))
        reject(lambda:check_plans({**fixture,"afq-dense":afq_reviewed()},cc))
        def row(f,ids,x=0,cnt=0):
            return dict(family=f,status="planned",exact_profiles=x,conservative_profiles=cnt,residual_profiles=len(ids),residual_identities=sorted(ids))
        old=[row(f,ids,12 if f=="afq-dense" else 0) for f,ids in all_res.items()]
        x,cn=PRIOR[str(cc)]
        old += [row("synthetic_prior_"+str(i),set(),x-12 if i==0 else 0,cn if i==0 else 0) for i in range(77)]
        ledger,totals=classify(old,cc)
        require(totals==dict(exact_profiles=x+45,conservative_profiles=cn+24,producer_only_profiles=3,residual_profiles=0),"fixture totals")
        require(next(r for r in ledger if r["family"]=="afq-dense")["producer_only_profiles"]==3,"AFQ candidate promoted")
        def bad(index,field,value):
            a=copy.deepcopy(old);a[index][field]=value;return a
        afq=next(i for i,r in enumerate(old) if r["family"]=="afq-dense")
        reject(lambda:classify(bad(afq,"residual_identities",sorted(afq_reviewed())[:3]),cc))
        reject(lambda:classify(bad(afq,"exact_profiles",15),cc))
        reject(lambda:classify(old[:-1],cc))
        reject(lambda:classify(bad(0,"residual_profiles",0),cc))
        reject(lambda:classify(bad(5,"exact_profiles",x-11),cc))
    preflight(root)
    print(f"DKR_R126_S9C3A2D3B6_SELF_TEST=PASS targets=2 residual_families=5 negative_cases={negatives} source_plans=true")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--source-root",type=Path,default=ROOT)
    parser.add_argument("--candle-root",type=Path)
    parser.add_argument("--json-out",type=Path)
    a=parser.parse_args()
    root=a.source_root.resolve()
    if a.self_test:self_test(root);return
    report=audit(root,a.candle_root)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(report,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D3B6_SOURCE=CLASSIFICATION_COMPLETE compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
