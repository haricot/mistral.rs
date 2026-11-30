#!/usr/bin/env python3
"""D.3B.2: additional adapter identity review and explicit residual ledger."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b_producers as previous

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
P="mistralrs-core/src/cuda/"
REVIEW={
    "qwen4-ple-gate":("qwen4_ple_gate_dynamic","b6c1cdfcdbc98586b69b396bc12242c2685d3dae"),
    "qwen4-ple-state":("qwen4_ple_state_dynamic","f9d422bff18de52ac08b22104e75c883ae87fcd8"),
    "qwen4-qsa-cache":("qwen4_qsa_cache_dynamic","3a1ed4736203e3662bd066d5532ffd747a626df1"),
    "qwen4-qsa-read":("qwen4_qsa_read_dynamic","b3e0c5d092e245dd71c9f4b4ef987ece585ef469"),
    "rms-variants":("rms_variants_dynamic","102201e6d5bcbaee02992c756a4aa744fc3e6f74"),
    "rounded-rope":("rounded_rope_dynamic","d16f07f2a9b34c28bbd7c254633fd562998ce9de"),
    "gated-add":("gated_add_dynamic","da85d34468f4d9a588576e4e3ea93003a7f04f21"),
    "causal-mask":("causal_mask_dynamic","87e59668475cac53151abdbaa9458fdda44d9a1b"),
    "indexed-copy":("indexed_copy_dynamic","db29521dd38506e2de00edb5ee505c365bcb7485"),
    "input-pad":("input_pad_dynamic","9e3b683700f007c314ce6546503bc20bf262b234"),
    "logits":("logits_dynamic","4cb74bec776a09dff83ba799c67182c0e58dc4f5"),
    "add-rms-norm":("add_rms_norm_dynamic","70ea9babb7cf8bb0806e09bfc8e8fb65ba8af162"),
}
def contracts():
    exact=defaultdict(set)
    def add(f,prefix,entry,tag):
        exact[f].add((prefix+tag+".v1","cuda."+entry+tag.replace(".","_")+".v1"))
    floats=("f16","bf16","f32")
    for dt in floats:
        add("qwen4-ple-gate","qwen4.ple.","dkr_qwen4_ple_","gate."+dt)
    for mode in ("rect","ragged"):
        for tag in ("hash","history"):
            add("qwen4-ple-state","qwen4.ple.","dkr_qwen4_ple_",tag+"."+mode)
        for tag in ("conv","conv.stateless","conv.update"):
            for dt in floats:
                add("qwen4-ple-state","qwen4.ple.","dkr_qwen4_ple_",tag+"."+mode+"."+dt)
    for tag in ("claim","resolve.rect","resolve.ragged"):
        add("qwen4-qsa-cache","qwen4.qsa.cache.","dkr_qsa_",tag)
    for tag in ("aux.write","finalize"):
        for dt in floats[:2]:
            add("qwen4-qsa-cache","qwen4.qsa.cache.","dkr_qsa_",tag+"."+dt)
    for tag in ("resolve.rect","resolve.ragged","topk"):
        add("qwen4-qsa-read","qwen4.qsa.read.","dkr_qsa_read_",tag)
    for tag in ("score.direct","score.staged","attention.dense.direct","attention.dense.split",
                "attention.sparse.direct","attention.sparse.split","reduce"):
        for dt in floats[:2]:
            add("qwen4-qsa-read","qwen4.qsa.read.","dkr_qsa_read_",tag+"."+dt)
    # Operation-only unions retain every planned implementation, not just
    # one dtype. They are conservative adapter envelopes, not model rules.
    ops={
        "rms-variants":{f"tensor.{kind}.{mode}.v1" for kind in ("rms_residual","rms_residual_then_rms") for mode in ("plain","scaled")},
        "rounded-rope":{f"rotary.rounded_rms_rope.b{b}.v1" for b in (32,1024)},
        "gated-add":{"tensor.sigmoid_gated_add.flat.v1","tensor.sigmoid_gated_add.rows.v1"},
        "causal-mask":{"attention.causal_mask_f32.inplace.v1"},
        "indexed-copy":{"tensor.indexed_row_copy.v1"},
        "input-pad":{"layout.pad_decode_u32.v1"},
        "logits":{"tensor.copy.contiguous.f32.v1","sampling.logits.penalties_sparse.f32.v1","sampling.logits.bias_sparse.f32.v1"},
        "add-rms-norm":{"tensor.add_rms_norm.scalar.b32.v1","tensor.add_rms_norm.scalar.b1024.v1"}|
                       {f"tensor.add_rms_norm.vec8.b{b}.v1" for b in range(32,1025,32)},
    }
    require({k:len(v) for k,v in exact.items()}=={"qwen4-ple-gate":3,"qwen4-ple-state":22,"qwen4-qsa-cache":7,"qwen4-qsa-read":17},"exact oracle count")
    return exact,ops

def reconcile(families,exact,ops):
    result={}
    for f,expected in exact.items():
        require(f in families and families[f]==expected,"exact adapter identity mismatch: "+f+
                " missing="+str(sorted(expected-families.get(f,set())))+
                " extra="+str(sorted(families.get(f,set())-expected)))
        result[f]=dict(kind="exact_identity_review",profiles=sorted(expected))
    for f,expected in ops.items():
        actual=families.get(f,set())
        require(actual and {o for o,i in actual}==expected,"adapter operation envelope mismatch: "+f)
        result[f]=dict(kind="conservative_operation_envelope",profiles=sorted(actual))
    return result

def audit(root,explicit=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=previous.audit(root,explicit)
    plans=inventory.audit(root)
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),"provenance mismatch")
    for name,(stem,digest) in REVIEW.items():
        require(previous.blob((root/(P+stem+".rs")).read_bytes())==digest,"reviewed source changed: "+name)
    exact,ops=contracts()
    reports={}
    old=previous.identities(prior["routes"])
    for cc,target in plans["targets"].items():
        families=defaultdict(set)
        for rec in target["inventory"]:
            for row in rec["rows"]:
                o,i,c=inventory.identity(row)
                require(c==int(cc),"target mismatch")
                families[rec["family"]].add((o,i))
        reviews=reconcile(families,exact,ops)
        new_exact=set().union(*(exact.values()))
        envelope=set().union(*(set(map(tuple,r["profiles"])) for r in reviews.values() if r["kind"]=="conservative_operation_envelope"))
        require(not (old&new_exact or old&envelope or new_exact&envelope),"review overlap")
        ledger=[]
        for f in prior["targets"][cc]["families"]:
            name=f["family"]
            own=families[name]
            e=own&(old|new_exact)
            u=own&envelope
            residual=own-e-u
            ledger.append(dict(family=name,status=f["status"],exact_profiles=len(e),
                conservative_profiles=len(u),residual_profiles=len(residual),
                residual_identities=sorted(residual),reachability_proven=False))
        require(sum(x["exact_profiles"] for x in ledger)==len(old|new_exact),"exact reconciliation")
        require(sum(x["conservative_profiles"] for x in ledger)==len(envelope),"envelope reconciliation")
        require(sum(x["exact_profiles"]+x["conservative_profiles"]+x["residual_profiles"] for x in ledger)==target["logical_profiles"],"master reconciliation")
        residual=sum(x["residual_profiles"] for x in ledger)
        reports[cc]=dict(reviews=reviews,families=ledger,exact_profiles=len(old|new_exact),
                         conservative_profiles=len(envelope),residual_profiles=residual)
        print(f"DKR_R126_S9C3A2D3B2_TARGET cc={cc} exact_profiles={len(old|new_exact)} conservative_profiles={len(envelope)} residual_profiles={residual} families={len(ledger)}",flush=True)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2d3b2.source.v1",source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_sources=REVIEW,targets=reports,census_counts=prior["census_counts"],coverage="partial",
        compilation=False,dependency_rules_emitted=False,native_verified=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test():
    exact,ops=contracts()
    fixture={**exact,**{f:{(o,"fixture.impl") for o in names} for f,names in ops.items()}}
    require(len(reconcile(fixture,exact,ops))==12,"positive fixture")
    for f in ("qwen4-ple-state","rms-variants"):
        bad={**fixture,f:set()}
        try: reconcile(bad,exact,ops)
        except ValueError: pass
        else: raise AssertionError("missing contract accepted")
    print("DKR_R126_S9C3A2D3B2_SELF_TEST=PASS exact_profiles=49 reviewed_families=12 negative_cases=2")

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
    print("DKR_R126_S9C3A2D3B2_SOURCE=PARTIAL_REVIEW_COMPLETE coverage=partial compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
