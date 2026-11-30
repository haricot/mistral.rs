#!/usr/bin/env python3
"""D.3B.4: quantization adapter review; exact and conservative evidence only."""
import argparse
import itertools
import json
import re
from pathlib import Path
from collections import defaultdict
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d3b3_attention as previous

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
Q="mistralrs-quant/src/"
REVIEW={Q+p+".rs":h for p,h in (
    ("typed_quant_launch","49f21fae4477505291dc3560371588f28ed7837d"),
    ("afq/dynamic","111e3978c8222889ea5808474e0e6eb3f5e6f37d"),
    ("hqq/dynamic","d4ab5d1c21c9e0354fa40dbef75ef798acd91d95"),
    ("bitsandbytes/dynamic","898730c7508878af0c65087bb3565e263e9ed772"),
    ("mxfp8/cuda_dynamic","b14797bbd5e680785f90cc9f466a797bad5202dd"),
    ("gptq/reconstruct_dynamic","70e79f689c62e6d1e26b850d69b63b2c6972837e"),
    ("gptq/marlin_dynamic","723a80bdca88b6f1d1976c2c88dd99840fb52081"),
    ("gptq/marlin_repack_dynamic","e35b02e51f70bb82be43f91345a68542b56ac6f0"),
    ("embedding/cuda_dynamic","742048eb209496afad156b45cd8ba143e1dbfd27"),
    ("embedding/packing_dynamic","c18e4ea4383db4520e31e9c2691e5a90571a2c9a"),
    ("cuda_memory_dynamic","360475f9c5807b3bdcb65d88c7831711f34d5021"),
    ("moe/typed_cuda","4eb53e7bbb28d4fc8626a02ff1fa0ff7a81a41a6"),
    ("gguf/mmq_dynamic","b93a5b28fe387f428f879d1cf90ba4e7a71e0e99"),
    ("gguf/mmvq_dynamic","b83f5f4b22152706a3a3487e8166350220061e40"),
    ("gguf/moe_dynamic","4a7ce76eba0628835f83368343be02ccbafc8ba3"),
    ("nvfp4/dequant_dynamic","4036a33f66627086f6e68c07d2c73169574f1c04"),
    ("nvfp4/gemv_dynamic","0a1d5e5623b87a3184662ac43922be3cd6bd87cd"),
    ("quantized_gemm_dynamic","1c914cce2c56244f0fea60ce096ec47d3e4b864d"),
    ("quantized_gemv_dynamic","324cd9f1b51da7254e6cd82ed2dd037712e6158e"),
    ("unquantized/dense_gemm_dynamic","61954ffcde0ebd05276cbd9a19d04d8688687b00"),
    ("gemv/dynamic","cc6deeccf9e41120910dedec0acdd445fe0fa9ec"),
    ("routed_gemv/dynamic","cab9feda6d27b1a4eadeffbf356b44b3a8ceea75"),
    ("scalar_fp8/dynamic","39d34c37dd30846db269cf22bee02a2b5374d63b"),
)}
REVIEW.update({
    "mistralrs-core/src/cuda/moe_dynamic.rs":"e4bd725f7764f2fa2e31609d9d6e1f47208f3351",
    "mistralrs-kernel-runtime/src/mapped_memory.rs":"15367953fc1eecbb756a4f7a05fcd16a89bc34f3",
})
DT=("f16","bf16","f32")
FMT=("q4_0","q4_1","q5_0","q5_1","q8_0","q2_k","q3_k","q4_k","q5_k","q6_k")
FMT_EXT=FMT+("q8_1",)
LAYOUTS=("d4","ds4","d2s6")
SM61_ONLY=set("gguf-mmq gguf-moe-compact gguf-glu-encode gguf-gated-mix gguf-moe-glu-encode gguf-moe-decode gguf-residual gguf-grouped-row".split())

def exact_contracts(cc):
    out=defaultdict(set)
    def typed(f,family,op,dt):
        out[f].add((f"quant.{family}.{op}.{dt}.v1",f"cuda.dkr_{family}_{op}_{dt}.v1"))
    for dt in DT:
        # qmm is present in the producer but not invoked by this reviewed adapter.
        for op in ("quant","dequant","qmv","routed"):
            typed("afq-dense","afq",op,dt)
        for op in ("dequant_u8","dequant_i32"):
            typed("hqq","hqq",op,dt)
        for op in ("int8","fp4","nf4"):
            typed("bitsandbytes","bnb",op,dt)
        for op in ("quantize","packed","dequantize","dense","vector4","vector8"):
            typed("mxfp8-dense","mxfp8",op,dt)
        if cc>=80 and dt!="f32":
            typed("mxfp8-dense","mxfp8","wmma",dt)
        for mode,row,ids in itertools.product(("plain","scaled","affine","mapped"),("none","row"),("u32","i64")):
            typed("embedding-gather","embedding",f"{mode}_{row}_{ids}",dt)
        for op in ("scale","int4","int8"):
            typed("embedding-pack","embedding_pack",op,dt)
    for dt in ("u8","u32"):
        typed("hqq","hqq","pack",dt)
    for mode,bits in itertools.product(("gptq","exllama"),(2,3,4,8)):
        typed("gptq-reconstruct","gptq_reconstruct",f"{mode}{bits}","f16")
        if mode=="exllama" or bits in (4,8):
            typed("gptq-gemm","gptq_gemm",f"{mode}{bits}","f16")
    out["mapped-memory"].add(("memory.mapped.touch_pages.v1","cuda.dkr_mapped_memory_touch_pages.v1"))
    for op in ("align.init","align.count","align.prefix","align.scatter","act.bf16","sum.bf16","capacity"):
        out["quant-moe"].add((f"quant.moe.{op}.v1","cuda.dkr_quant_moe_"+op.replace(".","_")+".v1"))
    # The 66 explicitly reviewed tile names: no F32 or SM61 Marlin.
    out["marlin"]=set()
    if cc>=80:
        tiles=[(1,128,128)]+[(m,256,64) for m in (1,2,3)]+[(m,128,64) for m in (1,2,3,4)]+[(m,64,128) for m in (1,2,3)]
        for family,(m,n,k),group,dt in itertools.product(("gptq","awq"),tiles,("col","64","128"),("f16","bf16")):
            typed("marlin","marlin",f"{family}_m{m}_n{n}_k{k}_g{group}",dt)
        for op,dt in itertools.product(("gptq4","gptq4_perm","gptq8","gptq8_perm","awq4","awq8"),("i32","u32")):
            typed("marlin","marlin_repack",op,dt)
    return dict(out)

def envelope_contracts(cc):
    q="quant.gguf."
    variants=lambda f: [f"b{n}" for n in range(1,9)]+([] if f in ("q2_k","q3_k") else ["prefetch"])
    ops={
        "gguf-mmvq":{q+f"mmvq.{f}.{v}.v1" for f in FMT for v in variants(f)}|{q+"q8_1.row.encode.v1"},
        "gguf-mmvq-fused":{q+f"mmvq.fused.{kind}.{f}.b{b}.v1" for f,kind,b in itertools.product(FMT,("qkv","glu"),range(1,9))}|
            {q+f"mmvq.fused.qkv.{f}.prefetch.v1" for f in FMT if f not in ("q2_k","q3_k")}|
            {q+f"moe.indexed_mmvq.{f}.v1" for f in FMT_EXT},
        "gguf-mmq":{q+f"mmq.{f}.x{x}.{b}.v1" for f,x,b in itertools.product(FMT,range(8,65,8),("full","tail"))}|
            {q+f"q8_1.mmq.{l}.encode.v1" for l in LAYOUTS},
        "gguf-moe-compact":{q+f"moe.compact.{f}.{b}.v1" for f,b in itertools.product(FMT,("full","tail"))}|
            {q+"moe."+op+".v1" for op in ("init","count","prefix","scatter","worklist","fill")}|
            {q+f"moe.encode.{l}.v1" for l in LAYOUTS},
        "gguf-glu-encode":{q+f"glu.{l}.encode.v1" for l in LAYOUTS},
        "gguf-moe-glu-encode":{q+f"moe.glu.encode.{l}.v1" for l in LAYOUTS},
        "gguf-gated-mix":{q+f"mix.{f}.v1" for f in FMT_EXT}|{q+"mix.silu.encode.v1"},
        "gguf-moe-decode":{q+f"moe.decode.{kind}.{f}.{v}.v1" for kind,f,v in itertools.product(("gate","down"),FMT_EXT,("direct","prefetch","stage16","stage8","stage4"))},
        "gguf-grouped-row":{q+f"grouped_row.{f}.{m}.v1" for f,m in itertools.product(FMT_EXT,("sorted","weighted"))},
        "gguf-residual":{q+f"lora.{kind}.{f}.v1" for kind,f in itertools.product(("gate","down"),FMT_EXT)}|
            {q+f"mixed.{f}.{m}.v1" for f,m in itertools.product(FMT,("direct","prefetch"))},
        "fp4-dequant":{f"quant.fp4.dequant.{f}.v1" for f in ("nvfp4","mxfp4")},
        "fp8-cast":{f"quant.fp8_e4m3.{m}.v1" for m in ("encode","decode")},
        "nvfp4-gemm":{f"quant.nvfp4.gemm.{m}.t16.v1" for m in ("plain","bias")},
        "nvfp4-gemv":{f"quant.nvfp4.gemv.{m}.b128.v1" for m in ("plain","bias")},
        "quant-gemm":{"quant.fp8.blockwise.gemm.t16.v1"}|{f"quant.mxfp4.gemm.{m}.t16.v1" for m in ("plain","bias")},
        "quant-gemv":{"quant.fp8.blockwise.gemv.b128.v1"}|{f"quant.mxfp4.gemv.{m}.b128.v1" for m in ("plain","bias")},
        "dense-gemm":{f"linear.gemm.{m}.t16.v1" for m in ("plain","bias")},
        "dense-gemv":{f"linear.gemv.{m}.b128.v1" for m in ("plain","bias")},
        "routed-quant":{f"moe.routed.{f}.{m}.plain.v1" for f,m in itertools.product(("fp8","mxfp8","mxfp4","nvfp4"),("gemv","gemm"))},
        "moe":{"moe.grouped_gemm.v1"},
    }
    if cc!=61:
        for f in SM61_ONLY: ops[f]=set()
    return ops

GGUF_COUNTS={"gguf-mmq":489,"gguf-mmvq":267,"gguf-mmvq-fused":515,"gguf-moe-compact":35,
    "gguf-glu-encode":9,"gguf-moe-glu-encode":9,"gguf-gated-mix":36,"gguf-moe-decode":110,
    "gguf-grouped-row":22,"gguf-residual":126}
def reconcile(families,cc):
    reviewed={}
    exact=exact_contracts(cc)
    for f,keys in exact.items():
        actual=families.get(f,set())
        allowed_residual={("quant.afq.qmm."+dt+".v1","cuda.dkr_afq_qmm_"+dt+".v1") for dt in DT} if f=="afq-dense" else set()
        require(actual==keys|allowed_residual,"exact quant identity mismatch: "+f+
                " missing="+str(sorted((keys|allowed_residual)-actual))+" extra="+str(sorted(actual-keys-allowed_residual)))
        reviewed[f]=dict(kind="exact_identity_review",profiles=sorted(keys),excluded=not actual)
    for f,ops in envelope_contracts(cc).items():
        actual=families.get(f,set())
        require({o for o,i in actual}==ops,"quant operation envelope mismatch: "+f+
                " missing="+str(sorted(ops-{o for o,i in actual}))+" extra="+str(sorted({o for o,i in actual}-ops)))
        if f in GGUF_COUNTS:
            require(len(actual)==(GGUF_COUNTS[f] if ops else 0),"GGUF profile count mismatch: "+f)
        reviewed[f]=dict(kind="conservative_operation_envelope",profiles=sorted(actual),excluded=not actual)
    return reviewed

def local_relations(cc,available):
    # Alternative/sequence evidence, deliberately no unconditional profile edges.
    q="quant.gguf."
    rows=[
        ("mmvq",["gguf-mmvq"],[[q+"q8_1.row.encode.v1"]],"shared lhs before projection"),
        ("fused_mmvq",["gguf-mmvq-fused"],[[q+"q8_1.row.encode.v1"]],"QKV, GLU and indexed projections use row encode"),
    ]
    if cc==61:
        rows.extend([
            ("mmq",["gguf-mmq"],[[q+f"q8_1.mmq.{l}.encode.v1" for l in LAYOUTS],
                                [q+f"glu.{l}.encode.v1" for l in LAYOUTS]],"alternative encode domains; match layout and route"),
            ("compact_moe",["gguf-moe-compact"],[[q+f"moe.encode.{l}.v1" for l in LAYOUTS],
                                [q+f"moe.glu.encode.{l}.v1" for l in LAYOUTS]],"alternative encoders; dispatch/worklist/fill conditional on caller"),
            ("moe_decode",["gguf-moe-decode"],[[q+"q8_1.row.encode.v1"]],"row encode before gate and before down"),
            ("gated_mix",["gguf-gated-mix"],[[q+"q8_1.row.encode.v1"],[q+"mix.silu.encode.v1"]],"alternative activation encode"),
        ])
    out=[]
    for name,families,alternatives,note in rows:
        require(all(o in available for alt in alternatives for o in alt),"missing related operation: "+name)
        out.append(dict(route=name,consumer_families=families,encoder_alternatives=alternatives,note=note,
                        dependency_rule=False))
    return out

def validate_pins(pins):
    require(len(pins)==25,"reviewed source count drift")
    for path,digest in pins.items():
        require(re.fullmatch(r"[0-9a-f]{40}",digest) is not None,
                "malformed reviewed Git blob SHA-1: "+path)

def audit(root,explicit=None):
    validate_pins(REVIEW)
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    # Fail before running expensive cumulative inventories.
    for path,digest in REVIEW.items():
        actual=census.blob((root/path).read_bytes())
        require(actual==digest,"reviewed source changed: "+path+" expected="+digest+" actual="+actual)
    prior=previous.audit(root,explicit)
    plans=inventory.audit(root)
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),"provenance mismatch")
    reports={}
    for cc,target in plans["targets"].items():
        families=defaultdict(set)
        for rec in target["inventory"]:
            for row in rec["rows"]:
                o,i,c=inventory.identity(row)
                require(c==int(cc) and (o,i) not in families[rec["family"]],"duplicate or wrong target")
                families[rec["family"]].add((o,i))
        reviews=reconcile(families,int(cc))
        relations=local_relations(int(cc),{o for rows in families.values() for o,i in rows})
        ledger=[]
        for old in prior["targets"][cc]["families"]:
            f=old["family"]
            residual=set(map(tuple,old["residual_identities"]))
            review=reviews.get(f)
            new=set(map(tuple,review["profiles"])) if review else set()
            require(new<=residual,"review overlap: "+f)
            exact=old["exact_profiles"]+(len(new) if review and review["kind"]=="exact_identity_review" else 0)
            conservative=old["conservative_profiles"]+(len(new) if review and review["kind"]=="conservative_operation_envelope" else 0)
            left=residual-new
            require(exact+conservative+len(left)==len(families[f]),"family reconciliation: "+f)
            ledger.append(dict(family=f,status=old["status"],exact_profiles=exact,conservative_profiles=conservative,
                residual_profiles=len(left),residual_identities=sorted(left),reachability_proven=False))
        totals={k:sum(r[k] for r in ledger) for k in ("exact_profiles","conservative_profiles","residual_profiles")}
        require(sum(totals.values())==target["logical_profiles"],"master reconciliation")
        reports[cc]=dict(**totals,families=ledger,reviews=reviews,encoder_relation_evidence=relations)
        print(f"DKR_R126_S9C3A2D3B4_TARGET cc={cc} "+" ".join(f"{k}={v}" for k,v in totals.items())+
              f" reviewed_families={len(reviews)} excluded_families={sum(r['excluded'] for r in reviews.values())} encoder_relation_groups={len(relations)}",flush=True)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2d3b4.source.v1",source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_sources=REVIEW,targets=reports,coverage="partial",compilation=False,dependency_rules_emitted=False,
        native_verified=False,consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test():
    validate_pins(REVIEW)
    bad=dict(REVIEW)
    path=Q+"moe/typed_cuda.rs"
    bad[path]=bad[path][:-2]
    try: validate_pins(bad)
    except ValueError: pass
    else: raise AssertionError("truncated source pin accepted")
    for cc in (61,80):
        exact=exact_contracts(cc)
        require(len(exact["marlin"])==(144 if cc==80 else 0),"Marlin matrix drift")
        require(len(exact["mxfp8-dense"])==(20 if cc==80 else 18),"MXFP8 matrix drift")
        require(len(exact["embedding-gather"])==48,"embedding matrix drift")
        require(len(exact["afq-dense"])==12,"AFQ reviewed subset drift")
        fixture={f:set(v) for f,v in exact.items()}
        fixture["afq-dense"].update(("quant.afq.qmm."+dt+".v1","cuda.dkr_afq_qmm_"+dt+".v1") for dt in DT)
        for f,ops in envelope_contracts(cc).items():
            rows={(o,"fixture.impl") for o in ops}
            # Expand identities without changing the operation domain.
            if ops and f in GGUF_COUNTS:
                first=min(ops)
                rows.update((first,f"fixture.extra.{j}") for j in range(GGUF_COUNTS[f]-len(rows)))
            fixture[f]=rows
        reviewed=reconcile(fixture,cc)
        require(len(reviewed)==31,"review family count drift")
        require(len(reviewed["afq-dense"]["profiles"])==12,"unreviewed AFQ promoted")
        local_relations(cc,{o for rows in fixture.values() for o,i in rows})
        for f in ("hqq","gguf-mmvq","afq-dense","marlin"):
            bad={**fixture,f:(set() if f!="marlin" or cc==80 else {("invalid","invalid")})}
            try: reconcile(bad,cc)
            except ValueError: pass
            else: raise AssertionError("invalid contract accepted: "+f)
    print("DKR_R126_S9C3A2D3B4_SELF_TEST=PASS targets=2 reviewed_families=31 negative_cases=9")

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
    print("DKR_R126_S9C3A2D3B4_SOURCE=PARTIAL_REVIEW_COMPLETE coverage=partial compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
