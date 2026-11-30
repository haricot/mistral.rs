#!/usr/bin/env python3
"""D.3B.3: attention/KV adapter identity and geometry review, not model closure."""
import argparse
import itertools
import json
from pathlib import Path
from collections import defaultdict
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d3b2_adapters as previous

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
P="mistralrs-paged-attn/src/cuda/backend/"
REVIEW={
    P+n+".rs":h for n,h in (
    ("paged_decode_dynamic","89b02e9243df19a42e6d321c5f4d22c578003ce8"),
    ("paged_v2_dynamic","97db503279a4196525c6aae1be4e58429549bab3"),
    ("paged_fp8_dynamic","7675e7aecabf93ed87d3b539c29b9ac34f2ee741"),
    ("paged_options_dynamic","4535bbb33ccaff73e0a085937d8d8f743d9d46ce"),
    ("flashinfer_decode_dynamic","76cacfacfd136c4565f990d6dd3e941a933752d8"),
    ("flashinfer_hnd_io_dynamic","c8bfc1d6ce53fcfa87350a6e17331ef059ee957b"),
    ("mla_cache_io_dynamic","e37be1cc4ec97de3e56f4e2ecfc73461724dc37e"),
    ("mla_decode_dynamic","51537b18294c17d717ce536dfba1341056d87e2e"),
    ("kv_cache_ops_dynamic","d90f0029e54fe05b5c0c21b8bd7d488e6f4718e6"),
    ("kv_fp8_gather_dynamic","f4da7275eec6cf62bb34eb91d0201c9f52fab5e5"),
    ("kv_fp8_write_dynamic","751b4b8bdb3a5123168f5fe8500514beb1e1fe63"),
    ("kv_gather_dynamic","d1414bb5b8d8fa48f552ddd7f51f8daef6933fd6"),
    ("kv_scales_dynamic","9a97f0a5de6156012d9189df46d1ff230c99045b"),
    ("kv_strided_store_dynamic","ae5726629e38c9785693f25303beb247c1fbcfd3"),
    ("prefill_sinks_dynamic","308ea36378b2c5bed3c7f828cb6cce9a5f3377ba"))}
REVIEW.update({
    "mistralrs-core/src/cuda/attention_prep_dynamic.rs":"cd9b4724223600146edcd814ff2ea2615267febb",
    "mistralrs-quant/src/rotary/dynamic.rs":"fec8fd417bd44112a0607262e1abd93a9189fd67"})
DTYPES=("f16","bf16","f32")
HEADS=(64,128,256,512)
GROUPS=(1,2,3,4,5,6,7,8,16)

def geometry(cc,width,hd,g):
    # Independent finite search matching the reviewed adapter's preference:
    # preserve safe old geometry, otherwise largest tile, closest thread count,
    # then smallest z. No runtime policy is installed by this oracle.
    stages=2 if cc>=80 else 1
    x=hd//max(16//width,hd//32)
    intended=max(128,x*g)
    z=intended//(x*g)
    tile=(2 if width==1 else 4) if g==1 else 1
    shared=2*stages*tile*g*z*hd*width+max(tile*intended*8,2*g*z*4)
    if x*g*z%32==0 and (z==1 or 2*stages*tile*width>=4) and shared<=48*1024:
        return ([x,g,z],shared)
    choices=[]
    for t in range(1,tile+1):
        for zz in range(1,1024//(x*g)+1):
            threads=x*g*zz
            if threads%32: continue
            stage=2*stages*t*g*zz*hd*width
            state=4*g*zz*hd if zz>1 else 0
            sm=max(stage+t*threads*8,max(stage,state)+2*g*zz*4)
            if sm<=48*1024:
                choices.append((-t,abs(threads-intended),zz,sm))
    if not choices: return None
    _,_,zz,sm=min(choices)
    return ([x,g,zz],sm)

def flash_contract(cc):
    decode={}
    merge={}
    rejected=[]
    for dt,hd in itertools.product(DTYPES,HEADS):
        width=4 if dt=="f32" else 2
        x=hd//max(16//width,hd//32)
        y=128//x
        merge[(f"attention.flashinfer.merge.d{hd}.v1",f"cuda.flashinfer_merge.{dt}.d{hd}.v1")]=([x,y,1],4*y*hd*width+512)
        for cache,g in itertools.product(("plain","fp8"),GROUPS):
            geom=geometry(cc,1 if cache=="fp8" else width,hd,g)
            if geom is None:
                rejected.append(dict(dtype=dt,cache=cache,head=hd,group=g))
                continue
            for w,s,mode in itertools.product(range(2),range(2),("direct","partition")):
                suffix=f"d{hd}.g{g}.w{w}.s{s}.{mode}.v1"
                decode[("attention.flashinfer.decode."+suffix,f"cuda.flashinfer_decode.{dt}.{cache}.safe2.{suffix}")]=geom
    require(len(decode)//8+len(rejected)==216,"geometry partition drift")
    return decode,merge,rejected

def envelopes():
    p="attention.paged."
    k="kv_cache."
    a="attention.prep."
    return {
        "attention-prep":{f"{a}{kind}.b{b}.v1" for kind in ("norm","qk","qk_pos","qkv_pos") for b in (32,64,128,256,512,1024)}|
            {a+x+".v1" for x in ("sincos","rotary","rotary_pos","gdn_norm.generic","gdn_norm.warp","gdn_norm.rows4")}|
            {"layout.pack_completion_u32.v1"},
        "paged-decode":{p+"decode.online.v1"},
        "paged-v2":{p+"v2.partition.p256.v1",p+"v2.merge.p256.v1"},
        "paged-fp8":{p+"fp8_decode.online.v1"},
        "paged-fp8-v2":{p+"fp8_v2.partition.p256.v1"},
        "paged-options":{p+f"options.{c}_{a}.p256.v1" for c in ("plain","fp8") for a in ("alibi","noalibi")}|{p+"options.sink_merge.p256.v1"},
        "flashinfer-hnd-io":{k+f"flashinfer.hnd.store_{c}.b256.v1" for c in ("plain","fp8")}|
            {k+f"flashinfer.hnd.gather_{c}_{b}_{o}.b256.v1" for c,b,o in itertools.product(("plain","fp8"),("i32","u32"),("i32","u32"))},
        "mla-cache-io":{k+f"mla.{m}.b256.v1" for m in ("store","gather")},
        "mla-decode":{"attention.mla.decode.ckv512.kpe64.v1"},
        "kv-cache-ops":{k+"copy_blocks.bytes.b256.v1",k+"reshape_store.vllm.b256.v1"},
        "kv-fp8-io":{k+x+".vllm.b256.v1" for x in ("fp8_store","fp8_gather","store_strided","fp8_store_strided")},
        "kv-gather":{k+"gather.vllm.contiguous.v1"},
        "kv-scales":{k+"scale_update.atomic_max.v1"},
        "prefill-sinks":{f"attention.prefill.sinks.{m}.{s}.d{d}.v1" for m,s,d in itertools.product(("dense","varlen","packed"),("plain","sink"),(64,80,96,112,128,192,256))},
    }

def reconcile(families,cc):
    decode,merge,rejected=flash_contract(cc)
    reviews={}
    for f,expected in (("flashinfer-decode",decode),("flashinfer-merge",merge)):
        actual=families.get(f,{})
        require(set(actual)==set(expected),"exact identity mismatch: "+f+
                " missing="+str(sorted(set(expected)-set(actual)))+
                " extra="+str(sorted(set(actual)-set(expected))))
        for key,(block,shared) in expected.items():
            row=actual[key]
            require(row["block"]==block and row["shared_mem_bytes"]==shared,"geometry mismatch: "+str(key))
        reviews[f]=dict(kind="exact_identity_geometry_review",profiles=sorted(expected))
    for f,expected in envelopes().items():
        actual=families.get(f,{})
        require(actual and {o for o,i in actual}==expected,"operation envelope mismatch: "+f)
        reviews[f]=dict(kind="conservative_operation_envelope",profiles=sorted(actual))
    # Adapter-local stage relations only; not ProfileDependency declarations.
    relations=[]
    for o,i in sorted(decode):
        if o.endswith(".partition.v1"):
            dt=i.split(".")[2]
            hd=int(o.split(".")[3][1:])
            target=(f"attention.flashinfer.merge.d{hd}.v1",f"cuda.flashinfer_merge.{dt}.d{hd}.v1")
            require(target in merge,"partition merge missing")
            relations.append(dict(partition=[o,i],merge=list(target)))
    require(len(relations)*2==len(decode),"partition relation count")
    return reviews,rejected,relations

def audit(root,explicit=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=previous.audit(root,explicit)
    plans=inventory.audit(root)
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),"provenance mismatch")
    for path,digest in REVIEW.items():
        require(census.blob((root/path).read_bytes())==digest,"reviewed source changed: "+path)
    reports={}
    for cc,target in plans["targets"].items():
        families=defaultdict(dict)
        for record in target["inventory"]:
            for row in record["rows"]:
                o,i,c=inventory.identity(row)
                require(c==int(cc) and (o,i) not in families[record["family"]],"duplicate or wrong target")
                families[record["family"]][o,i]=row
        reviews,rejected,relations=reconcile(families,int(cc))
        ledger=[]
        for old in prior["targets"][cc]["families"]:
            f=old["family"]
            residual=set(map(tuple,old["residual_identities"]))
            review=reviews.get(f)
            new=set(map(tuple,review["profiles"])) if review else set()
            require(new<=residual,"review overlaps previous coverage: "+f)
            exact=old["exact_profiles"]+(len(new) if review and review["kind"]=="exact_identity_geometry_review" else 0)
            conservative=old["conservative_profiles"]+(len(new) if review and review["kind"]=="conservative_operation_envelope" else 0)
            left=residual-new
            require(exact+conservative+len(left)==len(families[f]),"family reconciliation: "+f)
            ledger.append(dict(family=f,status=old["status"],exact_profiles=exact,conservative_profiles=conservative,
                residual_profiles=len(left),residual_identities=sorted(left),reachability_proven=False))
        totals={k:sum(r[k] for r in ledger) for k in ("exact_profiles","conservative_profiles","residual_profiles")}
        require(sum(totals.values())==target["logical_profiles"],"master reconciliation")
        reports[cc]=dict(**totals,families=ledger,reviews=reviews,quarantined_geometries=rejected,
            partition_merge_relations=relations,dependency_rules_emitted=False)
        print(f"DKR_R126_S9C3A2D3B3_TARGET cc={cc} "+ " ".join(f"{k}={v}" for k,v in totals.items())+
            f" reviewed_families={len(reviews)} eligible_geometries={len(relations)//4} quarantined_geometries={len(rejected)} partition_merge_relations={len(relations)}",flush=True)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2d3b3.source.v1",source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_sources=REVIEW,targets=reports,coverage="partial",compilation=False,dependency_rules_emitted=False,
        native_verified=False,consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test():
    for cc in (61,80):
        d,m,q=flash_contract(cc)
        fixture={f:{key:dict(block=b,shared_mem_bytes=s) for key,(b,s) in rows.items()}
                 for f,rows in (("flashinfer-decode",d),("flashinfer-merge",m))}
        fixture.update({f:{(o,"fixture.impl"):{} for o in ops} for f,ops in envelopes().items()})
        reviews,rejected,relations=reconcile(fixture,cc)
        require(len(reviews)==16 and rejected==q and len(relations)*2==len(d),"positive fixture")
        for family in ("flashinfer-decode","flashinfer-merge","paged-options"):
            bad={**fixture,family:{}}
            try: reconcile(bad,cc)
            except ValueError: pass
            else: raise AssertionError("missing contract accepted")
        key=min(d)
        bad={**fixture,"flashinfer-decode":{**fixture["flashinfer-decode"],key:dict(block=[1,1,1],shared_mem_bytes=0)}}
        try: reconcile(bad,cc)
        except ValueError: pass
        else: raise AssertionError("wrong geometry accepted")
    # S9B4D5 safe2 supersedes the older S9B4D3 139/77 baseline.
    for cc,eligible,quarantined in ((61,215,1),(80,209,7)):
        d,m,q=flash_contract(cc)
        require(len(d)==eligible*8 and len(m)==12 and len(q)==quarantined,
                f"SM{cc} safe2 baseline drift: decode={len(d)} merge={len(m)} quarantined={len(q)}")
    require(flash_contract(61)[2]==[dict(dtype="f32",cache="plain",head=512,group=16)],
            "SM61 safe2 quarantine identity drift")
    print("DKR_R126_S9C3A2D3B3_SELF_TEST=PASS targets=2 reviewed_families=16 negative_cases=8")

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
    print("DKR_R126_S9C3A2D3B3_SOURCE=PARTIAL_REVIEW_COMPLETE coverage=partial compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
