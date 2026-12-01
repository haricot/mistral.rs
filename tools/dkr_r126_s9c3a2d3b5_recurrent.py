#!/usr/bin/env python3
"""D.3B.5: recurrent/state-space and LoRA adapter review; no runtime rules."""
import argparse
import itertools
import importlib.util
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d3b4_quantization as previous

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
P="mistralrs-core/src/cuda/"
L="mistralrs-quant/src/lora/dynamic/"
REVIEW={
    P+"gdn.rs":"4919d84957152fa276f3607b09af44097a1dbe11",
    P+"gdn_recurrence_dynamic.rs":"d7057de1d9962a918e262a6665bfc368986ba520",
    P+"gdn_preparation_dynamic.rs":"7bf5e57900c9d493fddda4aa065ed9d967504d0f",
    P+"gdn_decode_dynamic.rs":"c00dbda5f07fed283f67ef1958a2262f543f066a",
    P+"gdn_transaction_dynamic.rs":"9b734de2929e713e007a0cb10fcf5d86162b8430",
    P+"gdn_checkpoint_dynamic.rs":"f18370dc9201b8c1b2cb736e104c87515ea575de",
    P+"gdn_speculative_dynamic.rs":"a2d11a2daafd8a65ce97c704ebb9a9445bfbc1f2",
    P+"ssm.rs":"72d80ac569945fd1faeeeaeea9027ddd97732ad3",
    P+"ssm_dynamic.rs":"96e2ae40b59593684671f645adbb71740846c2fc",
    P+"dynamic_conv.rs":"d2fb4b8a01290e2e2aeaf97abeeefb5299a88352",
    P+"dflash_context_dynamic.rs":"e49400d88ae6f1f5345193844a207986699bb537",
    P+"hyper_connection_dynamic.rs":"310299526a68e4e4b0c518e1d721211dd8329b3a",
    "mistralrs-quant/src/lfm3_dynamic.rs":"2729ae8427c4ad9665dfe03cca0ac37620d0a4a1",
    "mistralrs-quant/src/lfm3_conv/cuda.rs":"78c9e722ff20fb7c831b1110778c8f04bf226079",
    "mistralrs-quant/src/lfm3_spatial_conv.rs":"8ebf0c372a4ef389d690170c12849319899ef129",
    L+"cuda.rs":"d0ac6781a8b48538b0959c793b0393e19c39c36a",
    L+"moe_cuda.rs":"fa6bc04621100d7dcda8abc1919d9ac846a822fd",
    L+"execution.rs":"1d3e847ba44269e53057a64bf605cf69d7fb0021",
    L+"expert_cuda.rs":"ca0be5287d9c15810bcd52e2e6a714cade2ccfca",
    "mistralrs-quant/src/typed_quant_launch.rs":"49f21fae4477505291dc3560371588f28ed7837d",
}
DT=("f16","bf16","f32")
HALF=DT[:2]

def validate_pins(pins):
    require(set(pins)==set(REVIEW),"reviewed source set drift")
    for path,digest in pins.items():
        require(re.fullmatch(r"[0-9a-f]{40}",digest) is not None,"malformed reviewed Git blob SHA-1: "+path)

def contracts(cc):
    require(cc in (61,80),"unsupported review target")
    exact=defaultdict(set)
    envelopes=defaultdict(set)
    def add(dest,f,op,entry):
        dest[f].add((op+".v1","cuda."+entry+".v1"))
    def lora(f,family,tag):
        add(exact,f,"quant."+family+"."+tag,"dkr_"+family+"_"+tag.replace(".","_"))
    for dt in HALF:
        for mode in ("shrink","expand_add"):
            lora("dense-lora","dense_lora",mode+"."+dt)
    for mode in ("reset","count","scan_tiles","scan_sums","finalize","scatter"):
        lora("routed-metadata","routed_metadata",mode+".u32")
    for mode,dt in itertools.product(("direct","grouped_shrink","grouped_expand"),DT):
        lora("routed-simt","routed_simt",mode+"."+dt)
    exact["routed-wmma"]=set()
    if cc>=80:
        for dt in HALF:
            lora("routed-wmma","routed_wmma","grouped."+dt)
    for op,entry in (("pack.range","pack_range"),("pack.gather","pack_gather"),("keys","context_keys")):
        for dt in DT:
            add(exact,"dflash-context","dflash.context."+op+"."+dt,"dkr_dflash_"+entry+"_"+dt)
    for op,entry in (("silu","silu"),("norm","norm"),("mix","mix"),("combine","combine"),("combine.norm","combine_norm")):
        for dt in DT:
            add(exact,"hyper-connection","hyper.connection."+op+"."+dt,"dkr_hc_"+entry+"_"+dt)
    for mode,dt,wt in itertools.product(("scalar","vector"),HALF,HALF):
        add(exact,"hyper-connection","hyper.connection.up."+mode+"."+dt+"."+wt,"dkr_hc_up_"+mode+"_"+dt+"_"+wt)

    # Recurrent adapters request operations plus typed arguments and geometry.
    # Retain the full independently enumerated identity envelope, not a claim
    # that every geometry/dtype combination is reachable from a real model.
    rec=("scalar64","scalar128","fallback","warp64","warp128","vm1","vm2","vm4","vm8",
         "chunk32k64","chunk64k64","chunk32k128","vmchunk32")
    if cc>=80:
        rec+=("chunk64k128","vmchunk64")
    for dt,v in itertools.product(DT,rec):
        add(envelopes,"gdn-recurrence","gdn.recurrence."+v,"dkr_gdn_recurrence_"+dt+"_"+v)
    for dt,v in itertools.product(HALF,("update","update4","full","full4","save")):
        add(envelopes,"gdn-recurrence","gdn.conv."+v,"dkr_gdn_conv_"+dt+"_"+v)
    for dt in ("bf16","f32"):
        for op,entry in (("pack","pack"),("unpack","unpack"),("extract","extract")):
            add(envelopes,"gdn-preparation","gdn.ragged."+op,"dkr_gdn_"+entry+"_"+dt)
    for dt,out in itertools.product(HALF,("f32","bf16")):
        add(envelopes,"gdn-preparation","gdn.prepare","dkr_gdn_prepare_"+dt+"_"+out)
    for dt in HALF:
        add(envelopes,"gdn-preparation","gdn.gating","dkr_gdn_gating_"+dt)
    for v in ("warp","rows4"):
        add(envelopes,"gdn-preparation","gdn.fp8."+v,"dkr_gdn_fp8_"+v)
    for dt,sd in itertools.product(HALF,DT):
        variants=("k64","k128","fallback")
        if cc>=80:
            variants+=("cooperative","pipelined")
            if dt=="bf16":
                variants+=("vm4","vm32")
        for v in variants:
            add(envelopes,"gdn-decode","gdn.decode."+v,"dkr_gdn_decode_"+dt+"_"+sd+"_"+v)
    for dt,sd,mode in itertools.product(HALF,DT,("commit","apply")):
        suffix=dt+"_"+sd
        add(envelopes,"gdn-transaction","gdn.tx."+mode+"."+suffix,"dkr_gdn_tx_"+mode+"_"+suffix)
    for dt in HALF:
        add(envelopes,"gdn-transaction","gdn.tx.stage."+dt,"dkr_gdn_tx_stage_"+dt)
    add(envelopes,"gdn-transaction","gdn.tx.publish","dkr_gdn_tx_publish")
    for dt in HALF:
        add(envelopes,"gdn-checkpoint","gdn.commit.conv","dkr_gdn_commit_conv_"+dt)
        for sd,layout in itertools.product(DT,("km","vm")):
            add(envelopes,"gdn-checkpoint","gdn.commit.rec."+layout,"dkr_gdn_commit_rec_"+dt+"_"+sd+"_"+layout)
        for suffix in ("","4"):
            for mode in ("conv","pending"):
                add(envelopes,"gdn-checkpoint","gdn.checkpoint."+mode+suffix,"dkr_gdn_cp_"+mode+suffix+"_"+dt)
    for dt,sd,mode in itertools.product(HALF,DT,("km","vm","vm128")):
        add(envelopes,"gdn-speculative","gdn.spec.plain."+mode,"dkr_gdn_spec_plain_"+dt+"_"+sd+"_"+mode)
    for dt,sd,mode in itertools.product(HALF,DT,("checkpoint","batch","direct")):
        for reduction in (("paired","serial") if sd=="f32" else ("paired",)):
            for out in (("native","fp8") if dt=="bf16" else ("native",)):
                add(envelopes,"gdn-speculative","gdn.spec.fused."+mode+"."+out+"."+reduction,
                    "dkr_gdn_spec_fused_"+dt+"_"+sd+"_"+mode+"_"+out+"_"+reduction)
    if cc>=80:
        for v in ("native","fp8","advance","clear","flush"):
            add(envelopes,"gdn-speculative","gdn.spec.deferred."+v,"dkr_gdn_spec_deferred_"+v)
    for cf in (1,2,4,8):
        envelopes["ssm"].add((f"state_space.ssm_scan_f32.cf{cf}.v1",f"cuda.ssm_scan.f32.cf{cf}.v1"))
    for dt,v in itertools.product(DT,("k2","generic")):
        add(envelopes,"dynamic-conv","convolution.dynamic."+v,"dkr_dynamic_conv_"+dt+"_"+v)
    for dt in DT:
        for mode,bias in itertools.product(("generic","width7"),("nobias","bias")):
            add(envelopes,"lfm3-conv","lfm3.causal."+mode+"."+bias,"dkr_lfm3_causal_"+dt+"_"+mode+"_"+bias)
        add(envelopes,"lfm3-conv","lfm3.spatial","dkr_lfm3_spatial_"+dt)
    require(not set(exact)&set(envelopes),"review family overlap")
    counts={f:len(v) for f,v in {**exact,**envelopes}.items()}
    require(counts=={"dense-lora":4,"routed-metadata":6,"routed-simt":9,"routed-wmma":2 if cc==80 else 0,
        "dflash-context":9,"hyper-connection":23,"gdn-recurrence":55 if cc==80 else 49,
        "gdn-preparation":14,"gdn-decode":36 if cc==80 else 18,"gdn-transaction":15,
        "gdn-checkpoint":22,"gdn-speculative":59 if cc==80 else 54,"ssm":4,"dynamic-conv":6,"lfm3-conv":15},
        "independent contract cardinality drift")
    return exact,envelopes

def reconcile(families,cc):
    exact,envelopes=contracts(cc)
    reviews={}
    for kind,table in (("exact_identity_review",exact),("conservative_identity_envelope",envelopes)):
        for f,expected in table.items():
            actual=families.get(f,set())
            require(actual==expected,"adapter identity mismatch: "+f+
                " missing="+str(sorted(expected-actual))+" extra="+str(sorted(actual-expected)))
            reviews[f]=dict(kind=kind,profiles=sorted(expected),excluded=not expected)
    return reviews

def plan_worker(script,family,cc):
    """Run only plan functions, in a child with the inventory native-execution guard."""
    sys.dont_write_bytecode=True
    sys.addaudithook(inventory.no_native)
    sys.path.insert(0,str(script.parent))
    spec=importlib.util.spec_from_file_location("dkr_b5_plan",script)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if family=="routed-wmma" and cc==61:
        require(mod.images(cc)==[] and mod.plan(cc)==[],"WMMA producer admitted on SM61")
        images={}
    else:
        images=inventory.plan_images(mod,family,cc)
        require(images and all(isinstance(rows,list) and rows for rows in images.values()),
                "empty source plan: "+family)
    print(json.dumps([row for rows in images.values() for row in rows]))

def preflight(root):
    """Check all independent contracts against actual producer plans before cumulative audits."""
    reports={}
    for cc in (61,80):
        exact,env=contracts(cc)
        families={}
        for family in sorted(set(exact)|set(env)):
            script=root/"kernel-packages/cuda"/family/"build.py"
            require(script.is_file(),"missing source planner: "+family)
            run=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                "--plan-worker",str(script),family,str(cc)],cwd=root,capture_output=True,text=True,timeout=60)
            require(run.returncode==0,family+f" SM{cc} source plan failed: "+run.stderr[-4000:])
            rows=json.loads(run.stdout)
            require(isinstance(rows,list),"malformed source plan: "+family)
            actual=set()
            for row in rows:
                o,i,c=inventory.identity(row)
                require(c==cc and (o,i) not in actual,"duplicate or wrong target in source plan: "+family)
                actual.add((o,i))
            families[family]=actual
        reconcile(families,cc)
        local_relations(cc,{o for rows in families.values() for o,i in rows})
        reports[str(cc)]=families
        print(f"DKR_R126_S9C3A2D3B5_PREFLIGHT=PASS cc={cc} families={len(families)} profiles={sum(map(len,families.values()))} gdn_decode={len(families['gdn-decode'])} compilation=false",flush=True)
    return reports

def local_relations(cc,available):
    # Ordered stages or alternatives only, not unconditional ProfileDependency.
    def q(f,tag):return "quant."+f+"."+tag+".v1"
    result=[]
    def add(name,stages,condition):
        require(all(o in available for stage in stages for o in stage),"missing local relation: "+name)
        result.append(dict(route=name,stages=stages,condition=condition,dependency_rule=False))
    for dt in HALF:
        add("dense_lora_"+dt,[[q("dense_lora","shrink."+dt)],[q("dense_lora","expand_add."+dt)]],
            "nonempty selected rows and admitted dense route")
    add("routed_metadata",[[q("routed_metadata",op+".u32")] for op in
        ("reset","count","scan_tiles","scan_sums","finalize","scatter")],
        "admitted grouped metadata construction; scan_sums follows scan_tiles")
    for dt in DT:
        add("routed_simt_grouped_"+dt,[[q("routed_simt","grouped_shrink."+dt)],
            [q("routed_simt","grouped_expand."+dt)]],"grouped SIMT route; direct route is an alternative")
    if cc>=80:
        for out in ("native","fp8"):
            add("gdn_deferred_"+out,[["gdn.spec.deferred."+out+".v1"],["gdn.spec.deferred.advance.v1"]],
                "admitted deferred state update")
        add("gdn_deferred_flush",[["gdn.spec.deferred.flush.v1"],["gdn.spec.deferred.clear.v1"]],
            "deferred flush path")
    return result

def extend(old,families,reviews):
    ledger=[]
    seen=set()
    for row in old:
        f=row["family"]
        require(f not in seen,"duplicate prior family: "+f)
        seen.add(f)
        residual=set(map(tuple,row["residual_identities"]))
        require(len(residual)==row["residual_profiles"],"prior residual cardinality: "+f)
        review=reviews.get(f)
        new=set(map(tuple,review["profiles"])) if review else set()
        require(new<=residual,"review overlaps previous coverage: "+f)
        require(residual<=families.get(f,set()),"unknown residual identity: "+f)
        exact=row["exact_profiles"]+(len(new) if review and review["kind"]=="exact_identity_review" else 0)
        conservative=row["conservative_profiles"]+(len(new) if review and review["kind"]=="conservative_identity_envelope" else 0)
        left=residual-new
        require(exact+conservative+len(left)==len(families.get(f,set())),"family reconciliation: "+f)
        ledger.append(dict(family=f,status=row["status"],exact_profiles=exact,conservative_profiles=conservative,
            residual_profiles=len(left),residual_identities=sorted(left),reachability_proven=False))
    require(set(families)<=seen and set(reviews)<=seen,"unreconciled family")
    return ledger

def audit(root,explicit=None):
    validate_pins(REVIEW)
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    for path,digest in REVIEW.items():
        actual=census.blob((root/path).read_bytes())
        require(actual==digest,"reviewed source changed: "+path+" expected="+digest+" actual="+actual)
    preflight_plans=preflight(root)
    prior=previous.audit(root,explicit)
    plans=inventory.audit(root)
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),"provenance mismatch")
    reports={}
    for cc,target in plans["targets"].items():
        families=defaultdict(set)
        seen=set()
        for rec in target["inventory"]:
            for row in rec["rows"]:
                o,i,c=inventory.identity(row)
                require(c==int(cc) and (o,i) not in seen,"duplicate or wrong target")
                seen.add((o,i))
                families[rec["family"]].add((o,i))
        reviews=reconcile(families,int(cc))
        require(all(families.get(f,set())==rows for f,rows in preflight_plans[cc].items()),
                "source preflight and cumulative inventory disagree")
        relations=local_relations(int(cc),{o for rows in families.values() for o,i in rows})
        ledger=extend(prior["targets"][cc]["families"],families,reviews)
        totals={k:sum(r[k] for r in ledger) for k in ("exact_profiles","conservative_profiles","residual_profiles")}
        require(sum(totals.values())==target["logical_profiles"],"master reconciliation")
        residual=[dict(family=r["family"],profiles=r["residual_profiles"],identities=r["residual_identities"],
                       reason="adapter selection evidence not reviewed in this tranche") for r in ledger if r["residual_profiles"]]
        reports[cc]=dict(**totals,families=ledger,reviews=reviews,local_relation_evidence=relations,residual_families=residual)
        print(f"DKR_R126_S9C3A2D3B5_TARGET cc={cc} "+" ".join(f"{k}={v}" for k,v in totals.items())+
              f" reviewed_families={len(reviews)} excluded_families={sum(r['excluded'] for r in reviews.values())} residual_families={len(residual)} local_relation_groups={len(relations)}",flush=True)
        for r in residual:
            print(f"DKR_R126_S9C3A2D3B5_RESIDUAL cc={cc} family={r['family']} profiles={r['profiles']}",flush=True)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2d3b5.source.v1",source_head=head,**snap,candle_pin=prior["candle_pin"],
        reviewed_sources=REVIEW,source_plan_preflight=True,targets=reports,coverage="partial",compilation=False,dependency_rules_emitted=False,
        native_verified=False,consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test(root=ROOT):
    negative=0
    def reject(fn):
        nonlocal negative
        try:fn()
        except ValueError:negative+=1
        else:raise AssertionError("invalid fixture admitted")
    validate_pins(REVIEW)
    path=next(iter(REVIEW))
    reject(lambda:validate_pins({**REVIEW,path:REVIEW[path][:-1]}))
    for cc in (61,80):
        exact,env=contracts(cc)
        fixture={**exact,**env}
        reviewed=reconcile(fixture,cc)
        require(len(reviewed)==15,"family count")
        local_relations(cc,{o for rows in fixture.values() for o,i in rows})
        old=[dict(family=f,status="planned",exact_profiles=0,conservative_profiles=0,
                  residual_profiles=len(v),residual_identities=sorted(v)) for f,v in fixture.items()]
        ledger=extend(old,fixture,reviewed)
        require(not any(r["residual_profiles"] for r in ledger),"fixture residual")
        for family in ("gdn-recurrence","gdn-speculative","routed-simt"):
            reject(lambda f=family:reconcile({**fixture,f:fixture[f]-{min(fixture[f])}},cc))
        family="routed-wmma"
        reject(lambda:reconcile({**fixture,family:set() if cc==80 else contracts(80)[0][family]},cc))
        f="gdn-decode";o,i=min(fixture[f])
        reject(lambda:reconcile({**fixture,f:(fixture[f]-{(o,i)})|{(o,i+".invalid")}},cc))
        # Even with a valid operation name, the WM-like value-major decode
        # specialization must not be admitted for F16 or Pascal BF16.
        illegal=("gdn.decode.vm4.v1",f"cuda.dkr_gdn_decode_{'bf16' if cc==61 else 'f16'}_f32_vm4.v1")
        reject(lambda:reconcile({**fixture,f:fixture[f]|{illegal}},cc))
        reject(lambda:extend(ledger,fixture,reviewed))
        reject(lambda:local_relations(cc,{o for rows in fixture.values() for o,i in rows if o!="quant.routed_metadata.scatter.u32.v1"}))
        other=("unreviewed.op.v1","cuda.unreviewed.v1")
        rest=dict(family="unreviewed",status="planned",exact_profiles=0,conservative_profiles=0,
                  residual_profiles=1,residual_identities=[other])
        kept=extend(old+[rest],{**fixture,"unreviewed":{other}},reviewed)
        require(kept[-1]["residual_identities"]==[other],"unreviewed identity promoted")
    preflight(root)
    print(f"DKR_R126_S9C3A2D3B5_SELF_TEST=PASS targets=2 reviewed_families=15 negative_cases={negative} source_plans=true")

def main():
    if len(sys.argv)>1 and sys.argv[1]=="--plan-worker":
        _,_,script,family,cc=sys.argv
        plan_worker(Path(script),family,int(cc));return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test(a.source_root.resolve());return
    r=audit(a.source_root.resolve(),a.candle_root)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D3B5_SOURCE=PARTIAL_REVIEW_COMPLETE coverage=partial compilation=false dependency_rules_emitted=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
