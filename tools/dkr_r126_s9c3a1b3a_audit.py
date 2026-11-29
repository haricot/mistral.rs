#!/usr/bin/env python3
"""Cumulative source gate for the first Qwen4 tranche: stateless PLE gate."""
import argparse
from collections import Counter
import copy
import itertools
import json
import math
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, Rust
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, BLOCK_GAP
from dkr_r126_s9c3a1a2_audit import check_guards as utils_guards, check_plan as utils_plan, module, require
from dkr_r126_s9c3a1a3_audit import check_guards as nonzero_guards, check_plan as nonzero_plan
from dkr_r126_s9c3a1a4_audit import check_guards as glu_guards, check_plan as glu_plan, bf16, f32
from dkr_r126_s9c3a1a5_audit import check_guards as moe_guards, check_plan as moe_plan
from dkr_r126_s9c3a1b1_audit import check_guards as dflash_guards, check_plan as dflash_plan
from dkr_r126_s9c3a1b2_audit import check_guards as hc_guards, check_plan as hc_plan, half

CORE="mistralrs-core/src/cuda/"
FAMILY=CORE+"qwen4_exp.rs"
NAME="qwen4_ple_gate"
RESIDUAL={"qwen4_ple_hash","qwen4_ple_hist_update","qwen4_ple_conv","qwen4_qsa_aux_write",
          "qwen4_qsa_finalize","qwen4_qsa_select","qwen4_qsa_attention"}

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==FAMILY and r["name"]==NAME]
    require(len(selected)==1 and selected[0]["classification"]=="local_cfg_excluded","PLE gate legacy declaration fence")
    hits=[q for q in refs if q["site"].startswith("mistralrs-core/") and q["module"]=="ffi"
          and q["name"]==NAME and q["scope"]=="library_source"]
    require(len(hits)==1 and hits[0]["site"].startswith(FAMILY+":") and hits[0]["guard"] is not None,
            "PLE gate legacy call fence")
    return len(hits)

def expected_rows(cc):
    def t(n,dt,rank,a="read"):return dict(kind="tensor",name=n,dtype=dt,rank=rank,access=a)
    def s(n,dt):return dict(kind="scalar",name=n,dtype=dt)
    rows={}
    for dt in ("f16","bf16","f32"):
        entry="dkr_qwen4_ple_gate_"+dt
        args=[t("key",dt,2),t("query",dt,2),t("value",dt,2)]
        args.extend(t(n,"f32",1) for n in ("w_key","w_query","w_conv"))
        args.extend(t(n,dt,2,"write") for n in ("gated","normed"))
        args.extend((s("hc","u32"),s("hidden","u32"),s("eps","f32")))
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation=f"qwen4.ple.gate.{dt}.v1",implementation_id="cuda."+entry+".v1",
            entry=entry,artifact="ple_gate.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[512,1,1],shared_mem_bytes=0,arguments=args)
    return rows

def check_plan(rows,cc):
    require(len(rows)==3 and {r["entry"]:r for r in rows}==expected_rows(cc),"PLE gate exact plan mismatch")

def signed_sqrt(g):
    return math.copysign(math.sqrt(max(abs(g),1e-6)),g) if g else 0.

def sigmoid(g):
    return 1/(1+math.exp(-g))

def oracle():
    cases=0
    discriminators=0
    for cast,hc,hidden,mode in itertools.product((half,bf16,f32),(1,3,8),(1,7,64,513),(-1,0,1,2)):
        key=[cast(((j*17)%47-23)/16) for j in range(hc*hidden)]
        query=[cast((mode*key[j]) if mode!=2 else ((j*11)%29-14)/8) for j in range(hc*hidden)]
        value=[cast(((j*13)%31-15)/16) for j in range(hidden)]
        wk=[f32(.5+(j%17)/16) for j in range(hc*hidden)]
        wq=[f32(.75+(j%13)/16) for j in range(hc*hidden)]
        wc=[f32(.5+(j%11)/16) for j in range(hc*hidden)]
        mean_v=sum(v*v for v in value)/hidden
        eps=1e-6
        for c in range(hc):
            o=c*hidden
            k=key[o:o+hidden];q=query[o:o+hidden]
            inv_k=1/math.sqrt(sum(x*x for x in k)/hidden+eps)
            inv_q=1/math.sqrt(sum(x*x for x in q)/hidden+eps)
            dot=sum(k[j]*wk[o+j]*q[j]*wq[o+j] for j in range(hidden))*inv_k*inv_q/math.sqrt(hidden)
            sig=sigmoid(signed_sqrt(dot))
            gated=[sig*v for v in value]
            inv_g=1/math.sqrt(sig*sig*mean_v+eps)
            got=[cast(v*inv_g*wc[o+j]) for j,v in enumerate(gated)]
            # Independent explicit normalized-vector dot product and RMS of
            # unrounded gated values; compare before conversion to avoid
            # attributing FP64 evaluation-order differences to CUDA parity.
            nk=[k[j]*inv_k*wk[o+j] for j in range(hidden)]
            nq=[q[j]*inv_q*wq[o+j] for j in range(hidden)]
            g2=sum(a*b for a,b in zip(nk,nq))/math.sqrt(hidden)
            s2=sigmoid(signed_sqrt(g2))
            v2=[s2*v for v in value]
            den=math.sqrt(sum(v*v for v in v2)/hidden+eps)
            require(abs(sig-s2)<1e-12,"PLE signed gate")
            require(all(abs(a-v2[j]/den*wc[o+j])<1e-10
                        for j,a in enumerate(v*inv_g*wc[o+j] for j,v in enumerate(gated))),"PLE unrounded norm formula")
            rounded=[cast(v) for v in gated]
            ri=1/math.sqrt(sum(v*v for v in rounded)/hidden+eps)
            wrong=[cast(v*ri*wc[o+j]) for j,v in enumerate(rounded)]
            discriminators+=got!=wrong
            cases+=1
    require(discriminators>0,"oracle must distinguish rounded versus unrounded gate statistics")
    for x,expected in ((-4.,-2.),(-1e-9,-.001),(0.,0.),(1e-9,.001),(4.,2.)):
        require(signed_sqrt(x)==expected,"signed square-root floor")
        cases+=1
    return cases

def self_test():
    rows=[dict(path=FAMILY,name=NAME,classification="local_cfg_excluded")]
    refs=[dict(site=FAMILY+":1",module="ffi",name=NAME,scope="library_source",guard=["cfg"])]
    check_guards(rows,refs);valid=list(expected_rows(61).values());check_plan(valid,61)
    failures=0
    for r,q in (([],refs),(rows+rows,refs),([dict(rows[0],classification="review_legacy_candidate")],refs),
                (rows,[dict(refs[0],guard=None)])):
        try:check_guards(r,q)
        except ValueError:failures+=1
        else:raise AssertionError("invalid legacy fence admitted")
    for index,field,value in ((3,"dtype","bf16"),(6,"access","read"),(7,"rank",1),(10,"dtype","u32")):
        bad=copy.deepcopy(valid);bad[0]["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid PLE gate ABI admitted")
    bad=copy.deepcopy(valid);bad[0]["block"]=[256,1,1]
    try:check_plan(bad,61)
    except ValueError:failures+=1
    else:raise AssertionError("invalid PLE launch geometry admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] fn old(){ffi::qwen4_ple_gate();}',{"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t==NAME),"local fence fixture")
    print(f"DKR_R126_S9C3A1B3A_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"]);check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    for check,n in ((utils_guards,17),(nonzero_guards,36),(glu_guards,14),(moe_guards,5),(hc_guards,5)):
        require(check(r["extern_inventory"],r["qualified_ffi_inventory"])==n,"prior tranche drift")
    require(dflash_guards(r["extern_inventory"])==6,"DFlash tranche drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(not any(remaining_kind(x) is not None for x in remain),"group A residual")
    require(len(remain)==r["review_candidates"]==58,"workspace residual partition")
    core=[x for x in remain if x["path"].startswith(CORE)]
    require(len(core)==7 and all(x["path"]==FAMILY for x in core)
            and {x["name"] for x in core}==RESIDUAL,"Qwen4 residual partition")
    require(len(BLOCK_GAP)==6,"unsupported FP8 ledger drift")
    package=root/"kernel-packages/cuda/qwen4-ple-gate";build=module(package/"build.py")
    old=[(module(root/"kernel-packages/cuda"/name/"build.py"),check)
         for name,check in (("quant-utils",utils_plan),("nonzero",nonzero_plan),("fused-glu",glu_plan),
                            ("quant-moe",moe_plan),("dflash-context",dflash_plan),("hyper-connection",hc_plan))]
    source=(package/"ple_gate.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        for producer,check in old:check(producer.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==3 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "qwen4-ple-gate", source: "ple_gate.cu", fast_math: false }')==1
            and 'pkg.name == "qwen4-ple-gate"' in builder,"Cudaforge registration")
    ops=(root/FAMILY).read_text()
    require(ops.count("super::qwen4_ple_gate_dynamic::run(")==1,"strict PLE dispatch")
    mod=(root/CORE/"mod.rs").read_text()
    require('#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\nmod qwen4_ple_gate_dynamic;' in mod,"strict module gate")
    typed=(root/CORE/"qwen4_ple_gate_dynamic.rs").read_text().split("#[cfg(test)]",1)[0]
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","l.start_offset()","cu_ctx()",
                   "is_managing_stream_synchronization()","device_ptr_mut(&stream)","MAX_STREAMS:usize=8",
                   "MAX_TENSOR_BYTES","t.dtype()!=DType::F32","!eps.is_finite()","add(offset,n)?>len"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed
            and "extern " not in typed,"unexpected legacy or host synchronization")
    for marker in ("stats[3 * 8 + 1]","k * w_key[o], q * w_query[o]","sqrtf(fmaxf(fabsf(g), 1e-6f))",
                   "sig * sig * mean_vv","gr[i] = q4_t<T>(gv)","nr[i] = q4_t<T>(gv * inv_g * wc[i])",
                   "const float result = smem[0];\n  __syncthreads();\n  return result;"):
        require(marker in source,"PLE numerical kernel marker "+marker)
    require("<<<" not in source and "cudaStream_t" not in source,"static launcher reintroduced")
    return dict(schema="dkr.r126.s9c3a1b3a.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
                guarded=1,guarded_qualified_refs=hits,group_a_remaining=0,group_b_remaining=7,review_remaining=58,
                remaining_families=r["review_families"],remaining_qwen4_symbols=sorted(RESIDUAL),
                explicit_unsupported_previous=6,unsupported_symbols=sorted(BLOCK_GAP),
                plans=plans,profiles_added=3,images_added=1,projected_master_logical=4355,projected_master_physical_upper=559,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                stateless_gate=True,unrounded_gate_norm=True,legacy_block_retained=True,
                stateful_paths_migrated=False,compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=Path.cwd())
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    for name in r["remaining_qwen4_symbols"]:
        print(f"DKR_R126_S9C3A1B3A_REMAIN symbol={name}")
    print(f"DKR_R126_S9C3A1B3A_SOURCE=TRANCHE_COMPLETE guarded=1 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=0 group_b_remaining=7 review_remaining=58 profiles_added=3 images_added=1 stateless_gate=true unrounded_gate_norm=true legacy_block_retained=true stateful_paths_migrated=false explicit_unsupported=6 projected_master_logical=4355 projected_master_physical=559 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
