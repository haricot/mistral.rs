#!/usr/bin/env python3
"""Cumulative group-A declaration closure; exact Quant MoE plans and CPU oracle."""
import argparse
from collections import Counter
import copy
import itertools
import json
import math
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, Rust
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, EXCLUDED, BLOCK_GAP
from dkr_r126_s9c3a1a2_audit import check_guards as utils_guards, check_plan as utils_plan, module, require
from dkr_r126_s9c3a1a3_audit import check_guards as nonzero_guards, check_plan as nonzero_plan
from dkr_r126_s9c3a1a4_audit import check_guards as glu_guards, check_plan as glu_plan, bf16, bf16_ref, f32

QUANT="mistralrs-quant/src/moe/"
NAMES={"launch_moe_align","launch_gelu_tanh_and_mul_bf16","launch_silu_and_mul_bf16",
       "launch_moe_sum_bf16","launch_hunyuan_moe_capacity_mask"}

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==QUANT+"cuda.rs" and r["name"] in NAMES]
    require(len(selected)==len(NAMES)==5 and {r["name"] for r in selected}==NAMES,"missing/duplicate MoE declaration")
    require(all(r["classification"] in EXCLUDED for r in selected),"unexcluded MoE declaration")
    hits=[q for q in refs if q["site"].startswith("mistralrs-quant/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(len(hits)==5 and {q["name"] for q in hits}==NAMES,"legacy MoE reference inventory drift")
    require(all(q["guard"] or q["module_excluded"] for q in hits),"unexcluded MoE reference")
    return len(hits)

def expected_rows(cc):
    def t(n,dt,a="read"):return dict(kind="tensor",name=n,dtype=dt,rank=1,access=a)
    def s(n):return dict(kind="scalar",name=n,dtype="u32")
    rows={}
    def add(tag,op,args):
        entry="dkr_quant_moe_"+tag
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
                         operation="quant.moe."+op+".v1",implementation_id="cuda."+entry+".v1",
                         entry=entry,artifact="quant_moe.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
                         block=[256,1,1],shared_mem_bytes=0,arguments=args)
    add("align_init","align.init",[t("cursors","i32","write"),t("sorted","i32","write"),s("experts"),s("routes"),s("em")])
    add("align_count","align.count",[t("ids","u32"),t("cursors","i32","read_write"),s("experts"),s("routes")])
    add("align_prefix","align.prefix",[t("cursors","i32","read_write"),t("expert_ids","i32","write"),
        t("total","i32","write"),s("experts"),s("block"),s("em"),s("blocks")])
    add("align_scatter","align.scatter",[t("ids","u32"),t("cursors","i32","read_write"),t("sorted","i32","read_write"),
        s("experts"),s("routes"),s("em")])
    add("act_bf16","act.bf16",[t("input","bf16"),t("out","bf16","write"),s("tokens"),s("hidden"),s("act")])
    add("sum_bf16","sum.bf16",[t("input","bf16"),t("out","bf16","write"),s("tokens"),s("hidden"),s("topk")])
    add("capacity","capacity",[t("ids","u32"),t("weights","f32"),t("out","f32","read_write"),
        s("tokens"),s("experts"),s("topk"),s("capacity")])
    return rows

def check_plan(rows,cc):
    require(len(rows)==7 and {r["entry"]:r for r in rows}==expected_rows(cc),"MoE exact plan mismatch")

def align_oracle(ids,experts,block):
    n=len(ids)
    upper=n+experts*(block-1)
    em=min(n*block,upper) if n<experts else upper
    counts=[0]*experts
    for e in ids:
        if e<experts:counts[e]+=1
    bounds=[0]
    for c in counts:bounds.append(bounds[-1]+((c+block-1)//block)*block)
    require(bounds[-1]<=em,"EM capacity proof")
    cursors=bounds[:-1].copy()
    sorted_ids=[n]*em
    # Reverse route order models one legal atomic scatter schedule.
    for i in reversed(range(n)):
        e=ids[i]
        if e<experts:
            p=cursors[e];cursors[e]+=1
            require(p<bounds[e+1] and sorted_ids[p]==n,"scatter overlap")
            sorted_ids[p]=i
    import bisect
    eids=[bisect.bisect_right(bounds,b*block)-1 if b*block<bounds[-1] else -1
          for b in range((em+block-1)//block)]
    expected=[]
    expected_experts=[]
    for e in range(experts):
        routes=[i for i,v in enumerate(ids) if v==e]
        start=len(expected)
        require(sorted(sorted_ids[start:start+len(routes)])==routes,"expert route multiset")
        padding=(-len(routes))%block
        expected.extend(routes+[n]*padding)
        require(sorted_ids[start+len(routes):len(expected)]==[n]*padding,"expert padding")
        expected_experts.extend([e]*((len(routes)+padding)//block))
    require(bounds[-1]==len(expected),"total padded count")
    require(sorted_ids[len(expected):]==[n]*(em-len(expected)),"tail sentinel")
    require(eids==expected_experts+[-1]*(len(eids)-len(expected_experts)),"expert block mapping")

def capacity_oracle(ids,tokens,topk,experts):
    n=tokens*topk
    cap=max(topk,n//experts)
    # Independent reference: rank-slot-major stable sort by expert.
    ref=[False]*n
    for e in range(experts):
        order=sorted((r for r,v in enumerate(ids) if v==e),key=lambda r:(r%topk,r//topk))
        for r in order[:cap]:ref[r]=True
    actual=[False]*n
    for e in range(experts):
        accepted=0
        for p in range(topk):
            if accepted>=cap:break
            for base in range(0,tokens,256):
                if accepted>=cap:break
                matches=[t*topk+p for t in range(base,min(tokens,base+256)) if ids[t*topk+p]==e]
                for rank,r in enumerate(matches,1):
                    if accepted+rank<=cap:actual[r]=True
                accepted+=len(matches)
    require(actual==ref,"capacity priority/tile prefix")

def oracle():
    cases=0
    for experts in (1,2,3):
        for n in range(7):
            for ids in itertools.product(range(experts+1),repeat=n):
                for block in (1,3,8):
                    align_oracle(ids,experts,block)
                    cases+=1
                if n%2==0:
                    capacity_oracle(ids,n//2,2,experts)
                    cases+=1
    for tokens,topk,experts in ((1,4,8),(257,2,4),(513,3,8),(1025,4,17)):
        for mode in range(3):
            ids=[0 if mode==0 else (i*7+i//topk)%experts if mode==1 else
                 (0xffffffff if i%5==0 else i%experts) for i in range(tokens*topk)]
            capacity_oracle(ids,tokens,topk,experts)
            align_oracle(ids,experts,16)
            cases+=2
    values=(-7,-3,-1,-.125,0,.125,1,3,7)
    discriminators=0
    for g,u,act in itertools.product(values,values,(0,1)):
        a=f32(.5*g*(1+math.tanh(.7978845608*(g+.044715*g*g*g))) if act==0 else g/(1+math.exp(-g)))
        out=bf16(f32(a*u))
        require(out==bf16_ref(f32(a*u)),"single final BF16 rounding")
        discriminators+=out!=bf16(f32(bf16(a)*u))
        cases+=1
    require(discriminators>0,"activation oracle distinguishes double rounding")
    for v in ((1.,2.,3.),(1e8,1.,-1e8),(1e8,-1e8,1.),(-2.,-3.,5.)):
        a=0.
        for x in v:a=f32(a+bf16(x))
        require(bf16(a)==bf16_ref(a),"ordered FP32 sum")
        cases+=1
    return cases

def self_test():
    rows=[dict(path=QUANT+"cuda.rs",name=n,classification="local_cfg_excluded") for n in sorted(NAMES)]
    refs=[dict(site=QUANT+"cuda.rs:1",module="ffi",name=n,scope="library_source",guard=["cfg"],module_excluded=False)
          for n in sorted(NAMES)]
    check_guards(rows,refs)
    valid=list(expected_rows(61).values())
    check_plan(valid,61)
    failures=0
    bad=copy.deepcopy(rows);bad[0]["classification"]="review_legacy_candidate"
    for r,q in ((bad,refs),(rows[:-1],refs),(rows+[rows[0]],refs),(rows,[dict(refs[0],guard=None)]+refs[1:])):
        try:check_guards(r,q)
        except ValueError:failures+=1
        else:raise AssertionError("invalid legacy fence admitted")
    for entry,index,field,value in (("dkr_quant_moe_align_count",0,"dtype","i32"),
                                    ("dkr_quant_moe_align_prefix",2,"dtype","u32"),
                                    ("dkr_quant_moe_align_scatter",2,"access","write"),
                                    ("dkr_quant_moe_capacity",2,"access","write")):
        bad=copy.deepcopy(valid)
        next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid MoE ABI admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] mod ffi { extern "C" { fn launch_moe_align(); } }',
           {"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="launch_moe_align"),"nested FFI fence fixture")
    print(f"DKR_R126_S9C3A1A5_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"])
    check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    require(utils_guards(r["extern_inventory"],r["qualified_ffi_inventory"])==17,"quant-utils tranche drift")
    require(nonzero_guards(r["extern_inventory"],r["qualified_ffi_inventory"])==36,"nonzero tranche drift")
    require(glu_guards(r["extern_inventory"],r["qualified_ffi_inventory"])==14,"GLU tranche drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    group=Counter(k for x in remain if (k:=remaining_kind(x)) is not None)
    require(not group and len(remain)==r["review_candidates"]==70,"residual partition drift")
    require(len(BLOCK_GAP)==6,"unsupported FP8 ledger drift")
    require("dkr-static-closure-probe" in r["source_feature_intent"]["mistralrs-quant"],"strict feature absent")
    package=root/"kernel-packages/cuda/quant-moe"
    build=module(package/"build.py")
    old=[(module(root/"kernel-packages/cuda"/name/"build.py"),check)
         for name,check in (("quant-utils",utils_plan),("nonzero",nonzero_plan),("fused-glu",glu_plan))]
    source=(package/"quant_moe.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        for producer,check in old:check(producer.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==7 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
                             requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "quant-moe", source: "quant_moe.cu", fast_math: false }')==1
            and 'pkg.name == "quant-moe"' in builder,"Cudaforge registration")
    ops=(root/QUANT/"cuda.rs").read_text()
    for name,n in (("align",1),("act",2),("sum",1),("capacity",1)):
        require(ops.count("super::typed_cuda::"+name+"(")==n,"strict dispatch "+name)
    typed=(root/QUANT/"typed_cuda.rs").read_text().split("#[cfg(test)]",1)[0]
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","l.start_offset()","Arc::ptr_eq",
                   "Align::new(tokens,experts,topk,block)","ids.len()<g.routes as usize",
                   "signed_bound(em)","budget(&[","Stage::Init,g","Stage::Count,g","Stage::Prefix,g",
                   "Stage::Scatter,g","topk.max(n/experts)","dev.alloc_zeros::<f32>(n)"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed,
            "unexpected legacy or host synchronization")
    for marker in ("sorted[i]=static_cast<int32_t>(routes)","ids[i]<experts","end<=em",
                   "total[0]=static_cast<int32_t>(valid)","atomicAdd(cursors+ids[i],1)",
                   "out[i]=__float2bfloat16_rn(a*u)","sum=__fadd_rn","priority<topk&&accepted<capacity",
                   "match&&rank<=capacity"):
        require(marker in source,"MoE kernel marker "+marker)
    return dict(schema="dkr.r126.s9c3a1a5.source.v1",source_head=r["source_head"],
                status="GROUP_A_DECLARATIONS_COMPLETE",guarded=5,guarded_qualified_refs=hits,
                group_a_guarded=88,group_a_remaining=0,review_remaining=70,
                remaining_families=r["review_families"],explicit_unsupported_previous=6,
                unsupported_symbols=sorted(BLOCK_GAP),plans=plans,profiles_added=7,images_added=1,
                group_a_profiles_added=52,group_a_images_added=4,
                projected_master_logical=4320,projected_master_physical_upper=556,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                alignment_gpu_resident=True,single_round_bf16=True,group_a_declarations_complete=True,
                group_a_functional_complete=False,compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
    for family,n in sorted(r["remaining_families"].items()):
        print(f"DKR_R126_S9C3A1A5_REMAIN family={family} records={n}")
    print(f"DKR_R126_S9C3A1A5_SOURCE=GROUP_A_DECLARATIONS_COMPLETE guarded=5 guarded_refs={r['guarded_qualified_refs']} group_a_guarded=88 group_a_remaining=0 review_remaining=70 profiles_added=7 images_added=1 alignment_gpu_resident=true single_round_bf16=true explicit_unsupported=6 group_a_functional_complete=false projected_master_logical=4320 projected_master_physical=556 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
