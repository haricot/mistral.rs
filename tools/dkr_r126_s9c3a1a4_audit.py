#!/usr/bin/env python3
"""Cumulative source/plan audit for shared GLU, GPT-OSS and FP8 fusion."""
import argparse
from collections import Counter
import copy
import itertools
import json
import math
from pathlib import Path
import re
import struct
from dkr_r126_s9c3a_audit import audit as inventory, Rust
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, EXCLUDED
from dkr_r126_s9c3a1a2_audit import check_guards as utils_guards, check_plan as utils_plan, module, require
from dkr_r126_s9c3a1a3_audit import check_guards as nonzero_guards, check_plan as nonzero_plan

QUANT="mistralrs-quant/src/utils/"
DTYPES=("f16","bf16","f32")
NAMES={f"{op}_{dt}" for op in ("gptoss_swiglu","gptoss_swiglu_interleaved","fused_glu","fused_split_glu") for dt in DTYPES}
NAMES|={"fused_glu_quantize_bf16","fused_split_glu_quantize_bf16"}

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==QUANT+"ffi.rs" and r["name"] in NAMES]
    require(len(selected)==len(NAMES)==14 and {r["name"] for r in selected}==NAMES,"missing/duplicate GLU declaration")
    require(all(r["classification"] in EXCLUDED for r in selected),"unexcluded GLU declaration")
    hits=[q for q in refs if q["site"].startswith("mistralrs-quant/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(len(hits)==14 and {q["name"] for q in hits}==NAMES,"legacy GLU reference inventory drift")
    require(all(q["guard"] or q["module_excluded"] for q in hits),"unexcluded GLU reference")
    return len(hits)

def expected_rows(cc):
    def t(n,dt,a="read",rank=1):return dict(kind="tensor",name=n,dtype=dt,rank=rank,access=a)
    def s(n,dt="u32"):return dict(kind="scalar",name=n,dtype=dt)
    rows={}
    def add(op,dt,args):
        entry=f"dkr_fused_glu_{op}_{dt}"
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
                         operation=f"quant.glu.{op}.{dt}.v1",implementation_id="cuda."+entry+".v1",
                         entry=entry,artifact="fused_glu.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
                         block=[256,1,1],shared_mem_bytes=0,arguments=args)
    for dt in DTYPES:
        base=[t("gate",dt),t("up",dt),t("out",dt,"write"),
              s("rows"),s("cols"),s("gate_pitch"),s("up_pitch"),s("gate_step"),s("up_step")]
        add("pair",dt,base+[s("act","i32")])
        add("gptoss",dt,base+[s("alpha","f32"),s("limit","f32")])
    add("quant","bf16",[t("gate","bf16"),t("up","bf16"),t("out","fp8_e4m3","write",2),
        t("scales","f32","write",2),s("rows"),s("cols"),s("gate_pitch"),s("up_pitch"),
        s("scale_stride"),s("act","i32")])
    return rows

def check_plan(rows,cc):
    require(len(rows)==7 and {r["entry"]:r for r in rows}==expected_rows(cc),"GLU exact plan mismatch")

def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]
def bf16(x):
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    return struct.unpack("<f",struct.pack("<I",(bits+0x7fff+((bits>>16)&1))&0xffff0000))[0]

def bf16_ref(x):
    # Independent nearest-neighbor selection, including ties-to-even.
    x=f32(x)
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    top=bits>>16
    candidates=[(v,struct.unpack("<f",struct.pack("<I",v<<16))[0]) for v in (top,top+1)]
    return min(candidates,key=lambda pair:(abs(pair[1]-x),pair[0]&1))[1]

def oracle():
    cases=0
    for rows,cols,offset in itertools.product((1,3,7),(1,4,127,128),(0,1,9)):
        for inter in (False,True):
            gate=[[1000*r+c for c in range(cols)] for r in range(rows)]
            up=[[-1000*r-c-1 for c in range(cols)] for r in range(rows)]
            packed=[None]*offset
            for g,u in zip(gate,up):
                packed.extend(itertools.chain.from_iterable(zip(g,u)) if inter else g+u)
            step=2 if inter else 1
            base=offset+(1 if inter else cols)
            span=(rows-1)*2*cols+(cols-1)*step+1
            require(offset+span<=len(packed) and base+span==len(packed),"packed storage span")
            for r in range(rows):
                for c in range(cols):
                    require(packed[offset+r*2*cols+c*step]==gate[r][c] and
                            packed[base+r*2*cols+c*step]==up[r][c],"packed GLU mapping")
            cases+=1
    values=(-7,-3,-1,-.125,0,.125,1,3,7)
    functions=(lambda x:x/(1+math.exp(-x)),
               lambda x:.5*x*(1+math.tanh(.7978845608*(x+.044715*x*x*x))),
               lambda x:max(x,0),
               lambda x:x*(1+math.erf(x/math.sqrt(2)))/2,
               lambda x:1/(1+math.exp(-x)))
    discriminators=0
    for g,u,fn in itertools.product(values,values,functions):
        a=f32(fn(g))
        actual=bf16(f32(bf16(a)*u))
        expected=bf16_ref(f32(bf16_ref(a)*u))
        require(actual==expected,"two-stage BF16 rounding")
        discriminators+=actual!=bf16(f32(a*u))
        cases+=1
    require(discriminators>0,"oracle must distinguish one and two rounding steps")
    for rows,groups,padded in ((1,1,1),(3,2,8),(5,3,16)):
        indices=[cg*padded+r for cg in range(groups) for r in range(padded)]
        require(len(set(indices))==groups*padded and max(indices)==groups*padded-1,"group-major scale geometry")
        for r in range(padded):
            for cg in range(groups):
                products=[0.0]*128 if r>=rows else [bf16((i-64)*(r+1)*(cg+1)/32) for i in range(128)]
                maximum=max(map(abs,products))
                q=448/maximum if maximum else 1
                require(abs(1/q-(maximum/448 if maximum else 1))<1e-12,"inverse scale")
                require(max(map(abs,(x*q for x in products)))<=448.00001,"E4M3 saturation bound")
                cases+=1
    return cases

def self_test():
    rows=[dict(path=QUANT+"ffi.rs",name=n,classification="local_cfg_excluded") for n in sorted(NAMES)]
    refs=[dict(site=QUANT+"ops.rs:1",module="ffi",name=n,scope="library_source",guard=["cfg"],module_excluded=False)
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
    for entry,index,field,value in (("dkr_fused_glu_pair_bf16",2,"dtype","f32"),
                                    ("dkr_fused_glu_gptoss_f32",9,"dtype","i32"),
                                    ("dkr_fused_glu_quant_bf16",3,"rank",1),
                                    ("dkr_fused_glu_quant_bf16",2,"access","read")):
        bad=copy.deepcopy(valid)
        next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid GLU ABI admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] fn old(){ffi::fused_glu_f16();}',{"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="fused_glu_f16"),"GLU fence fixture")
    print(f"DKR_R126_S9C3A1A4_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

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
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    group=Counter(k for x in remain if (k:=remaining_kind(x)) is not None)
    require(group==Counter({"quant_moe":5}) and len(remain)==r["review_candidates"]==75,"residual partition drift")
    require("dkr-static-closure-probe" in r["source_feature_intent"]["mistralrs-quant"],"strict feature absent")
    package=root/"kernel-packages/cuda/fused-glu"
    build=module(package/"build.py")
    old_utils=module(root/"kernel-packages/cuda/quant-utils/build.py")
    old_nonzero=module(root/"kernel-packages/cuda/nonzero/build.py")
    source=(package/"fused_glu.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        utils_plan(old_utils.plan(cc),cc)
        nonzero_plan(old_nonzero.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==7 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
                             requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "fused-glu", source: "fused_glu.cu", fast_math: false }')==1
            and 'pkg.name == "fused-glu"' in builder,"Cudaforge registration")
    ops=(root/QUANT/"ops.rs").read_text()
    for name in ("pair","split","gptoss_pair","gptoss_interleaved","quant_pair","quant_split"):
        require(ops.count("super::typed_glu::"+name+"(")==1,"strict dispatch "+name)
    typed=(root/QUANT/"typed_glu.rs").read_text()
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","layout.start_offset()","Arc::ptr_eq",
                   "Geometry::packed(l,cols,true)","Geometry::packed(l,cols,false)","g.budget(",
                   "g.cols%128!=0","scale_stride","ElementType::Fp8E4m3","device_ptr_mut(&stream)"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed,
            "unexpected legacy or host synchronization")
    for marker in ("rounded<T>(activation","rounded<T>(static_cast<float>(a)*static_cast<float>(u))",
                   "g=fminf(g,limit)","u=fmaxf(fminf(u,limit),-limit)","(u+1.f)*glu",
                   "normcdff(x)","row<rows?","448.f/maximum","scales[uint64_t(cg)*scale_stride+row]",
                   "__nv_fp8_e4m3(values[j]*q)"):
        require(marker in source,"fused kernel marker "+marker)
    return dict(schema="dkr.r126.s9c3a1a4.source.v1",source_head=r["source_head"],
                status="SOURCE_TRANCHE_COMPLETE",guarded=14,guarded_qualified_refs=hits,
                group_a_remaining=5,review_remaining=75,remaining_families=dict(group),
                explicit_unsupported_previous=6,plans=plans,profiles_added=7,images_added=1,
                projected_master_logical=4313,projected_master_physical_upper=555,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                shared_layout_profiles=True,bf16_two_stage_rounding=True,group_major_scales=True,padded_rows_initialized=True,
                compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
        print(f"DKR_R126_S9C3A1A4_REMAIN family={family} records={n}")
    print(f"DKR_R126_S9C3A1A4_SOURCE=TRANCHE_COMPLETE guarded=14 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=5 review_remaining=75 profiles_added=7 images_added=1 shared_layout_profiles=true bf16_two_stage_rounding=true group_major_scales=true projected_master_logical=4313 projected_master_physical=555 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
