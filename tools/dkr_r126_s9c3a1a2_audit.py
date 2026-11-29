#!/usr/bin/env python3
"""Source and plan closure of quant-utils; no CUDA compiler or runtime claim."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, Rust
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, EXCLUDED

QUANT="mistralrs-quant/src/utils/"
INTS=("u8","u32","i32","i64")
FLOATS=("f32","f16","bf16")
NAMES={f"bitwise_{op}_{dt}" for op in ("and","or","xor") for dt in INTS}
NAMES|={f"leftshift_{dt}" for dt in INTS}
NAMES|={"softcap_f32","softcap_f16_to_f32","softcap_bf16_to_f32"}
REMAIN={"nonzero_count":18,"gptoss_swiglu":6,"glu":6,"glu_quantized":2,"quant_moe":5}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==QUANT+"ffi.rs" and r["name"] in NAMES]
    require(len(selected)==len(NAMES)==19 and {r["name"] for r in selected}==NAMES,
            "missing or duplicate utility declaration")
    require(all(r["classification"] in EXCLUDED for r in selected),"unexcluded utility declaration")
    hits=[q for q in refs if q["site"].startswith("mistralrs-quant/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(all(q["guard"] or q["module_excluded"] for q in hits),"unexcluded utility FFI reference")
    # Two historical shift declarations had no dispatch. All other symbols
    # were referenced in the historic utility implementation.
    expected=NAMES-{"leftshift_u32","leftshift_i64"}
    require({q["name"] for q in hits}==expected,"legacy qualified utility reference inventory drift")
    return len(hits)

def module(path):
    spec=importlib.util.spec_from_file_location("dkr_quant_utils_builder",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def expected_rows(cc):
    def t(n,dt,a="read"): return dict(kind="tensor",name=n,dtype=dt,rank=1,access=a)
    def s(n,dt="u32"): return dict(kind="scalar",name=n,dtype=dt)
    rows=[]
    for op in ("and","or","xor","leftshift","softcap"):
        for dt in FLOATS if op=="softcap" else INTS:
            entry=f"dkr_quant_utils_{op}_{dt}"
            if op in ("and","or","xor"):
                args=[t("lhs",dt),t("rhs",dt),t("output",dt,"write"),s("elements")]
            else:
                args=[t("input",dt),t("output","f32" if op=="softcap" else dt,"write"),
                      s("elements"),s("cap","f32") if op=="softcap" else s("shift")]
            rows.append(dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
                             operation=f"quant.utils.{op}.{dt}.v1",
                             implementation_id=f"cuda.{entry}.v1",entry=entry,
                             artifact="quant_utils.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
                             block=[256,1,1],shared_mem_bytes=0,arguments=args))
    return {r["entry"]:r for r in rows}

def check_plan(rows,cc):
    require(len(rows)==19 and {r["entry"]:r for r in rows}==expected_rows(cc),
            "quant-utils exact plan mismatch")

def integer_oracle():
    # Compare bit-by-bit independent construction with fixed-width algebra.
    cases=0
    for width in (8,32,64):
        mask=(1<<width)-1
        values=(0,1,2,3,mask,mask-1,1<<(width-1),(1<<(width-1))-1,0xaaaaaaaaaaaaaaaa&mask)
        for a in values:
            for b in values:
                for op in ("and","or","xor"):
                    bits=0
                    for i in range(width):
                        x,y=(a>>i)&1,(b>>i)&1
                        z=(x and y) if op=="and" else (x or y) if op=="or" else (x!=y)
                        bits|=int(z)<<i
                    want={"and":a&b,"or":a|b,"xor":a^b}[op]
                    require(bits==want,"integer bitwise oracle")
                    cases+=1
            for shift in range(width):
                bits=sum(((a>>i)&1)<<(i+shift) for i in range(width-shift))
                require(bits==(a<<shift)&mask,"integer shift oracle")
                cases+=1
    return cases

def self_test():
    rows=[dict(path=QUANT+"ffi.rs",name=n,classification="local_cfg_excluded") for n in sorted(NAMES)]
    refs=[dict(site=QUANT+"ops.rs:1",module="ffi",name=n,scope="library_source",guard=["cfg"],module_excluded=False)
          for n in NAMES-{"leftshift_u32","leftshift_i64"}]
    check_guards(rows,refs)
    valid=list(expected_rows(61).values())
    check_plan(valid,61)
    failures=0
    bad=[dict(x) for x in rows]
    bad[0]["classification"]="review_legacy_candidate"
    for r,q in ((bad,refs),(rows[:-1],refs),(rows+[rows[0]],refs),(rows,[dict(refs[0],guard=None)]+refs[1:])):
        try: check_guards(r,q)
        except ValueError: failures+=1
        else: raise AssertionError("invalid legacy fence admitted")
    import copy
    for field,value in (("dtype","i64"),("access","read")):
        bad=copy.deepcopy(valid)
        out=next(a for a in next(r for r in bad if r["entry"]=="dkr_quant_utils_and_i32")["arguments"]
                 if a["name"]=="output")
        out[field]=value
        try: check_plan(bad,61)
        except ValueError: failures+=1
        else: raise AssertionError("incorrect typed output admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] fn old(){ ffi::bitwise_and_i32(); }',
           {"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="bitwise_and_i32"),"reference guard fixture")
    print(f"DKR_R126_S9C3A1A2_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={integer_oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"])
    check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"prior group-A tranche")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,
            "baseline projection drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    group=Counter(k for x in remain if (k:=remaining_kind(x)) is not None)
    require(group==Counter(REMAIN) and len(remain)==r["review_candidates"]==107,"residual partition drift")
    require("dkr-static-closure-probe" in r["source_feature_intent"]["mistralrs-quant"],"strict feature absent")
    package=root/"kernel-packages/cuda/quant-utils"
    build=module(package/"build.py")
    source=(package/"quant_utils.cu").read_text()
    plans={}
    for cc in (61,80):
        rows=build.plan(cc)
        check_plan(rows,cc)
        entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
        require(len(entries)==19 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
                             requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "quant-utils", source: "quant_utils.cu", fast_math: false }')==1
            and builder.count('else if pkg.name == "quant-utils"')==1,"Cudaforge producer registration")
    ops=(root/QUANT/"ops.rs").read_text()
    typed=(root/QUANT/"typed_elementwise.rs").read_text()
    for marker in ("super::typed_elementwise::binary(","super::typed_elementwise::leftshift(",
                   "super::typed_elementwise::softcap("):
        require(ops.count(marker)==1,"strict dispatch "+marker)
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry",
                   "prevalidate_launch_with_default_shared","LaunchPlanCache<Key,PrevalidatedLaunchPlan>",
                   "device_ptr_mut(&stream)","layout.start_offset()","rl.start_offset()",
                   "shift>=dt.size_bytes()*8","aggregate tensor exceeds typed ABI budget",
                   "Arc::ptr_eq","launch!(i32,i32)","launch!(half::bf16,f32)",
                   "if n==0"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "to_device(" not in typed and ".synchronize(" not in typed,
            "unexpected legacy/transfer/synchronization route")
    require("tanhf(x / cap) * cap" in source and "__uint_as_float" in source,
            "softcap exact source contract")
    return dict(schema="dkr.r126.s9c3a1a2.source.v1",source_head=r["source_head"],
                status="SOURCE_TRANCHE_COMPLETE",guarded=19,guarded_qualified_refs=hits,
                group_a_remaining=37,review_remaining=107,remaining_families=dict(group),
                explicit_unsupported_previous=6,plans=plans,profiles_added=19,images_added=1,
                projected_master_logical=4287,projected_master_physical_upper=553,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=Path.cwd())
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f: json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    for family,n in sorted(r["remaining_families"].items()):
        print(f"DKR_R126_S9C3A1A2_REMAIN family={family} records={n}")
    print(f"DKR_R126_S9C3A1A2_SOURCE=TRANCHE_COMPLETE guarded=19 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=37 review_remaining=107 profiles_added=19 images_added=1 projected_master_logical=4287 projected_master_physical=553 compilation=false link_qualified=false full_closure=false")

if __name__=="__main__":
    main()
