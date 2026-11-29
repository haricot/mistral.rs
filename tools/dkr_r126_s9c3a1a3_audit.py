#!/usr/bin/env python3
"""Cumulative source/plan closure for stable typed NonZero; no CUDA execution."""
import argparse
from collections import Counter
import copy
import itertools
import json
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, Rust
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, EXCLUDED
from dkr_r126_s9c3a1a2_audit import check_guards as prior_guards, check_plan as prior_plan, module, require

QUANT="mistralrs-quant/src/utils/"
DTYPES=("u8","u32","i16","i32","i64","f16","bf16","f32","f64")
NAMES={f"{op}_{dt}" for op in ("count_nonzero","nonzero") for dt in DTYPES}
REMAIN={"gptoss_swiglu":6,"glu":6,"glu_quantized":2,"quant_moe":5}

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==QUANT+"ffi.rs" and r["name"] in NAMES]
    require(len(selected)==len(NAMES)==18 and {r["name"] for r in selected}==NAMES,
            "missing/duplicate nonzero declaration")
    require(all(r["classification"] in EXCLUDED for r in selected),"unexcluded nonzero declaration")
    hits=[q for q in refs if q["site"].startswith("mistralrs-quant/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(all(q["guard"] or q["module_excluded"] for q in hits),"unexcluded nonzero FFI reference")
    require(len(hits)==36 and {q["name"] for q in hits}==NAMES-{"nonzero_i32"},
            "legacy CCCL reference inventory drift")
    return len(hits)

def expected_rows(cc):
    def t(n,dt="u32",a="read",rank=1):return dict(kind="tensor",name=n,dtype=dt,rank=rank,access=a)
    def s(n):return dict(kind="scalar",name=n,dtype="u32")
    rows={}
    def add(tag,op,args):
        entry="dkr_nonzero_"+tag
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
                         operation="tensor.nonzero."+op+".v1",implementation_id="cuda."+entry+".v1",
                         entry=entry,artifact="nonzero.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
                         block=[256,1,1],shared_mem_bytes=0,arguments=args)
    for dt in DTYPES:
        add("count_"+dt,"count."+dt,[t("input",dt),t("counts",a="write"),s("elements")])
        add("emit_"+dt,"emit."+dt,[t("input",dt),t("offsets"),t("dims"),t("output",a="write",rank=2),
                                 s("elements"),s("rank"),s("count")])
    add("prefix","prefix",[t("offsets",a="read_write"),t("total",a="write"),s("tiles")])
    return rows

def check_plan(rows,cc):
    require(len(rows)==19 and {r["entry"]:r for r in rows}==expected_rows(cc),"nonzero exact plan mismatch")

def stable_compact(values,dims,tile=1024,items=4):
    # Simulate the tile counts, exclusive offsets, thread-local prefix,
    # and coordinate emission independently of GPU compilation.
    chunks=[values[i:i+tile] for i in range(0,len(values),tile)]
    counts=[sum(x!=0 for x in c) for c in chunks]
    offsets=list(itertools.accumulate([0]+counts))[:-1]
    result=[None]*sum(counts)
    for b,c in enumerate(chunks):
        local=0
        for start in range(0,len(c),items):
            for j,x in enumerate(c[start:start+items]):
                if x!=0:
                    i=b*tile+start+j
                    coords=[]
                    for d in reversed(dims):
                        coords.append(i%d);i//=d
                    row=offsets[b]+local
                    require(result[row] is None,"duplicate emitted row")
                    result[row]=tuple(reversed(coords))
                    local+=1
        require(local==counts[b],"tile count mismatch")
    return result

def oracle():
    cases=0
    for dims in ((),(0,),(0,3),(1,),(7,),(1023,),(1024,),(1025,),
                 (2,1025),(3,2,171),(2,3,1025),(257,1024)):
        n=1
        for d in dims:n*=d
        for pattern in range(5):
            values=[(0 if pattern==0 else 1 if pattern==1 else
                     int(i%7==0) if pattern==2 else int(i%1024 in (0,1023)) if pattern==3
                     else float("nan") if i%11==0 else -0.0 if i%3==0 else -1)
                    for i in range(n)]
            expected=[coords for coords,x in zip(itertools.product(*(range(d) for d in dims)),values) if x!=0]
            require(stable_compact(values,dims)==expected,"stable coordinate oracle")
            cases+=1
    # Exhaust all 16-bit encodings, including subnormal, signed zero, NaN and infinity.
    import struct
    for bits in range(65536):
        f16=struct.unpack("<e",struct.pack("<H",bits))[0]
        bf16=struct.unpack("<f",struct.pack("<I",bits<<16))[0]
        pred=(bits&0x7fff)!=0
        require(pred==(f16!=0) and pred==(bf16!=0),"16-bit zero predicate mismatch")
        cases+=2
    return cases

def self_test():
    rows=[dict(path=QUANT+"ffi.rs",name=n,classification="local_cfg_excluded") for n in sorted(NAMES)]
    refs=[dict(site=QUANT+"ops.rs:1",module="ffi",name=n,scope="library_source",guard=["cfg"],module_excluded=False)
          for n in sorted(NAMES-{"nonzero_i32"}) for _ in range(4 if n=="nonzero_i64" else 2)]
    check_guards(rows,refs)
    valid=list(expected_rows(61).values())
    check_plan(valid,61)
    failures=0
    bad=copy.deepcopy(rows);bad[0]["classification"]="review_legacy_candidate"
    for r,q in ((bad,refs),(rows[:-1],refs),(rows+[rows[0]],refs),(rows,[dict(refs[0],guard=None)]+refs[1:])):
        try:check_guards(r,q)
        except ValueError:failures+=1
        else:raise AssertionError("invalid legacy fence admitted")
    for entry,index,field,value in (("dkr_nonzero_count_i16",0,"dtype","i32"),
                                    ("dkr_nonzero_emit_i32",3,"rank",1),
                                    ("dkr_nonzero_prefix",0,"access","write")):
        bad=copy.deepcopy(valid)
        next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid nonzero ABI admitted")
    r=Rust("fixture.rs",'#[cfg(all(feature="cuda",not(feature="strict"),unknown))] mod old { fn f(){ffi::nonzero_i64();} }',
           {"cuda","strict"},{"cuda","strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="nonzero_i64"),"CCCL module fence fixture")
    print(f"DKR_R126_S9C3A1A3_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"])
    check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    require(prior_guards(r["extern_inventory"],r["qualified_ffi_inventory"])==17,"quant-utils tranche drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    group=Counter(k for x in remain if (k:=remaining_kind(x)) is not None)
    require(group==Counter(REMAIN) and len(remain)==r["review_candidates"]==89,"residual partition drift")
    require("dkr-static-closure-probe" in r["source_feature_intent"]["mistralrs-quant"],"strict feature absent")
    package=root/"kernel-packages/cuda/nonzero"
    build=module(package/"build.py")
    old_build=module(root/"kernel-packages/cuda/quant-utils/build.py")
    source=(package/"nonzero.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        prior_plan(old_build.plan(cc),cc)
        rows=build.plan(cc)
        check_plan(rows,cc)
        require(len(entries)==19 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
                             requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "nonzero", source: "nonzero.cu", fast_math: false }')==1
            and 'pkg.name == "nonzero"' in builder,"Cudaforge registration")
    ops=(root/QUANT/"ops.rs").read_text()
    require(ops.count("super::typed_nonzero::cuda_fwd(storage, layout)")==1,"typed NonZero dispatch")
    typed=(root/QUANT/"typed_nonzero.rs").read_text()
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","layout.start_offset()","Arc::ptr_eq",
                   "run!(i16)","run!(i32)","run!(f64)","count>self.n","output_elements",
                   "capture_status()","CU_STREAM_CAPTURE_STATUS_NONE","dev.clone_dtoh(&total)?[0]",
                   "g.n==0","out_elements==0"):
        require(marker in typed,"typed adapter marker "+marker)
    require(typed.count("clone_dtoh(")==1 and "ffi::" not in typed and "to_device(" not in typed
            and ".synchronize(" not in typed,"unexpected CPU fallback/synchronization")
    for marker in ("BLOCK=256, ITEMS=4, TILE=BLOCK*ITEMS","inclusive_scan(local,shared)-local",
                   "offsets[i]=carry+inc-v","output[uint64_t(row)*rank+d-1]",
                   "(v & 0x7fffu) != 0","v != 0.0","const double *input"):
        require(marker in source,"stable kernel source marker "+marker)
    require("atomicAdd(" not in source,"unordered atomic emission")
    abi=(root/"mistralrs-kernel-runtime/src/universal.rs").read_text()
    require("    I16," in abi and "Self::F16 | Self::Bf16 | Self::I16 => 2" in abi
            and "fn dkr_nonzero_i16_typed_abi()" in abi,"native I16 typed ABI")
    return dict(schema="dkr.r126.s9c3a1a3.source.v1",source_head=r["source_head"],
                status="SOURCE_TRANCHE_COMPLETE",guarded=18,guarded_qualified_refs=hits,
                group_a_remaining=19,review_remaining=89,remaining_families=dict(group),
                explicit_unsupported_previous=6,plans=plans,profiles_added=19,images_added=1,
                projected_master_logical=4306,projected_master_physical_upper=554,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                i16_native=True,stable_order=True,host_count_readback=True,graph_capture_supported=False,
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
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    for family,n in sorted(r["remaining_families"].items()):
        print(f"DKR_R126_S9C3A1A3_REMAIN family={family} records={n}")
    print(f"DKR_R126_S9C3A1A3_SOURCE=TRANCHE_COMPLETE guarded=18 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=19 review_remaining=89 profiles_added=19 images_added=1 i16_native=true stable_order=true host_count_readback=true graph_capture=false projected_master_logical=4306 projected_master_physical=554 compilation=false link_qualified=false full_closure=false")

if __name__=="__main__":
    main()
