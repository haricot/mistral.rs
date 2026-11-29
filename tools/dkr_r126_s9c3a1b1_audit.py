#!/usr/bin/env python3
"""Cumulative group-B.1 source closure; DFlash context contracts and oracle."""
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
from dkr_r126_s9c3a1a4_audit import check_guards as glu_guards, check_plan as glu_plan, bf16
from dkr_r126_s9c3a1a5_audit import check_guards as moe_guards, check_plan as moe_plan

CORE="mistralrs-core/src/cuda/"
DTYPES=("f16","bf16","f32")
NAMES={f"dflash_{op}_{dt}" for op in ("pack_taps","context_keys") for dt in DTYPES}
FAMILY=CORE+"dflash_context.rs"

def check_guards(rows):
    selected=[r for r in rows if r["path"]==FAMILY and r["name"] in NAMES]
    require(len(selected)==len(NAMES)==6 and {r["name"] for r in selected}==NAMES,"DFlash declaration inventory drift")
    require(all(r["classification"]=="module_cfg_excluded" for r in selected),"DFlash legacy module not excluded")
    for r in selected:
        refs=r["references"]
        require(len(refs)==1 and refs[0]["site"].startswith(FAMILY+":") and refs[0]["module_excluded"],
                "DFlash legacy macro binding not excluded "+r["name"])
    return len(selected)

def expected_rows(cc):
    def t(n,dt,rank,a="read"):return dict(kind="tensor",name=n,dtype=dt,rank=rank,access=a)
    def s(n,dt="u32"):return dict(kind="scalar",name=n,dtype=dt)
    rows={}
    def add(tag,op,dt,args):
        entry=f"dkr_dflash_{tag}_{dt}"
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
                         operation=f"dflash.context.{op}.{dt}.v1",implementation_id="cuda."+entry+".v1",
                         entry=entry,artifact="dflash_context.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
                         block=[256,1,1],shared_mem_bytes=0,arguments=args)
    for dt in DTYPES:
        base=[s(n) for n in ("source_rows","rows","width","out_width","offset")]
        add("pack_range","pack.range",dt,[t("input",dt,2),t("out",dt,2,"write")]+base+[s("start")])
        add("pack_gather","pack.gather",dt,[t("input",dt,2),t("indices","u32",1),t("out",dt,2,"write")]+base)
        add("context_keys","keys",dt,[t("input",dt,4),t("weights",dt,2),t("cos",dt,2),t("sin",dt,2),
            t("positions","u32",1),t("out",dt,4,"write")]+[s(n) for n in ("heads","rows","head_dim","rot_dim","rope_rows")]+[s("eps","f32")])
    return rows

def check_plan(rows,cc):
    require(len(rows)==9 and {r["entry"]:r for r in rows}==expected_rows(cc),"DFlash exact plan mismatch")

def oracle():
    cases=0
    for source,widths in itertools.product((1,3,7),((1,1),(3,5),(2,7,3),(1,)*64)):
        taps=[[10000*i+100*r+c for r in range(source) for c in range(w)] for i,w in enumerate(widths)]
        for indices in ([0],list(range(source)),list(reversed(range(source))),[0]*(source+2)):
            out_width=sum(widths);out=[None]*(len(indices)*out_width)
            offset=0
            for tap,w in zip(taps,widths):
                for i in range(len(indices)*w):
                    r,c=divmod(i,w)
                    p=r*out_width+offset+c
                    require(out[p] is None,"overlapping tap columns")
                    out[p]=tap[indices[r]*w+c]
                offset+=w
            ref=[v for r in indices for tap,w in zip(taps,widths) for v in tap[r*w:(r+1)*w]]
            require(out==ref,"tap range/gather mapping")
            cases+=1
    for layers,heads,rows,dim in itertools.product((1,3),(1,2),(1,4),(8,64,256,300)):
        for rot in (1,dim//2):
            weights=[[bf16(.5+(l+1)*(j+1)/dim) for j in range(dim)] for l in range(layers)]
            positions=[(r*3+1)%7 for r in range(rows)]
            values=[bf16(((i*17)%47-23)/16) for i in range(layers*heads*rows*dim)]
            for row in range(layers*heads*rows):
                layer,token=row//rows//heads,row%rows
                x=values[row*dim:(row+1)*dim]
                inv=1/math.sqrt(sum(v*v for v in x)/dim+1e-6)
                z=[bf16(v*inv*w) for v,w in zip(x,weights[layer])]
                actual=z.copy()
                for j in range(rot):
                    theta=positions[token]*(j+1)/rot;c=bf16(math.cos(theta));s=bf16(math.sin(theta))
                    actual[j]=bf16(z[j]*c-z[j+rot]*s)
                    actual[j+rot]=bf16(z[j+rot]*c+z[j]*s)
                # Independent layer/head/token coordinates and complex rotation.
                l,h,r=layer,(row//rows)%heads,token
                start=((l*heads+h)*rows+r)*dim
                ref=[bf16(v*inv*weights[l][j]) for j,v in enumerate(values[start:start+dim])]
                for j in range(rot):
                    theta=positions[r]*(j+1)/rot
                    q=complex(ref[j],ref[j+rot])*complex(bf16(math.cos(theta)),bf16(math.sin(theta)))
                    ref[j],ref[j+rot]=bf16(q.real),bf16(q.imag)
                require(actual==ref,"layer-specific rounded partial RoPE")
                cases+=1
    return cases

def self_test():
    rows=[dict(path=FAMILY,name=n,classification="module_cfg_excluded",
               references=[dict(site=FAMILY+":1",module_excluded=True)]) for n in sorted(NAMES)]
    check_guards(rows)
    valid=list(expected_rows(61).values());check_plan(valid,61)
    failures=0
    bad=copy.deepcopy(rows);bad[0]["classification"]="review_legacy_candidate"
    badref=copy.deepcopy(rows);badref[0]["references"][0]["module_excluded"]=False
    for r in (bad,badref,rows[:-1],rows+[rows[0]]):
        try:check_guards(r)
        except ValueError:failures+=1
        else:raise AssertionError("invalid legacy fence admitted")
    for entry,index,field,value in (("dkr_dflash_pack_gather_f16",1,"dtype","i32"),
                                    ("dkr_dflash_pack_range_bf16",1,"access","read"),
                                    ("dkr_dflash_context_keys_f32",1,"rank",1),
                                    ("dkr_dflash_context_keys_f32",11,"dtype","u32")):
        bad=copy.deepcopy(valid)
        next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid DFlash ABI admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] mod old;',{"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="old"),"module fence fixture")
    print(f"DKR_R126_S9C3A1B1_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"]);check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    for check,count in ((utils_guards,17),(nonzero_guards,36),(glu_guards,14),(moe_guards,5)):
        require(check(r["extern_inventory"],r["qualified_ffi_inventory"])==count,"group A tranche drift")
    hits=check_guards(r["extern_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(not any(remaining_kind(x) is not None for x in remain),"group A residual")
    require(len(remain)==r["review_candidates"]==64,"workspace residual partition")
    families=Counter(x["path"] for x in remain if x["path"].startswith(CORE))
    require(families==Counter({CORE+"hyper_connection.rs":5,CORE+"qwen4_exp.rs":8}),"group B residual partition")
    require(len(BLOCK_GAP)==6,"unsupported FP8 ledger drift")
    package=root/"kernel-packages/cuda/dflash-context"
    build=module(package/"build.py")
    old=[(module(root/"kernel-packages/cuda"/name/"build.py"),check)
         for name,check in (("quant-utils",utils_plan),("nonzero",nonzero_plan),("fused-glu",glu_plan),("quant-moe",moe_plan))]
    source=(package/"dflash_context.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        for producer,check in old:check(producer.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==9 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "dflash-context", source: "dflash_context.cu", fast_math: false }')==1
            and 'pkg.name == "dflash-context"' in builder,"Cudaforge registration")
    mod=(root/CORE/"mod.rs").read_text()
    require('#[cfg(all(feature = "cuda", not(feature = "dkr-static-closure-probe")))]\npub(crate) mod dflash_context;' in mod
            and '#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\n#[path = "dflash_context_dynamic.rs"]\npub(crate) mod dflash_context;' in mod,
            "strict module selection")
    typed=(root/CORE/"dflash_context_dynamic.rs").read_text().split("#[cfg(test)]",1)[0]
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","l.start_offset()","Arc::ptr_eq","add(offset,n)?>s.len()",
                   "row_indices.iter().any","range(row_indices)","for (tap,&width)","offset!=out_width",
                   "rot_dim>head_dim/2","positions.dims1()?!=rows","budget(&["):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed
            and "extern " not in typed,"unexpected legacy or host synchronization")
    for marker in ("uint64_t(r)*out_width+offset+c","source<source_rows","pos>=rope_rows","layer=row/rows/heads",
                   "weights+uint64_t(layer)*head_dim","cast<T>(static_cast<float>(input[base+j])*inv",
                   "uint64_t(rot_dim)*2+tid","__shared__ float sum[256]"):
        require(marker in source,"DFlash kernel marker "+marker)
    return dict(schema="dkr.r126.s9c3a1b1.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
                guarded=6,guarded_macro_refs=hits,group_a_remaining=0,group_b_remaining=13,review_remaining=64,
                remaining_families=r["review_families"],explicit_unsupported_previous=6,unsupported_symbols=sorted(BLOCK_GAP),
                plans=plans,profiles_added=9,images_added=1,projected_master_logical=4329,projected_master_physical_upper=557,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                per_tap_launch=True,pointer_table=False,indexed_layer_rms_rope=True,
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
        print(f"DKR_R126_S9C3A1B1_REMAIN family={family} records={n}")
    print(f"DKR_R126_S9C3A1B1_SOURCE=TRANCHE_COMPLETE guarded=6 guarded_macro_refs={r['guarded_macro_refs']} group_a_remaining=0 group_b_remaining=13 review_remaining=64 profiles_added=9 images_added=1 per_tap_launch=true pointer_table=false indexed_layer_rms_rope=true explicit_unsupported=6 projected_master_logical=4329 projected_master_physical=557 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
