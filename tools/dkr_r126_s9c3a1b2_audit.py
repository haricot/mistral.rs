#!/usr/bin/env python3
"""Cumulative group-B.2 source closure and independent HC numerical/layout oracle."""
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
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, BLOCK_GAP
from dkr_r126_s9c3a1a2_audit import check_guards as utils_guards, check_plan as utils_plan, module, require
from dkr_r126_s9c3a1a3_audit import check_guards as nonzero_guards, check_plan as nonzero_plan
from dkr_r126_s9c3a1a4_audit import check_guards as glu_guards, check_plan as glu_plan, bf16, f32
from dkr_r126_s9c3a1a5_audit import check_guards as moe_guards, check_plan as moe_plan
from dkr_r126_s9c3a1b1_audit import check_guards as dflash_guards, check_plan as dflash_plan

CORE="mistralrs-core/src/cuda/"
FAMILY=CORE+"hyper_connection.rs"
NAMES={"mistral_hc_"+n for n in ("up_mix","silu","norm","mix","combine")}
DTYPES=("f16","bf16","f32")

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==FAMILY and r["name"] in NAMES]
    require(len(selected)==len(NAMES)==5 and {r["name"] for r in selected}==NAMES,"HC declaration inventory drift")
    require(all(r["classification"]=="module_cfg_excluded" for r in selected),"HC legacy module not excluded")
    hits=[q for q in refs if q["site"].startswith("mistralrs-core/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(len(hits)==5 and {q["name"] for q in hits}==NAMES,"HC historical call inventory drift")
    require(all(q["module_excluded"] and q["site"].startswith(FAMILY+":") for q in hits),"HC legacy call not excluded")
    return len(hits)

def expected_rows(cc):
    def t(n,dt,a="read"):return dict(kind="tensor",name=n,dtype=dt,rank=1,access=a)
    def s(n,dt="u32"):return dict(kind="scalar",name=n,dtype=dt)
    rows={}
    def add(tag,op,dt,args,block=256):
        entry="dkr_hc_"+tag+"_"+dt
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation="hyper.connection."+op+"."+dt.replace("_",".")+".v1",implementation_id="cuda."+entry+".v1",
            entry=entry,artifact="hyper_connection.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[block,1,1],shared_mem_bytes=0,arguments=args)
    for dt in DTYPES:
        add("silu","silu",dt,[t("input",dt),t("out",dt,"write"),s("elements"),s("columns"),s("pitch"),s("hc")])
        add("norm","norm",dt,[t("input",dt),t("weight","f32"),t("out",dt,"write"),s("hc"),s("hidden"),s("eps","f32")])
        add("mix","mix",dt,[t("input",dt),t("gate",dt),t("out",dt,"write"),s("elements"),s("hc"),s("hidden")])
        base=[t("res",dt),t("block",dt),t("inject",dt),t("out",dt,"write")]
        add("combine","combine",dt,base+[s("pitch"),s("hc"),s("hidden")])
        add("combine_norm","combine.norm",dt,base+[t("weight","f32"),t("normed",dt,"write"),s("pitch"),s("hc"),s("hidden"),s("eps","f32")])
    for dt,wt in itertools.product(DTYPES[:2],repeat=2):
        for mode,block in (("scalar",128),("vector",256)):
            add("up_"+mode,"up."+mode,dt+"_"+wt,[t("lo",dt),t("weight",wt),t("input",dt),t("out",dt,"write"),
                s("hidden"),s("rank"),s("hc")],block)
    return rows

def check_plan(rows,cc):
    require(len(rows)==23 and {r["entry"]:r for r in rows}==expected_rows(cc),"HC exact plan mismatch")

def half(x):return struct.unpack("<e",struct.pack("<e",x))[0]
def sigmoid(x):return 1/(1+math.exp(-x))

def dense_geometry(dims,strides):
    cols=dims[-1]
    rows=math.prod(dims[:-1])
    if cols>1 and strides[-1]!=1:return None
    if not rows:return cols,0
    pitch=None
    expected=None
    for d,s in zip(reversed(dims[:-1]),reversed(strides[:-1])):
        if d<=1:continue
        if expected is not None and expected!=s:return None
        if expected is None:pitch=s
        expected=d*s
    pitch=cols if pitch is None else pitch
    if pitch<cols:return None
    return pitch,(rows-1)*pitch+cols

def oracle():
    cases=0
    # Compare admitted pitched geometry to independent multidimensional offsets.
    for dims in ((1,),(4,),(1,4),(3,4),(2,1,4),(1,3,4),(2,3,4),(2,0,4),(2,1,1)):
        for strides in itertools.product((0,1,2,4,7,12,21),repeat=len(dims)):
            g=dense_geometry(dims,strides)
            if g is None:continue
            pitch,span=g
            offsets=[sum(a*b for a,b in zip(i,strides)) for i in itertools.product(*(range(d) for d in dims))]
            ref=[r*pitch+c for r in range(math.prod(dims[:-1])) for c in range(dims[-1])]
            require(offsets==ref and (max(offsets)+1 if offsets else 0)==span,"HC pitched layout mapping")
            cases+=1
    # Both paths preserve the rounded low-rank projection before sigmoid.
    for cast,wt,rank,hc in itertools.product((half,bf16),(half,bf16),(1,7,64,72),(1,2,4)):
        lo=[cast(((k*7)%23-11)/32) for k in range(rank)]
        weights=[[wt(((r*13+k*3)%29-14)/32) for k in range(rank)] for r in range(hc*5)]
        xn=[cast(((k*11)%23-11)/8) for k in range(hc*5)]
        gates=[cast(sum(a*b for a,b in zip(lo,w))) for w in weights]
        reference=[cast(sum(xn[c*5+h]*sigmoid(gates[c*5+h]) for c in range(hc))/hc) for h in range(5)]
        fused=[]
        for h in range(5):
            accum=0
            for c in range(hc):
                r=c*5+h
                projection=sum(lo[k]*weights[r][k] for k in range(rank))
                accum+=xn[r]*sigmoid(cast(projection))
            fused.append(cast(accum/hc))
        require(fused==reference,"rounded low-rank projection")
        cases+=1
    # Historical discriminating fixtures: a final-only rounding is wrong.
    for cast,delta,res,expected,unrounded in (
        (bf16,1/256,37/128,27/128,217/1024),
        (half,1/2048,9/32,1684/8192,1685/8192)):
        require(cast(res*sigmoid(cast(1+delta)))==expected,"projection rounding fixture")
        require(cast(res*sigmoid(1+delta))==unrounded and expected!=unrounded,"unrounded projection discriminator")
        cases+=1
    # Residual must be rounded BEFORE the norm; normalize each stream, not the
    # full concatenation. Also test pitched injection and no-next-norm output.
    discriminators=0
    for cast,tokens,hc,hidden in itertools.product((half,bf16,f32),(1,3),(1,2,4),(1,7,33)):
        width=hc*hidden
        res=[cast(((i*19)%47-23)/16) for i in range(tokens*width)]
        block=[cast(((i*11)%31-15)/16) for i in range(tokens*hidden)]
        pitch=hc+3
        inj=[cast(((i*7)%19-9)/8) for i in range(tokens*pitch)]
        weight=[f32(0.5+(j+1)/width) for j in range(width)]
        out=[];normed=[]
        for r in range(tokens*hc):
            t,c=divmod(r,hc)
            gate=2*sigmoid(inj[t*pitch+c]/hc)
            full=[res[r*hidden+j]+block[t*hidden+j]*gate for j in range(hidden)]
            rounded=[cast(v) for v in full]
            inv=1/math.sqrt(sum(v*v for v in rounded)/hidden+1e-6)
            bad_inv=1/math.sqrt(sum(v*v for v in full)/hidden+1e-6)
            good=[cast(v*inv*weight[c*hidden+j]) for j,v in enumerate(rounded)]
            bad=[cast(v*bad_inv*weight[c*hidden+j]) for j,v in enumerate(full)]
            discriminators+=good!=bad
            out.extend(rounded);normed.extend(good)
        ref=[cast(res[(t*hc+c)*hidden+j]+block[t*hidden+j]*2*sigmoid(inj[t*pitch+c]/hc))
             for t in range(tokens) for c in range(hc) for j in range(hidden)]
        require(ref==out,"combine residual")
        expected=[]
        for t in range(tokens):
            for c in range(hc):
                row=ref[(t*hc+c)*hidden:(t*hc+c+1)*hidden]
                den=math.sqrt(sum(v*v for v in row)/hidden+1e-6)
                expected.extend(cast(v*(1/den)*weight[c*hidden+j]) for j,v in enumerate(row))
        require(normed==expected,"rounded residual grouped norm")
        cases+=1
    require(discriminators>0,"oracle must distinguish unrounded residual")
    for cast,hc,cols in itertools.product((half,bf16,f32),(1,2,4),(1,7,32)):
        for v in (-3,-.25,0,.125,1,5):
            scaled=cast(v/hc)
            require(math.isfinite(cast(scaled*sigmoid(scaled))),"scaled SiLU finite")
            cases+=1
    return cases

def self_test():
    rows=[dict(path=FAMILY,name=n,classification="module_cfg_excluded") for n in sorted(NAMES)]
    refs=[dict(site=FAMILY+":1",module="ffi",name=n,scope="library_source",module_excluded=True) for n in sorted(NAMES)]
    check_guards(rows,refs)
    valid=list(expected_rows(61).values());check_plan(valid,61)
    failures=0
    bad=copy.deepcopy(rows);bad[0]["classification"]="review_legacy_candidate"
    badref=copy.deepcopy(refs);badref[0]["module_excluded"]=False
    for r,q in ((bad,refs),(rows,badref),(rows[:-1],refs),(rows+[rows[0]],refs)):
        try:check_guards(r,q)
        except ValueError:failures+=1
        else:raise AssertionError("invalid legacy fence admitted")
    for entry,index,field,value in (("dkr_hc_up_scalar_f16_bf16",1,"dtype","f16"),
                                    ("dkr_hc_norm_bf16",1,"dtype","bf16"),
                                    ("dkr_hc_combine_norm_f32",5,"access","read"),
                                    ("dkr_hc_silu_f16",4,"dtype","i32")):
        bad=copy.deepcopy(valid)
        next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid HC ABI admitted")
    bad=copy.deepcopy(valid);next(r for r in bad if r["entry"]=="dkr_hc_up_vector_bf16_f16")["block"]=[128,1,1]
    try:check_plan(bad,61)
    except ValueError:failures+=1
    else:raise AssertionError("invalid vector geometry admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] mod old;',{"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="old"),"module fence fixture")
    print(f"DKR_R126_S9C3A1B2_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"]);check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    for check,n in ((utils_guards,17),(nonzero_guards,36),(glu_guards,14),(moe_guards,5)):
        require(check(r["extern_inventory"],r["qualified_ffi_inventory"])==n,"group A tranche drift")
    require(dflash_guards(r["extern_inventory"])==6,"DFlash tranche drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(not any(remaining_kind(x) is not None for x in remain),"group A residual")
    require(len(remain)==r["review_candidates"]==59,"workspace residual partition")
    families=Counter(x["path"] for x in remain if x["path"].startswith(CORE))
    require(families==Counter({CORE+"qwen4_exp.rs":8}),"group B residual partition")
    require(len(BLOCK_GAP)==6,"unsupported FP8 ledger drift")
    package=root/"kernel-packages/cuda/hyper-connection"
    build=module(package/"build.py")
    old=[(module(root/"kernel-packages/cuda"/name/"build.py"),check)
         for name,check in (("quant-utils",utils_plan),("nonzero",nonzero_plan),("fused-glu",glu_plan),
                            ("quant-moe",moe_plan),("dflash-context",dflash_plan))]
    source=(package/"hyper_connection.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        for producer,check in old:check(producer.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==23 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "hyper-connection", source: "hyper_connection.cu", fast_math: false }')==1
            and 'pkg.name == "hyper-connection"' in builder,"Cudaforge registration")
    mod=(root/CORE/"mod.rs").read_text()
    require('#[cfg(all(feature = "cuda", not(feature = "dkr-static-closure-probe")))]\npub(crate) mod hyper_connection;' in mod
            and '#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\n#[path = "hyper_connection_dynamic.rs"]\npub(crate) mod hyper_connection;' in mod,
            "strict module selection")
    typed=(root/CORE/"hyper_connection_dynamic.rs").read_text().split("#[cfg(test)]",1)[0]
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","l.start_offset()","cu_ctx()",
                   "is_managing_stream_synchronization()","slice.device_ptr(&stream)","device_ptr_mut(&stream)",
                   "add(offset,n)?>len","dense_rows(inject)","Mode::CombineNorm","Mode::UpVector",
                   "rank>=64&&rank%8==0","aligned_16(&weight)","MAX_TENSOR_BYTES","check_weight(w,width)"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed
            and "extern " not in typed,"unexpected legacy or host synchronization")
    for marker in ("hc_sigmoid(hc_f(hc_t<T>(sum)))","hc_f(hc_t<T>(hc_f(input[source]) / hc))",
                   "const T v = hc_t<T>(fmaf","const float vf = hc_f(v)","hc_f(orow[i]) * inv * wr[i]",
                   "hc_up_mix_vector_kernel","HC_UP_LANES","hc_block_sum"):
        require(marker in source,"HC numerical kernel marker "+marker)
    # No host launcher or dynamic null tensor pointer in the typed manifest.
    require("<<<" not in source and "cudaStream_t" not in source,"static launcher reintroduced")
    return dict(schema="dkr.r126.s9c3a1b2.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
                guarded=5,guarded_qualified_refs=hits,group_a_remaining=0,group_b_remaining=8,review_remaining=59,
                remaining_families=r["review_families"],explicit_unsupported_previous=6,unsupported_symbols=sorted(BLOCK_GAP),
                plans=plans,profiles_added=23,images_added=1,projected_master_logical=4352,projected_master_physical_upper=558,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                up_vector_retained=True,combine_vector_retained=False,cross_stream_event_guards=True,
                rounded_residual_norm=True,nullable_tensor_args=False,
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
        print(f"DKR_R126_S9C3A1B2_REMAIN family={family} records={n}")
    print(f"DKR_R126_S9C3A1B2_SOURCE=TRANCHE_COMPLETE guarded=5 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=0 group_b_remaining=8 review_remaining=59 profiles_added=23 images_added=1 up_vector_retained=true combine_vector_retained=false cross_stream_event_guards=true rounded_residual_norm=true nullable_tensor_args=false explicit_unsupported=6 projected_master_logical=4352 projected_master_physical=558 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
