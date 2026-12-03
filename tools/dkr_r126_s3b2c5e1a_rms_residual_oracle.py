#!/usr/bin/env python3
"""C.5E.1A: SM61 F16 residual RMSNorm and residual-then-RMSNorm.

Compare admitted fast policy, rebuilt typed fast/standard, and original
R1.22 static device kernels fast/standard. Plain Candle RMSNorm and
add-before-RMSNorm are separate qualifications, not covered here.
"""
import argparse
import ctypes as C
import itertools
import json
import math
import os
import random
import re
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5a_mmq_encoder_oracle as enc
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

require,sha=glu.require,glu.sha
U64,P=glu.U64,glu.P
U32,F32=C.c_uint32,C.c_float
CURRENT="70bed113451f2013f97f01fcfb64ebf9e9b3372e"
HISTORICAL="556dca9fa4e3"
SOURCE="kernel-packages/cuda/rms-variants/rms_variants.cu"
LEGACY="mistralrs-core/src/cuda/sort.cu"
HEADER="mistralrs-core/src/cuda/radix_topk.cuh"
A,B,S,D,E=("A_admitted_fast","B_typed_fast","C_typed_standard","D_static_fast","E_static_standard")
VARIANTS=(A,B,S,D,E)
PAIRS=((A,B),(B,S),(D,E),(B,D),(S,E),(A,D))
MODES=("residual_plain","residual_scaled","then_plain","then_scaled")
WIDTHS=(33,128,255,256,1023,1024,1025,2048,4096,8192,8193)
PATTERNS=("ordinary","tiny","zero","cancellation")
FAST=dict(fast_math=True,fmad=True,ftz=True,prec_div=False,prec_sqrt=False)


def typed_name(mode,dt="f16"):
    op,kind=mode.split("_")
    return f"dkr_rms_{op}_{dt}_{kind}"


def arguments(mode,dt="f16"):
    then=mode.startswith("then")
    def tensor(n,rank,access):
        return dict(kind="tensor",name=n,dtype=dt,rank=rank,access=access)
    def scalar(n,t):
        return dict(kind="scalar",name=n,dtype=t)
    a=[tensor("input",2,"read"),tensor("residual",2,"read"),
       tensor("residual_weight" if then else "weight",1,"read")]
    if mode.endswith("scaled"):
        a.append(tensor("scale",1,"read"))
    if then:
        a.extend([tensor("norm_weight",1,"read"),tensor("residual_output",2,"write"),
                  tensor("normalized_output",2,"write")])
    else:
        a.append(tensor("output",2,"write"))
    a.extend([scalar("rows","u32"),scalar("width","u32")])
    a.extend([scalar(n,"f32") for n in (("residual_eps","norm_eps") if then else ("eps",))])
    return a


def target(ptx):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"PTX target/address")


def typed_entries(ptx):
    target(ptx)
    expected={typed_name(m,dt):[64 if a["kind"]=="tensor" else 32 for a in arguments(m,dt)]
              for dt in ("f16","bf16","f32") for m in MODES}
    require(glu.entries(ptx)==expected,"typed RMS entry set/ABI mismatch")
    return {m:typed_name(m) for m in MODES}


def static_entries(ptx):
    target(ptx)
    expected={}
    for then in (False,True):
        for vec in (False,True):
            base="rms_norm_residual"+("_then_rms_norm" if then else "")+("_vec8" if vec else "")+"_kernel"
            expected[base]=("then" if then else "residual","vec8" if vec else "scalar",
                            [8]*(7 if then else 5)+[4]*(3 if then else 2))
    names={}
    for symbol,params in re.findall(r"\.entry\s+([A-Za-z_$][\w$.]*)\s*\(([^)]*)\)",ptx,re.S):
        if not any(n in symbol for n in expected):
            continue
        demangled=glu.run(["c++filt",symbol]).decode().strip()
        match=re.search(r"\b(rms_norm_residual(?:_then_rms_norm)?(?:_vec8)?_kernel)<\s*(?:__half|half)\s*>",demangled)
        if not match:
            continue
        op,geometry,widths=expected[match.group(1)]
        key=op+"_"+geometry
        require(key not in names and mat.param_sizes(params)==widths,"historical RMS ABI: "+symbol)
        names[key]=symbol
    require(len(names)==4,"historical F16 entries not found: "+repr(names))
    return names


def admitted(root):
    # Existing gate checks full scope identity, receipt and every artifact.
    _,_,info=enc.admitted(root)
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    policies=policy.validate(policy.load(root,rows,61),policy.image_pairs(rows),61)
    images={}
    for mode in MODES:
        op,kind=mode.split("_")
        family="residual_then_rms" if op=="then" else "residual"
        operation="tensor.rms_"+family+"."+kind+".v1"
        impl="cuda.rms_variants.f16."+family+"."+kind+".v1"
        p,r=records[(operation,impl,61)]
        require(r["entry"]==typed_name(mode) and r["arguments"]==arguments(mode)
                and r["block"]==[256,1,1] and r["shared_mem_bytes"]==0,"admitted RMS ABI")
        pair=(r["sha256"],r["cubin_sha256"])
        require(policies[pair]["math_policy"]==FAST,"admitted RMS expected fast policy")
        ptx,cubin=p.parent/r["artifact"],p.parent/r["cubin_artifact"]
        require(sha(ptx.read_bytes())==pair[0] and sha(cubin.read_bytes())==pair[1],"RMS image drift")
        images[mode]=(ptx,cubin,pair)
    # Consolidation can have more than one manifest pointing to same bytes.
    require(len({v[2] for v in images.values()})==1,"expected one physical RMS image pair")
    ptx,cubin,pair=images[MODES[0]]
    return cubin,typed_entries(ptx.read_text()),dict(scope_id=info["scope_id"],receipt_sha256=info["receipt_sha256"],
        path=str(cubin),ptx_sha256=pair[0],cubin_sha256=pair[1],math_policy=FAST)


def legacy_block(width,unaligned):
    if width%8==0 and not unaligned:
        return "vec8",min(((width//8+31)//32)*32,1024)
    return "scalar",32 if width<1024 else 1024


def pack(values):
    return b"".join(struct.pack("<e",x) for x in values)


def unpack(data):
    return [v[0] for v in struct.iter_unpack("<e",data)]


def half(x):
    return struct.unpack("<e",struct.pack("<e",x))[0]


def fixture(rows,width,pattern,eps):
    rng=random.Random(0x1265E10+rows*17+width)
    w=pack(rng.uniform(.25,1.75) for _ in range(width))
    nw=pack(rng.uniform(.25,1.75) for _ in range(width))
    weights=unpack(w)
    x=[];r=[]
    for i in range(rows):
        if pattern=="zero":
            v=[0.0]*width
        elif pattern=="tiny":
            v=[rng.randrange(-1024,1025)*2**-24 for _ in range(width)]
        else:
            v=[half(rng.uniform(-4,4)) for _ in range(width)]
        x.extend(v)
        if pattern=="cancellation":
            inv=1/math.sqrt(math.fsum(t*t for t in v)/width+eps)
            r.extend(half(-t*inv*a) for t,a in zip(v,weights))
        elif pattern=="tiny":
            r.extend(rng.randrange(-1024,1025)*2**-24 for _ in range(width))
        elif pattern=="zero":
            r.extend([0.0]*width if i%2==0 else [0.25]*width)
        else:
            r.extend(half(rng.uniform(-2,2)) for _ in range(width))
    return dict(x=pack(x),r=pack(r),w=w,nw=nw,scale=pack([.75]))


def reference(data,rows,width,mode,eps1,eps2):
    x,r,w,nw=map(unpack,(data["x"],data["r"],data["w"],data["nw"]))
    scale=unpack(data["scale"])[0] if mode.endswith("scaled") else 1.0
    residual=[];normalized=[];rtol=[];ntol=[];rounded_den=[]
    for j in range(rows):
        start=j*width
        xv=x[start:start+width];rv=r[start:start+width]
        inv=1/math.sqrt(math.fsum(t*t for t in xv)/width+eps1)
        v=[(s+t*inv*a)*scale for s,t,a in zip(rv,xv,w)]
        rounded=[half(t) for t in v]
        # Independent ideal FP64 reduction + final F16 rounding. Bounds
        # are diagnostic, not exact emulation of GPU reduction/FMA.
        # Absolute term handles cancellation, relative term F16 rounding.
        err=[2e-6*(abs(s)+abs(t*inv*a))*abs(scale)+.00051*abs(z)+2**-25
             for s,t,a,z in zip(rv,xv,w,v)]
        residual.extend(rounded);rtol.extend(err)
        if mode.startswith("then"):
            denom=math.sqrt(math.fsum(t*t for t in v)/width+eps2)
            rounded_rms=math.sqrt(math.fsum(t*t for t in rounded)/width+eps2)
            # Second denominator uses unrounded residual; numerator uses
            # stored half residual. Also retain alternate denominator
            # to measure the distinction, not to decide parity.
            for z,a,e in zip(rounded,nw,err):
                y=z*a/denom
                normalized.append(half(y))
                rounded_den.append(half(z*a/rounded_rms))
                ntol.append(2*e*abs(a)/denom+.0011*abs(y)+2e-6+2**-25)
    result={"residual":(pack(residual),rtol)}
    if mode.startswith("then"):
        result["normalized"]=(pack(normalized),ntol)
    return result,pack(rounded_den)


def metrics(actual,ref):
    ideal,tol=ref
    result=mat.compare(actual,ideal)
    result["tolerance_exceeded"]=sum(abs(a-b)>t for a,b,t in zip(unpack(actual),unpack(ideal),tol))
    return result


class Driver(glu.Driver):
    def evaluate_rms(self,functions,data,rows,width,mode,eps1,eps2,unaligned):
        then=mode.startswith("then")
        scaled=mode.endswith("scaled")
        guard=glu.GUARD+(2 if unaligned else 0)
        size=rows*width*2
        keys=("x","r","w","nw","scale")
        labels=("residual","normalized") if then else ("residual",)
        allocations=[]
        try:
            for n in [*(len(data[k])+guard for k in keys),*([size+2*guard]*len(labels))]:
                allocations.append(self.alloc(n))
            inputs={k:p+guard for k,p in zip(keys,allocations)}
            bases=allocations[len(keys):]
            for k,p in inputs.items():
                self.copy_in(p,data[k])
            result={}
            geometry,block=legacy_block(width,unaligned)
            for variant,fs in functions.items():
                legacy=variant in (D,E)
                args=[U64(inputs[k]) for k in ("x","r","w")]
                if scaled or legacy:
                    args.append(U64(inputs["scale"] if scaled else 0))
                if then:
                    args.append(U64(inputs["nw"]))
                args.extend(U64(p+guard) for p in bases)
                if not legacy:
                    args.append(U32(rows))
                args.extend((U32(width),F32(eps1)))
                if then:
                    args.append(F32(eps2))
                name=mode.split("_")[0]+"_"+geometry if legacy else mode
                ptrs=(P*len(args))(*(C.addressof(a) for a in args))
                repeats=[]
                for fill in (0xA5,0x5A,0x3C):
                    for p in bases:
                        self.call("cuMemsetD8_v2",p,fill,size+2*guard)
                    self.call("cuLaunchKernel",fs[name],rows,1,1,block if legacy else 256,1,1,0,None,ptrs,None)
                    self.call("cuCtxSynchronize")
                    outputs={}
                    for label,p in zip(labels,bases):
                        raw=self.copy_out(p,size+2*guard)
                        require(raw[:guard]==raw[-guard:]==bytes([fill])*guard,"output guard corruption")
                        outputs[label]=raw[guard:-guard]
                        mat.compare(outputs[label],outputs[label])
                    require(all(self.copy_out(p,len(data[k]))==data[k] for k,p in inputs.items()),"input modified")
                    repeats.append(outputs)
                require(repeats[0]==repeats[1]==repeats[2],"nonrepeatable/unwritten RMS: "+variant)
                result[variant]=repeats[0]
            return result
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def self_test():
    require(legacy_block(1024,False)==("vec8",128) and legacy_block(1024,True)==("scalar",1024)
            and legacy_block(1023,False)==("scalar",32) and legacy_block(8192,False)==("vec8",1024),
            "legacy block")
    require([len(arguments(m)) for m in MODES]==[7,8,10,11],"typed argument count")
    ptx=".version 8.0\n.target sm_61\n.address_size 64\n"
    for dt,m in itertools.product(("f16","bf16","f32"),MODES):
        params=",".join(".param .u%d p%d"%(64 if a["kind"]=="tensor" else 32,i)
                        for i,a in enumerate(arguments(m,dt)))
        ptx+=".visible .entry "+typed_name(m,dt)+"("+params+") {}\n"
    require(len(typed_entries(ptx))==4,"typed entries")
    try:
        typed_entries(ptx.replace(".u64",".u32",1))
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad ABI accepted")
    d=dict(x=pack([1,1]),r=pack([0,0]),w=pack([1,1]),nw=pack([1,1]),scale=pack([.5]))
    ref,_=reference(d,1,2,"then_scaled",0,0)
    require(unpack(ref["residual"][0])==[.5,.5] and unpack(ref["normalized"][0])==[1,1],"known reference")
    require(metrics(pack([2,2]),ref["normalized"])["tolerance_exceeded"]==2,"bad reference accepted")
    print("DKR_R126_S3B2C5E1A_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope and args.output,"--scope/--output required")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),"external compiler flags")
    root=args.scope.resolve(strict=True);out=args.output.resolve()
    require(not out.is_relative_to(root) and not root.is_relative_to(out),"overlapping roots")
    image=admitted(root)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-S3B2C5E1A-RMS-RESIDUAL-V1",status="INCOMPLETE",admitted=image[2],
        nvcc=glu.run(["nvcc","--version"]).decode(),ptxas=glu.run(["ptxas","--version"]).decode(),
        historical_binary_recovered=False,plain_candle_rms_qualified=False,add_before_rms_qualified=False,
        model_attribution=False,builds={},cases=[])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for tree,ref,files in (("typed",CURRENT,(SOURCE,)),("static",HISTORICAL,(LEGACY,HEADER))):
        revision=glu.run(["git","rev-parse",ref+"^{commit}"],repo).decode().strip()
        hashes={}
        for rel in files:
            raw=glu.run(["git","show",revision+":"+rel],repo)
            p=out/tree/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            hashes[rel]=sha(raw)
        report[tree]=dict(revision=revision,sources_sha256=hashes)
    require(sha(glu.run(["git","show",HISTORICAL+":"+SOURCE],repo))==report["typed"]["sources_sha256"][SOURCE],
            "historical typed source drift")
    save()
    print("DKR_R126_S3B2C5E1A_ADMISSION=VERIFIED admitted_policy=fast",flush=True)
    images={A:image[:2]}
    for v,tree,source,fast,parse in ((B,"typed",SOURCE,True,typed_entries),
            (S,"typed",SOURCE,False,typed_entries),(D,"static",LEGACY,True,static_entries),
            (E,"static",LEGACY,False,static_entries)):
        print("BUILD",v,flush=True)
        ptx,cubin,info=glu.compile_image(out,out/tree/source,v,
            glu.FLAGS+["-DALLOW_LEGACY_BF16","--expt-extended-lambda"]+enc.math_flags(fast),out/"compile.log")
        names=parse(ptx.read_text())
        images[v]=(cubin,names)
        report["builds"][v]=dict(info,entries=names)
        save()
    driver=Driver()
    try:
        functions={v:driver.load(*p) for v,p in images.items()}
        for rows,width,pattern in itertools.product((1,3),WIDTHS,PATTERNS):
            eps1=F32(1e-5 if pattern=="cancellation" else 1e-6).value
            eps2=F32(1e-6 if pattern=="cancellation" else 1e-5).value
            data=fixture(rows,width,pattern,eps1)
            for unaligned in ((False,True) if width%8==0 else (False,)):
                for mode in MODES:
                    ref,alt=reference(data,rows,width,mode,eps1,eps2)
                    result=driver.evaluate_rms(functions,data,rows,width,mode,eps1,eps2,unaligned)
                    comparisons={x+"__"+y:{label:mat.compare(result[x][label],result[y][label])
                                           for label in ref} for x,y in PAIRS}
                    refs={v:{label:metrics(d,ref[label]) for label,d in fs.items()} for v,fs in result.items()}
                    record=dict(rows=rows,width=width,pattern=pattern,mode=mode,unaligned=unaligned,
                        legacy_geometry=legacy_block(width,unaligned),eps1=eps1,eps2=eps2,
                        input_sha256={k:sha(d) for k,d in data.items()},
                        output_sha256={v:{k:sha(d) for k,d in fs.items()} for v,fs in result.items()},
                        comparisons=comparisons,reference=refs)
                    if alt:
                        record["rounded_denominator_diagnostic"]=mat.compare(ref["normalized"][0],alt)
                    report["cases"].append(record)
                    print("CASE",rows,width,pattern,mode,"unaligned="+str(unaligned),
                          json.dumps({k:sum(d["different_words"] for d in fs.values()) for k,fs in comparisons.items()}),
                          "reference_exceeded="+str(sum(d["tolerance_exceeded"] for fs in refs.values() for d in fs.values())),flush=True)
                save()
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==8*4*(len(WIDTHS)+sum(w%8==0 for w in WIDTHS)),"coverage")
    summary={}
    for mode in MODES:
        for label in ("residual","normalized") if mode.startswith("then") else ("residual",):
            subset=[c for c in cases if c["mode"]==mode]
            by_pair={}
            for x,y in PAIRS:
                key=x+"__"+y
                values=[c["comparisons"][key][label] for c in subset]
                total=sum(v["elements"] for v in values)
                by_pair[key]=dict(cases=len(values),elements=total,different_words=sum(v["different_words"] for v in values),
                    numeric_differences=sum(v["numeric_differences"] for v in values),max_abs=max(v["max_abs"] for v in values),
                    rmse=math.sqrt(math.fsum(v["rmse"]**2*v["elements"] for v in values)/total))
            summary[mode+"_"+label]=by_pair
            print("SUMMARY",mode,label,json.dumps(by_pair),flush=True)
    def exact(x,y):
        return all(d["exact"] for c in cases for d in c["comparisons"][x+"__"+y].values())
    baseline=exact(A,B)
    ref_pass=all(d["tolerance_exceeded"]==0 for c in cases for fs in c["reference"].values() for d in fs.values())
    report.update(status="COMPLETE",summary=summary,baseline_exact=baseline,same_fast_exact=exact(B,D),
                  same_standard_exact=exact(S,E),kernel_math_effect=not exact(B,S),scalar_reference_pass=ref_pass,
                  repeat_exact=True)
    save()
    for label,value in (("BASELINE_REPRODUCTION",baseline),("SAME_FAST",report["same_fast_exact"]),
                        ("SAME_STANDARD",report["same_standard_exact"])):
        print("DKR_R126_S3B2C5E1A_"+label+"="+("EXACT" if value else "DIVERGENCE"))
    print("DKR_R126_S3B2C5E1A_KERNEL_MATH_EFFECT="+("OBSERVED" if report["kernel_math_effect"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5E1A_SCALAR_REFERENCE="+("PASS" if ref_pass else "FAIL"))
    print("DKR_R126_S3B2C5E1A_ORACLE=COMPLETE cases="+str(len(cases))+" model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline and report["same_fast_exact"] and report["same_standard_exact"] and ref_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
