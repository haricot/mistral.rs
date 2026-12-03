#!/usr/bin/env python3
"""C.5E.1B: F16 add-before-RMSNorm, SM61.

Reuse the two hash-verified C.5E.1A static diagnostic images; compile
only the typed fast/standard images. Preserve the failed previous gate.
Require exact residual addition and same-policy historical parity.
Use an interval BEFORE final half rounding for the scalar diagnostic.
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

import dkr_r126_s3b2c5e1a_rms_residual_oracle as rms
import dkr_r126_s3b2c5e1a_rounding_diagnostic as rounding
import dkr_r126_s3b2c5c3_mmvq_propagation_oracle as prop

glu,enc,mat,policy,scope_tools=rms.glu,rms.enc,rms.mat,rms.policy,rms.scope_tools
require,sha=rms.require,rms.sha
A,B,S,D,E=rms.VARIANTS
VARIANTS,PAIRS=rms.VARIANTS,rms.PAIRS
SOURCE="kernel-packages/cuda/add-rms-norm/add_rms_norm.cu"
WIDTHS=(1,7,8,33,128,255,256,257,1023,1024,1025,2048,4096,8192,8193,8200)
PATTERNS=("ordinary","tiny","zero","cancellation","midpoint")
PROFILES={("scalar",b) for b in (32,1024)}|{("vec8",b) for b in range(32,1025,32)}


def name(mode,dt="f16"):
    return "dkr_add_rms_norm_"+dt+"_"+mode


def typed_entries(ptx):
    rms.target(ptx)
    expected={name(m,d):[64]*5+[32,32] for d in ("f16","bf16","f32")
              for m in ("scalar","vec8") if d!="f32" or m=="scalar"}
    require(glu.entries(ptx)==expected,"typed add RMS entry set/ABI mismatch")
    return {m:name(m) for m in ("scalar","vec8")}


def static_entries(ptx):
    rms.target(ptx)
    names={}
    for symbol,args in re.findall(r"\.entry\s+([A-Za-z_$][\w$.]*)\s*\(([^)]*)\)",ptx,re.S):
        if "add_rms_norm" not in symbol:
            continue
        demangled=glu.run(["c++filt",symbol]).decode().strip()
        match=re.search(r"\badd_rms_norm(_vec8)?_kernel<\s*(?:__half|half)\s*>",demangled)
        if not match:
            continue
        mode="vec8" if match.group(1) else "scalar"
        require(mode not in names and mat.param_sizes(args)==[8]*5+[4,4],
                "static add RMS ABI: "+symbol)
        names[mode]=symbol
    require(set(names)=={"scalar","vec8"},"static F16 symbols missing: "+repr(names))
    return names


def arguments():
    return [dict(kind="tensor",name=n,dtype="f16",rank=r,access=a) for n,r,a in
            (("input",2,"read"),("residual",2,"read"),("weight",1,"read"),
             ("residual_output",2,"write"),("normalized_output",2,"write"))]+[
                dict(kind="scalar",name="columns",dtype="u32"),
                dict(kind="scalar",name="eps",dtype="f32")]


def admitted(root):
    _,_,info=enc.admitted(root)
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    policies=policy.validate(policy.load(root,rows,61),policy.image_pairs(rows),61)
    images=[]
    for mode,block in sorted(PROFILES):
        key=(f"tensor.add_rms_norm.{mode}.b{block}.v1",
             f"cuda.add_rms_norm.f16.{mode}.b{block}.v1",61)
        path,r=records[key]
        require(r["entry"]==name(mode) and r["arguments"]==arguments()
                and r["block"]==[block,1,1] and r["shared_mem_bytes"]==0,
                "admitted add RMS ABI: "+repr(key))
        pair=(r["sha256"],r["cubin_sha256"])
        require(policies[pair]["math_policy"]==rms.FAST,"admitted policy not fast")
        ptx,cubin=path.parent/r["artifact"],path.parent/r["cubin_artifact"]
        require(sha(ptx.read_bytes())==pair[0] and sha(cubin.read_bytes())==pair[1],"admitted image drift")
        images.append((ptx,cubin,pair))
    require(len({p for _,_,p in images})==1,"expected one physical add RMS pair")
    ptx,cubin,pair=images[0]
    return cubin,typed_entries(ptx.read_text()),dict(scope_id=info["scope_id"],receipt_sha256=info["receipt_sha256"],
        path=str(cubin),ptx_sha256=pair[0],cubin_sha256=pair[1],math_policy=rms.FAST,profiles=len(PROFILES))


def scenarios():
    base=[(rows,w,p,u) for rows,w,p in itertools.product((1,3),WIDTHS,PATTERNS)
          for u in ((False,True) if w%8==0 else (False,))]
    seen={rms.legacy_block(w,u) for _,w,_,u in base}
    extra=[(1,b*8,"ordinary",False) for m,b in sorted(PROFILES-seen) if m=="vec8"]
    cases=base+extra
    require(len(cases)==len(set(cases)) and {rms.legacy_block(w,u) for _,w,_,u in cases}==PROFILES,
            "profile coverage")
    return cases


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def fixture(rows,width,pattern):
    rng=random.Random(0x1265E1B+rows*17+width)
    weights=rms.pack(rng.uniform(.25,1.75) for _ in range(width))
    x=[];r=[]
    for i in range(rows*width):
        if pattern=="zero":
            a,b=(0.,0.) if i<width else (.25,-.25)
        elif pattern=="tiny":
            a,b=(rng.randrange(-1024,1025)*2**-24 for _ in range(2))
        elif pattern=="midpoint":
            a,b=((1.,2**-11),(1.+2**-10,2**-11),(-1.,-2**-11),
                 (-1.-2**-10,-2**-11),(0.,2**-24),(2**-14,-2**-24))[i%6]
        else:
            a=rms.half(rng.uniform(-4,4))
            b=rms.half(-a+rng.choice((0.,2**-10,-2**-10,2**-14))) if pattern=="cancellation" else rms.half(rng.uniform(-2,2))
        x.append(a);r.append(b)
    return dict(x=rms.pack(x),r=rms.pack(r),w=weights)


def reference(data,rows,width,eps,mode,block):
    x,r,w=map(rms.unpack,(data["x"],data["r"],data["w"]))
    summed=[rms.half(f32(a+b)) for a,b in zip(x,r)]
    # For nonnegative sum of squares, maximum sequential addition depth
    # per lane plus two five-step shuffle reductions. Extra allowance
    # for div/rsqrt/multiply is diagnostic, not a certified CUDA bound.
    lanes=8 if mode=="vec8" else 1
    depth=((width+block*lanes-1)//(block*lanes))*lanes+10
    u=2**-24
    gamma=depth*u/(1-depth*u)
    relative=gamma+2e-6
    ideal=[];intervals=[];alt=[]
    for j in range(rows):
        offset=j*width
        z=summed[offset:offset+width]
        inv=1/math.sqrt(math.fsum(t*t for t in z)/width+eps)
        raw=[a+b for a,b in zip(x[offset:offset+width],r[offset:offset+width])]
        raw_inv=1/math.sqrt(math.fsum(t*t for t in raw)/width+eps)
        for t,a in zip(z,w):
            y=t*inv*a
            ideal.append(rms.half(y))
            intervals.append(rounding.interval(y,abs(y)*relative))
            alt.append(rms.half(t*raw_inv*a))
    return rms.pack(summed),rms.pack(ideal),intervals,rms.pack(alt),dict(depth=depth,relative=relative)


def interval_metrics(actual,ideal,intervals,width):
    result=mat.compare(actual,ideal)
    values=rms.unpack(actual)
    require(len(values)==len(intervals),"reference geometry")
    bad=[i for i,(v,(lo,hi)) in enumerate(zip(values,intervals)) if not lo<=v<=hi]
    result["interval_exceeded"]=len(bad)
    result["first_exceeded"]=[dict(row=i//width,column=i%width,value=values[i],
        interval=intervals[i],ideal=struct.unpack_from("<e",ideal,2*i)[0]) for i in bad[:8]]
    return result


class Driver(glu.Driver):
    def evaluate_add(self,functions,data,rows,width,eps,unaligned):
        mode,block=rms.legacy_block(width,unaligned)
        guard=glu.GUARD+(2 if unaligned else 0)
        size=rows*width*2
        keys=("x","r","w")
        allocations=[]
        try:
            for n in [*(len(data[k])+2*guard for k in keys),size+2*guard,size+2*guard]:
                allocations.append(self.alloc(n))
            inputs=allocations[:3];bases=allocations[3:]
            original={}
            for k,p in zip(keys,inputs):
                original[k]=bytes([0xC7])*guard+data[k]+bytes([0xC7])*guard
                self.copy_in(p,original[k])
            args=[*[rms.U64(p+guard) for p in allocations],rms.U32(width),rms.F32(eps)]
            ptrs=(rms.P*len(args))(*(C.addressof(a) for a in args))
            result={}
            for v,fs in functions.items():
                samples=[]
                for fill in (0xA5,0x5A,0x3C):
                    for p in bases:
                        self.call("cuMemsetD8_v2",p,fill,size+2*guard)
                    self.call("cuLaunchKernel",fs[mode],rows,1,1,block,1,1,0,None,ptrs,None)
                    self.call("cuCtxSynchronize")
                    outputs={}
                    for label,p in zip(("residual","normalized"),bases):
                        raw=self.copy_out(p,size+2*guard)
                        require(raw[:guard]==raw[-guard:]==bytes([fill])*guard,"output guard corruption")
                        outputs[label]=raw[guard:-guard]
                        mat.compare(outputs[label],outputs[label])
                    require(all(self.copy_out(p,len(original[k]))==original[k] for k,p in zip(keys,inputs)),
                            "input or guard changed")
                    samples.append(outputs)
                require(samples[0]==samples[1]==samples[2],"nonrepeatable/unwritten output")
                result[v]=samples[0]
            return result
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def self_test():
    require(len(PROFILES)==34 and len(scenarios())==267,"coverage count")
    require(rms.legacy_block(8200,False)==("vec8",1024) and
            rms.legacy_block(1024,True)==("scalar",1024),"geometry")
    ptx=".version 8.0\n.target sm_61\n.address_size 64\n"
    for dt in ("f16","bf16","f32"):
        for m in ("scalar","vec8"):
            if dt=="f32" and m=="vec8":
                continue
            args=",".join(".param .u%d p%d"%(b,i) for i,b in enumerate([64]*5+[32,32]))
            ptx+=".visible .entry "+name(m,dt)+"("+args+") {}\n"
    require(len(typed_entries(ptx))==2,"typed entries")
    try:
        typed_entries(ptx.replace(".u64",".u32",1))
    except RuntimeError:
        pass
    else:
        raise AssertionError("incorrect ABI accepted")
    d=dict(x=rms.pack([1,1]),r=rms.pack([1,1]),w=rms.pack([1,1]))
    z,y,intervals,alt,_=reference(d,1,2,0.0,"scalar",32)
    require(rms.unpack(z)==[2,2] and rms.unpack(y)==[1,1] and y==alt,"known dot")
    require(interval_metrics(y,y,intervals,2)["interval_exceeded"]==0,"known interval")
    require(interval_metrics(rms.pack([2,2]),y,intervals,2)["interval_exceeded"]==2,"bad interval accepted")
    d=fixture(1,6,"midpoint")
    z,_,_,_,_=reference(d,1,6,1e-6,"scalar",32)
    require(rms.unpack(z)==[1,1+2**-9,-1,-1-2**-9,2**-24,2**-14-2**-24],"half ties")
    print("DKR_R126_S3B2C5E1B_SELF_TEST=PASS profiles=34 cases=267 gpu=false")


def aggregate(values):
    total=sum(v["elements"] for v in values)
    return dict(cases=len(values),elements=total,different_words=sum(v["different_words"] for v in values),
        numeric_differences=sum(v["numeric_differences"] for v in values),
        max_abs=max(v["max_abs"] for v in values),
        rmse=math.sqrt(math.fsum(v["rmse"]**2*v["elements"] for v in values)/total))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for n in ("scope","previous-report","output"):
        parser.add_argument("--"+n,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope and args.previous_report and args.output,"missing arguments")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),"external compiler flags")
    root=args.scope.resolve(strict=True);out=args.output.resolve();prev=args.previous_report.resolve(strict=True)
    require(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (root,prev.parent)),
            "overlapping evidence/output roots")
    require(prev.is_file() and prev.stat().st_size<=16*1024*1024,"previous report size/type")
    raw=prev.read_bytes()
    require(sha(raw)==rounding.PREVIOUS_SHA,"C.5E.1A report digest mismatch")
    old=json.loads(raw)
    require(old["schema"]=="DKR-R126-S3B2C5E1A-RMS-RESIDUAL-V1" and old["status"]=="COMPLETE"
            and old["baseline_exact"] and old["same_standard_exact"] and not old["same_fast_exact"]
            and not old["scalar_reference_pass"] and len(old["cases"])==544,"previous evidence mismatch")
    image=admitted(root)
    require(all(image[2][k]==old["admitted"][k] for k in ("scope_id","receipt_sha256")),"scope drift")
    nvcc=glu.run(["nvcc","--version"]).decode();ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==old["nvcc"] and ptxas==old["ptxas"],"compiler drift")
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    historical={}
    for rel,expected in old["static"]["sources_sha256"].items():
        require(sha(glu.run(["git","show",old["static"]["revision"]+":"+rel],repo))==expected,"static source drift")
    for v in (D,E):
        historical[v]=prop.reused_image(prev,old,v,static_entries)
    source=glu.run(["git","show",rms.CURRENT+":"+SOURCE],repo)
    require(source==glu.run(["git","show",rms.HISTORICAL+":"+SOURCE],repo),"historical external source drift")
    out.mkdir(parents=True,exist_ok=False)
    dst=out/"typed"/SOURCE;dst.parent.mkdir(parents=True);dst.write_bytes(source)
    report=dict(schema="DKR-R126-S3B2C5E1B-ADD-RMS-V1",status="INCOMPLETE",admitted=image[2],
        previous_report_sha256=rounding.PREVIOUS_SHA,previous_gate_passed=False,
        nvcc=nvcc,ptxas=ptxas,source_sha256=sha(source),source_revision=rms.CURRENT,
        historical=old["static"],reused={v:p[2] for v,p in historical.items()},
        historical_binary_recovered=False,formal_error_bound=False,model_attribution=False,
        builds={},cases=[])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    print("DKR_R126_S3B2C5E1B_ADMISSION=VERIFIED profiles=34 reused_historical=2",flush=True)
    images={A:image[:2],**{v:p[:2] for v,p in historical.items()}}
    for v,fast in ((B,True),(S,False)):
        print("BUILD",v,flush=True)
        ptx,cubin,info=glu.compile_image(out,dst,v,glu.FLAGS+
            ["-DALLOW_LEGACY_BF16","--expt-extended-lambda"]+enc.math_flags(fast),out/"compile.log")
        names=typed_entries(ptx.read_text())
        images[v]=(cubin,names);report["builds"][v]=dict(info,entries=names)
        save()
    driver=Driver()
    try:
        functions={v:driver.load(*images[v]) for v in VARIANTS}
        for rows,width,pattern,unaligned in scenarios():
            eps=f32(1e-5 if pattern in ("tiny","cancellation") else 1e-6)
            mode,block=rms.legacy_block(width,unaligned)
            data=fixture(rows,width,pattern)
            z,y,intervals,alt,budget=reference(data,rows,width,eps,mode,block)
            outputs=driver.evaluate_add(functions,data,rows,width,eps,unaligned)
            pairs={x+"__"+w:{label:mat.compare(outputs[x][label],outputs[w][label])
                              for label in ("residual","normalized")} for x,w in PAIRS}
            refs={v:dict(residual=mat.compare(fs["residual"],z),
                normalized=interval_metrics(fs["normalized"],y,intervals,width)) for v,fs in outputs.items()}
            report["cases"].append(dict(rows=rows,width=width,pattern=pattern,unaligned=unaligned,
                mode=mode,block=block,eps=eps,budget=budget,input_sha256={k:sha(d) for k,d in data.items()},
                output_sha256={v:{k:sha(d) for k,d in fs.items()} for v,fs in outputs.items()},
                comparisons=pairs,reference=refs,rounded_vs_unrounded_denominator=mat.compare(y,alt)))
            print("CASE",rows,width,pattern,mode,block,"unaligned="+str(unaligned),
                  json.dumps({k:sum(d["different_words"] for d in v.values()) for k,v in pairs.items()}),
                  "residual_ref_diff="+str(sum(v["residual"]["different_words"] for v in refs.values())),
                  "interval_exceeded="+str(sum(v["normalized"]["interval_exceeded"] for v in refs.values())),flush=True)
            save()
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==267 and {(c["mode"],c["block"]) for c in cases}==PROFILES,"coverage")
    summary={}
    for mode in ("scalar","vec8"):
        subset=[c for c in cases if c["mode"]==mode]
        summary[mode]={label:{x+"__"+w:aggregate([c["comparisons"][x+"__"+w][label] for c in subset])
                          for x,w in PAIRS} for label in ("residual","normalized")}
        print("SUMMARY",mode,json.dumps(summary[mode]),flush=True)
    def exact(x,w):
        return all(d["exact"] for c in cases for d in c["comparisons"][x+"__"+w].values())
    baseline=exact(A,B);same_fast=exact(B,D);same_standard=exact(S,E)
    residual_exact=all(v["residual"]["exact"] for c in cases for v in c["reference"].values())
    interval_pass=all(v["normalized"]["interval_exceeded"]==0 for c in cases for v in c["reference"].values())
    report.update(status="COMPLETE",summary=summary,baseline_exact=baseline,same_fast_exact=same_fast,
        same_standard_exact=same_standard,kernel_math_effect=not exact(B,S),
        residual_reference_exact=residual_exact,scalar_interval_pass=interval_pass,repeat_exact=True,
        alternative_denominator_different_words=sum(c["rounded_vs_unrounded_denominator"]["different_words"] for c in cases))
    save()
    for label,value in (("BASELINE_REPRODUCTION",baseline),("SAME_FAST",same_fast),
                        ("SAME_STANDARD",same_standard),("RESIDUAL_REFERENCE",residual_exact)):
        print("DKR_R126_S3B2C5E1B_"+label+"="+("EXACT" if value else "DIVERGENCE"))
    print("DKR_R126_S3B2C5E1B_KERNEL_MATH_EFFECT="+("OBSERVED" if report["kernel_math_effect"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5E1B_SCALAR_INTERVAL="+("PASS" if interval_pass else "FAIL"))
    print("DKR_R126_S3B2C5E1B_ORACLE=COMPLETE cases=267 profiles=34 repeat_exact=true model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline and same_fast and same_standard and residual_exact and interval_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
