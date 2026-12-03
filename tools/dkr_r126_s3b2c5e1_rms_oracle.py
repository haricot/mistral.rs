#!/usr/bin/env python3
"""F16 residual RMS and residual-then-RMS, SM61.

A is the admitted FAST image; B/C recompile typed standard/fast;
D/E compile the historical STATIC kernels, fast/standard. Historical
TU is a byte-preserving extraction of sort.cu helpers, both kernel
regions, and the F16 host instantiation wrappers. No runtime changes.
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
import dkr_r126_s3b2c5a_mmq_encoder_oracle as mmq
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

A,B,F,D,E=glu.VARIANTS
require,sha=glu.require,glu.sha
U64,I32,P=glu.U64,glu.I32,glu.P
U32,FP32=C.c_uint32,C.c_float
SOURCE="kernel-packages/cuda/rms-variants/rms_variants.cu"
STATIC="mistralrs-core/src/cuda/sort.cu"
CURRENT="70bed113451f2013f97f01fcfb64ebf9e9b3372e"
HISTORICAL="556dca9fa4e31ec80b77c642ded8c03a76d690e1"
TYPED_BLOB="aa12fe5c70323597c5748f775854e0f7659d63bc"
STATIC_BLOB="339ba90788ac5426dbd96a266afee722672ae0d2"
MODES=("residual_plain","residual_scaled","then_plain","then_scaled")
GEOMETRIES=tuple((n,0) for n in (127,128,1023,1024,1025,2048,4096,8192))+((1024,2),(2048,2))
SHAPES=tuple((r,n,o) for (n,o),r in itertools.product(GEOMETRIES,(1,17)))+((76,2048,0),)
PATTERNS=("ordinary","constant","zero","tiny","cancellation")
PAIRS=((A,F),(B,F),(F,D),(B,E),(D,E),(A,D))


def symbol(dtype,mode):
    op,kind=mode.split("_")
    return "dkr_rms_"+op+"_"+dtype+"_"+kind


def widths(mode):
    then=mode.startswith("then")
    scaled=mode.endswith("scaled")
    return [64]*(4+3*then+scaled-then)+[32]*(3+then)
    # residual: 4/5 pointers, then: 6/7 pointers.


def typed_entries(ptx):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"typed PTX target")
    expected={symbol(dt,m):widths(m) for dt,m in itertools.product(("f16","bf16","f32"),MODES)}
    require(glu.entries(ptx)==expected,"typed RMS entry set/ABI mismatch")
    return {m:symbol("f16",m) for m in MODES}


def historical_entries(ptx):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"historical PTX target")
    entries=re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S)
    found={}
    for mode,vec in itertools.product(("residual","then"),(False,True)):
        stem=("rms_norm_residual" if mode=="residual" else "rms_norm_residual_then_rms_norm")+("_vec8" if vec else "")+"_kernel"
        prefix="_Z"+str(len(stem))+stem+"I6__half"
        matches=[(name,args) for name,args in entries if name.startswith(prefix)]
        require(len(matches)==1,"historical RMS symbol ambiguous: "+stem+" "+repr([n for n,_ in entries]))
        name,args=matches[0]
        require(mat.param_sizes(args)==([8]*5+[4]*2 if mode=="residual" else [8]*7+[4]*3),
                "historical ABI mismatch: "+name)
        found[mode+("_vec8" if vec else "_scalar")]=name
    return found


def admitted(root):
    # Reuse the full active scope/receipt gate, but RMS is FAST unlike
    # the standard GGUF row encoder.
    _,_,enc=row.admitted(root)
    root,records,_=scope_tools.inventory(root)
    all_rows=[r for _,r in records.values()]
    receipt=policy.load(root,all_rows,61)
    require(receipt is not None,"missing MathPolicy receipt")
    policies=policy.validate(receipt,policy.image_pairs(all_rows),61)
    matches=set()
    expected_policy=dict(fast_math=True,fmad=True,ftz=True,prec_div=False,prec_sqrt=False)
    for dtype,mode in itertools.product(("f16","bf16","f32"),MODES):
        then=mode.startswith("then"); scaled=mode.endswith("scaled")
        kind="scaled" if scaled else "plain"
        op="residual_then_rms" if then else "residual"
        operation="tensor.rms_"+op+"."+kind+".v1"
        key=(operation,f"cuda.rms_variants.{dtype}.{op}.{kind}.v1",61)
        path,r=records[key]
        def tensor(name,rank,access):
            return dict(kind="tensor",name=name,dtype=dtype,rank=rank,access=access)
        args=[tensor("input",2,"read"),tensor("residual",2,"read"),
              tensor("residual_weight" if then else "weight",1,"read")]
        if scaled: args.append(tensor("scale",1,"read"))
        if then:
            args += [tensor("norm_weight",1,"read"),tensor("residual_output",2,"write"),
                     tensor("normalized_output",2,"write")]
        else: args.append(tensor("output",2,"write"))
        args += [dict(kind="scalar",name=n,dtype=t) for n,t in
                 (("rows","u32"),("width","u32"))]
        args += [dict(kind="scalar",name=n,dtype="f32") for n in
                 (("residual_eps","norm_eps") if then else ("eps",))]
        require(r["entry"]==symbol(dtype,mode) and r["arguments"]==args and
                r["block"]==[256,1,1] and r["shared_mem_bytes"]==0,"RMS admitted ABI: "+str(key))
        pair=(r["sha256"],r["cubin_sha256"])
        require(policies[pair]["math_policy"]==expected_policy,"RMS admitted policy")
        matches.add((path.parent/r["artifact"],path.parent/r["cubin_artifact"],*pair))
    require(len(matches)==1,"expected one shared RMS image")
    ptx,cubin,hp,hc=matches.pop()
    require(sha(ptx.read_bytes())==hp and sha(cubin.read_bytes())==hc,"RMS image hash")
    return cubin,typed_entries(ptx.read_text()),dict(path=str(cubin),ptx_sha256=hp,cubin_sha256=hc,
        math_policy=expected_policy,scope_id=enc["scope_id"],receipt_sha256=enc["receipt_sha256"])


def export(repo,out):
    def get(ref,path,blob):
        require(glu.run(["git","rev-parse",ref+":"+path],repo).decode().strip()==blob,"source blob drift")
        return glu.run(["git","show",ref+":"+path],repo)
    typed=get(CURRENT,SOURCE,TYPED_BLOB)
    require(typed==get(HISTORICAL,SOURCE,TYPED_BLOB),"historical typed source changed")
    raw=get(HISTORICAL,STATIC,STATIC_BLOB)
    src=raw.decode()
    guard="#ifndef MISTRALRS_DKR_RMS_VARIANTS\n"
    end="#endif  // MISTRALRS_DKR_RMS_VARIANTS"
    blocks=list(re.finditer(re.escape(guard)+r"(.*?)"+re.escape(end),src,re.S))
    require(len(blocks)==4,"historical RMS region count")
    start=src.index("template <typename T>\n__device__ __forceinline__ float rms_residual_to_float(T value)")
    helpers=src[start:blocks[0].start()]
    require("float rms_block_sum(" in helpers and "rms_vec8_block_size(" in helpers,"historical helpers")
    def wrapper(region,name):
        match=re.search(r'extern "C" void '+name+r'\([^}]+?\n\}',region,re.S)
        require(match is not None,"historical F16 wrapper absent")
        return match.group()
    fragments=[helpers,blocks[0].group(1),blocks[1].group(1),
               wrapper(blocks[2].group(1),"rms_norm_residual_f16"),
               wrapper(blocks[3].group(1),"rms_norm_residual_then_rms_norm_f16")]
    require(all(x in src for x in fragments),"extraction mismatch")
    extracted=('#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n'
               '#include <algorithm>\n#include <stdint.h>\n#include <type_traits>\n\n'+"\n\n".join(fragments)+"\n").encode()
    t=out/"typed-rms.cu";h=out/"historical-rms.cu"
    t.write_bytes(typed);h.write_bytes(extracted)
    (out/"historical-sort.cu.original").write_bytes(raw)
    return t,h,dict(typed_revision=CURRENT,historical_revision=HISTORICAL,typed_blob=TYPED_BLOB,
        historical_blob=STATIC_BLOB,typed_sha256=sha(typed),historical_full_sha256=sha(raw),
        historical_extracted_sha256=sha(extracted),fragment_sha256=[sha(x.encode()) for x in fragments],
        historical_extracted=True,historical_binary_recovered=False)


def layout(n,offset):
    require(n>0 and offset in (0,2),"geometry")
    vec=n%8==0 and offset==0
    lanes=min(((n//8+31)//32)*32,1024) if vec else (32 if n<1024 else 1024)
    return vec,lanes


def pack(values):
    return b"".join(struct.pack("<e",v) for v in values)


def unpack(data):
    return [x[0] for x in struct.iter_unpack("<e",data)]


def half(x):
    return struct.unpack("<e",struct.pack("<e",x))[0]


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def fixture(rows,n,pattern):
    rng=random.Random(0x1265E1+rows*31+n)
    x=[];r=[]
    w=[rng.uniform(.5,1.5) for _ in range(n)]
    nw=[rng.uniform(.5,1.5) for _ in range(n)]
    for i in range(rows):
        if pattern=="constant":
            x.extend([2.0]*n);r.extend([.5]*n)
        elif pattern=="zero":
            x.extend([0.0]*n);r.extend([0.0]*n)
        elif pattern=="tiny":
            x.extend(rng.uniform(-2**-13,2**-13) for _ in range(n))
            r.extend(rng.uniform(-2**-13,2**-13) for _ in range(n))
        elif pattern=="cancellation":
            # Partial cancellation, not a deliberately singular normalization.
            x.extend([1.0]*n)
            r.extend(-half(v)+rng.uniform(-.02,.02) for v in w)
        else:
            x.extend(rng.uniform(-4,4) for _ in range(n))
            r.extend(rng.uniform(-2,2) for _ in range(n))
    if pattern in ("constant","zero"):
        w=[1.0]*n;nw=[1.0]*n
    return [pack(v) for v in (x,r,w,[.75],nw)]


def reference(inputs,rows,n,mode,eps1,eps2):
    x,r,w,s,nw=map(unpack,inputs)
    scale=s[0] if mode.endswith("scaled") else 1.0
    then=mode.startswith("then")
    result=[[],[]] if then else [[]]
    # FP64 arithmetic on exact stored F16 inputs; epsilon is F32 ABI.
    # Important: second denominator uses UNROUNDED residual values,
    # numerator uses the stored F16 residual.
    for i in range(rows):
        xx=x[i*n:(i+1)*n];rr=r[i*n:(i+1)*n]
        inv=1/math.sqrt(math.fsum(v*v for v in xx)/n+eps1)
        norm=[v*inv*a for v,a in zip(xx,w)]
        z=[(v+a)*scale for v,a in zip(rr,norm)]
        stored=[half(v) for v in z]
        # Diagnostic tolerance, not a formal floating-point proof.
        err=[2e-6*(abs(a)+abs(b)+1)*abs(scale) for a,b in zip(rr,norm)]
        result[0].extend((v,.0006*abs(v)+e+2**-24) for v,e in zip(z,err))
        if then:
            inv2=1/math.sqrt(math.fsum(v*v for v in z)/n+eps2)
            rms_z=math.sqrt(math.fsum(v*v for v in z)/n)
            rms_err=math.sqrt(math.fsum(v*v for v in err)/n)
            rel_inv=2*(rms_z*rms_err+rms_err*rms_err)/(rms_z*rms_z+eps2)+2e-6
            for v,a,e in zip(stored,nw,err):
                value=v*inv2*a
                tol=.0006*abs(value)+abs(value)*rel_inv+abs(a)*inv2*(e+.0006*abs(v)+2**-24)+2**-24
                result[1].append((value,tol))
    return result


def metrics(data,ref):
    vals=unpack(data)
    require(len(vals)==len(ref) and all(map(math.isfinite,vals)),"reference geometry/nonfinite")
    delta=[abs(v-r) for v,(r,t) in zip(vals,ref)]
    return dict(elements=len(vals),max_abs=max(delta),
        rmse=math.sqrt(math.fsum(d*d for d in delta)/len(delta)),
        tolerance_exceeded=sum(d>t for d,(_,t) in zip(delta,ref)),
        rounded_reference=mat.compare(data,pack(r for r,_ in ref)))


class Driver(glu.Driver):
    def evaluate_rms(self,functions,inputs,rows,n,offset,mode,eps1,eps2):
        vec,lanes=layout(n,offset)
        then=mode.startswith("then");scaled=mode.endswith("scaled")
        size=rows*n*2;prefix=glu.GUARD+offset
        allocs=[]
        try:
            for length in [*(len(d)+prefix+glu.GUARD for d in inputs),
                           *([size+prefix+glu.GUARD]*(2 if then else 1))]:
                allocs.append(self.alloc(length))
            # Deliberately offset every data pointer by 2 for scalar fallback.
            # Guard inputs as well as outputs.
            inp=[p+prefix for p in allocs[:5]]
            physical=[bytes([0xC3])*prefix+d+bytes([0x3C])*glu.GUARD for d in inputs]
            for p,d in zip(allocs[:5],physical):self.copy_in(p,d)
            bases=allocs[5:];outs=[p+prefix for p in bases]
            result={}
            for v,fs in functions.items():
                historical=v in (D,E)
                if historical:
                    key=("then" if then else "residual")+("_vec8" if vec else "_scalar")
                    args=[U64(p) for p in (inp[0],inp[1],inp[2],inp[3] if scaled else 0)]
                    if then:args.append(U64(inp[4]))
                    args += [U64(p) for p in outs]+[I32(n),FP32(eps1)]
                else:
                    key=mode
                    args=[U64(p) for p in inp[:3]]
                    if scaled:args.append(U64(inp[3]))
                    if then:args.append(U64(inp[4]))
                    args += [U64(p) for p in outs]+[U32(rows),U32(n),FP32(eps1)]
                if then:args.append(FP32(eps2))
                ptrs=(P*len(args))(*(C.addressof(a) for a in args))
                repeats=[]
                for fill in (0xA5,0x5A):
                    for p in bases:self.call("cuMemsetD8_v2",p,fill,size+prefix+glu.GUARD)
                    self.call("cuLaunchKernel",fs[key],rows,1,1,lanes if historical else 256,1,1,0,None,ptrs,None)
                    self.call("cuCtxSynchronize")
                    data=[]
                    for p in bases:
                        d=self.copy_out(p,size+prefix+glu.GUARD)
                        require(d[:prefix]==bytes([fill])*prefix and d[-glu.GUARD:]==bytes([fill])*glu.GUARD,
                                "RMS output guard corruption: "+v)
                        data.append(d[prefix:-glu.GUARD])
                    require(all(self.copy_out(p,len(d))==d for p,d in zip(allocs[:5],physical)),"RMS input changed")
                    repeats.append(data)
                require(repeats[0]==repeats[1],"RMS repeat/unwritten divergence: "+v)
                for d in repeats[0]:mat.compare(d,d)
                result[v]=repeats[0]
            return result
        finally:
            for p in reversed(allocs):self.call("cuMemFree_v2",p)


def self_test():
    require(widths("residual_plain")==[64]*4+[32]*3 and widths("residual_scaled")==[64]*5+[32]*3
            and widths("then_plain")==[64]*6+[32]*4 and widths("then_scaled")==[64]*7+[32]*4,"typed ABI")
    require(layout(128,0)==(True,32) and layout(1024,2)==(False,1024)
            and layout(4096,0)==(True,512) and layout(8192,0)==(True,1024),"geometry")
    inputs=fixture(1,128,"constant")
    ref=reference(inputs,1,128,"then_plain",0.0,0.0)
    require(all(x==1.5 for x,_ in ref[0]) and all(x==1 for x,_ in ref[1]),"known reference")
    require(metrics(pack([1]*128),ref[1])["tolerance_exceeded"]==0,"known output")
    require(metrics(pack([2]*128),ref[1])["tolerance_exceeded"]==128,"bad output refused")
    ptx=".version 8.0\n.target sm_61\n.address_size 64\n"
    for dt,m in itertools.product(("f16","bf16","f32"),MODES):
        ptx+=".visible .entry "+symbol(dt,m)+"("+",".join(f".param .u{b} p{i}" for i,b in enumerate(widths(m)))+") {}\n"
    require(len(typed_entries(ptx))==4,"typed entries")
    try:typed_entries(ptx.replace(".u64",".u32",1))
    except RuntimeError:pass
    else:raise AssertionError("invalid ABI accepted")
    print("DKR_R126_S3B2C5E1_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test();return 0
    require(args.scope and args.output,"--scope/--output required")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),"external NVCC flags refused")
    root=args.scope.resolve(strict=True);out=args.output.resolve()
    require(not out.is_relative_to(root) and not root.is_relative_to(out),"overlapping roots")
    image=admitted(root)
    out.mkdir(parents=True,exist_ok=False)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    typed,historical,source=export(repo,out)
    report=dict(schema="DKR-R126-S3B2C5E1-RMS-V1",status="INCOMPLETE",admitted=image[2],
        sources=source,nvcc=glu.run(["nvcc","--version"]).decode(),ptxas=glu.run(["ptxas","--version"]).decode(),
        historical_binary_recovered=False,model_attribution=False,dtype="f16",
        standalone_candle_rms_qualified=False,add_rms_qualified=False,builds={},cases=[])
    path=out/"report.json"
    def save():path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    images={A:image[:2]}
    print("DKR_R126_S3B2C5E1_ADMISSION=VERIFIED admitted_policy=fast profiles=12",flush=True)
    for v,src,fast,parse in ((B,typed,False,typed_entries),(F,typed,True,typed_entries),
                            (D,historical,True,historical_entries),(E,historical,False,historical_entries)):
        print("BUILD",v,flush=True)
        p,c,info=glu.compile_image(out,src,v,glu.FLAGS+["-DALLOW_LEGACY_BF16","--expt-extended-lambda"]+
            mmq.math_flags(fast),out/"compile.log")
        names=parse(p.read_text());images[v]=(c,names)
        report["builds"][v]=dict(info,entries=names);save()
    driver=Driver()
    try:
        funcs={v:driver.load(*p) for v,p in images.items()}
        for (rows,n,offset),pattern in itertools.product(SHAPES,PATTERNS):
            inputs=fixture(rows,n,pattern)
            eps1=f32(1e-5 if pattern=="tiny" else 1e-6)
            eps2=f32(1e-5)
            vec,lanes=layout(n,offset)
            for mode in MODES:
                name=f"r{rows}-w{n}-offset{offset}-{pattern}-{mode}"
                print("RUN",name,flush=True)
                result=driver.evaluate_rms(funcs,inputs,rows,n,offset,mode,eps1,eps2)
                refs=reference(inputs,rows,n,mode,eps1,eps2)
                comp={x+"__"+y:[mat.compare(a,b) for a,b in zip(result[x],result[y])] for x,y in PAIRS}
                cpu={v:[metrics(d,r) for d,r in zip(ds,refs)] for v,ds in result.items()}
                report["cases"].append(dict(case=name,rows=rows,width=n,offset=offset,pattern=pattern,
                    mode=mode,vector=vec,legacy_block=lanes,typed_block=256,eps1=eps1,eps2=eps2,
                    input_sha256=[sha(x) for x in inputs],output_sha256={v:[sha(x) for x in ds] for v,ds in result.items()},
                    comparisons=comp,reference=cpu))
                print("CASE",name,json.dumps(dict(different_words={v:[d["different_words"] for d in ds] for v,ds in comp.items()},
                    reference_exceeded={v:[d["tolerance_exceeded"] for d in ds] for v,ds in cpu.items()})),flush=True)
            save()
    finally:driver.close()
    cases=report["cases"]
    require(len(cases)==len(SHAPES)*len(PATTERNS)*len(MODES)==420,"case count")
    summary={}
    for mode in MODES:
        subset=[c for c in cases if c["mode"]==mode]
        summary[mode]={}
        for label in subset[0]["comparisons"]:
            values=[d for c in subset for d in c["comparisons"][label]]
            total=sum(d["elements"] for d in values)
            summary[mode][label]=dict(elements=total,different_words=sum(d["different_words"] for d in values),
                numeric_differences=sum(d["numeric_differences"] for d in values),
                max_abs=max(d["max_abs"] for d in values),
                rmse=math.sqrt(math.fsum(d["rmse"]**2*d["elements"] for d in values)/total))
        print("SUMMARY",mode,json.dumps(summary[mode]),flush=True)
    exact=lambda x,y:all(d["exact"] for c in cases for d in c["comparisons"][x+"__"+y])
    baseline=exact(A,F);same_fast=exact(F,D);same_standard=exact(B,E)
    ref_pass=all(d["tolerance_exceeded"]==0 for c in cases for ds in c["reference"].values() for d in ds)
    report.update(status="COMPLETE",baseline_exact=baseline,same_fast_exact=same_fast,
        same_standard_exact=same_standard,typed_math_effect=not exact(B,F),
        historical_math_effect=not exact(D,E),scalar_reference_pass=ref_pass,summary=summary)
    save()
    for label,ok in (("BASELINE_REPRODUCTION",baseline),("SAME_FAST",same_fast),("SAME_STANDARD",same_standard)):
        print("DKR_R126_S3B2C5E1_"+label+"="+("EXACT" if ok else "DIVERGENCE"))
    for label,changed in (("TYPED_MATH_EFFECT",report["typed_math_effect"]),("HISTORICAL_MATH_EFFECT",report["historical_math_effect"])):
        print("DKR_R126_S3B2C5E1_"+label+"="+("OBSERVED" if changed else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5E1_SCALAR_REFERENCE="+("PASS" if ref_pass else "FAIL"))
    print("DKR_R126_S3B2C5E1_ORACLE=COMPLETE cases=420 admitted_policy=fast model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline and same_fast and same_standard and ref_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
