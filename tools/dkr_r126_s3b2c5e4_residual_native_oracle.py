#!/usr/bin/env python3
"""C.5E.4: residual native Candle kernels, pinned SM61 image diagnostics.

Use the actual hash-verified native PTX/CUBIN and rebuild the exact pinned
source with explicit Fast/Standard controls. No model dispatch, new runtime
kernel, catalogue mutation, policy promotion or formal error-bound claim.
The RoPE angles are fixed rounded inputs, not a qualification of cuBLAS.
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
import tempfile
from collections import Counter
from pathlib import Path

import dkr_r126_s3b2c5e1c_native_rms_oracle as native
import dkr_r126_s3b2c5e3_attention_rotary_oracle as att
from dkr_r126_candle_native_preflight import candidates

glu, enc, rms, mat = native.glu, native.enc, native.rms, native.mat
require, sha = native.require, native.sha
U64, I32 = C.c_uint64, C.c_int32
PREFIX = "DKR_R126_S3B2C5E4_"
FLASH_SHA = "245a30972f36d9d387ef3c792aceb89864c26bf25e53f042b27af3d2b7b8714e"
NATIVE_SHA = "32189e3533f54ab288cc7cbee0ebe117320c9d804db587c77c43aa6d158a843c"
NATIVE_RECEIPT_SHA = "24588d2c0ee84f3970fea232088e8499a77aaa43f043a62cba54810af6c54a19"
A, P, F, S = "A_native_cubin", "B_native_ptx", "C_source_fast", "D_source_standard"
VARIANTS = A, P, F, S
PAIRS = tuple(itertools.combinations(VARIANTS, 2))
# (family, input format, output format, operation kind)
OPS = {
    "usin_f32": ("unary","f","f","sin"),
    "ucos_f32": ("unary","f","f","cos"),
    "usilu_f32": ("unary","f","f","silu"),
    "usilu_f16": ("unary","e","e","silu"),
    "cast_f32_f16": ("cast","f","e","cast"),
    "cast_u32_f32": ("cast","I","f","cast"),
    "softmax_f32": ("reduce","f","f","softmax"),
    "softmax_f16": ("reduce","e","e","softmax"),
    "badd_f16": ("binary","e","e","add"),
    "bmul_f16": ("binary","e","e","mul"),
    "bdiv_f32": ("binary","f","f","div"),
}
WIDTHS = (1, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025)
PATTERNS = ("ordinary","sharp","rounding")
POSITIONS = (0,1,7,31,127,255,256,1023,2048,8191,16384,32768,65535,65536,127999,128000)


def pack(values, dt):
    return b"".join(struct.pack("<"+dt,x) for x in values)


def unpack(raw, dt):
    return [v[0] for v in struct.iter_unpack("<"+dt,raw)]


def rounded(x, dt):
    return struct.unpack("<"+dt,struct.pack("<"+dt,x))[0]


def f32(x):
    return rounded(x,"f")


def half(x):
    return rounded(x,"e")


def spec_cases():
    for name,(family,_,_,kind) in OPS.items():
        layouts = ("dense",) if kind=="softmax" else ("dense","strided")
        for rows,width,pattern,layout in itertools.product((1,3),WIDTHS,PATTERNS,layouts):
            yield name,rows,width,pattern,layout
        if kind in ("sin","cos"):
            for theta,partial,layout in itertools.product((10000,1000000),(False,True),layouts):
                yield name,len(POSITIONS),64,f"rope-{theta}-{int(partial)}",layout
        if family=="binary":
            for width,pattern in itertools.product((33,129,1025),PATTERNS):
                yield name,3,width,pattern,"broadcast"


def values_for(name, rows, width, pattern):
    _,dt,_,kind=OPS[name]
    n=rows*width
    rng=random.Random(0x1265E40+rows*31+width*17+sum(map(ord,name)))
    if pattern.startswith("rope-"):
        _,theta,partial=pattern.split("-")
        theta,partial=int(theta),bool(int(partial))
        require(rows==len(POSITIONS) and width==64 and kind in ("sin","cos"),"RoPE fixture")
        # Match the model's conceptual fixed F32 angle formation. Host pow
        # and multiplication supply inputs; no claim about GPU matmul/pow.
        return [f32(f32(p)*f32(1.0/f32(theta**(i/width)))) if not partial or i<width//2 else 0.
                for p in POSITIONS for i in range(width)]
    if dt=="I":
        anchors=(0,1,127999,128000,2**24-1,2**24,2**24+1,2**24+3,2**32-1)
        return [rng.randrange(128001) if pattern=="ordinary" else
                (rng.randrange(2**32) if pattern=="sharp" else anchors[i%len(anchors)])
                for i in range(n)]
    if kind=="cast":
        anchors=(0.,-0.,2**-25,-2**-25,3*2**-25,2**-24,2**-14,
                 1+2**-11,1+3*2**-11,-1-2**-11,65504.,-65504.)
        return [f32(rng.uniform(-10,10) if pattern=="ordinary" else
                    rng.uniform(-65504,65504) if pattern=="sharp" else anchors[i%len(anchors)])
                for i in range(n)]
    if kind in ("sin","cos"):
        anchors=(0.,-0.,2**-24,-2**-24,math.pi/2,math.pi,-math.pi,
                 2*math.pi,127999.,128000.,-128000.)
        return [f32(rng.uniform(-10,10) if pattern=="ordinary" else
                    rng.uniform(-128000,128000) if pattern=="sharp" else anchors[i%len(anchors)])
                for i in range(n)]
    anchors=(0.,-0.,2**-24,-2**-24,2**-14,1.,1+2**-10,-1.,-1-2**-10,0.5,-0.5)
    limit=10 if pattern=="sharp" else 4
    return [rounded(anchors[i%len(anchors)] if pattern=="rounding" else rng.uniform(-limit,limit),dt)
            for i in range(n)]


def fixture(name, rows, width, pattern, layout):
    family,dt,out,kind=OPS[name]
    x=values_for(name,rows,width,pattern)
    n=rows*width
    require(len(x)==n,"input shape")
    rhs=[]
    if family=="binary":
        rng=random.Random(0x1265E49+rows*31+width)
        count=width if layout=="broadcast" else n
        rhs=[rounded(((-1 if i%2 else 1)*rng.uniform(0.25,4)) if kind=="div"
                     else (x[i]*(-1 if i%2 else 1) if pattern=="rounding" else rng.uniform(-4,4)),dt)
             for i in range(count)]
    info=b""
    def storage(values, stride):
        if stride==(width,1):
            return pack(values,dt)
        if stride==(0,1):
            require(len(values)==width,"broadcast shape")
            return pack(values,dt)
        raw=[13 if dt=="I" else -13.25]*(1+(rows-1)*stride[0]+(width-1)*stride[1])
        for r,c in itertools.product(range(rows),range(width)):
            raw[r*stride[0]+c*stride[1]]=values[r*width+c]
        return pack(raw,dt)
    if layout=="dense":
        inputs=[pack(x,dt)]
        if rhs:
            inputs.append(pack(rhs,dt))
    else:
        left=(width*2+3,2)
        right=(0,1) if layout=="broadcast" else (width*2+5,2)
        inputs=[storage(x,left)]
        meta=[rows,width,*left]
        if rhs:
            inputs.append(storage(rhs,right))
            meta+=list(right)
        info=pack(meta,"Q")
    y=[rhs[i%width] for i in range(n)] if layout=="broadcast" else rhs
    return dict(name=name,rows=rows,width=width,pattern=pattern,layout=layout,
                inputs=inputs,info=info,x=x,y=y,out=out)


def oracle(case):
    name=case["name"]
    _,dt,out,kind=OPS[name]
    x,y=case["x"],case["y"]
    ideal=[]; staged=[]; bounds=[]
    if kind=="softmax":
        w=case["width"]
        for r in range(case["rows"]):
            a=x[r*w:(r+1)*w]; top=max(a)
            ex=[math.exp(v-top) for v in a]
            den=math.fsum(ex)
            truth=[v/den for v in ex]
            if dt=="e":
                # Device half delta, half exp, FP32 accumulation, then
                # half multiplication; track a staged rather than exact
                # mathematical softmax diagnostic. Allow either rounding
                # of the reciprocal at the final multiply.
                ex2=[half(math.exp(half(v-top))) for v in a]
                inv=1.0/math.fsum(ex2)
                approx=[v*inv for v in ex2]
            else:
                approx=truth
            ideal.extend(truth);staged.extend(approx)
        rel,absolute=(3e-3,2*2**-24) if dt=="e" else (2e-5,2e-8)
    elif kind=="silu":
        ideal=[v/(1+math.exp(-v)) for v in x]
        staged=([v/half(1+half(math.exp(-v))) for v in x] if dt=="e" else ideal)
        rel,absolute=(3e-3,2*2**-24) if dt=="e" else (3e-6,2e-8)
    elif kind in ("sin","cos"):
        fn=math.sin if kind=="sin" else math.cos
        ideal=staged=[fn(v) for v in x]
        rel,absolute=0.,2e-6
    elif kind=="div":
        ideal=staged=[a/b for a,b in zip(x,y)]
        rel,absolute=3e-6,1e-8
    elif kind=="cast":
        ideal=staged=x
        rel,absolute=0.,0.
    else:
        require(kind in ("add","mul"),"unclassified operation")
        ideal=staged=[a+b if kind=="add" else a*b for a,b in zip(x,y)]
        rel,absolute=0.,0.
    # Bounds are diagnostic envelopes before final storage rounding.
    for v in staged:
        err=rel*abs(v)+absolute
        bounds.append((rounded(v-err,out),rounded(v+err,out)))
    return pack([rounded(v,out) for v in staged],out),bounds,pack([rounded(v,out) for v in ideal],out)


def compare(a,b,dt):
    require(len(a)==len(b) and len(a)>0,"comparison extent")
    width=struct.calcsize("<"+dt)
    x,y=unpack(a,dt),unpack(b,dt)
    require(all(math.isfinite(v) for v in x+y),"nonfinite output")
    errors=[abs(v-w) for v,w in zip(x,y)]
    return dict(elements=len(x),different_words=sum(a[i:i+width]!=b[i:i+width]
                for i in range(0,len(a),width)),numeric_differences=sum(v!=w for v,w in zip(x,y)),
                max_abs=max(errors),rmse=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                exact=a==b)


def reference(raw,ref,bounds,truth,dt):
    metric=compare(raw,ref,dt)
    values=unpack(raw,dt)
    require(len(values)==len(bounds),"interval geometry")
    bad=[i for i,(v,(lo,hi)) in enumerate(zip(values,bounds)) if not lo<=v<=hi]
    metric.update(interval_exceeded=len(bad),first_exceeded=[
        dict(index=i,value=values[i],interval=bounds[i]) for i in bad[:8]],
        mathematical_reference=compare(raw,truth,dt))
    return metric


def entries(path,family):
    ptx=path.read_text()
    rms.target(ptx)
    result={}
    for name,(f,_,_,_) in OPS.items():
        if f!=family:
            continue
        found=re.findall(r"\.entry\s+"+re.escape(name)+r"\s*\(([^)]*)\)",ptx,re.S)
        expected=[8,8,4] if f=="reduce" else [8]*(6 if f=="binary" else 5)
        require(len(found)==1 and mat.param_sizes(found[0])==expected,
                "native ABI mismatch: "+name)
        result[name]=name
    return result


class Driver(glu.Driver):
    def execute(self,func,case):
        family,_,out,_=OPS[case["name"]]
        rows,width=case["rows"],case["width"]
        n=rows*width
        g=glu.GUARD
        outsize=n*struct.calcsize("<"+out)
        inputs=case["inputs"]+([case["info"]] if case["info"] else [])
        alloc=[]
        try:
            for d in inputs:
                alloc.append(self.alloc(len(d)+2*g))
            alloc.append(self.alloc(outsize+2*g))
            dst=alloc[-1]+g
            ptrs_data=[U64(p+g) for p in alloc[:len(case["inputs"])]]
            if family=="reduce":
                args=[*ptrs_data,U64(dst),I32(width)]
                grid=(rows,1,1);block=(1,32,1)
            else:
                info=alloc[-2]+g if case["info"] else 0
                args=[U64(n),U64(2),U64(info),*ptrs_data,U64(dst)]
                grid=((n+255)//256,1,1);block=(256,1,1)
            args_ptr=(glu.P*len(args))(*(C.addressof(a) for a in args))
            result=[]
            for fill in (0xA5,0x5A):
                guard=bytes([fill])*g
                for p,d in zip(alloc,inputs):
                    self.copy_in(p,guard+d+guard)
                self.call("cuMemsetD8_v2",alloc[-1],fill,outsize+2*g)
                self.call("cuLaunchKernel",func,*grid,*block,0,None,args_ptr,None)
                self.call("cuCtxSynchronize")
                raw=self.copy_out(alloc[-1],outsize+2*g)
                require(raw[:g]==raw[-g:]==guard,"output guard corruption")
                require(all(self.copy_out(p,len(d)+2*g)==guard+d+guard
                            for p,d in zip(alloc,inputs)),"input or guard changed")
                result.append(raw[g:-g])
            require(result[0]==result[1],"repeat mismatch or unwritten output")
            return result[0]
        finally:
            for p in reversed(alloc):
                self.call("cuMemFree_v2",p)


def previous(path,digest,schema,status,flags):
    raw=path.read_bytes()
    require(sha(raw)==digest,"previous report digest mismatch: "+str(path))
    doc=json.loads(raw)
    require(doc["schema"]==schema and doc["status"]==status
            and all(doc[k] is True for k in flags),"previous qualification incomplete")
    return doc


def receipt_path(explicit, roots):
    if explicit:
        require(sha(explicit.read_bytes())==NATIVE_RECEIPT_SHA,"native receipt identity mismatch")
        return explicit.resolve(strict=True)
    matches=[p for p in candidates(roots,[]) if p.is_file() and
             p.stat().st_size<=1024*1024 and sha(p.read_bytes())==NATIVE_RECEIPT_SHA]
    require(matches,"exact native receipt not found; supply --native-receipt")
    # Identical receipt copies name the same sealed catalogue.
    return matches[0].resolve(strict=True)


def self_test():
    specs=list(spec_cases())
    require(len(specs)==len(set(specs)) and {s[0] for s in specs}==set(OPS),"fixture coverage")
    counts=Counter(s[0] for s in specs)
    require(counts=={n:(60 if f=="reduce" else 120+ (8 if k in ("sin","cos") else 9 if f=="binary" else 0))
                      for n,(f,_,_,k) in OPS.items()},"case count")
    for name,rows,width,pattern,layout in specs:
        c=fixture(name,rows,width,pattern,layout)
        ref,bounds,truth=oracle(c)
        require(len(ref)==rows*width*struct.calcsize("<"+c["out"])
                and reference(ref,ref,bounds,truth,c["out"])["interval_exceeded"]==0,"reference identity")
    c=fixture("softmax_f16",1,32,"ordinary","dense")
    c["x"]=[0.]*32
    ref,bounds,truth=oracle(c)
    require(unpack(ref,"e")==[1/32]*32,"uniform softmax")
    require(reference(pack([0.]*32,"e"),ref,bounds,truth,"e")["interval_exceeded"]==32,
            "negative reference test")
    c=fixture("usin_f32",len(POSITIONS),64,"rope-1000000-1","strided")
    require(all(v==0 for r in range(len(POSITIONS)) for v in c["x"][r*64+32:r*64+64]),
            "partial RoPE tail")
    # Synthetic PTX exercises the exact native argument parser, including
    # a refused width drift. No synthetic image is admitted by main.
    with tempfile.TemporaryDirectory() as tmp:
        ptx=Path(tmp)/"synthetic.ptx"
        header=".version 8.0\n.target sm_61\n.address_size 64\n"
        parts=[]
        for name,(family,_,_,_) in OPS.items():
            if family!="unary":
                continue
            fields=",".join(".param .u64 p"+str(i) for i in range(5))
            parts.append(".visible .entry "+name+"("+fields+") {}\n")
        text=header+"".join(parts)
        ptx.write_text(text)
        require(len(entries(ptx,"unary"))==4,"synthetic ABI coverage")
        ptx.write_text(text.replace(".param .u64 p0",".param .u32 p0",1))
        try:
            entries(ptx,"unary")
        except RuntimeError:
            pass
        else:
            raise RuntimeError("ABI width drift accepted")
    print(PREFIX+f"SELF_TEST=PASS profiles={len(OPS)} cases={len(specs)} gpu=false")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--receipt-search-root",type=Path,action="append",default=[])
    for n in ("scope","baseline-scope","prep-report","flash-report","native-report",
              "native-receipt","candle-source","output"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return 0
    require(all((a.scope,a.baseline_scope,a.prep_report,a.flash_report,a.native_report,a.output)),
            "missing scope/evidence/output")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS",
                                                "CUDA_FORCE_PTX_JIT","CUDA_DISABLE_PTX_JIT")),
            "external compiler/JIT override")
    root,baseline,prep,flash,nreport=[v.resolve(strict=True) for v in
                                      (a.scope,a.baseline_scope,a.prep_report,a.flash_report,a.native_report)]
    out=a.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(v) and not v.is_relative_to(out)
            for v in (root,baseline,prep.parent,flash.parent,nreport.parent)),"overlapping evidence/output")
    prior=previous(flash,FLASH_SHA,"DKR-R126-S3B2C5E3-ATTENTION-ROTARY-V1","FLASHINFER_COMPLETE",
                   ("passed","attention_rotary_qualified","flashinfer_qualified","baseline_exact",
                    "diagnostic_interval_pass","source_policy_provenance","repeat_exact"))
    require(len(prior["cases"])==1728 and len(prior["profiles"])==73
            and prior["direct_vs_split_paired_cases"]==864,"FlashInfer coverage")
    nprior=previous(nreport,NATIVE_SHA,"DKR-R126-S3B2C5E1C-NATIVE-RMS-V1","COMPLETE",
                    ("native_cubin_ptx_exact","source_policy_provenance",
                     "scalar_interval_pass","repeat_exact"))
    ext=att.extended_admitted(root,baseline,prep)
    require(ext==prior["extension"],"scope extension evidence drift")
    require(nprior["native_receipt"]["receipt_sha256"]==NATIVE_RECEIPT_SHA,"native receipt chain")
    receipt=receipt_path(a.native_receipt,a.receipt_search_root)
    print(PREFIX+"NATIVE_RECEIPT="+str(receipt),flush=True)
    require(not out.is_relative_to(receipt.parent) and not receipt.is_relative_to(out),
            "overlapping native evidence/output")
    out.mkdir(parents=True,exist_ok=False)
    candle,native_env,old_native=native.preflight(receipt,out)
    require(old_native==nprior["native_receipt"],"native bundle drift from 5E.1C")
    cubins=Path(native_env["DKR_EMBED_CUBIN_DIR"])
    native_dir=Path(native_env["DKR_EMBED_NATIVE_DIR"])
    manifest=json.loads((cubins/"manifest.json").read_text())
    images={}
    for family in sorted({v[0] for v in OPS.values()}):
        row=manifest["families"][family]
        ptx=native_dir/family/(family+".ptx")
        cubin=cubins/"cubins"/(family+".cubin")
        require(row["target_cc"]==61 and sha(ptx.read_bytes())==row["ptx_sha256"]
                and sha(cubin.read_bytes())==row["cubin_sha256"],"native image drift: "+family)
        images[family]=dict(ptx=str(ptx),cubin=str(cubin),entries=entries(ptx,family),
                            ptx_sha256=row["ptx_sha256"],cubin_sha256=row["cubin_sha256"])
    source_repo=native.checkout(a.candle_source or candle)
    _,source=native.export_source(source_repo,out/"source")
    source_root=out/"source/candle-kernels/src"
    source["family_sha256"]={f:sha((source_root/(f+".cu")).read_bytes()) for f in images}
    report=dict(schema="DKR-R126-S3B2C5E4-RESIDUAL-NATIVE-V1",status="VERIFIED",
                flash_report_sha256=FLASH_SHA,native_report_sha256=NATIVE_SHA,
                extension=ext,native_receipt=old_native,receipt_path=str(receipt),source=source,
                images=images,builds={},cases=[],formal_error_bound=False,model_attribution=False,
                production_dispatch_exercised=False,candle_api_exercised=False,
                excluded=["position matmul/cuBLAS","model-specific frequency factors",
                          "prefill SDPA pipeline","nonfinite inputs","GDN/SSM outside LFM3",
                          "BF16/FP8","long-context end-to-end attention",
                          "all nonselected native/typed operators"])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    print(PREFIX+"ADMISSION=VERIFIED profiles=11 images=4 scope_extension=true native_receipt=true",flush=True)
    if a.verify_only:
        print(PREFIX+"VERIFY_ONLY=PASS gpu=false",flush=True)
        print("REPORT=",path)
        return 0
    nvcc=glu.run(["nvcc","--version"]).decode()
    ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==prior["nvcc"]==nprior["nvcc"] and ptxas==prior["ptxas"]==nprior["ptxas"],"compiler drift")
    report.update(status="INCOMPLETE",nvcc=nvcc,ptxas=ptxas)
    save()
    compiled={}
    for family,image in images.items():
        controls={}
        for variant,fast in ((F,True),(S,False)):
            print("BUILD",family,variant,flush=True)
            ptx,cubin,info=glu.compile_image(out,source_root/(family+".cu"),family+"-"+variant,
                                            native.FLAGS+enc.math_flags(fast),out/"compile.log")
            require(entries(ptx,family)==image["entries"],"rebuilt ABI drift")
            info["admitted_image_exact"]=all(info[k]==image[k] for k in ("ptx_sha256","cubin_sha256"))
            controls[variant]=info
            compiled[family,variant]=cubin
            report["builds"][family]=controls
            save()
        matching=[v for v in (F,S) if controls[v]["admitted_image_exact"]]
        print(PREFIX+"SOURCE_POLICY family="+family+" matches="+json.dumps(matching),flush=True)
        require(matching,"no exact native source-policy reconstruction: "+family)
    driver=Driver()
    functions={v:{} for v in VARIANTS}
    try:
        for family,image in images.items():
            for variant,artifact in ((A,Path(image["cubin"])),(P,Path(image["ptx"])),
                                     (F,compiled[family,F]),(S,compiled[family,S])):
                functions[variant].update(driver.load(artifact,image["entries"]))
        for i,spec in enumerate(spec_cases()):
            c=fixture(*spec)
            name=c["name"]
            family,_,dt,kind=OPS[name]
            outputs={v:driver.execute(functions[v][name],c) for v in VARIANTS}
            ref,bounds,truth=oracle(c)
            metrics={v:reference(y,ref,bounds,truth,dt) for v,y in outputs.items()}
            same=[v for v in (F,S) if report["builds"][family][v]["admitted_image_exact"]]
            baseline_exact=outputs[A]==outputs[P] and all(outputs[A]==outputs[v] for v in same)
            interval_pass=all(metrics[v]["interval_exceeded"]==0 for v in (A,P,*same))
            record=dict(entry=name,rows=c["rows"],width=c["width"],pattern=c["pattern"],layout=c["layout"],
                input_sha256=[sha(x) for x in c["inputs"]],info_sha256=sha(c["info"]),
                output_sha256={v:sha(y) for v,y in outputs.items()},references=metrics,
                comparisons={u+"__"+v:compare(outputs[u],outputs[v],dt) for u,v in PAIRS},
                baseline_exact=baseline_exact,admitted_interval_pass=interval_pass,
                source_math_effect=outputs[F]!=outputs[S])
            if kind in ("sin","cos"):
                # Feed each variant's *actual* F32 result into its native cast
                # image. Isolate conversion accuracy from trigonometric drift.
                cast={}
                cast_exact={}
                cast_refs={}
                for v in VARIANTS:
                    d=dict(name="cast_f32_f16",rows=c["rows"],width=c["width"],
                           inputs=[outputs[v]],info=b"")
                    cast[v]=driver.execute(functions[v]["cast_f32_f16"],d)
                    expected=pack([half(x) for x in unpack(outputs[v],"f")],"e")
                    cast_exact[v]=cast[v]==expected
                    ideal=[math.sin(x) if kind=="sin" else math.cos(x) for x in c["x"]]
                    hbounds=[(half(x-2e-6),half(x+2e-6)) for x in ideal]
                    htruth=pack([half(x) for x in ideal],"e")
                    cast_refs[v]=reference(cast[v],htruth,hbounds,htruth,"e")
                record["rope_cast"]=dict(exact_conversion=cast_exact,references=cast_refs,
                    output_sha256={v:sha(y) for v,y in cast.items()},
                    comparisons={u+"__"+v:compare(cast[u],cast[v],"e") for u,v in PAIRS},
                    source_math_effect=cast[F]!=cast[S])
                record["baseline_exact"] &= cast[A]==cast[P] and all(cast[A]==cast[v] for v in same)
                record["admitted_interval_pass"] &= all(cast_exact[v] and cast_refs[v]["interval_exceeded"]==0
                                                       for v in (A,P,*same))
                # Both alternate cast controls must be correct for their own
                # rounded inputs even when alternate trig has diagnostic drift.
                record["admitted_interval_pass"] &= all(cast_exact.values())
            report["cases"].append(record)
            print("CASE",i,name,c["rows"],c["width"],c["pattern"],c["layout"],
                  "baseline="+str(record["baseline_exact"]).lower(),
                  "interval="+str(record["admitted_interval_pass"]).lower(),
                  "effect="+str(record["source_math_effect"]).lower(),flush=True)
            if i%16==0:
                save()
    finally:
        driver.close()
        save()
    cases=report["cases"]
    require(len(cases)==len(list(spec_cases())) and Counter(c["entry"] for c in cases)==
            Counter(s[0] for s in spec_cases()),"case coverage")
    summary={}
    for name in OPS:
        cs=[c for c in cases if c["entry"]==name]
        summary[name]=dict(cases=len(cs),baseline_exact=all(c["baseline_exact"] for c in cs),
            admitted_interval_pass=all(c["admitted_interval_pass"] for c in cs),
            source_math_effect_cases=sum(c["source_math_effect"] for c in cs),
            source_fast_interval_exceeded=sum(c["references"][F]["interval_exceeded"] for c in cs),
            source_standard_interval_exceeded=sum(c["references"][S]["interval_exceeded"] for c in cs),
            fast_standard_different_words=sum(c["comparisons"][F+"__"+S]["different_words"] for c in cs),
            rope_cast_effect_cases=sum(c.get("rope_cast",{}).get("source_math_effect",False) for c in cs))
    baseline_exact=all(c["baseline_exact"] for c in cases)
    interval_pass=all(c["admitted_interval_pass"] for c in cases)
    passed=baseline_exact and interval_pass
    report.update(status="COMPLETE",passed=passed,baseline_exact=baseline_exact,
                  admitted_interval_pass=interval_pass,repeat_exact=True,
                  source_policy_provenance=True,summary=summary,
                  native_profiles=len(OPS),cases_count=len(cases),full_scope_qualified=False)
    save()
    print(PREFIX+"BASELINE="+("EXACT" if baseline_exact else "DIVERGENCE"))
    print(PREFIX+"ADMITTED_INTERVAL="+("PASS" if interval_pass else "FAIL"))
    print(PREFIX+"SOURCE_MATH_EFFECT="+json.dumps({n:v["source_math_effect_cases"] for n,v in summary.items()}))
    print(PREFIX+"ROPE_CAST_MATH_EFFECT="+json.dumps({n:summary[n]["rope_cast_effect_cases"] for n in ("usin_f32","ucos_f32")}))
    print(PREFIX+("ORACLE=PASS" if passed else "ORACLE=FAIL")+
          f" cases={len(cases)} profiles={len(OPS)} repeat_exact=true model_attribution=false")
    print("REPORT=",path)
    return 0 if passed else 1


if __name__=="__main__":
    raise SystemExit(main())
