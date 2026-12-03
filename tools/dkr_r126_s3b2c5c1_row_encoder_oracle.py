#!/usr/bin/env python3
"""SM61 F16 Q8_1 row encoder: differential and independent scalar reference.

A = admitted image; B/C = typed standard/fast; D/E = historical fast/standard.
No production modifications. The historical translation unit is recompiled,
not recovered from the original executable. The reference computes ideal
real-valued Q8 rounding on exact F16 inputs, not a CUDA instruction emulator.
"""
import argparse
import ctypes as C
import itertools
import json
import math
import os
import random
import re
import shutil
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5a_mmq_encoder_oracle as mmq
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

CURRENT=mmq.CURRENT
HISTORICAL=mmq.HISTORICAL
SOURCE="kernel-packages/cuda/gguf-mmvq/gguf_mmvq.cu"
LEGACY="mistralrs-quant/kernels/mmvq_gguf/mmvq_gguf.cu"
HEADERS=("mistralrs-quant/kernels/mmvq_gguf/prefetch_row.cuh",
         "mistralrs-quant/kernels/gguf/vecdot.cuh",
         "mistralrs-quant/kernels/gemv/row.cuh")
VARIANTS,PAIRS=glu.VARIANTS,glu.PAIRS
U64,I32,P=glu.U64,glu.I32,glu.P
require,sha=glu.require,glu.sha
GUARD=glu.GUARD
ENTRY="mmvq_gguf_quantize_q8_1_f16"
PATTERNS=("ordinary","threshold","zero","tiny","constant")
BATCHES=(1,2,8)
WIDTHS=(512,768)


def row_entries(ptx,typed):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx)
            and re.search(r"\.address_size\s+64\b",ptx),"PTX target/address mismatch")
    expected={"mmvq_gguf_quantize_q8_1_"+dt for dt in ("f16","bf16","f32")}
    found={}
    all_names=set()
    for name,args in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S):
        require(name not in all_names,"duplicate PTX entry")
        all_names.add(name)
        if name in expected:
            found.update(glu.entries(".entry "+name+"("+args+")"))
    require(found=={name:[64,64,32,32] for name in expected},"row encoder ABI mismatch")
    require(not typed or all_names==expected,"unexpected typed image 11 entry")
    return {"row":ENTRY}


def admitted(root):
    # Reuse the complete, hash-pinned scope and receipt validation from C.5A.
    _,_,info=mmq.admitted(root)
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    receipt=policy.load(root,rows,61)
    require(receipt is not None,"missing math receipt")
    policies=policy.validate(receipt,policy.image_pairs(rows),61)
    key=("quant.gguf.q8_1.row.encode.v1","cuda.gguf_q8_1.f16.v1",61)
    path,row=records[key]
    expected=[
        dict(kind="tensor",name="input",dtype="f16",rank=2,access="read"),
        dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="write",
             representation="gguf.q8_1.row.v1"),
        dict(kind="scalar",name="columns",dtype="i32"),
        dict(kind="scalar",name="padded_columns",dtype="i32"),
    ]
    require(row["entry"]==ENTRY and row["arguments"]==expected
            and row["block"]==[256,1,1] and row["shared_mem_bytes"]==0,
            "admitted row ABI mismatch")
    pair=(row["sha256"],row["cubin_sha256"])
    require(policies[pair]["math_policy"]==dict(fast_math=False,fmad=True,
            ftz=False,prec_div=True,prec_sqrt=True),"expected standard math")
    ptx,cubin=path.parent/row["artifact"],path.parent/row["cubin_artifact"]
    require(sha(ptx.read_bytes())==pair[0] and sha(cubin.read_bytes())==pair[1],
            "admitted image drift")
    return cubin,row_entries(ptx.read_text(),True),dict(
        scope_id=info["scope_id"],receipt_sha256=info["receipt_sha256"],
        ptx_sha256=pair[0],cubin_sha256=pair[1],path=str(cubin),
        math_policy=policies[pair]["math_policy"])


def export_sources(repo,root,ref,typed):
    revision=glu.run(["git","rev-parse",ref+"^{commit}"],repo).decode().strip()
    hashes={}
    for rel in (LEGACY,*HEADERS,*((SOURCE,) if typed else ())):
        raw=glu.run(["git","show",revision+":"+rel],repo)
        dst=root/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(raw)
        hashes[rel]=sha(raw)
    return dict(revision=revision,sources_sha256=hashes)


def inputs(batch,k,pattern):
    require(pattern in PATTERNS and batch>0 and k%32==0,"invalid input fixture")
    rng=random.Random(0x1265C100+batch*17+k)
    out=bytearray()
    for row in range(batch):
        for col in range(k):
            group=col//32
            if pattern=="constant":
                x=1.0
            elif pattern=="zero" and (group+row)%7==0:
                x=0.0
            elif pattern=="tiny":
                # Exact F16 subnormal/normal values; no FP32 subnormal inputs.
                x=rng.randrange(-2048,2049)*2**-24
            elif pattern=="threshold":
                # Power-of-two anchor and F16 neighbours of half-integer ties.
                anchor=2.0**((group+row)%7-3)
                if col%32==0:
                    x=anchor
                elif col%32 in (1,2):
                    x=anchor*0.5*(-1 if col%32==2 else 1)
                else:
                    q=rng.randrange(127)
                    v=(q+0.5)*anchor/127
                    bits=struct.unpack("<H",struct.pack("<e",v))[0]
                    bits+=rng.choice((-1,0,1))
                    x=struct.unpack("<e",struct.pack("<H",bits))[0]*rng.choice((-1,1))
            else:
                x=rng.uniform(-5,5)
            out.extend(struct.pack("<e",x))
    return bytes(out)


def group_offset(row,col,padded):
    return (row*(padded//32)+col//32)*36


def regions(batch,k,padded,pattern):
    for row in range(batch):
        for col in range(0,padded,32):
            region=("padding" if col>=k else
                    "zero" if pattern=="zero" and (col//32+row)%7==0 else "data")
            yield row,col,group_offset(row,col,padded),region


def fields(data,offset):
    return struct.unpack_from("<2e32b",data,offset)


def diff(a,b,batch,k,padded,pattern):
    require(len(a)==len(b)==batch*(padded//32)*36,"packed length mismatch")
    stats={r:dict(groups=0,different_groups=0,scale_words=0,sum_words=0,
                  q_values=0,max_q_delta=0,first=None) for r in ("data","zero","padding")}
    for row,col,offset,region in regions(batch,k,padded,pattern):
        r=stats[region]
        r["groups"]+=1
        sd=a[offset:offset+2]!=b[offset:offset+2]
        ss=a[offset+2:offset+4]!=b[offset+2:offset+4]
        av=fields(a,offset)[2:]
        bv=fields(b,offset)[2:]
        delta=[abs(x-y) for x,y in zip(av,bv)]
        nd=sum(d!=0 for d in delta)
        r["scale_words"]+=int(sd)
        r["sum_words"]+=int(ss)
        r["q_values"]+=nd
        r["max_q_delta"]=max(r["max_q_delta"],max(delta))
        if sd or ss or nd:
            r["different_groups"]+=1
            if r["first"] is None:
                r["first"]=dict(row=row,column=col,
                    scale_a=a[offset:offset+2].hex(),scale_b=b[offset:offset+2].hex(),
                    sum_a=a[offset+2:offset+4].hex(),sum_b=b[offset+2:offset+4].hex(),
                    q_a=list(av),q_b=list(bv))
    require((a==b)==all(r["different_groups"]==0 for r in stats.values()),
            "diff accounting incomplete")
    return dict(exact=a==b,regions=stats)


def ideal_q(x,amax):
    if amax==0:
        return 0
    # F16 values are exact multiples of 2^-24. Integer arithmetic avoids
    # floating rounding at the mathematical half-integer ties.
    n=int(abs(x)*2**24)*127
    d=int(amax*2**24)
    q,r=divmod(n,d)
    q+=int(2*r>=d)
    return -q if x<0 else q


def reference(source,batch,k,padded,pattern):
    values=[v[0] for v in struct.iter_unpack("<e",source)]
    require(len(values)==batch*k,"reference input length")
    result=[]
    for row,col,offset,region in regions(batch,k,padded,pattern):
        xs=values[row*k+col:row*k+col+32] if col<k else [0.0]*32
        amax=max(map(abs,xs))
        d=struct.unpack("<e",struct.pack("<e",amax/127))[0]
        s=struct.unpack("<e",struct.pack("<e",math.fsum(xs)))[0]
        q=[ideal_q(x,amax) for x in xs]
        result.append((offset,region,d,s,q,xs))
    return result


def compare_reference(data,ref,pattern):
    stats=dict(groups=0,scale_numeric_differences=0,sum_numeric_differences=0,
               q_differences=0,max_q_delta=0,reconstruction_squared_error=0.0,
               reconstruction_max_abs=0.0,elements=0)
    for offset,region,d,s,q,xs in ref:
        actual_d,actual_s,*actual_q=fields(data,offset)
        require(math.isfinite(actual_d) and actual_d>=0 and math.isfinite(actual_s)
                and all(-127<=v<=127 for v in actual_q),"invalid packed row")
        if region in ("zero","padding"):
            require(actual_d==actual_s==0 and not any(actual_q),"nonzero zero/padding group")
            continue
        if pattern=="constant":
            require(actual_d==d and actual_s==32 and actual_q==[127]*32,
                    "constant input reference mismatch")
        stats["groups"]+=1
        stats["scale_numeric_differences"]+=int(actual_d!=d)
        stats["sum_numeric_differences"]+=int(actual_s!=s)
        delta=[abs(a-b) for a,b in zip(actual_q,q)]
        stats["q_differences"]+=sum(v!=0 for v in delta)
        stats["max_q_delta"]=max(stats["max_q_delta"],max(delta))
        errors=[abs(actual_d*a-x) for a,x in zip(actual_q,xs)]
        stats["reconstruction_squared_error"]+=math.fsum(e*e for e in errors)
        stats["reconstruction_max_abs"]=max(stats["reconstruction_max_abs"],max(errors))
        stats["elements"]+=len(xs)
    stats["reconstruction_rmse"]=math.sqrt(stats["reconstruction_squared_error"]/stats["elements"])
    return stats


class Driver(glu.Driver):
    def evaluate_row(self,functions,source,batch,k,padded):
        require(len(source)==batch*k*2 and k%32==0 and padded>=k and padded%512==0,
                "invalid row geometry")
        require(len(functions)==len(VARIANTS),"missing variant")
        size=batch*(padded//32)*36
        x=self.alloc(len(source))
        try:
            base=self.alloc(size+2*GUARD)
            try:
                self.copy_in(x,source)
                results={}
                for variant,fs in zip(VARIANTS,functions):
                    outputs=[]
                    for fill in (0xA5,0x5A):
                        self.call("cuMemsetD8_v2",base,fill,size+2*GUARD)
                        args=[U64(x),U64(base+GUARD),I32(k),I32(padded)]
                        ptrs=(P*len(args))(*(C.addressof(a) for a in args))
                        self.call("cuLaunchKernel",fs["row"],padded//256,batch,1,
                                  256,1,1,0,None,ptrs,None)
                        self.call("cuCtxSynchronize")
                        data=self.copy_out(base,size+2*GUARD)
                        guard=bytes([fill])*GUARD
                        require(data[:GUARD]==data[-GUARD:]==guard,"output guard corruption")
                        require(self.copy_out(x,len(source))==source,"input changed")
                        outputs.append(data[GUARD:-GUARD])
                    require(outputs[0]==outputs[1],"nonrepeatable or unwritten output")
                    results[variant]=outputs[0]
                return results
            finally:
                self.call("cuMemFree_v2",base)
        finally:
            self.call("cuMemFree_v2",x)


def self_test():
    ptx=".version 8.0\n.target sm_61\n.address_size 64\n"
    for dt in ("f16","bf16","f32"):
        ptx+=".visible .entry mmvq_gguf_quantize_q8_1_"+dt+"(.param .u64 a,.param .u64 b,.param .u32 c,.param .u32 d) {}\n"
    require(row_entries(ptx,True)=={"row":ENTRY},"PTX ABI")
    try:
        row_entries(ptx.replace(".u64",".u32",1),True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad ABI accepted")
    require(ideal_q(.5,1)==64 and ideal_q(-.5,1)==-64 and ideal_q(0,0)==0,"exact ties")
    require(group_offset(1,32,512)==17*36,"row-major packing")
    require(inputs(2,768,"threshold")==inputs(2,768,"threshold"),"determinism")
    src=inputs(1,32,"constant")
    ref=reference(src,1,32,512,"constant")
    a=struct.pack("<2e32b",1/127,32,*([127]*32))+bytes(15*36)
    r=compare_reference(a,ref,"constant")
    require(r["q_differences"]==0 and r["scale_numeric_differences"]==0,"known row")
    b=bytearray(a);b[36+4]=1
    d=diff(a,b,1,32,512,"constant")
    require(d["regions"]["padding"]["q_values"]==1 and not d["exact"],"padding diff")
    try:
        compare_reference(b,ref,"constant")
    except RuntimeError:
        pass
    else:
        raise AssertionError("nonzero padding accepted")
    print("DKR_R126_S3B2C5C1_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope is not None and args.output is not None,"--scope/--output required")
    for tool in ("git","nvcc","ptxas"):
        require(shutil.which(tool),"missing executable: "+tool)
    for var in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS"):
        require(not os.environ.get(var),"external compiler flags refused: "+var)
    root=args.scope.resolve(strict=True)
    out=args.output.resolve()
    require(not out.is_relative_to(root) and not root.is_relative_to(out),"overlapping roots")
    cubin,names,admission=admitted(root)
    print("DKR_R126_S3B2C5C1_ADMISSION=VERIFIED "+json.dumps(admission),flush=True)
    out.mkdir(parents=True,exist_ok=False)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    typed,historical=out/"typed",out/"historical"
    report=dict(schema="DKR-R126-S3B2C5C1-ROW-ENCODER-V1",status="INCOMPLETE",
                admitted=admission,typed=export_sources(repo,typed,CURRENT,True),
                historical=export_sources(repo,historical,HISTORICAL,False),
                nvcc=glu.run(["nvcc","--version"]).decode(),
                ptxas=glu.run(["ptxas","--version"]).decode(),
                historical_binary_recovered=False,model_attribution=False,
                cases=[],builds={})
    # Seal identical local dependencies and the F16 body independently.
    def body(tree):
        text=(tree/LEGACY).read_text()
        start=text.index("mmvq_gguf_quantize_q8_1_f16(")
        end=text.index('extern "C" __global__ void',start)
        return text[start:end].strip()
    require(body(typed)==body(historical),"F16 encoder body drift")
    require(all(report["typed"]["sources_sha256"][h]==report["historical"]["sources_sha256"][h]
                for h in HEADERS),"local header drift")
    report["identical_f16_body_sha256"]=sha(body(typed).encode())
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    images=[(cubin,names)]
    common=glu.FLAGS+["-DALLOW_LEGACY_BF16"]
    for variant,tree,source,flags,is_typed in (
        (VARIANTS[1],typed,SOURCE,common+["-DDKR_GGUF_MMVQ_IMAGE=11"]+mmq.math_flags(False),True),
        (VARIANTS[2],typed,SOURCE,common+["-DDKR_GGUF_MMVQ_IMAGE=11"]+mmq.math_flags(True),True),
        (VARIANTS[3],historical,LEGACY,common+["--expt-extended-lambda","--use_fast_math"],False),
        (VARIANTS[4],historical,LEGACY,common+["--expt-extended-lambda"],False),
    ):
        print("BUILD",variant,flush=True)
        ptx,binpath,info=glu.compile_image(out,tree/source,variant,flags,out/"compile.log")
        symbols=row_entries(ptx.read_text(),is_typed)
        images.append((binpath,symbols))
        report["builds"][variant]=dict(info,entries=symbols)
        save()
    driver=Driver()
    try:
        functions=[driver.load(path,symbols) for path,symbols in images]
        for batch,k,pattern in itertools.product(BATCHES,WIDTHS,PATTERNS):
            padded=(k+511)//512*512
            name=f"b{batch}-k{k}-{pattern}"
            source=inputs(batch,k,pattern)
            result=driver.evaluate_row(functions,source,batch,k,padded)
            ref=reference(source,batch,k,padded,pattern)
            row=dict(case=name,batch=batch,k=k,padded=padded,pattern=pattern,
                     repeat_exact=True,input_sha256=sha(source),
                     output_sha256={v:sha(d) for v,d in result.items()},
                     reference={v:compare_reference(d,ref,pattern) for v,d in result.items()},
                     comparisons={})
            for i,j in PAIRS:
                label=VARIANTS[i]+"__"+VARIANTS[j]
                row["comparisons"][label]=diff(result[VARIANTS[i]],result[VARIANTS[j]],
                                               batch,k,padded,pattern)
            report["cases"].append(row)
            save()
            print("CASE",name,json.dumps({
                label:{region:d["different_groups"] for region,d in comp["regions"].items()}
                for label,comp in row["comparisons"].items()}),flush=True)
    finally:
        driver.close()
    report["summary"]={}
    for i,j in PAIRS:
        label=VARIANTS[i]+"__"+VARIANTS[j]
        stats={}
        for region in ("data","zero","padding"):
            rows=[c["comparisons"][label]["regions"][region] for c in report["cases"]]
            stats[region]={key:sum(r[key] for r in rows) for key in
                          ("groups","different_groups","scale_words","sum_words","q_values")}
            stats[region]["max_q_delta"]=max(r["max_q_delta"] for r in rows)
        report["summary"][label]=stats
        print("SUMMARY",label,json.dumps(stats))
    report["reference_summary"]={}
    for variant in VARIANTS:
        rows=[c["reference"][variant] for c in report["cases"]]
        stats={key:sum(r[key] for r in rows) for key in
              ("groups","elements","scale_numeric_differences","sum_numeric_differences","q_differences")}
        stats["max_q_delta"]=max(r["max_q_delta"] for r in rows)
        stats["reconstruction_rmse"]=math.sqrt(math.fsum(
            r["reconstruction_squared_error"] for r in rows)/stats["elements"])
        stats["reconstruction_max_abs"]=max(r["reconstruction_max_abs"] for r in rows)
        report["reference_summary"][variant]=stats
        print("REFERENCE",variant,json.dumps(stats))
    def exact(i,j):
        return all(c["comparisons"][VARIANTS[i]+"__"+VARIANTS[j]]["exact"]
                   for c in report["cases"])
    baseline=exact(0,1)
    report.update(status="COMPLETE",baseline_exact=baseline,
                  same_fast_exact=exact(2,3),same_standard_exact=exact(1,4),
                  typed_math_effect=not exact(1,2),historical_math_effect=not exact(3,4),
                  zero_padding_valid=True,constant_reference_pass=True)
    save()
    for name,value in (("BASELINE_REPRODUCTION",baseline),("SAME_FAST",report["same_fast_exact"]),
                       ("SAME_STANDARD",report["same_standard_exact"])):
        print("DKR_R126_S3B2C5C1_"+name+"="+("EXACT" if value else "DIVERGENCE"))
    print("DKR_R126_S3B2C5C1_MATH_EFFECT="+("OBSERVED" if report["typed_math_effect"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5C1_ORACLE=COMPLETE cases=30 repeat_exact=true zero_padding_valid=true constant_reference_pass=true model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline else 1


if __name__=="__main__":
    raise SystemExit(main())
