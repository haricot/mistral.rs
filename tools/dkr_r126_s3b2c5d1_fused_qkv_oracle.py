#!/usr/bin/env python3
"""SM61 F16 fused QKV parity, fixed admitted Q8_1 row encoder.
Reuse historical plain/fused and projected prefetch diagnostic images.
Rebuild only four typed fused diagnostic images. No catalogue mutation.
"""
import argparse
import ctypes as C
import itertools
import json
import math
import os
import re
import shutil
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5a_mmq_encoder_oracle as mmq
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_s3b2c5c2_mmvq_operator_oracle as op
import dkr_r126_s3b2c5c3_mmvq_propagation_oracle as prop
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

SOURCE="kernel-packages/cuda/gguf-mmvq-fused/gguf_mmvq_fused.cu"
INDEXED="mistralrs-quant/kernels/indexed_moe/indexed_moe.cu"
VARIANTS,PAIRS=glu.VARIANTS,glu.PAIRS
A,B,F,D,E=VARIANTS
U64,I32,P=glu.U64,glu.I32,glu.P
require,sha=glu.require,glu.sha
SHAPES=((64,64,64),(65,33,17),(129,31,33))
PROJECTIONS=("q","k","v")


class PrefetchProjections(C.Structure):
    _fields_=[(n,U64) for n in ("q","k","v","input","q_out","k_out","v_out")]+[
        (n,I32) for n in ("q_rows","k_rows","columns")]


def entry(fmt,variant,dt="f16"):
    return (f"dkr_mmvq_fused_{fmt}_{dt}_prefetch" if variant=="prefetch" else
            f"mmvq_gguf_{fmt}_{dt}_fused_qkv_cuda{variant}")


def typed_entries(ptx,fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"typed PTX target")
    expected={}
    for dt in ("f16","bf16","f32"):
        for b in range(1,9):
            expected[entry(fmt,str(b),dt)]=[64]*7+[32]*5
            expected[f"mmvq_gguf_{fmt}_{dt}_fused_glu_cuda{b}"]=[64]*4+[32]*5
        expected[entry(fmt,"prefetch",dt)]=[64]*7+[32]*5
    expected[f"dkr_moe_indexed_{fmt}"]=[64]*4+[32]*7
    require(glu.entries(ptx)==expected,"typed fused image entry set/ABI mismatch: "+fmt)
    return {v:entry(fmt,v) for v in ("1","2","8","prefetch")}


def historical_entries(ptx,fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"historical PTX target")
    found=dict(re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S))
    result={v:entry(fmt,v) for v in ("1","2","8")}
    for name in result.values():
        require(name in found and mat.param_sizes(found[name])==[8]*7+[4]*5,
                "historical fused QKV ABI: "+name)
    return result


def historical_prefetch(ptx,fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"historical prefetch PTX target")
    weight="block_"+fmt[:-1]+"K"
    dot="vec_dot_"+fmt[:-1]+"K_q8_1"
    vdr=2 if fmt=="q4_k" else 1
    stem="_Z23mmvq_prefetch_projectedI"
    prefix=re.compile("^"+stem+r"(?:6__half|4half)Li256ELi32E"+
                      str(len(weight))+re.escape(weight)+r"Li"+str(vdr)+"E")
    names=[]; candidates=[]
    for symbol,args in re.findall(r"\.entry\s+([A-Za-z_$][\w$.]*)\s*\(([^)]*)\)",ptx,re.S):
        if not symbol.startswith(stem):
            continue
        candidates.append(symbol)
        m=prefix.match(symbol)
        if not m or dot not in symbol[m.end():]:
            continue
        # One by-value struct, 7 pointers + 3 ints + 4 trailing pad bytes.
        require(re.fullmatch(r"\s*\.param\s+\.align\s+8\s+\.b8\s+\w+\[72\]\s*",args),
                "historical projected aggregate ABI: "+args)
        names.append(symbol)
    require(len(names)==1,"projected prefetch symbol ambiguous: "+fmt+" "+repr(candidates))
    return {"prefetch":names[0]}


def geometry(rows,batch,mode):
    require(len(rows)==3 and min(rows)>0 and batch in (1,2,8),"invalid geometry")
    if mode=="prefetch":
        require(batch==1,"prefetch batch")
        return (sum(rows),1,1)
    blocks=[(n+1)//2 for n in rows]
    if mode=="packed":
        return (sum(blocks),1,1)
    require(mode=="rectangular","unknown grid")
    return (max(blocks),3,1)


def admitted(root,enc):
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    receipt=policy.load(root,rows,61)
    require(receipt is not None,"missing receipt")
    policies=policy.validate(receipt,policy.image_pairs(rows),61)
    images={}
    for fmt in op.FORMATS:
        matched=set()
        args=[dict(kind="tensor",name=n,dtype="u8",rank=2,access="read",
                   representation=f"gguf.{fmt}.packed.v1") for n in PROJECTIONS]
        args+=[dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="read",
                    representation="gguf.q8_1.row.v1")]
        args+=[dict(kind="tensor",name=n+"_out",dtype="f16",rank=2,access="write") for n in PROJECTIONS]
        args+=[dict(kind="scalar",name=n,dtype="i32") for n in
               ("columns","q_rows","k_rows","v_rows","stride_q8_blocks")]
        for v in ("1","2","8","prefetch"):
            suffix=v if v=="prefetch" else "b"+v
            key=(f"quant.gguf.mmvq.fused.qkv.{fmt}.{suffix}.v1",
                 f"cuda.gguf_mmvq_fused.qkv.{fmt}.f16.{suffix}.v1",61)
            path,r=records[key]
            require(r["entry"]==entry(fmt,v) and r["arguments"]==args and
                    r["block"]==op.block(1 if v=="prefetch" else int(v)) and
                    r["shared_mem_bytes"]==0,"admitted fused ABI mismatch")
            pair=(r["sha256"],r["cubin_sha256"])
            require(policies[pair]["math_policy"]==enc[2]["math_policy"],"unexpected fused math policy")
            matched.add((path.parent/r["artifact"],path.parent/r["cubin_artifact"],*pair))
        require(len(matched)==1,"one fused image expected")
        ptx,cubin,p_hash,c_hash=matched.pop()
        require(sha(ptx.read_bytes())==p_hash and sha(cubin.read_bytes())==c_hash,"image drift")
        images[fmt]=(cubin,typed_entries(ptx.read_text(),fmt),
                     dict(path=str(cubin),ptx_sha256=p_hash,cubin_sha256=c_hash,
                          math_policy=policies[(p_hash,c_hash)]["math_policy"]))
    return images


def weights_for(fmt,rows,k,known):
    stride=k//256*mat.FORMATS[fmt][2]
    # Generate distinct deterministic projection weights even at equal N.
    result=[]
    for i,n in enumerate(rows):
        if known:
            w=mat.packed_weights(fmt,n,k,True)
            if i:
                # Negate all quantized weights using the superblock scale;
                # use 2x for V, producing known, distinct Q/K/V outputs.
                w=bytearray(w)
                bs=mat.FORMATS[fmt][2]
                for off in range(0,len(w),bs):
                    pos=off+(0 if fmt=="q4_k" else 208)
                    w[pos:pos+2]=__import__("struct").pack("<e",-.125 if i==1 else .25)
                w=bytes(w)
        else:
            w=mat.packed_weights(fmt,n+3*i,k)[:n*stride]
        result.append(w)
    require(len(set(result))==3,"projection weights must differ")
    return result


class Driver(op.Driver):
    def fused(self,functions,fmt,mode,weights,y,rows,batch,k,padded):
        require(all(len(w)==n*(k//256)*mat.FORMATS[fmt][2] for w,n in zip(weights,rows))
                and len(y)==batch*(padded//32)*36,"input geometry")
        allocations=[]
        try:
            sizes=[n*batch*2 for n in rows]
            for length in [*map(len,weights),len(y),*(s+2*glu.GUARD for s in sizes)]:
                allocations.append(self.alloc(length))
            ws=allocations[:3]; yp=allocations[3]; bases=allocations[4:]
            for ptr,w in zip(ws,weights):
                self.copy_in(ptr,w)
            self.copy_in(yp,y)
            outs=[p+glu.GUARD for p in bases]
            result={}
            for v,fs in functions.items():
                samples=[]
                for fill in (0xA5,0x5A):
                    for ptr,size in zip(bases,sizes):
                        self.call("cuMemsetD8_v2",ptr,fill,size+2*glu.GUARD)
                    if mode=="prefetch" and v in (D,E):
                        args=[PrefetchProjections(*ws,yp,*outs,rows[0],rows[1],k)]
                    else:
                        args=[*[U64(p) for p in (*ws,yp,*outs)],
                              *[I32(n) for n in (k,*rows,padded//32)]]
                    ptrs=(P*len(args))(*(C.addressof(a) for a in args))
                    name="prefetch" if mode=="prefetch" else str(batch)
                    self.call("cuLaunchKernel",fs[name],*geometry(rows,batch,mode),
                              *op.block(batch),0,None,ptrs,None)
                    self.call("cuCtxSynchronize")
                    outputs=[]
                    for ptr,size in zip(bases,sizes):
                        data=self.copy_out(ptr,size+2*glu.GUARD)
                        guard=bytes([fill])*glu.GUARD
                        require(data[:glu.GUARD]==data[-glu.GUARD:]==guard,"projection guard corruption")
                        outputs.append(data[glu.GUARD:-glu.GUARD])
                    require(all(self.copy_out(p,len(w))==w for p,w in zip(ws,weights))
                            and self.copy_out(yp,len(y))==y,"input changed")
                    samples.append(outputs)
                require(samples[0]==samples[1],"nonrepeatable/unwritten QKV")
                for data in samples[0]:
                    mat.compare(data,data)
                result[v]=samples[0]
            return result
        finally:
            for ptr in reversed(allocations):
                self.call("cuMemFree_v2",ptr)


def self_test():
    require(C.sizeof(PrefetchProjections)==72 and C.alignment(PrefetchProjections)==8 and
            PrefetchProjections.q_rows.offset==56 and PrefetchProjections.columns.offset==64,"struct ABI")
    require(geometry((65,33,17),8,"packed")== (59,1,1),"packed grid")
    require(geometry((65,33,17),8,"rectangular")== (33,3,1),"rectangular grid")
    require(geometry((65,33,17),1,"prefetch")== (115,1,1),"prefetch grid")
    target=".version 8.0\n.target sm_61\n.address_size 64\n"
    for fmt in op.FORMATS:
        vdr=2 if fmt=="q4_k" else 1
        w="block_"+fmt[:-1]+"K"
        name=f"_Z23mmvq_prefetch_projectedI6__halfLi256ELi32E{len(w)}{w}Li{vdr}EXadL_ZL17vec_dot_{fmt[:-1]}K_q8_1EEEv19PrefetchProjections"
        ptx=target+".visible .entry "+name+"(.param .align 8 .b8 args[72]) {}"
        require(historical_prefetch(ptx,fmt)=={"prefetch":name},"projected symbol")
        try:
            historical_prefetch(ptx.replace("[72]","[68]"),fmt)
        except RuntimeError:
            pass
        else:
            raise AssertionError("bad struct ABI accepted")
        weights=weights_for(fmt,(1,1,1),256,True)
        for w,expected in zip(weights,(.125,-.125,.25)):
            require(op.decode_block(fmt,w)==[expected]*256,"known projection")
    print("DKR_R126_S3B2C5D1_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for arg in ("scope","encoder-report","operator-report","output"):
        parser.add_argument("--"+arg,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(all(v is not None for v in (args.scope,args.encoder_report,args.operator_report,args.output)),"missing arguments")
    for var in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS"):
        require(not os.environ.get(var),"external compiler flags refused: "+var)
    for tool in ("git","nvcc","ptxas"):
        require(shutil.which(tool),"missing executable: "+tool)
    root=args.scope.resolve(strict=True); out=args.output.resolve()
    ep,er=prop.read_report(args.encoder_report,op.PREVIOUS_SHA,"DKR-R126-S3B2C5C1-ROW-ENCODER-V1")
    mp,mr=prop.read_report(args.operator_report,prop.OPERATOR_REPORT_SHA,"DKR-R126-S3B2C5C2-MMVQ-OPERATOR-V1")
    require(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (root,ep.parent,mp.parent)),
            "overlapping roots")
    enc,plain=op.admitted(root)
    require(er["admitted"]==mr["encoder_admitted"]==enc[2] and
            mr["admitted"]=={f:v[2] for f,v in plain.items()} and mr["scalar_reference_pass"] and
            not mr["kernel_math_effect"],"previous admission/qualification drift")
    images=admitted(root,enc)
    nvcc=glu.run(["nvcc","--version"]).decode(); ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==er["nvcc"]==mr["nvcc"] and ptxas==er["ptxas"]==mr["ptxas"],"compiler drift")
    old_enc={c["case"]:c for c in er["cases"]}
    old={}
    for fmt in op.FORMATS:
        old[fmt]={}
        for v in (D,E):
            old[fmt][v]=[prop.reused_image(ep,er,v,lambda p:historical_entries(p,fmt)),
                         prop.reused_image(mp,mr,"prefetch_"+v,lambda p:historical_prefetch(p,fmt))]
    out.mkdir(parents=True,exist_ok=False)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    tree=out/"typed"
    info=row.export_sources(repo,tree,row.CURRENT,True)
    require(info==er["typed"],"typed source drift")
    for rel in (SOURCE,INDEXED):
        raw=glu.run(["git","show",info["revision"]+":"+rel],repo)
        dst=tree/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
        info["sources_sha256"][rel]=sha(raw)
    report=dict(schema="DKR-R126-S3B2C5D1-FUSED-QKV-V1",status="INCOMPLETE",
                scope_id=enc[2]["scope_id"],receipt_sha256=enc[2]["receipt_sha256"],
                encoder_report_sha256=op.PREVIOUS_SHA,operator_report_sha256=prop.OPERATOR_REPORT_SHA,
                encoder_admitted=enc[2],admitted={f:v[2] for f,v in images.items()},
                reused_historical={f:{v:[p[2] for p in parts] for v,parts in fs.items()} for f,fs in old.items()},
                typed=info,nvcc=nvcc,ptxas=ptxas,historical_binary_recovered=False,
                model_attribution=False,encoder_policy_fixed=True,builds={},cases=[])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    print("DKR_R126_S3B2C5D1_ADMISSION=VERIFIED reused_historical_images=4",flush=True)
    for fmt,image in op.FORMATS.items():
        for v,fast in ((B,False),(F,True)):
            name=fmt+"_"+v
            print("BUILD",name,flush=True)
            ptx,cubin,info=glu.compile_image(out,tree/SOURCE,name,
                glu.FLAGS+["-DALLOW_LEGACY_BF16",f"-DDKR_GGUF_MMVQ_FUSED_IMAGE={image}"]+
                mmq.math_flags(fast),out/"compile.log")
            names=typed_entries(ptx.read_text(),fmt)
            old[fmt][v]=[(cubin,names,info)]
            report["builds"][name]=info
            save()
    driver=Driver()
    try:
        encoder=driver.load(*enc[:2])["row"]
        for fmt in op.FORMATS:
            funcs={A:driver.load(*images[fmt][:2])}
            for v,parts in old[fmt].items():
                funcs[v]={}
                for cubin,names,_ in parts:
                    funcs[v].update(driver.load(cubin,names))
            separate={A:driver.load(*plain[fmt][:2])}
            for batch,k,pattern in itertools.product((1,2,8),(512,768),("ordinary","constant")):
                padded=(k+511)//512*512
                src=row.inputs(batch,k,pattern)
                y=driver.encode(encoder,src,batch,k,padded)
                prior=old_enc[f"b{batch}-k{k}-{pattern}"]
                require(sha(src)==prior["input_sha256"] and sha(y)==prior["output_sha256"][A],"encoder replay drift")
                for rows in SHAPES:
                    weights=weights_for(fmt,rows,k,pattern=="constant")
                    refs=[op.scalar_reference(fmt,w,y,n,batch,k,padded) for w,n in zip(weights,rows)]
                    singles=[driver.evaluate(separate,fmt,str(batch),w,y,n,batch,k,padded)[A]
                             for w,n in zip(weights,rows)]
                    rect=None
                    for mode in (("rectangular","packed","prefetch") if batch==1 else ("rectangular","packed")):
                        result=driver.fused(funcs,fmt,mode,weights,y,rows,batch,k,padded)
                        if mode=="rectangular":
                            rect=result
                        comparisons={VARIANTS[i]+"__"+VARIANTS[j]:
                            {p:mat.compare(x,z) for p,x,z in zip(PROJECTIONS,result[VARIANTS[i]],result[VARIANTS[j]])}
                            for i,j in PAIRS}
                        separate_comp={p:mat.compare(x,z) for p,x,z in zip(PROJECTIONS,result[A],singles)}
                        cross={v:{p:mat.compare(x,z) for p,x,z in zip(PROJECTIONS,result[v],rect[v])}
                               for v in VARIANTS}
                        reference={v:{p:op.reference_metrics(x,r) for p,x,r in zip(PROJECTIONS,result[v],refs)}
                                   for v in VARIANTS}
                        record=dict(format=fmt,batch=batch,k=k,rows=rows,pattern=pattern,mode=mode,
                            encoder_sha256=sha(y),weights_sha256=[sha(w) for w in weights],
                            output_sha256={v:[sha(x) for x in values] for v,values in result.items()},
                            comparisons=comparisons,separate=separate_comp,rectangular=cross,reference=reference)
                        report["cases"].append(record)
                        save()
                        print("CASE",fmt,batch,k,rows,pattern,mode,
                              json.dumps({label:sum(d["different_words"] for d in ds.values()) for label,ds in comparisons.items()}),
                              "separate_diff=",sum(d["different_words"] for d in separate_comp.values()),
                              "reference_exceeded=",sum(d["tolerance_exceeded"] for ds in reference.values() for d in ds.values()),flush=True)
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==168,"case count")
    def exact(i,j):
        return all(d["exact"] for c in cases for d in c["comparisons"][VARIANTS[i]+"__"+VARIANTS[j]].values())
    baseline=exact(0,1)
    ref_pass=all(d["tolerance_exceeded"]==0 for c in cases for ds in c["reference"].values() for d in ds.values())
    report.update(status="COMPLETE",baseline_exact=baseline,same_fast_exact=exact(2,3),
                  same_standard_exact=exact(1,4),kernel_math_effect=not exact(1,2),
                  scalar_reference_pass=ref_pass,
                  separate_exact=all(d["exact"] for c in cases for d in c["separate"].values()),
                  packed_rectangular_exact=all(d["exact"] for c in cases if c["mode"]=="packed"
                                              for ds in c["rectangular"].values() for d in ds.values()))
    save()
    for label,key in (("BASELINE_REPRODUCTION","baseline_exact"),("SAME_FAST","same_fast_exact"),
                      ("SAME_STANDARD","same_standard_exact"),("SEPARATE","separate_exact"),
                      ("PACKED_RECTANGULAR","packed_rectangular_exact")):
        print("DKR_R126_S3B2C5D1_"+label+"="+("EXACT" if report[key] else "DIVERGENCE"))
    print("DKR_R126_S3B2C5D1_KERNEL_MATH_EFFECT="+("OBSERVED" if report["kernel_math_effect"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5D1_SCALAR_REFERENCE="+("PASS" if ref_pass else "FAIL"))
    print("DKR_R126_S3B2C5D1_ORACLE=COMPLETE cases=168 encoder_policy_fixed=true model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline and ref_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
