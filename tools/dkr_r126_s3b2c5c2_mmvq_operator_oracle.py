#!/usr/bin/env python3
"""SM61 dense MMVQ Q4_K/Q6_K, fixed Q8_1 row input.
A/B/C/D/E: admitted, typed standard/fast, historical fast/standard.
Reuse hash-verified historical plain images from C.5C.1. Prefetch has a
separate historical translation unit. No encoder-policy change in C.5C.2.
"""
import argparse
import ctypes as C
import itertools
import json
import math
import os
import re
import shutil
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5a_mmq_encoder_oracle as mmq
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

FORMATS={"q4_k":8,"q6_k":10}
BATCHES=(1,2,8)
VARIANTS,PAIRS=glu.VARIANTS,glu.PAIRS
U64,I32,P=glu.U64,glu.I32,glu.P
require,sha=glu.require,glu.sha
PREFETCH="mistralrs-quant/kernels/mmvq_gguf/mmvq_prefetch.cu"
PREVIOUS_SHA="8bb23ca517251430f0e077cf70d776101bd046e5082733c2ad38c8e324748882"


def block(batch):
    return [32,8 if batch==1 else 4 if batch<=4 else 2,1]


def plain_name(fmt,batch,dt="f16"):
    return f"mmvq_gguf_{fmt}_{dt}_plain_cuda{batch}"


def prefetch_name(fmt,dt="f16"):
    return f"dkr_mmvq_{fmt}_{dt}_prefetch"


def typed_entries(ptx,fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"typed PTX target")
    expected={plain_name(fmt,b,dt):[64]*3+[32]*4
              for dt in ("f16","bf16","f32") for b in range(1,9)}
    expected.update({prefetch_name(fmt,dt):[64]*3+[32] for dt in ("f16","bf16","f32")})
    require(glu.entries(ptx)==expected,"typed MMVQ entry set/ABI mismatch")
    return {**{str(b):plain_name(fmt,b) for b in BATCHES},"prefetch":prefetch_name(fmt)}


def historical_plain(ptx,fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"historical PTX target")
    names={str(b):plain_name(fmt,b) for b in BATCHES}
    # The full historical image contains aggregate arguments for other ops.
    found=dict(re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S))
    for name in names.values():
        require(name in found and mat.param_sizes(found[name])==[8]*3+[4]*4,
                "historical plain ABI mismatch: "+name)
    return names


def historical_prefetch(ptx,fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
            re.search(r"\.address_size\s+64\b",ptx),"historical prefetch PTX target")
    require(fmt in FORMATS,"unknown prefetch format")
    # NVCC can emit internal-linkage template function-pointer encodings
    # which the host c++filt cannot demangle. Match the Itanium template
    # prefix directly: T=half, qk=256, qi=32, Weight, vdr=2/1.
    weight="block_"+fmt[:-1]+"K"
    dot="vec_dot_"+fmt[:-1]+"K_q8_1"
    vdr=2 if fmt=="q4_k" else 1
    prefix=re.compile(r"^_Z13mmvq_prefetchI(?:6__half|4half)Li256ELi32E"+
                      str(len(weight))+re.escape(weight)+r"Li"+str(vdr)+r"E")
    names=[]
    candidates=[]
    # PTX identifiers may also contain '$' and '.', not just word chars.
    for symbol,args in re.findall(r"\.entry\s+([A-Za-z_$][\w$.]*)\s*\(([^)]*)\)",ptx,re.S):
        if not symbol.startswith("_Z13mmvq_prefetchI"):
            continue
        candidates.append(symbol)
        match=prefix.match(symbol)
        if not match or dot not in symbol[match.end():]:
            continue
        require(mat.param_sizes(args)==[8,8,8,4],"historical prefetch ABI: "+symbol)
        names.append(symbol)
    require(len(names)==1,"historical prefetch F16 entry ambiguous: "+fmt+" "+
            repr(names)+"; direct candidates="+repr(candidates))
    return {"prefetch":names[0]}


def admitted(root):
    enc=row.admitted(root)
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    receipt=policy.load(root,rows,61)
    require(receipt is not None,"missing math receipt")
    policies=policy.validate(receipt,policy.image_pairs(rows),61)
    images={}
    for fmt in FORMATS:
        matched=set()
        for v in [*map(str,BATCHES),"prefetch"]:
            variant=v if v=="prefetch" else "b"+v
            key=(f"quant.gguf.mmvq.{fmt}.{variant}.v1",
                 f"cuda.gguf_mmvq.{fmt}.f16.{variant}.v1",61)
            path,r=records[key]
            expected=[
                dict(kind="tensor",name="weight",dtype="u8",rank=2,access="read",representation=f"gguf.{fmt}.packed.v1"),
                dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="read",representation="gguf.q8_1.row.v1"),
                dict(kind="tensor",name="output",dtype="f16",rank=2,access="write"),
                *[dict(kind="scalar",name=n,dtype="i32") for n in
                  (("columns",) if v=="prefetch" else ("columns","rows","stride_q8_blocks","stride_output"))]]
            require(r["entry"]==(prefetch_name(fmt) if v=="prefetch" else plain_name(fmt,int(v)))
                    and r["arguments"]==expected and r["block"]==block(1 if v=="prefetch" else int(v))
                    and r["shared_mem_bytes"]==0,"admitted MMVQ ABI")
            pair=(r["sha256"],r["cubin_sha256"])
            require(policies[pair]["math_policy"]==enc[2]["math_policy"],"unexpected MMVQ policy")
            matched.add((path.parent/r["artifact"],path.parent/r["cubin_artifact"],*pair))
        require(len(matched)==1,"one image per format expected")
        ptx,cubin,p_hash,c_hash=matched.pop()
        require(sha(ptx.read_bytes())==p_hash and sha(cubin.read_bytes())==c_hash,"image drift")
        images[fmt]=(cubin,typed_entries(ptx.read_text(),fmt),
                     dict(path=str(cubin),ptx_sha256=p_hash,cubin_sha256=c_hash,
                          math_policy=policies[(p_hash,c_hash)]["math_policy"]))
    return enc,images


def decode_block(fmt,b):
    # Scalar GGUF dequantization, independent of the GPU DP4A implementation.
    if fmt=="q4_k":
        d,m=struct.unpack_from("<2e",b)
        sc=b[4:16]
        qs=b[16:]
        result=[]
        for j in range(8):
            scale=sc[j]&63 if j<4 else (sc[j+4]&15)|((sc[j-4]>>6)<<4)
            minimum=sc[j+4]&63 if j<4 else (sc[j+4]>>4)|((sc[j]>>6)<<4)
            for i in range(32):
                q=(qs[(j//2)*32+i]>>(4*(j%2)))&15
                result.append(d*scale*q-m*minimum)
        return result
    ql,qh=b[:128],b[128:192]
    scales=struct.unpack_from("<16b",b,192)
    d=struct.unpack_from("<e",b,208)[0]
    result=[]
    for h in range(2):
        for j in range(4):
            for i in range(32):
                low=(ql[h*64+(j%2)*32+i]>>(4*(j//2)))&15
                high=(qh[h*32+i]>>(2*j))&3
                result.append(d*scales[h*8+j*2+i//16]*((low|(high<<4))-32))
    return result


def scalar_reference(fmt,w,y,n,batch,k,padded):
    size=mat.FORMATS[fmt][2]
    decoded=[]
    for i in range(n):
        base=i*(k//256)*size
        decoded.append([v for j in range(k//256)
                        for v in decode_block(fmt,w[base+j*size:base+(j+1)*size])])
    activations=[]
    for j in range(batch):
        values=[]
        for col in range(0,k,32):
            d,_,*q=row.fields(y,row.group_offset(j,col,padded))
            values.extend(d*x for x in q)
        activations.append(values)
    result=[]
    for x in activations:
        for weights in decoded:
            products=[a*b for a,b in zip(x,weights)]
            exact=math.fsum(products)
            # Diagnostic conservative FP32 accumulation allowance plus F16
            # rounding; not a formal error bound for arbitrary inputs.
            tolerance=1e-5*math.fsum(map(abs,products))+0.0005*abs(exact)+2**-23
            result.append((exact,tolerance))
    return result


def reference_metrics(data,ref):
    values=[v[0] for v in struct.iter_unpack("<e",data)]
    require(len(values)==len(ref) and all(map(math.isfinite,values)),"reference geometry/nonfinite")
    errors=[abs(v-r) for v,(r,_) in zip(values,ref)]
    exceed=sum(e>t for e,(_,t) in zip(errors,ref))
    return dict(elements=len(values),max_abs=max(errors),rmse=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                tolerance_exceeded=exceed)


class Driver(mat.Driver):
    def encode(self,func,source,batch,k,padded):
        size=batch*(padded//32)*36
        x=self.alloc(len(source))
        try:
            base=self.alloc(size+2*glu.GUARD)
            try:
                self.copy_in(x,source)
                result=self.repeated(func,(padded//256,batch,1),(256,1,1),0,
                                     [U64(x),U64(base+glu.GUARD),I32(k),I32(padded)],base,size)
                require(self.copy_out(x,len(source))==source,"encoder input changed")
                return result
            finally:
                self.call("cuMemFree_v2",base)
        finally:
            self.call("cuMemFree_v2",x)

    def evaluate(self,functions,fmt,variant,w,y,n,batch,k,padded):
        prefetch=variant=="prefetch"
        require(not prefetch or batch==1,"prefetch batch must be one")
        require(len(w)==n*(k//256)*mat.FORMATS[fmt][2] and
                len(y)==batch*(padded//32)*36,"input geometry")
        allocations=[]
        try:
            # Historical plain kernels read an extra row for odd N. Keep
            # typed buffers exact-sized; pad only the historical allocation.
            legacy_w=w+(bytes((k//256)*mat.FORMATS[fmt][2]) if n%2 and not prefetch else b"")
            for length in (len(w),len(legacy_w),len(y),n*batch*2+2*glu.GUARD):
                allocations.append(self.alloc(length))
            wt,wh,yp,base=allocations
            self.copy_in(wt,w);self.copy_in(wh,legacy_w);self.copy_in(yp,y)
            result={}
            for v,fs in functions.items():
                wp=wh if v.startswith(("D_","E_")) else wt
                args=[U64(wp),U64(yp),U64(base+glu.GUARD),I32(k)]
                if not prefetch:
                    args.extend([I32(n),I32(padded//32),I32(n)])
                result[v]=self.repeated(fs[variant],(n if prefetch else (n+1)//2,1,1),
                                       tuple(block(batch)),0,args,base,n*batch*2)
                require(self.copy_out(wt,len(w))==w and self.copy_out(wh,len(legacy_w))==legacy_w
                        and self.copy_out(yp,len(y))==y,"MMVQ input changed")
                mat.compare(result[v],result[v])
            return result
        finally:
            for ptr in reversed(allocations):
                self.call("cuMemFree_v2",ptr)


def self_test():
    for fmt in FORMATS:
        w=mat.packed_weights(fmt,1,256,True)
        require(decode_block(fmt,w)==[.125]*256,"known weight decode "+fmt)
        y=struct.pack("<2e32b",1/127,32,*([127]*32))*8
        ref=scalar_reference(fmt,w,y,1,1,256,256)
        require(abs(ref[0][0]-32)<.01,"known dot")
        require(reference_metrics(struct.pack("<e",32),ref)["tolerance_exceeded"]==0,"reference tolerance")
        require(reference_metrics(struct.pack("<e",64),ref)["tolerance_exceeded"]==1,"bad dot refused")
        require(len(decode_block(fmt,mat.packed_weights(fmt,1,256)))==256,"block decode")
    require(block(1)==[32,8,1] and block(2)==[32,4,1] and block(8)==[32,2,1],"geometry")
    # Synthetic PTX uses the native template prefix; no c++filt dependency.
    target=".version 8.0\n.target sm_61\n.address_size 64\n"
    params=".param .u64 w,.param .u64 x,.param .u64 y,.param .u32 k"
    def entry(symbol,parameters=params):
        return ".visible .entry "+symbol+"("+parameters+") {}\n"
    q4="_Z13mmvq_prefetchI6__halfLi256ELi32E10block_q4_KLi2EXadL_ZL17vec_dot_q4_K_q8_1PKvPK10block_q8_1RKiEEEvPKT2_S6_PT_i"
    q6="_Z13mmvq_prefetchI6__halfLi256ELi32E10block_q6_KLi1EXadL_ZL17vec_dot_q6_K_q8_1PKvPK10block_q8_1RKiEEEvPKT2_S6_PT_i"
    # Include other output types and projected kernels as distractors.
    distractors=entry(q4.replace("6__half","f",1))+entry(q4.replace("13mmvq_prefetch","23mmvq_prefetch_projected",1))
    ptx=target+entry(q4)+entry(q6)+distractors
    require(historical_prefetch(ptx,"q4_k")=={"prefetch":q4},"Q4_K prefetch symbol")
    require(historical_prefetch(ptx,"q6_k")=={"prefetch":q6},"Q6_K prefetch symbol")
    opaque=q4.replace("ZL17vec_dot","ZL30__nv$vec_dot",1)
    require(historical_prefetch(target+entry(opaque),"q4_k")=={"prefetch":opaque},
            "NVCC-style opaque identifier")
    for bad in (target+entry(q4.replace("Li2E","Li1E",1)),
                target+entry(q4.replace("vec_dot_q4_K","vec_dot_q6_K",1)),
                target+entry(q4,params.replace(".u64",".u32",1)),
                ptx+entry(opaque)):
        try:
            historical_prefetch(bad,"q4_k")
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid or ambiguous historical prefetch accepted")
    print("DKR_R126_S3B2C5C2_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--encoder-report",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(all(v is not None for v in (args.scope,args.encoder_report,args.output)),"missing arguments")
    for var in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS"):
        require(not os.environ.get(var),"external compiler flags refused: "+var)
    for tool in ("git","nvcc","ptxas","c++filt"):
        require(shutil.which(tool),"missing executable: "+tool)
    root=args.scope.resolve(strict=True)
    out=args.output.resolve()
    require(not out.is_relative_to(root) and not root.is_relative_to(out),"overlapping roots")
    previous_path=args.encoder_report.resolve(strict=True)
    raw=previous_path.read_bytes()
    require(sha(raw)==PREVIOUS_SHA,"C.5C.1 report digest mismatch")
    previous=json.loads(raw)
    require(previous["status"]=="COMPLETE" and previous["baseline_exact"] and
            previous["same_fast_exact"] and previous["same_standard_exact"],"C.5C.1 evidence incomplete")
    enc,admitted_images=admitted(root)
    require(previous["admitted"]==enc[2],"encoder admission changed")
    nvcc=glu.run(["nvcc","--version"]).decode()
    ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==previous["nvcc"] and ptxas==previous["ptxas"],"compiler drift")
    old_cases={c["case"]:c for c in previous["cases"]}
    # Original D/E full translation units also contain all plain symbols.
    historical_images={}
    for v in VARIANTS[3:]:
        ptx=previous_path.parent/(v+".ptx")
        cubin=previous_path.parent/(v+".cubin")
        info=previous["builds"][v]
        require(sha(ptx.read_bytes())==info["ptx_sha256"] and
                sha(cubin.read_bytes())==info["cubin_sha256"],"historical image drift")
        historical_images[v]=(ptx,cubin,info)
    print("DKR_R126_S3B2C5C2_ADMISSION=VERIFIED reused_historical_plain=2",flush=True)
    out.mkdir(parents=True,exist_ok=False)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    typed,historical=out/"typed",out/"historical"
    report=dict(schema="DKR-R126-S3B2C5C2-MMVQ-OPERATOR-V1",status="INCOMPLETE",
                scope_id=enc[2]["scope_id"],receipt_sha256=enc[2]["receipt_sha256"],
                encoder_report_sha256=PREVIOUS_SHA,encoder_admitted=enc[2],
                admitted={f:v[2] for f,v in admitted_images.items()},
                typed=row.export_sources(repo,typed,row.CURRENT,True),
                historical=row.export_sources(repo,historical,row.HISTORICAL,False),
                nvcc=nvcc,ptxas=ptxas,historical_binary_recovered=False,
                model_attribution=False,encoder_policy_fixed=True,cases=[],builds={},
                reused_historical={v:info for v,(_,_,info) in historical_images.items()})
    require(report["typed"]==previous["typed"] and report["historical"]==previous["historical"],
            "source evidence drift")
    raw=glu.run(["git","show",report["historical"]["revision"]+":"+PREFETCH],repo)
    (historical/PREFETCH).write_bytes(raw)
    report["historical"]["sources_sha256"][PREFETCH]=sha(raw)
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    log=out/"compile.log"
    common=glu.FLAGS+["-DALLOW_LEGACY_BF16"]
    def compile_one(tree,source,name,flags):
        print("BUILD",name,flush=True)
        ptx,cubin,info=glu.compile_image(out,tree/source,name,flags,log)
        report["builds"][name]=info
        save()
        return ptx,cubin
    prefetch_images={}
    for v,fast in ((VARIANTS[3],True),(VARIANTS[4],False)):
        prefetch_images[v]=compile_one(historical,PREFETCH,"prefetch_"+v,
            common+["--expt-extended-lambda"]+(["--use_fast_math"] if fast else []))
    images={}
    for fmt,image in FORMATS.items():
        images[fmt]={VARIANTS[0]:[admitted_images[fmt][:2]]}
        for v,fast in ((VARIANTS[1],False),(VARIANTS[2],True)):
            ptx,cubin=compile_one(typed,row.SOURCE,fmt+"_"+v,
                common+[f"-DDKR_GGUF_MMVQ_IMAGE={image}"]+mmq.math_flags(fast))
            images[fmt][v]=[(cubin,typed_entries(ptx.read_text(),fmt))]
        for v in VARIANTS[3:]:
            ptx,cubin,_=historical_images[v]
            pp,pc=prefetch_images[v]
            images[fmt][v]=[(cubin,historical_plain(ptx.read_text(),fmt)),
                            (pc,historical_prefetch(pp.read_text(),fmt))]
    driver=Driver()
    try:
        encoder=driver.load(*enc[:2])["row"]
        functions={}
        for fmt,variants in images.items():
            functions[fmt]={}
            for v,parts in variants.items():
                functions[fmt][v]={}
                for cubin,names in parts:
                    functions[fmt][v].update(driver.load(cubin,names))
        for fmt,batch,k,n in itertools.product(FORMATS,BATCHES,(512,768),(64,65)):
            padded=(k+511)//512*512
            for pattern in ("ordinary","constant"):
                source=row.inputs(batch,k,pattern)
                packed=driver.encode(encoder,source,batch,k,padded)
                old=old_cases[f"b{batch}-k{k}-{pattern}"]
                require(sha(source)==old["input_sha256"] and
                        sha(packed)==old["output_sha256"][VARIANTS[0]],"C.5C.1 buffer drift")
                weights=mat.packed_weights(fmt,n,k,pattern=="constant")
                ref=scalar_reference(fmt,weights,packed,n,batch,k,padded)
                plain=None
                for variant in ([str(batch),"prefetch"] if batch==1 else [str(batch)]):
                    result=driver.evaluate(functions[fmt],fmt,variant,weights,packed,n,batch,k,padded)
                    references={v:reference_metrics(data,ref) for v,data in result.items()}
                    comparisons={VARIANTS[i]+"__"+VARIANTS[j]:mat.compare(result[VARIANTS[i]],result[VARIANTS[j]])
                                 for i,j in PAIRS}
                    if variant=="prefetch":
                        cross={v:mat.compare(plain[v],result[v]) for v in VARIANTS}
                    else:
                        plain=result
                        cross=None
                    entry=dict(case=f"{fmt}-b{batch}-k{k}-n{n}-{pattern}-{variant}",
                               format=fmt,batch=batch,k=k,n=n,pattern=pattern,variant=variant,
                               input_sha256=sha(source),encoder_sha256=sha(packed),weights_sha256=sha(weights),
                               output_sha256={v:sha(d) for v,d in result.items()},
                               comparisons=comparisons,reference=references,plain_prefetch=cross)
                    report["cases"].append(entry)
                    save()
                    print("CASE",entry["case"],json.dumps({
                        v:d["different_words"] for v,d in comparisons.items()}),
                        "reference_exceeded=",sum(d["tolerance_exceeded"] for d in references.values()),flush=True)
    finally:
        driver.close()
    report["summary"]={}
    for fmt,kind in itertools.product(FORMATS,("plain","prefetch")):
        cases=[c for c in report["cases"] if c["format"]==fmt and
               (c["variant"]=="prefetch")== (kind=="prefetch")]
        summary={}
        for label in cases[0]["comparisons"]:
            values=[c["comparisons"][label] for c in cases]
            summary[label]=dict(cases=len(values),exact_cases=sum(v["exact"] for v in values),
                elements=sum(v["elements"] for v in values),different_words=sum(v["different_words"] for v in values),
                max_abs=max(v["max_abs"] for v in values),
                rmse=math.sqrt(math.fsum(v["rmse"]**2*v["elements"] for v in values)/sum(v["elements"] for v in values)))
        report["summary"][fmt+"_"+kind]=summary
        print("SUMMARY",fmt,kind,json.dumps(summary),flush=True)
    for v in VARIANTS:
        refs=[c["reference"][v] for c in report["cases"]]
        print("REFERENCE",v,json.dumps(dict(max_abs=max(r["max_abs"] for r in refs),
            tolerance_exceeded=sum(r["tolerance_exceeded"] for r in refs))))
    def exact(i,j):
        return all(c["comparisons"][VARIANTS[i]+"__"+VARIANTS[j]]["exact"] for c in report["cases"])
    baseline=exact(0,1)
    reference_pass=all(d["tolerance_exceeded"]==0 for c in report["cases"] for d in c["reference"].values())
    report.update(status="COMPLETE",baseline_exact=baseline,same_fast_exact=exact(2,3),
                  same_standard_exact=exact(1,4),kernel_math_effect=not exact(1,2),
                  scalar_reference_pass=reference_pass)
    save()
    for name,value in (("BASELINE_REPRODUCTION",baseline),("SAME_FAST",report["same_fast_exact"]),
                       ("SAME_STANDARD",report["same_standard_exact"])):
        print("DKR_R126_S3B2C5C2_"+name+"="+("EXACT" if value else "DIVERGENCE"))
    print("DKR_R126_S3B2C5C2_KERNEL_MATH_EFFECT="+("OBSERVED" if report["kernel_math_effect"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5C2_SCALAR_REFERENCE="+("PASS" if reference_pass else "FAIL"))
    print("DKR_R126_S3B2C5C2_ORACLE=COMPLETE cases=%d repeat_exact=true encoder_policy_fixed=true model_attribution=false"%len(report["cases"]))
    print("REPORT=",path)
    return 0 if baseline and reference_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
