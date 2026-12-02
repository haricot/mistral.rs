#!/usr/bin/env python3
"""SM61 Q4_K/Q6_K dense MMQ differential oracle; no production changes.

First hold packed weights and encoded activations fixed across A/B/C/D/E.
Then vary only the encoder, evaluating a 2x2 typed math-policy matrix.
Historical PTX is rebuilt from the original instance translation units.
The historical cooperative tail loads are given explicit zero overread space.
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
import dkr_r126_s3b2c5a_mmq_encoder_oracle as encoder
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools
from dkr_r126_gguf_mmq_plan import shared

FORMATS = {"q4_k": (8, 12, 144, "ds4"), "q6_k": (10, 14, 210, "d4")}
TILES = (24, 40)
VARIANTS = glu.VARIANTS
PAIRS = glu.PAIRS
U64, I32, P = glu.U64, glu.I32, glu.P
require, sha = glu.require, glu.sha
GUARD = glu.GUARD
# Legacy load rounds each 144-byte column tile to a full 256-thread load.
# Max tile 40: 5760 bytes rounded to 6144. Reserve a larger bounded tail.
OVERREAD = 8192


def div_up(a, b):
    return (a+b-1)//b


class UInt3(C.Structure):
    _fields_ = [("x", C.c_uint32), ("y", C.c_uint32), ("z", C.c_uint32)]


def fastdiv(d):
    require(0 < d < 2**31, "invalid divisor")
    shift = (d-1).bit_length()
    mp = ((2**32)*((1<<shift)-d)//d+1)&0xffffffff
    return UInt3(mp, shift, d)


def historical_args(w, y, dst, n, batch, k, tile):
    # Exact mul_mat_q signature, conventional (non Stream-K) dense branch.
    blocks = k//256
    one = lambda: fastdiv(1)
    return [U64(w), U64(y), U64(0), U64(0), U64(dst), U64(0),
            fastdiv(blocks), I32(n), I32(batch), I32(blocks),
            I32(batch), I32(n), one(), one(), I32(0), I32(0), I32(0),
            one(), one(), I32(0), I32(0), I32(0), I32(1),
            fastdiv(div_up(batch,tile))]


def param_sizes(params):
    sizes = []
    for arg in params.split(",") if params.strip() else []:
        m = re.search(r"\.param\s+(?:\.align\s+(\d+)\s+)?\.[usbf](8|16|32|64)\b\s+\w+(?:\[(\d+)\])?", arg)
        require(m is not None, "unrecognized PTX param: "+arg)
        align,bits,count = m.groups()
        if count:
            require(align=="4" and bits=="8" and count=="12", "unexpected aggregate ABI")
        sizes.append(int(bits)//8*int(count or 1))
    return sizes


def historical_entries(ptx, fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx)
            and re.search(r"\.address_size\s+64\b",ptx),"historical PTX target")
    found = {}
    for symbol,args in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S):
        if "mul_mat_q" not in symbol or "fixup" in symbol:
            continue
        name = glu.run(["c++filt",symbol]).decode().strip()
        match = re.search(r"\bmul_mat_q<\s*\(ggml_type\)(\d+),\s*(\d+),\s*(true|false)\s*>",name)
        if not match:
            continue
        kind,tile,tail = match.groups()
        if int(kind)!=FORMATS[fmt][1] or int(tile) not in TILES:
            continue
        key = (int(tile),"tail" if tail=="true" else "full")
        require(key not in found,"duplicate historical entry")
        expected = [C.sizeof(a) for a in historical_args(1,2,3,65,17,512,int(tile))]
        require(param_sizes(args)==expected,"historical ABI mismatch: "+name)
        found[key]=symbol
    require(set(found)==set(itertools.product(TILES,("full","tail"))),
            "historical entries not located: "+fmt+" "+str(found))
    return found


def typed_entries(ptx, fmt):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx)
            and re.search(r"\.address_size\s+64\b",ptx),"typed PTX target")
    found=glu.entries(ptx)
    names={}
    for tile,bounds in itertools.product(TILES,("full","tail")):
        name=f"dkr_mmq_{fmt}_f16_x{tile}_{bounds}"
        require(found.get(name)==[64,64,64,32,32,32],"typed ABI mismatch: "+name)
        names[tile,bounds]=name
    return names


def admitted(root):
    enc_path,enc_names,enc_info=encoder.admitted(root)
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    doc=policy.load(root,rows,61)
    require(doc is not None,"missing math receipt")
    policies=policy.validate(doc,policy.image_pairs(rows),61)
    images={}
    for fmt,(_,_,_,layout) in FORMATS.items():
        matched=set()
        for tile,bounds in itertools.product(TILES,("full","tail")):
            key=(f"quant.gguf.mmq.{fmt}.x{tile}.{bounds}.v1",
                 f"cuda.gguf_mmq.{fmt}.f16.x{tile}.{bounds}.v1",61)
            path,row=records[key]
            expected=[
                dict(kind="tensor",name="weight",dtype="u8",rank=2,access="read",representation=f"gguf.{fmt}.packed.v1"),
                dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="read",representation=f"gguf.q8_1.mmq.{layout}.v1"),
                dict(kind="tensor",name="output",dtype="f16",rank=2,access="write"),
                *[dict(kind="scalar",name=n,dtype="i32") for n in ("rows","batch","blocks_k")]]
            require(row["entry"]==f"dkr_mmq_{fmt}_f16_x{tile}_{bounds}" and
                    row["arguments"]==expected and row["block"]==[32,8,1] and
                    row["shared_mem_bytes"]==shared(fmt,tile)<=48*1024,"admitted MMQ ABI")
            pair=(row["sha256"],row["cubin_sha256"])
            require(policies[pair]["math_policy"]==enc_info["math_policy"],"unexpected MMQ policy")
            matched.add((path.parent/row["artifact"],path.parent/row["cubin_artifact"],*pair))
        require(len(matched)==1,"expected one image per weight format")
        ptx,cubin,p_hash,c_hash=matched.pop()
        require(sha(ptx.read_bytes())==p_hash and sha(cubin.read_bytes())==c_hash,"image drift")
        images[fmt]=(cubin,typed_entries(ptx.read_text(),fmt),
                     dict(path=str(cubin),ptx_sha256=p_hash,cubin_sha256=c_hash,
                          math_policy=policies[(p_hash,c_hash)]["math_policy"]))
    return (enc_path,enc_names,enc_info),images


def packed_weights(fmt,n,k,known=False):
    """Valid finite synthetic GGUF blocks; no quantizer dependency."""
    rng=random.Random(0x1265B00+n*13+k+FORMATS[fmt][1])
    out=bytearray()
    for _ in range(n*(k//256)):
        if fmt=="q4_k":
            # Q4_K dm, 12 packed six-bit scales/minima, 128 nibble bytes.
            if known:
                out.extend(struct.pack("<2e",0.125,0))
                out.extend(bytes([1]*4+[0]*4+[1]*4))
                out.extend(bytes([0x11])*128)
            else:
                out.extend(struct.pack("<2e",rng.uniform(.001,.008),rng.uniform(.001,.008)))
                out.extend(rng.randbytes(12))
                out.extend(rng.randbytes(128))
        else:
            # Q6_K low/high bits, 16 signed scales, fp16 superblock scale.
            if known:
                out.extend(bytes([0x11])*128+bytes([0xAA])*64+bytes([1])*16)
                out.extend(struct.pack("<e",0.125))
            else:
                out.extend(rng.randbytes(192))
                out.extend(struct.pack("<16b",*(rng.randrange(-32,33) for _ in range(16))))
                out.extend(struct.pack("<e",rng.uniform(.001,.008)))
    require(len(out)==n*(k//256)*FORMATS[fmt][2],"packed weight length")
    return bytes(out)


def compare(a,b):
    require(len(a)==len(b) and len(a)%2==0 and len(a)>0,"output length")
    x=[v[0] for v in struct.iter_unpack("<e",a)]
    y=[v[0] for v in struct.iter_unpack("<e",b)]
    require(all(map(math.isfinite,x)) and all(map(math.isfinite,y)),"nonfinite output")
    delta=[abs(u-v) for u,v in zip(x,y)]
    nx=math.fsum(u*u for u in x)
    ny=math.fsum(v*v for v in y)
    cosine=math.fsum(u*v for u,v in zip(x,y))/math.sqrt(nx*ny) if nx and ny else None
    return dict(exact=a==b,elements=len(x),different_words=sum(
        a[i:i+2]!=b[i:i+2] for i in range(0,len(a),2)),
        numeric_differences=sum(d!=0 for d in delta),max_abs=max(delta),
        rmse=math.sqrt(math.fsum(d*d for d in delta)/len(delta)),cosine=cosine)


class Driver(encoder.Driver):
    def repeated(self,func,grid,block,smem,args,base,size):
        outputs=[]
        for fill in (0xA5,0x5A):
            self.call("cuMemsetD8_v2",base,fill,size+2*GUARD)
            ptrs=(P*len(args))(*(C.addressof(a) for a in args))
            self.call("cuLaunchKernel",func,*grid,*block,smem,None,ptrs,None)
            self.call("cuCtxSynchronize")
            data=self.copy_out(base,size+2*GUARD)
            guard=bytes([fill])*GUARD
            require(data[:GUARD]==data[-GUARD:]==guard,"output guard corruption")
            outputs.append(data[GUARD:-GUARD])
        require(outputs[0]==outputs[1],"nonrepeatable or unwritten output")
        return outputs[0]

    def encode_pair(self,functions,layout,source,batch,k):
        padded=div_up(k,512)*512
        size=batch*(padded//128)*144
        x=self.alloc(len(source))
        try:
            base=self.alloc(size+2*GUARD)
            try:
                self.copy_in(x,source)
                results={}
                for label,fs in functions.items():
                    args=encoder.launch_args("A_admitted",x,base+GUARD,k,padded,batch)
                    results[label]=self.repeated(fs[layout],(batch,padded//512,1),
                                                  (128,1,1),0,args,base,size)
                    require(self.copy_out(x,len(source))==source,"encoder input changed")
                return results,padded
            finally:
                self.call("cuMemFree_v2",base)
        finally:
            self.call("cuMemFree_v2",x)

    def evaluate_mmq(self,functions,fmt,tile,n,batch,k,weights,packed):
        bounds="full" if n%64==0 else "tail"
        require(len(weights)==n*(k//256)*FORMATS[fmt][2],"weight geometry")
        require(all(len(y)==batch*(div_up(k,512)*512//128)*144 for y in packed.values()),"activation geometry")
        size=n*batch*2
        allocations=[]
        try:
            for length in (len(weights),len(packed["standard"])+OVERREAD,size+2*GUARD):
                allocations.append(self.alloc(length))
            w,y,base=allocations
            self.copy_in(w,weights)
            result={}
            # A/B/C/D/E on identical standard buffer. A/C/D on fast buffer.
            # A and C form a 2x2 encoder/kernel policy experiment.
            for label in ("standard","fast"):
                physical=packed[label]+bytes(OVERREAD)
                self.copy_in(y,physical)
                selected=VARIANTS if label=="standard" else (VARIANTS[0],VARIANTS[2],VARIANTS[3])
                for variant in selected:
                    if variant.startswith(("D_","E_")):
                        args=historical_args(w,y,base+GUARD,n,batch,k,tile)
                    else:
                        args=[U64(w),U64(y),U64(base+GUARD),I32(n),I32(batch),I32(k//256)]
                    key=(tile,bounds)
                    name=variant+"_"+label
                    result[name]=self.repeated(functions[variant][key],
                        (div_up(n,64),div_up(batch,tile),1),(32,8,1),
                        shared(fmt,tile),args,base,size)
                    require(self.copy_out(w,len(weights))==weights and
                            self.copy_out(y,len(physical))==physical,"MMQ input changed")
                    require(compare(result[name],result[name])["exact"],"output check")
            return result
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def self_test():
    require(C.sizeof(UInt3)==12 and C.alignment(UInt3)==4,"uint3 layout")
    for d in (1,2,3,4,17,76):
        p=fastdiv(d)
        for n in range(300):
            require((((n*p.x)>>32)+n)>>p.y==n//d,"fastdiv")
    args=historical_args(1,2,3,65,17,768,24)
    require(len(args)==24,"historical param count")
    require([C.sizeof(a) for a in args]==[8]*6+[12]+[4]*5+[12]*2+[4]*3+[12]*2+[4]*4+[12],
            "historical ABI widths")
    require(param_sizes(".param .u64 p,.param .align 4 .b8 a[12],.param .u32 n")==[8,12,4],
            "aggregate parser")
    for fmt in FORMATS:
        require(packed_weights(fmt,65,512)==packed_weights(fmt,65,512),"weight reproducibility")
        require(len(packed_weights(fmt,1,256,True))==FORMATS[fmt][2],"known block")
        for tile in TILES:
            require(shared(fmt,tile)<=48*1024,"shared memory budget")
    a=struct.pack("<2e",1,2);b=struct.pack("<2e",1,3)
    require(compare(a,a)["exact"] and compare(a,b)["max_abs"]==1 and
            compare(a,b)["different_words"]==1,"comparison fixture")
    print("DKR_R126_S3B2C5B_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--encoder-report",type=Path,required=False)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(all(v is not None for v in (args.scope,args.output,args.encoder_report)),
            "--scope --encoder-report --output required")
    for var in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS"):
        require(not os.environ.get(var),"external compiler flags refused: "+var)
    for tool in ("git","nvcc","ptxas","c++filt"):
        require(shutil.which(tool),"missing executable: "+tool)
    root=args.scope.resolve(strict=True)
    out=args.output.resolve()
    require(not out.is_relative_to(root) and not root.is_relative_to(out),"overlapping roots")
    previous=json.loads(args.encoder_report.read_text())
    require(previous["schema"]=="DKR-R126-S3B2C5A-MMQ-ENCODER-V1" and
            previous["status"]=="COMPLETE" and previous["baseline_exact"] and
            previous["admitted"]["scope_id"]==encoder.SCOPE_ID,"encoder evidence mismatch")
    old_cases={c["case"]:c for c in previous["cases"]}
    enc,admitted_images=admitted(root)
    require(previous["admitted"]["cubin_sha256"]==enc[2]["cubin_sha256"],"encoder identity changed")
    print("DKR_R126_S3B2C5B_ADMISSION=VERIFIED formats=2 tiles=2",flush=True)
    out.mkdir(parents=True,exist_ok=False)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    typed,historical=out/"typed",out/"historical"
    report=dict(schema="DKR-R126-S3B2C5B-MMQ-OPERATOR-V1",status="INCOMPLETE",
                scope_id=encoder.SCOPE_ID,receipt_sha256=encoder.RECEIPT_SHA,
                encoder_report_sha256=sha(args.encoder_report.read_bytes()),
                encoder_admitted=enc[2],admitted={f:v[2] for f,v in admitted_images.items()},
                typed=encoder.export_typed(repo,typed),
                historical=glu.export_source(repo,historical,encoder.HISTORICAL,False),
                nvcc=glu.run(["nvcc","--version"]).decode(),
                ptxas=glu.run(["ptxas","--version"]).decode(),
                historical_binary_recovered=False,model_attribution=False,
                historical_tail_allocation_bytes=OVERREAD,cases=[],builds={})
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for fmt in FORMATS:
        rel=glu.KERNEL_DIR+f"/mmq_instance_{fmt}.cu"
        data=glu.run(["git","show",report["historical"]["revision"]+":"+rel],repo)
        (historical/rel).write_bytes(data)
        report["historical"]["sources_sha256"][rel]=sha(data)
    save()
    log=out/"compile.log"
    def compile_one(tree,source,name,flags,parse):
        print("BUILD",name,flush=True)
        ptx,cubin,info=glu.compile_image(out,tree/source,name,flags,log)
        names=parse(ptx.read_text())
        report["builds"][name]=dict(info,entries={str(k):v for k,v in names.items()})
        save()
        return cubin,names
    def typed_flags(image,fast):
        return glu.FLAGS+["-DALLOW_LEGACY_BF16",f"-DDKR_GGUF_MMQ_IMAGE={image}"]+encoder.math_flags(fast)
    enc_fast=compile_one(typed,encoder.SOURCE,"encoder_fast",typed_flags(11,True),encoder.typed_entries)
    images={}
    for fmt,(image,_,_,_) in FORMATS.items():
        images[fmt]={VARIANTS[0]:admitted_images[fmt][:2]}
        for v,fast in ((VARIANTS[1],False),(VARIANTS[2],True)):
            images[fmt][v]=compile_one(typed,encoder.SOURCE,fmt+"_"+v,
                                      typed_flags(image,fast),lambda p:typed_entries(p,fmt))
        for v,fast in ((VARIANTS[3],True),(VARIANTS[4],False)):
            flags=glu.FLAGS+["--expt-extended-lambda"]+(["--use_fast_math"] if fast else [])
            images[fmt][v]=compile_one(historical,glu.KERNEL_DIR+f"/mmq_instance_{fmt}.cu",
                                       fmt+"_"+v,flags,lambda p:historical_entries(p,fmt))
    driver=Driver()
    try:
        enc_functions={"standard":driver.load(*enc[:2]),"fast":driver.load(*enc_fast)}
        functions={fmt:{v:driver.load(*pair) for v,pair in fs.items()} for fmt,fs in images.items()}
        # Positive sanity check: every packed weight represents exactly 1/8.
        for fmt,(_,_,_,layout) in FORMATS.items():
            n,batch,k,tile=64,17,512,24
            buffers,_=driver.encode_pair(enc_functions,layout,struct.pack("<e",1)*batch*k,batch,k)
            actual=driver.evaluate_mmq(functions[fmt],fmt,tile,n,batch,k,
                                      packed_weights(fmt,n,k,True),buffers)
            for label,data in actual.items():
                values=[v[0] for v in struct.iter_unpack("<e",data)]
                require(max(abs(v-k/8) for v in values)<=0.125,"known dot product failed: "+fmt+" "+label)
            print("KNOWN_DOT",fmt,"PASS",flush=True)
        for fmt,(_,_,_,layout) in FORMATS.items():
            for batch,k in itertools.product((17,76),(512,768)):
                name=f"b{batch}-k{k}-{layout}-ordinary"
                source=encoder.inputs(batch,k,"ordinary")
                buffers,padded=driver.encode_pair(enc_functions,layout,source,batch,k)
                old=old_cases[name]
                require(old["input_sha256"]==sha(source) and
                        old["output_sha256"][VARIANTS[0]]==sha(buffers["standard"]) and
                        old["output_sha256"][VARIANTS[2]]==sha(buffers["fast"]),
                        "encoder output differs from C.5A evidence")
                for n,tile in itertools.product((64,65),TILES):
                    weights=packed_weights(fmt,n,k)
                    result=driver.evaluate_mmq(functions[fmt],fmt,tile,n,batch,k,weights,buffers)
                    row=dict(case=f"{fmt}-b{batch}-k{k}-n{n}-x{tile}",
                             format=fmt,batch=batch,k=k,n=n,tile=tile,padded=padded,
                             shared_bytes=shared(fmt,tile),encoder_case=name,
                             weights_sha256=sha(weights),encoder_sha256={v:sha(d) for v,d in buffers.items()},
                             output_sha256={v:sha(d) for v,d in result.items()},comparisons={})
                    comp=row["comparisons"]
                    for i,j in PAIRS:
                        a,b=VARIANTS[i],VARIANTS[j]
                        comp[a+"__"+b]=compare(result[a+"_standard"],result[b+"_standard"])
                    for v in (VARIANTS[0],VARIANTS[2],VARIANTS[3]):
                        comp["encoder_only__"+v]=compare(result[v+"_standard"],result[v+"_fast"])
                    comp["kernel_policy_on_fast"]=compare(result[VARIANTS[0]+"_fast"],result[VARIANTS[2]+"_fast"])
                    comp["historical_fast_on_fast"]=compare(result[VARIANTS[2]+"_fast"],result[VARIANTS[3]+"_fast"])
                    comp["combined_policy"]=compare(result[VARIANTS[0]+"_standard"],result[VARIANTS[2]+"_fast"])
                    report["cases"].append(row)
                    save()
                    print("CASE",row["case"],json.dumps({v:{"different_words":d["different_words"],
                         "max_abs":d["max_abs"]} for v,d in comp.items()}),flush=True)
    finally:
        driver.close()
    report["summary"]={}
    for fmt in FORMATS:
        rows=[c for c in report["cases"] if c["format"]==fmt]
        summary={}
        for label in rows[0]["comparisons"]:
            values=[r["comparisons"][label] for r in rows]
            summary[label]=dict(cases=len(values),exact_cases=sum(v["exact"] for v in values),
                elements=sum(v["elements"] for v in values),
                different_words=sum(v["different_words"] for v in values),
                max_abs=max(v["max_abs"] for v in values),
                rmse=math.sqrt(math.fsum(v["rmse"]**2*v["elements"] for v in values)/
                               sum(v["elements"] for v in values)),
                min_cosine=min((v["cosine"] for v in values if v["cosine"] is not None),default=None))
        report["summary"][fmt]=summary
        for label,value in summary.items():
            print("SUMMARY",fmt,label,json.dumps(value),flush=True)
    def exact(label):
        return all(c["comparisons"][label]["exact"] for c in report["cases"])
    baseline=exact(VARIANTS[0]+"__"+VARIANTS[1])
    report.update(status="COMPLETE",baseline_exact=baseline,known_dot_pass=True,
                  same_fast_exact=exact(VARIANTS[2]+"__"+VARIANTS[3]),
                  same_standard_exact=exact(VARIANTS[1]+"__"+VARIANTS[4]),
                  kernel_math_effect=not exact(VARIANTS[1]+"__"+VARIANTS[2]),
                  encoder_effect=not exact("encoder_only__"+VARIANTS[0]))
    save()
    for name,value in (("BASELINE_REPRODUCTION",baseline),("SAME_FAST",report["same_fast_exact"]),
                       ("SAME_STANDARD",report["same_standard_exact"])):
        print("DKR_R126_S3B2C5B_"+name+"="+("EXACT" if value else "DIVERGENCE"))
    for name,value in (("KERNEL_MATH_EFFECT",report["kernel_math_effect"]),
                       ("ENCODER_PROPAGATION",report["encoder_effect"])):
        print("DKR_R126_S3B2C5B_"+name+"="+("OBSERVED" if value else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5B_ORACLE=COMPLETE cases=32 repeat_exact=true known_dot=true model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline else 1


if __name__=="__main__":
    raise SystemExit(main())
