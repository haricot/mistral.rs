#!/usr/bin/env python3
"""MMQ Q8_1 plain F16 encoder differential oracle, SM61, D4/DS4.

Compare the newly admitted CUBIN with standard/fast reconstructions of the
typed and historical sources. Zero and padding behavior is accounted for
separately because the typed source explicitly guards zero maxima.
No catalogue or production dispatch mutation. Historical binaries are rebuilt.
"""
import argparse
import ctypes as C
import itertools
import json
import os
import random
import re
import shutil
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

CURRENT = "70bed113451f2013f97f01fcfb64ebf9e9b3372e"
HISTORICAL = glu.HISTORICAL
SCOPE_ID = "01fe5c2ea6602dd2c4d66f248acffeae20ebc0d387be21fab437e251f9aa9cd7"
RECEIPT_SHA = "1bb94fa2c828f3016220b107b7bbfc7ab145e0eb77eb7f1b09b1f5aa7b945f37"
SOURCE = "kernel-packages/cuda/gguf-mmq/gguf_mmq.cu"
LAYOUTS = ("d4", "ds4")
VARIANTS, PAIRS = glu.VARIANTS, glu.PAIRS
U64, I64, I32, P = glu.U64, glu.I64, glu.I32, glu.P
require, sha = glu.require, glu.sha


def math_flags(fast):
    return (["--use_fast_math"] if fast else []) + [
        "--fmad=true", "--ftz=" + str(fast).lower(),
        "--prec-div=" + str(not fast).lower(),
        "--prec-sqrt=" + str(not fast).lower(),
    ]


def typed_entries(ptx):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)", ptx)
            and re.search(r"\.address_size\s+64\b", ptx), "typed PTX target/address mismatch")
    found = glu.entries(ptx)
    expected = {"dkr_mmq_encode_" + layout + "_" + dt: [64,64,32,32,32]
                for layout in ("d4","ds4","d2s6") for dt in ("f16","bf16","f32")}
    require(found == expected, "typed encoder image 11 ABI/entry set mismatch")
    return {layout: "dkr_mmq_encode_" + layout + "_f16" for layout in LAYOUTS}


def historical_entries(ptx):
    require(re.search(r"\.target\s+sm_61(?:[\s,]|$)", ptx), "historical PTX target mismatch")
    names = {}
    for name, widths in glu.entries(ptx).items():
        if "quantize_mmq_q8_1" not in name:
            continue
        demangled = glu.run(["c++filt", name]).decode().strip()
        match = re.search(
            r"\bquantize_mmq_q8_1<\s*(?:__half|half)\s*,\s*"
            r"\(mmq_q8_1_ds_layout\)([01])\s*>", demangled)
        if not match:
            continue
        layout = LAYOUTS[int(match.group(1))]
        require(layout not in names and widths == [64]*8+[32,32],
                "historical F16 encoder ABI mismatch: " + demangled)
        names[layout] = name
    require(set(names) == set(LAYOUTS), "historical F16 encoder entries not located")
    return names


def expected_args(layout):
    return [
        dict(kind="tensor",name="input",dtype="f16",rank=2,access="read"),
        dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="write",
             representation="gguf.q8_1.mmq."+layout+".v1"),
        *[dict(kind="scalar",name=n,dtype="i32") for n in
          ("columns","padded_columns","batch")],
    ]


def admitted(root):
    root, records, manifests = scope_tools.inventory(root)
    rows = [r for _,r in records.values()]
    receipt = scope_tools.decode(scope_tools.read(root/scope_tools.SCOPE_FILENAME, 4096))
    grouped = {}
    for key,(path,_) in records.items():
        grouped.setdefault(path,set()).add(key)
    require(receipt == scope_tools.scope_receipt(grouped,manifests,61)
            and receipt["scope_id"] == SCOPE_ID and receipt["profile_count"] == 2819,
            "admitted scope identity mismatch")
    raw = scope_tools.read(root/policy.FILENAME, policy.MAX_BYTES)
    require(sha(raw)==RECEIPT_SHA, "math receipt identity mismatch")
    doc = policy.load(root,rows,61)
    require(doc is not None, "missing math policy")
    policies = policy.validate(doc,policy.image_pairs(rows),61)
    policy.verify_files(root,records)
    images = set()
    for layout in LAYOUTS:
        key = ("quant.gguf.q8_1.mmq."+layout+".encode.v1",
               "cuda.gguf_mmq_encode."+layout+".f16.v1",61)
        path,row = records[key]
        require(row["entry"]=="dkr_mmq_encode_"+layout+"_f16"
                and row["block"]==[128,1,1] and row["shared_mem_bytes"]==0
                and row["arguments"]==expected_args(layout), "admitted ABI mismatch")
        pair = (row["sha256"],row["cubin_sha256"])
        require(policies[pair]["math_policy"] == dict(
            fast_math=False,fmad=True,ftz=False,prec_div=True,prec_sqrt=True),
            "admitted encoder must use standard math")
        images.add((path.parent/row["artifact"],path.parent/row["cubin_artifact"],*pair))
    require(len(images)==1,"expected common D4/DS4 image")
    ptx,cubin,ptx_sha,cubin_sha = images.pop()
    require(sha(ptx.read_bytes())==ptx_sha and sha(cubin.read_bytes())==cubin_sha,
            "admitted image drift")
    return cubin,typed_entries(ptx.read_text()),dict(
        scope_id=SCOPE_ID,receipt_sha256=RECEIPT_SHA,ptx_sha256=ptx_sha,
        cubin_sha256=cubin_sha,path=str(cubin),math_policy=policies[(ptx_sha,cubin_sha)]["math_policy"])


def export_typed(repo,root):
    info=glu.export_source(repo,root,CURRENT,False)
    data=glu.run(["git","show",info["revision"]+":"+SOURCE],repo)
    dest=root/SOURCE
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(data)
    info["sources_sha256"][SOURCE]=sha(data)
    return info


def inputs(batch,k,pattern):
    rng=random.Random(0x1265A00+17*batch+k)
    data=bytearray()
    for row in range(batch):
        for col in range(k):
            if pattern=="threshold":
                q=rng.randrange(127)
                x=1.0 if col%32==0 else (q+0.5)/127
                bits=struct.unpack("<H",struct.pack("<e",x))[0]
                if col%32:
                    bits+=rng.choice((-1,0,1))
                x=struct.unpack("<e",struct.pack("<H",bits))[0]
                x*=rng.choice((-1,1))
            elif pattern=="zero" and (col//32+row)%7==0:
                x=0.0
            else:
                x=rng.uniform(-5,5)
            data.extend(struct.pack("<e",x))
    return bytes(data)


def launch_args(variant,x,y,k,padded,batch):
    if variant.startswith(("D_","E_")):
        return [U64(x),U64(0),U64(y),I64(k),I64(k),I64(0),I64(0),
                I64(padded),I32(batch),I32(1)]
    return [U64(x),U64(y),I32(k),I32(padded),I32(batch)]


class Driver(glu.Driver):
    def evaluate_plain(self,functions,layout,source,k,batch,padded):
        require(len(source)==batch*k*2 and k%32==0 and padded>=k and padded%512==0,
                "invalid test geometry")
        require(len(functions)==len(VARIANTS),"missing variant")
        size=batch*(padded//128)*144
        allocations=[]
        try:
            for n in (len(source),size+2*glu.GUARD):
                allocations.append(self.alloc(n))
            x,base=allocations
            y=base+glu.GUARD
            self.copy_in(x,source)
            results={}
            for variant,fs in zip(VARIANTS,functions):
                outputs=[]
                for fill in (0xA5,0x5A):
                    self.call("cuMemsetD8_v2",base,fill,size+2*glu.GUARD)
                    args=launch_args(variant,x,y,k,padded,batch)
                    ptrs=(P*len(args))(*(C.addressof(a) for a in args))
                    self.call("cuLaunchKernel",fs[layout],batch,padded//512,1,
                              128,1,1,0,None,ptrs,None)
                    self.call("cuCtxSynchronize")
                    data=self.copy_out(base,size+2*glu.GUARD)
                    guard=bytes([fill])*glu.GUARD
                    require(data[:glu.GUARD]==data[-glu.GUARD:]==guard,
                            "output guard corruption: "+variant)
                    outputs.append(data[glu.GUARD:-glu.GUARD])
                    require(self.copy_out(x,len(source))==source,"input changed: "+variant)
                require(outputs[0]==outputs[1],"nondeterministic/unwritten output: "+variant)
                results[variant]=outputs[0]
            return results
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def check_typed_zero(data,batch,k,padded,layout,pattern):
    # For DS4 the scale and sum are both zero (allow either sign of zero).
    # In both layouts the int8 payload must be entirely zero.
    for plane in range(padded//128):
        for row in range(batch):
            offset=(plane*batch+row)*144
            for group in range(4):
                col=plane*128+group*32
                if col<k and not (pattern=="zero" and (col//32+row)%7==0):
                    continue
                m=offset+4*group
                q=offset+16+32*group
                scales=struct.unpack_from("<f" if layout=="d4" else "<2e",data,m)
                require(all(s==0 for s in scales) and data[q:q+32]==bytes(32),
                        "typed zero/padding group is not zero")


def summarize(cases):
    summary={}
    for layout in LAYOUTS:
        summary[layout]={}
        for i,j in PAIRS:
            label=VARIANTS[i]+"__"+VARIANTS[j]
            regions={}
            for region in ("data","padding","zero"):
                rows=[c["comparisons"][label]["regions"][region]
                      for c in cases if c["layout"]==layout]
                regions[region]={key:sum(r[key] for r in rows) for key in
                    ("groups","different_groups","scale_words","sum_words","q_values")}
                regions[region]["max_q_delta"]=max(r["max_q_delta"] for r in rows)
            summary[layout][label]=regions
    return summary


def self_test():
    glu.self_test()
    synthetic=".version 8.0\n.target sm_61\n.address_size 64\n"
    for layout in ("d4","ds4","d2s6"):
        for dt in ("f16","bf16","f32"):
            synthetic+=".visible .entry dkr_mmq_encode_"+layout+"_"+dt+"("
            synthetic+=",".join(".param .b%d a%d"%(w,i)
                                for i,w in enumerate([64,64,32,32,32]))+") {}\n"
    require(set(typed_entries(synthetic))==set(LAYOUTS),"typed entry test")
    try:
        typed_entries(synthetic.replace(".b64",".b32",1))
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad ABI accepted")
    require([a.value for a in launch_args("A_admitted",16,32,768,1024,17)]
            ==[16,32,768,1024,17],"typed arguments")
    require([a.value for a in launch_args("D_historical_fast",16,32,768,1024,17)]
            ==[16,0,32,768,768,0,0,1024,17,1],"historical arguments")
    require(inputs(17,768,"threshold")==inputs(17,768,"threshold"),"determinism")
    require(inputs(1,512,"zero")[:64]==bytes(64),"zero fixture")
    require(math_flags(False)==["--fmad=true","--ftz=false","--prec-div=true","--prec-sqrt=true"],
            "standard flags")
    require(math_flags(True)[0]=="--use_fast_math","fast flags")
    check_typed_zero(bytes(576),1,256,512,"ds4","ordinary")
    bad=bytearray(576);bad[2*144+16]=1
    try:
        check_typed_zero(bad,1,256,512,"ds4","ordinary")
    except RuntimeError:
        pass
    else:
        raise AssertionError("bad padding accepted")
    print("DKR_R126_S3B2C5A_SELF_TEST=PASS gpu=false")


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
    for tool in ("git","nvcc","ptxas","c++filt"):
        require(shutil.which(tool),"missing executable: "+tool)
    for var in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS"):
        require(not os.environ.get(var),"external compiler flags refused: "+var)
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    scope=args.scope.resolve(strict=True)
    out=args.output.resolve()
    require(not out.is_relative_to(scope) and not scope.is_relative_to(out),
            "output must be separate from scope")
    cubin,names,admission=admitted(scope)
    print("DKR_R126_S3B2C5A_ADMISSION=VERIFIED "+json.dumps(admission),flush=True)
    out.mkdir(parents=True,exist_ok=False)
    current,historical=out/"typed",out/"historical"
    report=dict(schema="DKR-R126-S3B2C5A-MMQ-ENCODER-V1",status="INCOMPLETE",
                admitted=admission,typed=export_typed(repo,current),
                historical=glu.export_source(repo,historical,HISTORICAL,False),
                nvcc=glu.run(["nvcc","--version"]).decode(),
                ptxas=glu.run(["ptxas","--version"]).decode(),
                historical_binary_recovered=False,model_attribution=False,
                layouts=list(LAYOUTS),cases=[],builds={})
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    images=[(cubin,names)]
    for variant,tree,source,flags,is_typed in (
        (VARIANTS[1],current,SOURCE,glu.FLAGS+["-DALLOW_LEGACY_BF16","-DDKR_GGUF_MMQ_IMAGE=11"]+math_flags(False),True),
        (VARIANTS[2],current,SOURCE,glu.FLAGS+["-DALLOW_LEGACY_BF16","-DDKR_GGUF_MMQ_IMAGE=11"]+math_flags(True),True),
        (VARIANTS[3],historical,glu.KERNEL_DIR+"/mmq_quantize.cu",glu.FLAGS+["--expt-extended-lambda","--use_fast_math"],False),
        (VARIANTS[4],historical,glu.KERNEL_DIR+"/mmq_quantize.cu",glu.FLAGS+["--expt-extended-lambda"],False),
    ):
        print("BUILD",variant,flush=True)
        ptx,binpath,info=glu.compile_image(out,tree/source,variant,flags,out/"compile.log")
        symbols=(typed_entries if is_typed else historical_entries)(ptx.read_text())
        images.append((binpath,symbols))
        report["builds"][variant]=dict(info,entries=symbols)
        save()
    driver=Driver()
    try:
        functions=[driver.load(path,symbols) for path,symbols in images]
        for batch,k,layout,pattern in itertools.product(
                (17,76),(512,768),LAYOUTS,("ordinary","threshold","zero")):
            padded=(k+511)//512*512
            name=f"b{batch}-k{k}-{layout}-{pattern}"
            source=inputs(batch,k,pattern)
            result=driver.evaluate_plain(functions,layout,source,k,batch,padded)
            for variant in VARIANTS[:3]:
                check_typed_zero(result[variant],batch,k,padded,layout,pattern)
            row=dict(case=name,batch=batch,k=k,padded=padded,layout=layout,pattern=pattern,
                     repeat_exact=True,typed_zero_exact=True,input_sha256=sha(source),
                     output_sha256={v:sha(d) for v,d in result.items()},comparisons={})
            for i,j in PAIRS:
                label=VARIANTS[i]+"__"+VARIANTS[j]
                row["comparisons"][label]=glu.diff(result[VARIANTS[i]],result[VARIANTS[j]],
                                                   batch,k,padded,layout,pattern)
            report["cases"].append(row)
            save()
            print("CASE",name,json.dumps({
                label:{region:d["different_groups"] for region,d in comp["regions"].items()}
                for label,comp in row["comparisons"].items()}),flush=True)
    finally:
        driver.close()
    report["summary"]=summarize(report["cases"])
    for layout,summary in report["summary"].items():
        for label,regions in summary.items():
            print("SUMMARY",layout,label,json.dumps(regions))
    baseline=all(c["comparisons"][VARIANTS[0]+"__"+VARIANTS[1]]["exact"]
                 for c in report["cases"])
    def useful_exact(i,j):
        return all(c["comparisons"][VARIANTS[i]+"__"+VARIANTS[j]]
                   ["regions"]["data"]["different_groups"]==0 for c in report["cases"])
    report.update(status="COMPLETE",baseline_exact=baseline,
                  typed_math_effect_data=not useful_exact(1,2),
                  historical_math_effect_data=not useful_exact(3,4),
                  same_fast_data_exact=useful_exact(2,3),
                  same_standard_data_exact=useful_exact(1,4))
    save()
    print("DKR_R126_S3B2C5A_BASELINE_REPRODUCTION="+("EXACT" if baseline else "DIVERGENCE"))
    print("DKR_R126_S3B2C5A_MATH_EFFECT_DATA="+("OBSERVED" if report["typed_math_effect_data"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5A_SAME_FAST_DATA="+("EXACT" if report["same_fast_data_exact"] else "DIVERGENCE"))
    print("DKR_R126_S3B2C5A_SAME_STANDARD_DATA="+("EXACT" if report["same_standard_data_exact"] else "DIVERGENCE"))
    print("REPORT=",path)
    print("DKR_R126_S3B2C5A_ORACLE=COMPLETE cases=24 repeat_exact=true typed_zero_exact=true model_attribution=false")
    return 0 if baseline else 1


if __name__=="__main__":
    raise SystemExit(main())
