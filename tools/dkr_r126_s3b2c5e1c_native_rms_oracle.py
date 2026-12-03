#!/usr/bin/env python3
"""C.5E.1C: real Candle native F16 RMSNorm + isolated source math controls.

The two API executions use the same embedded binary with explicit CUBIN/PTX
selection in fresh processes. Source controls are diagnostics, not substitutes
for the admitted image. No production policy or catalogue is changed.
"""
import argparse
import ctypes as C
import io
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import dkr_r126_s3b2c5e1b_add_rms_oracle as add
from dkr_r126_candle_native_preflight import candle_source, native_gate

rms, glu, enc, mat = add.rms, add.glu, add.enc, add.mat
require, sha = add.require, add.sha
REV = "d40ac1b4d69a209d08f76c5b5bd4e267ec63b4f0"
PREVIOUS_SHA = "45fac8ba2d1cbf76723106894cc40a9bed751addeac90dbca63fb021ee56a2ab"
PREFIX = "DKR_R126_S3B2C5E1C_"
WIDTHS = tuple(sorted(set(add.WIDTHS + (32, 7168))))
FLAGS = ["--expt-relaxed-constexpr", "-std=c++17", "-O3",
         "-DCANDLE_CUDA_BF16_FALLBACK=1", "-DCANDLE_CUDA_LEGACY_FP8=1",
         "-DCANDLE_CUDA_LEGACY_FP4=1"]
API = ("A_candle_cubin", "B_candle_ptx")
CONTROLS = ("C_source_fast", "D_source_standard")


def scenarios():
    return list(itertools.product((1, 3), WIDTHS, add.PATTERNS, (0, 1)))


def block(width):
    return 32 if width < 1024 else 1024


def fixture(rows, width, pattern):
    d = add.fixture(rows, width, pattern)
    # Reuse the exact rounded-residual semantics qualified in 1B as inputs,
    # but do not execute or qualify the fused operation again.
    x = rms.pack(rms.half(add.f32(a+b)) for a,b in
                 zip(rms.unpack(d["x"]), rms.unpack(d["r"])))
    return x, d["w"]


def reference(x, w, rows, width, eps):
    v, a = rms.unpack(x), rms.unpack(w)
    require(len(v) == rows*width and len(a) == width, "oracle shape")
    # Nonnegative FP32 square accumulation and the native launch geometry.
    # This is the existing diagnostic budget, NOT a proved CUDA error bound.
    depth = (width+block(width)-1)//block(width)+10
    u = 2**-24
    relative = depth*u/(1-depth*u)+2e-6
    ideal, intervals = [], []
    for row in range(rows):
        z = v[row*width:(row+1)*width]
        scale = 1/math.sqrt(math.fsum(t*t for t in z)/width+eps)
        for t, weight in zip(z, a):
            y = scale*t*weight
            ideal.append(rms.half(y))
            intervals.append(add.rounding.interval(y, abs(y)*relative))
    return rms.pack(ideal), intervals, dict(depth=depth, relative=relative)


def entry(ptx):
    rms.target(ptx)
    matches = re.findall(r"\.entry\s+rmsnorm_f16\s*\(([^)]*)\)", ptx, re.S)
    require(len(matches) == 1 and mat.param_sizes(matches[0]) == [8,8,8,4,4,4],
            "native RMSNorm ABI mismatch")
    return {"rms": "rmsnorm_f16"}


def trace_info(log, mode):
    hits = re.findall(r"^CANDLE_DKR_IMAGE_LOADED family=reduce target=sm61 format="+mode+
                      r" (.*)$", log, re.M)
    require(len(hits) == 1 and "DKR_R125_P1_FALLBACK" not in log,
            "missing or ambiguous native reduce trace / fallback: "+mode)
    fields = dict(re.findall(r"(\w+)=([0-9a-f]{64})(?:\s|$)", hits[0]))
    require(set(fields) == ({"ptx_sha256","cubin_sha256"} if mode == "cubin"
                            else {"ptx_sha256"}), "native reduce trace hashes")
    return fields


def preflight(receipt, out):
    # Reuse the production receipt verifier, rather than selecting a loose PTX.
    metadata=out/"cargo-metadata.json"
    with metadata.open("wb") as stream:
        subprocess.run(["cargo","metadata","--offline","--locked","--format-version","1",
                        "--no-default-features","--features",
                        "mistralrs-core/dkr-sm61-cubin-qualified,mistralrs-core/dkr-static-closure-probe"],
                       stdout=stream,check=True)
    root, verifier=candle_source(metadata)
    obj, native_env=native_gate(receipt,verifier)
    index=Path(native_env["DKR_EMBED_CUBIN_DIR"])/"manifest.json"
    raw=index.read_bytes()
    require(sha(raw)==obj["cubin_manifest_sha256"],"native CUBIN manifest drift")
    rec=json.loads(raw)["families"]["reduce"]
    ptx=Path(native_env["DKR_EMBED_NATIVE_DIR"])/"reduce/reduce.ptx"
    cubin=Path(native_env["DKR_EMBED_CUBIN_DIR"])/"cubins/reduce.cubin"
    require(rec["target_cc"]==61 and sha(ptx.read_bytes())==rec["ptx_sha256"]
            and sha(cubin.read_bytes())==rec["cubin_sha256"],"native reduce artifact drift")
    entry(ptx.read_text())
    return root,native_env,dict(receipt_sha256=sha(receipt.read_bytes()),
             catalogue_sha256=obj["catalogue_sha256"], manifest_sha256=sha(raw),
             ptx_sha256=rec["ptx_sha256"],cubin_sha256=rec["cubin_sha256"])


def build_example(scope, native_env, out):
    _,_,info=enc.admitted(scope)
    env=dict(os.environ)
    env.update(native_env)
    env.update(DKR_EMBED_TYPED_DIR=str(scope),DKR_REQUIRE_MATH_POLICY_BUILD="1",
               CUDA_COMPUTE_CAP="61",CARGO_INCREMENTAL="0",
               CARGO_PROFILE_RELEASE_DEBUG="0",CARGO_PROFILE_RELEASE_STRIP="debuginfo")
    env.setdefault("CARGO_BUILD_JOBS","1")
    cmd=["cargo","build","--offline","--locked","--release","-p","mistralrs-core",
         "--no-default-features","--features","dkr-sm61-cubin-qualified,dkr-static-closure-probe",
         "--example","dkr_r126_s3b2c5e1c_native_rms","--message-format=json-render-diagnostics"]
    print(PREFIX+"RUST_BUILD=START",flush=True)
    binaries=set()
    with (out/"cargo-build.jsonl").open("w") as log:
        proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,text=True)
        for line in proc.stdout:
            log.write(line)
            event=json.loads(line)
            if event.get("reason")=="compiler-message":
                sys.stderr.write(event["message"].get("rendered") or "")
            if (event.get("reason")=="compiler-artifact" and event.get("executable")
                and event["target"]["name"]=="dkr_r126_s3b2c5e1c_native_rms"
                and "example" in event["target"]["kind"]):
                binaries.add(Path(event["executable"]).resolve(strict=True))
        require(proc.wait()==0,"Rust example build failed")
    require(len(binaries)==1,"Rust example executable not uniquely resolved")
    print(PREFIX+"RUST_BUILD=PASS",flush=True)
    return binaries.pop(),dict(scope_id=info["scope_id"],receipt_sha256=info["receipt_sha256"],
                              command=cmd)


def checkout(explicit):
    candidates = [explicit] if explicit else [
        Path.home()/"tmp/candle_dkr/candle",
        *sorted((Path.home()/".cargo/git/checkouts").glob("candle-*/*"))]
    for p in candidates:
        if p and p.is_dir():
            test = subprocess.run(["git","-C",str(p),"cat-file","-e",REV+"^{commit}"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if test.returncode == 0:
                return p.resolve()
    raise RuntimeError("pinned Candle git object unavailable; use --candle-source")


def export_source(repo, out):
    archive = glu.run(["git","archive",REV,"candle-kernels/src"],repo)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        require(all(m.isfile() or m.isdir() for m in tar.getmembers()), "unexpected source archive member")
        tar.extractall(out, filter="data")
    src = out/"candle-kernels/src/reduce.cu"
    require(src.is_file(),"missing pinned source")
    return src, dict(revision=REV, archive_sha256=sha(archive),
                     reduce_sha256=sha(src.read_bytes()))


class Driver(glu.Driver):
    def evaluate_native(self, functions, x, w, rows, width, offset, eps):
        g = glu.GUARD + 2*offset
        outguard = glu.GUARD
        size = len(x)
        alloc = []
        try:
            for n in (len(x)+2*g,len(w)+2*g,size+2*outguard):
                alloc.append(self.alloc(n))
            xp, wp, yp = alloc
            originals = [bytes([0xC7])*g+d+bytes([0xC7])*g for d in (x,w)]
            for p,d in zip(alloc,originals):
                self.copy_in(p,d)
            args = [C.c_uint64(xp+g),C.c_uint64(yp+outguard),C.c_uint64(wp+g),
                    C.c_int32(width),C.c_int32(block(width)),C.c_float(eps)]
            ptrs = (glu.P*len(args))(*(C.addressof(a) for a in args))
            outputs = {}
            for name, fs in functions.items():
                samples = []
                for fill in (0xA5,0x5A,0x3C):
                    self.call("cuMemsetD8_v2",yp,fill,size+2*outguard)
                    self.call("cuLaunchKernel",fs["rms"],rows,1,1,block(width),1,1,
                              0,None,ptrs,None)
                    self.call("cuCtxSynchronize")
                    raw = self.copy_out(yp,size+2*outguard)
                    require(raw[:outguard] == raw[-outguard:] == bytes([fill])*outguard,
                            "output guard corruption")
                    samples.append(raw[outguard:-outguard])
                    require(all(self.copy_out(p,len(d)) == d for p,d in zip(alloc,originals)),
                            "input or guard changed")
                require(samples[0] == samples[1] == samples[2],"nonrepeatable source output")
                outputs[name] = samples[0]
            return outputs
        finally:
            for p in reversed(alloc):
                self.call("cuMemFree_v2",p)


def self_test():
    cases = scenarios()
    require(len(cases) == len(set(cases)) == 360, "case coverage")
    require({block(w) for _,w,_,_ in cases} == {32,1024}, "block coverage")
    require(block(1023)==32 and block(1024)==1024,"boundary")
    x,w=fixture(3,7,"zero")
    y,iv,_=reference(x,w,3,7,add.f32(1e-6))
    require(y==rms.pack([0.]*21),"zero oracle")
    require(add.interval_metrics(y,y,iv,7)["interval_exceeded"]==0,"oracle identity")
    require(add.interval_metrics(rms.pack([1.]*21),y,iv,7)["interval_exceeded"]==21,
            "invalid oracle output accepted")
    ptx=".version 8.0\n.target sm_61\n.address_size 64\n.visible .entry rmsnorm_f16("+",".join(
        ".param .u%d p%d"%(b,i) for i,b in enumerate([64,64,64,32,32,32]))+") {}"
    require(entry(ptx)=={"rms":"rmsnorm_f16"},"ABI test")
    digest="a"*64
    log="CANDLE_DKR_IMAGE_LOADED family=reduce target=sm61 format=cubin cubin_sha256="+digest+" ptx_sha256="+digest
    require(trace_info(log,"cubin")["ptx_sha256"]==digest,"trace test")
    for test in (lambda:entry(ptx.replace(".u64",".u32",1)),
                 lambda:trace_info(log,"ptx"),
                 lambda:trace_info(log+"\nDKR_R125_P1_FALLBACK","cubin")):
        try:
            test()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("negative case accepted")
    print(PREFIX+"SELF_TEST=PASS profiles=2 cases=360 gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for n in ("binary","scope","native-receipt","candle-source","previous-report","output"):
        parser.add_argument("--"+n,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.native_receipt and args.previous_report and args.output and
            (args.binary or args.scope),"missing receipt/report/output and binary or scope")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),
            "external compiler flags")
    binary=args.binary.resolve(strict=True) if args.binary else None
    scope=args.scope.resolve(strict=True) if args.scope else None
    receipt=args.native_receipt.resolve(strict=True)
    prev=args.previous_report.resolve(strict=True)
    out=args.output.resolve()
    require(not out.exists() and not out.is_relative_to(prev.parent)
            and not prev.is_relative_to(out) and not receipt.is_relative_to(out)
            and (binary is None or not binary.is_relative_to(out))
            and (scope is None or (not out.is_relative_to(scope) and not scope.is_relative_to(out))),
            "output must be new and separate from previous evidence")
    raw=prev.read_bytes()
    require(sha(raw)==PREVIOUS_SHA,"1B report digest mismatch")
    old=json.loads(raw)
    require(old["schema"]=="DKR-R126-S3B2C5E1B-ADD-RMS-V1" and old["status"]=="COMPLETE"
            and len(old["cases"])==267 and all(old[k] for k in (
                "baseline_exact","same_fast_exact","same_standard_exact",
                "residual_reference_exact","scalar_interval_pass","repeat_exact")),
            "1B gate not qualified")
    nvcc=glu.run(["nvcc","--version"]).decode()
    ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==old["nvcc"] and ptxas==old["ptxas"],"compiler drift")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-S3B2C5E1C-NATIVE-RMS-V1",status="INCOMPLETE",
                previous_report_sha256=PREVIOUS_SHA,
                nvcc=nvcc,ptxas=ptxas,builds={},native={},cases=[],
                formal_error_bound=False, model_attribution=False,
                source_policy_provenance=False)
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    root,native_env,expected=preflight(receipt,out)
    report["native_receipt"]=expected
    repo=checkout(args.candle_source or root)
    if binary is None:
        binary,build=build_example(scope,native_env,out)
        report["rust_build"]=build
    report["binary_sha256"]=sha(binary.read_bytes())
    report["binary_path"]=str(binary)
    save()
    inp=out/"fixtures"
    inp.mkdir()
    specs=scenarios()
    manifest=[]
    for i,(rows,width,pattern,offset) in enumerate(specs):
        eps=add.f32(1e-5 if pattern in ("tiny","cancellation") else 1e-6)
        x,w=fixture(rows,width,pattern)
        (inp/f"case-{i:04}.bin").write_bytes(x+w)
        manifest.append(f"{rows}\t{width}\t{offset}\t{eps:.17g}\n")
    (inp/"cases.tsv").write_text("".join(manifest))
    report["fixtures_manifest_sha256"]=sha((inp/"cases.tsv").read_bytes())
    for name,mode in zip(API,("cubin","ptx")):
        print("RUN",name,flush=True)
        env=dict(os.environ,CANDLE_DKR_IMAGE_MODE=mode,CANDLE_DKR_TRACE="1",
                 MISTRALRS_DKR_ARTIFACT_SOURCE="embedded")
        env.pop("CANDLE_DKR_S31_DIR",None)
        log=out/(name+".log")
        with log.open("w") as stream:
            subprocess.run([str(binary),str(inp),str(out/name)],env=env,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        trace=log.read_text()
        require(f"{PREFIX}CANDLE_API=PASS mode={mode} cases={len(specs)} repeat_exact=true" in trace,
                "native API completion marker missing")
        hashes=trace_info(trace,mode)
        require(all(expected[k]==v for k,v in hashes.items()),"loaded image differs from native receipt: "+mode)
        report["native"][name]=dict(hashes,log_sha256=sha(log.read_bytes()))
        save()
    require(report["native"][API[0]]["ptx_sha256"]==report["native"][API[1]]["ptx_sha256"],
            "native PTX identity drift between modes")
    require(sha(binary.read_bytes())==report["binary_sha256"],"binary changed")
    print(PREFIX+"NATIVE_TRACE=VERIFIED modes=2 same_ptx_identity=true receipt_match=true",flush=True)
    src,source=export_source(repo,out/"source")
    report["source"]=source
    images={}
    for name,fast in zip(CONTROLS,(True,False)):
        print("BUILD",name,flush=True)
        ptx,cubin,info=glu.compile_image(out,src,name,FLAGS+enc.math_flags(fast),out/"compile.log")
        images[name]=(cubin,entry(ptx.read_text()))
        report["builds"][name]=dict(info,admitted_image_exact=all(info[k]==expected[k] for k in ("ptx_sha256","cubin_sha256")))
        save()
    driver=Driver()
    try:
        functions={k:driver.load(*v) for k,v in images.items()}
        for i,(rows,width,pattern,offset) in enumerate(specs):
            eps=add.f32(1e-5 if pattern in ("tiny","cancellation") else 1e-6)
            raw=(inp/f"case-{i:04}.bin").read_bytes()
            x,w=raw[:2*rows*width],raw[2*rows*width:]
            ideal,intervals,budget=reference(x,w,rows,width,eps)
            outputs={k:(out/k/f"case-{i:04}.bin").read_bytes() for k in API}
            outputs.update(driver.evaluate_native(functions,x,w,rows,width,offset,eps))
            require(all(len(y)==len(x) for y in outputs.values()),"output byte count")
            refs={k:add.interval_metrics(y,ideal,intervals,width) for k,y in outputs.items()}
            pairs={a+"__"+b:mat.compare(outputs[a],outputs[b])
                   for a,b in itertools.combinations(API+CONTROLS,2)}
            report["cases"].append(dict(rows=rows,width=width,pattern=pattern,offset=offset,
                 block=block(width),eps=eps,budget=budget,input_sha256=sha(raw),
                 output_sha256={k:sha(v) for k,v in outputs.items()},reference=refs,comparisons=pairs))
            print("CASE",i,rows,width,pattern,"offset="+str(offset),
                  json.dumps({k:v["different_words"] for k,v in pairs.items()}),
                  "interval_exceeded="+str(sum(v["interval_exceeded"] for v in refs.values())),flush=True)
            save()
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==len(specs) and {c["block"] for c in cases}=={32,1024},"coverage")
    def exact(a,b):
        return all(c["comparisons"][a+"__"+b]["exact"] for c in cases)
    native_exact=exact(*API)
    fast_exact=exact(API[0],CONTROLS[0])
    standard_exact=exact(API[0],CONTROLS[1])
    interval_pass=all(v["interval_exceeded"]==0 for c in cases for v in c["reference"].values())
    control_effect=not exact(*CONTROLS)
    report.update(status="COMPLETE",native_cubin_ptx_exact=native_exact,
                  source_policy_provenance=any(v["admitted_image_exact"] for v in report["builds"].values()),
                  native_matches_source_fast=fast_exact,native_matches_source_standard=standard_exact,
                  source_math_effect=control_effect,scalar_interval_pass=interval_pass,
                  repeat_exact=True,profiles=2,
                  summary={key:add.aggregate([c["comparisons"][key] for c in cases])
                           for key in cases[0]["comparisons"]})
    save()
    print(PREFIX+"NATIVE_CUBIN_PTX="+("EXACT" if native_exact else "DIVERGENCE"))
    print(PREFIX+"SOURCE_CONTROL_MATCH="+("BOTH" if fast_exact and standard_exact else
          "FAST" if fast_exact else "STANDARD" if standard_exact else "NEITHER"))
    print(PREFIX+"SOURCE_MATH_EFFECT="+("OBSERVED" if control_effect else "NOT_OBSERVED"))
    print(PREFIX+"SCALAR_INTERVAL="+("PASS" if interval_pass else "FAIL"))
    passed=native_exact and interval_pass and (fast_exact or standard_exact)
    print(PREFIX+"ORACLE="+("PASS" if passed else "FAIL")+
          f" cases={len(cases)} profiles=2 repeat_exact=true model_attribution=false")
    print("REPORT=",path)
    return 0 if passed else 1


if __name__=="__main__":
    raise SystemExit(main())
