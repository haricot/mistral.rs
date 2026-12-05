#!/usr/bin/env python3
"""6C: one bounded contiguous-cache LFM3 production-path replay.

Build once from the sealed 6B inputs, run strict PTX and strict CUBIN in
separate processes, correlate actual adapter evidence with the exact receipt,
then run alternating untraced pairs. Historical parity is a separate gate.
No promotion, no alternate MathPolicy, no claim of paged or full model coverage.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess as sp
import sys
import threading
import time

import dkr_r126_s3b2c5e1c_native_rms_oracle as native
import dkr_r126_s3b2c6b_embed_qualification as embed
from dkr_r122_s5_evidence import merge
from dkr_r122_s684b_gate import verify_reference

PREFIX="DKR_R126_S3B2C6C_"
SCOPE_ID="3590a3919e92aedf1bf251c3932c77a6c9b6607d4516ede50e0f057bf2d139b8"
MATH_SHA="b8213f9000b2393c72a3fde6dd96a7d61dd3de3664fbb8be205fb74a4338c9c6"
QUAL_SHA="b01b7b020f8d337ece8e2aa3be61697e046a022ef396ef2f72af80390ba971fb"
CANDIDATE_SHA="8252d6f125fd0eb1330312fe6f87969fae7f575da734e87057a46ecf70c91709"
NATIVE_SHA="24588d2c0ee84f3970fea232088e8499a77aaa43f043a62cba54810af6c54a19"
FEATURE="dkr-r126-native-qualification"
EXAMPLE="dkr_r126_s3b1_model"
CASES=("short","medium")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def command(argv,env=None):
    return sp.check_output(argv,env=env,text=True).strip()


def clean_env():
    # Keep normal toolchain/cache configuration, not inherited DKR route
    # selections, forced CUDA JIT, or old experimental math overrides.
    e={k:v for k,v in os.environ.items()
       if not k.startswith(("DKR_","CANDLE_DKR_","MISTRALRS_DKR_","CANDLE_DEQUANTIZE_ALL"))
       and k not in ("CUDA_FORCE_PTX_JIT","CUDA_DISABLE_PTX_JIT","NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")}
    e.update(HF_HUB_OFFLINE="1",CUDA_COMPUTE_CAP="61",MISTRALRS_CUDA_GRAPHS="0",
             MISTRALRS_FLASHINFER_DECODE="0",CARGO_INCREMENTAL="0",
             CARGO_PROFILE_RELEASE_DEBUG="0",CARGO_PROFILE_RELEASE_STRIP="debuginfo")
    e.setdefault("CARGO_BUILD_JOBS","1")
    return e


def logits(a,b):
    require(a["prompt_ids"]==b["prompt_ids"] and a["vocab"]==b["vocab"] and
            a["raw_rows"]==b["raw_rows"] and a["raw_rows"]>0,"logit geometry drift")
    x,y=a["logits"],b["logits"]
    require(len(x)==len(y)==a["vocab"] and len(x)>1 and
            all(math.isfinite(z) for z in x+y),"invalid logits")
    d=[u-v for u,v in zip(x,y)]
    den=math.sqrt(math.fsum(v*v for v in x)*math.fsum(v*v for v in y))
    require(den>0,"zero logit norm")
    cosine=math.fsum(u*v for u,v in zip(x,y))/den
    rms=math.sqrt(math.fsum(v*v for v in d)/len(d))
    maximum=max(map(abs,d))
    ax=max(range(len(x)),key=x.__getitem__); ay=max(range(len(y)),key=y.__getitem__)
    # JSON values originate from F32; explicitly distinguish signed zero.
    import struct
    words=sum(struct.pack("<f",u)!=struct.pack("<f",v) for u,v in zip(x,y))
    return dict(elements=len(x),different_words=words,exact=words==0,
                cosine=cosine,rms=rms,max_abs=maximum,argmax=[ax,ay],
                historical_gate=rms<=0.05 and maximum<=0.25 and cosine>=0.9999 and ax==ay)


def generated(a,b):
    require(a["usage"]["prompt_tokens"]==b["usage"]["prompt_tokens"] and
            a["usage"]["completion_tokens"]==b["usage"]["completion_tokens"]==24 and
            len(a["tokens"])==len(b["tokens"])==24,"generation geometry")
    tokens=all(x["token"]==y["token"] and x["bytes"]==y["bytes"]
               for x,y in zip(a["tokens"],b["tokens"]))
    differences=[abs(x["logprob"]-y["logprob"]) for x,y in zip(a["tokens"],b["tokens"])]
    require(all(math.isfinite(x) for x in differences),"nonfinite logprob")
    channels=all(a[k]==b[k] for k in ("content","reasoning_content","finish_reason"))
    maximum=max(differences)
    return dict(tokens_exact=tokens,channels_exact=channels,max_logprob_delta=maximum,
                exact=tokens and channels and maximum==0,
                historical_gate=tokens and channels and maximum<=0.1)


def compare(a,b):
    require(a["model"]==b["model"] and a["paged_requested"] is False and
            b["paged_requested"] is False and set(CASES)<=set(a["cases"]) and
            set(CASES)<=set(b["cases"]),"model/cache/case drift")
    result={}
    for key in CASES:
        x,y=a["cases"][key],b["cases"][key]
        require(all(len(c[k])==2 for c in (x,y) for k in ("raw","generation")),"repeat coverage")
        result[key]=dict(raw=[logits(u,v) for u,v in zip(x["raw"],y["raw"])],
                         generation=[generated(u,v) for u,v in zip(x["generation"],y["generation"])])
    return result


def repeat(doc):
    return compare(doc,{**doc,"cases":{k:{n:list(reversed(v)) for n,v in doc["cases"][k].items()}
                                       for k in CASES}})


def passed(comparison,flag):
    return all(r[flag] for c in comparison.values() for group in c.values() for r in group)


def key(row):
    return row["operation"],row["entry"],row["ptx_sha256"],row["target_cc"]


def trace(log,mode,qualification,native_rows,diagnostic_math_sha=None):
    lines=log.splitlines()
    if diagnostic_math_sha is None:
        require("MISTRAL_DKR_NUMERICAL_QUALIFICATION=VERIFIED profiles=2891 receipt_sha256="+QUAL_SHA
                +" candidate_sha256="+CANDIDATE_SHA in log,"embedded qualification admission not observed")
    else:
        require("MISTRAL_DKR_NUMERICAL_QUALIFICATION=VERIFIED" not in log,"diagnostic must not claim qualification")
    require("MISTRAL_DKR_MATH_POLICY=VERIFIED images=143 receipt_sha256="+(diagnostic_math_sha or MATH_SHA) in log,
            "embedded math admission not observed")
    require("CANDLE_DKR_TYPED_IMAGE_FALLBACK" not in log and "CANDLE_DKR_IMAGE_FALLBACK" not in log,
            "image fallback observed")
    ev=merge(lines)
    require(ev["processes"]==1,"expected one runtime snapshot")
    rows=ev["rows"]
    require(not any(r[k] for r in rows for k in ("adapter_error","prepare_error","rejected","fallback_selected")),
            "runtime error or recorded fallback")
    typed=defaultdict(list)
    for row in qualification["profiles"]:
        typed[key(row)].append(row)
    ti={};ni={}
    resolved=defaultdict(set)
    for line in lines:
        tag="MISTRAL_DKR_PROFILE_RESOLVED "
        if tag in line:
            row=json.loads(line.split(tag,1)[1])
            k=key(row)
            matches=[p for p in typed.get(k,[]) if p["implementation_id"]==row["implementation_id"]
                     and p["cubin_sha256"]==row["cubin_sha256"]]
            require(len(matches)==1,"resolved exact profile outside receipt")
            resolved[k].add(row["implementation_id"])
        for tag,index in (("CANDLE_DKR_TYPED_IMAGE_LOADED ",ti),("CANDLE_DKR_IMAGE_LOADED ",ni)):
            if tag not in line:
                continue
            fields=dict(s.split("=",1) for s in line.split(tag,1)[1].split() if "=" in s)
            require(fields["format"]==mode and fields["target"]=="sm61","image mode or target drift")
            p=fields["ptx_sha256"]
            value=fields.get("cubin_sha256")
            require(p not in index or index[p]==value,"inconsistent loaded image")
            index[p]=value
    require(ti and ni,"native and typed image loading must be observed")
    allowed_typed=defaultdict(set)
    for row in qualification["profiles"]:
        allowed_typed[row["ptx_sha256"]].add(row["cubin_sha256"])
    allowed_native=defaultdict(set)
    for r in native_rows.values():
        allowed_native[r["ptx_sha256"]].add(r["cubin_sha256"])
    for loaded,allowed in ((ti,allowed_typed),(ni,allowed_native)):
        require(all(p in allowed and (mode=="ptx" or c in allowed[p]) for p,c in loaded.items()),
                "loaded image outside sealed catalogue")
    result=[]; natives=[]
    for r in rows:
        if r["abi"]=="dkr.typed.v1" and r["adapter_ok"]:
            k=(r["operation"],r["entry"],r["sha256"],r["target_cc"])
            matches=[p for p in typed.get(k,[]) if p["implementation_id"] in resolved.get(k,set())]
            require(len(matches)==1,"unknown or ambiguous executed typed identity: "+str(k))
            row=matches[0]
            require(k[3]==61 and k[2] in ti and
                    (mode=="ptx" or ti[k[2]]==row["cubin_sha256"]),"typed image trace missing or mismatched")
            result.append(dict(operation=row["operation"],implementation_id=row["implementation_id"],
                entry=row["entry"],target_cc=row["target_cc"],ptx_sha256=row["ptx_sha256"],
                cubin_sha256=row["cubin_sha256"],math_policy=row["math_policy"],state=row["state"],
                evidence=row["evidence"],adapter_ok=r["adapter_ok"]))
        if r["abi"]=="candle.native.ptx.v1" and r["submitted"]:
            require(r["sha256"] and r["target_cc"]==61 and r["sha256"] in ni and
                    r["operation"] in native_rows,"native static/unknown submission")
            row=native_rows[r["operation"]]
            require(r["sha256"]==row["ptx_sha256"] and
                    (mode=="ptx" or ni[r["sha256"]]==row["cubin_sha256"]),"native image provenance")
            natives.append(r)
    require(result and natives,"typed and native execution unobserved")
    return dict(profiles=result,native_rows=natives,typed_images=len(ti),native_images=len(ni),
                states=dict(Counter(r["state"] for r in result)),
                typed_adapter_ok=sum(r["adapter_ok"] for r in result),
                native_submitted=sum(r["submitted"] for r in natives),
                exact_resolved_profiles=sum(len(v) for v in resolved.values()),
                recorded_fallbacks=0,recorded_errors=0,host_telemetry_only=True)


def preflight(a,out,env):
    require(sha(a.receipt)==QUAL_SHA and sha(a.candidate)==CANDIDATE_SHA and
            sha(a.native_receipt)==NATIVE_SHA,"sealed qualification input drift")
    root,records,manifests=embed.scope.inventory(a.scope)
    math_raw=embed.read(root/embed.policy.FILENAME)
    require(embed.policy.digest(math_raw)==MATH_SHA,"MathPolicy receipt drift")
    grouped=defaultdict(set)
    for k,(p,_) in records.items():grouped[p].add(k)
    sr=embed.scope.scope_receipt(grouped,manifests,61)
    require(sr["scope_id"]==SCOPE_ID and sr["profile_count"]==2891 and
            sr==embed.decode(embed.read(root/embed.scope.SCOPE_FILENAME)),"scope drift")
    rows=[r for _,r in records.values()]
    policies=embed.policy.validate(embed.decode(math_raw),embed.policy.image_pairs(rows),61)
    embed.policy.verify_files(root,records)
    receipt=embed.project(read(a.candidate),CANDIDATE_SHA,records,policies,sr,MATH_SHA)
    require(embed.policy.encoded(receipt)==a.receipt.read_bytes(),"6B projection replay drift")
    # Use the same previously qualified native receipt, no regeneration.
    _,native_env,info=native.preflight(a.native_receipt,out)
    require(info["receipt_sha256"]==NATIVE_SHA,"native preflight drift")
    native_rows=read(Path(native_env["DKR_EMBED_CUBIN_DIR"])/"manifest.json")["families"]
    verify_reference(a.historical)
    model_hash=sha(a.gguf)
    require((a.historical/"model.sha256").read_text().split()[0]==model_hash,"historical model bytes drift")
    historical={mode:read(a.historical/(mode+"-contiguous.json")) for mode in ("static","external")}
    previous=read(a.previous)
    require(previous["schema"]=="DKR-R126-S3B1-MODEL-V1" and previous["mode"]=="cubin"
            and previous["paged_requested"] is False and
            previous["scope_id"]=="9f3ac6d08a000d8f30824e956626060a2555ad730d0790f95e5dfad1f5e9317d",
            "previous R1.26 report schema/scope")
    require(all(x["model"]==str(a.gguf) for x in (*historical.values(),previous)),
            "model pathname differs from reference; preserve named snapshot")
    env.update(native_env,DKR_EMBED_TYPED_DIR=str(root),DKR_REQUIRE_MATH_POLICY_BUILD="1",
               DKR_EMBED_QUALIFICATION_FILE=str(a.receipt),DKR_EMBED_QUALIFICATION_SHA256=QUAL_SHA)
    gpus=command(["nvidia-smi","--query-gpu=index,name,compute_cap,driver_version,memory.total",
                  "--format=csv,noheader,nounits"],env)
    require(len(gpus.splitlines())==1 and gpus.split(",")[2].strip()=="6.1","expected one physical SM61 GPU")
    inputs=dict(scope_id=SCOPE_ID,math_policy_sha256=MATH_SHA,qualification_sha256=QUAL_SHA,
        candidate_sha256=CANDIDATE_SHA,native_receipt_sha256=NATIVE_SHA,model_sha256=model_hash,
        template_sha256=sha(a.template) if a.template else None,
        historical_report_sha256=sha(a.historical/"qualification-s684b.json"),
        historical_static_sha256=sha(a.historical/"static-contiguous.json"),
        historical_external_sha256=sha(a.historical/"external-contiguous.json"),
        previous_r126_sha256=sha(a.previous),previous_r126_scope_id=previous["scope_id"],
        previous_r126_previously_pinned=False,gpu=gpus)
    return receipt,native_rows,historical,previous,inputs


def build(out,env):
    flags=["--offline","--locked","-p","mistralrs","--no-default-features","--features",FEATURE]
    # Metadata is workspace-wide; no CUDA compiler is called by this audit.
    meta=sp.check_output(["cargo","metadata","--offline","--locked","--format-version","1",
                          "--no-default-features","--features","mistralrs/"+FEATURE],env=env)
    (out/"strict-metadata.json").write_bytes(meta)
    sp.run([sys.executable,"tools/dkr_r126_strict_features.py","--static-closure-probe"],
           input=meta,env=env,check=True)
    cmd=["cargo","build",*flags,"--release","--example",EXAMPLE,"--message-format=json-render-diagnostics"]
    print(PREFIX+"BUILD=START",flush=True)
    bins=set()
    with (out/"build.jsonl").open("w") as log:
        proc=sp.Popen(cmd,env=env,stdout=sp.PIPE,text=True)
        for line in proc.stdout:
            log.write(line)
            event=json.loads(line)
            if event.get("reason")=="compiler-message":
                sys.stderr.write(event["message"].get("rendered") or "")
            if event.get("reason")=="compiler-artifact" and event.get("executable") and event["target"]["name"]==EXAMPLE:
                bins.add(Path(event["executable"]).resolve(strict=True))
        require(proc.wait()==0,"model build failed")
    require(len(bins)==1,"model executable not unique")
    binary=bins.pop()
    print(PREFIX+"BUILD=PASS binary="+str(binary),flush=True)
    return binary,dict(command=cmd,binary=str(binary),binary_sha256=sha(binary))


def sample_vram(pid):
    try:
        raw=sp.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],
                            text=True,timeout=3).strip()
        vals=[]
        for line in raw.splitlines():
            p,v=map(str.strip,line.split(",",1))
            if p==str(pid):vals.append(int(v))
        return sum(vals) if vals else None
    except (ValueError,sp.CalledProcessError,sp.TimeoutExpired,OSError):
        return None


def run(binary,out,env,a,label,mode,traced,scope_id=SCOPE_ID):
    e={k:v for k,v in env.items() if not k.startswith("DKR_EMBED_")}
    e.pop("DKR_REQUIRE_MATH_POLICY_BUILD",None)
    e.update(MISTRALRS_DKR_ARTIFACT_SOURCE="embedded",DKR_REQUIRE_MODEL_SCOPE="1",
             CANDLE_DKR_IMAGE_MODE=mode,DKR_TELEMETRY="1" if traced else "0",
             DKR_S3B1_GGUF=str(a.gguf),DKR_S3B1_OUTPUT=str(out/(label+".json")))
    if traced:e["CANDLE_DKR_TRACE"]="1"
    if a.template:e["DKR_S3B1_CHAT_TEMPLATE"]=str(a.template)
    samples=[];start=time.monotonic()
    logfile=out/(label+".log")
    print(PREFIX+"RUN="+label,flush=True)
    with logfile.open("xb") as log:
        proc=sp.Popen([str(binary)],env=e,stdout=log,stderr=sp.STDOUT)
        stop=threading.Event()
        def sampler():
            while not stop.is_set():
                value=sample_vram(proc.pid)
                if value is not None:samples.append(value)
                stop.wait(0.20)
        thread=None
        if not traced:
            thread=threading.Thread(target=sampler)
            thread.start()
        try:
            rc=proc.wait()
            wall=time.monotonic()-start
        finally:
            if proc.poll() is None:
                proc.terminate();proc.wait()
            stop.set()
            if thread is not None:thread.join()
    (out/(label+".exit")).write_text(str(rc)+"\n")
    require(rc==0,"model process failed: "+str(logfile))
    doc=read(out/(label+".json"))
    require(doc["schema"]=="DKR-R126-S3B1-MODEL-V1" and doc["scope_id"]==scope_id and
            doc["mode"]==mode and doc["paged_requested"] is False and set(doc["cases"])==set(CASES),
            "model report identity")
    return doc,dict(process_seconds=wall,
                    sampled_peak_vram_mib=max(samples) if samples else None,
                    vram_samples=len(samples),report_sha256=sha(out/(label+".json")),
                    log_sha256=sha(logfile))


def performance(doc,meta):
    r=dict(meta,**{k:doc[k] for k in ("admission_seconds","device_init_seconds",
                                      "load_seconds","first_raw_request_seconds")})
    r["cases"]={}
    for name in CASES:
        gs=doc["cases"][name]["generation"]
        r["cases"][name]=[{k:g["usage"][k] for k in
            ("avg_prompt_tok_per_sec","avg_compl_tok_per_sec","total_prompt_time_sec",
             "total_completion_time_sec","prompt_tokens","completion_tokens")} for g in gs]
    return r


def self_test():
    x=dict(prompt_ids=[1,2],vocab=3,raw_rows=2,logits=[0.,1.,2.])
    require(logits(x,x)["exact"] and logits(x,x)["historical_gate"],"identity")
    require(not logits(x,dict(x,logits=[0.,1.,4.]))["historical_gate"],"historical divergence")
    try:logits(x,dict(x,prompt_ids=[2,1]))
    except ValueError:pass
    else:raise AssertionError("different prompt accepted")
    require(not logits(x,dict(x,logits=[-0.,1.,2.]))["exact"],"signed zero")
    # Synthetic ambiguous telemetry key: only one of two exact logical
    # profiles was resolved. Do not assign success to its image neighbour.
    p,c,n,nc=("a"*64,"b"*64,"c"*64,"d"*64)
    row=dict(operation="op",implementation_id="impl.a",entry="fn",ptx_sha256=p,
             cubin_sha256=c,target_cc=61,math_policy={},state="OPERATOR_EVIDENCE",evidence=[])
    other=dict(row,implementation_id="impl.b",state="PROVENANCE_ONLY")
    from dkr_r122_s5_evidence import EVENTS
    def event(abi,op,entry,digest,**updates):
        return dict(dict.fromkeys(EVENTS,0),abi=abi,operation=op,entry=entry,
                    sha256=digest,target_cc=61,**{}) | updates
    ev=dict(schema="DKR-RUNTIME-EVIDENCE-V1",pid=1,dropped_rows=0,rows=[
        event("dkr.typed.v1","op","fn",p,adapter_ok=1),
        event("candle.native.ptx.v1","unary","native",n,submitted=1)])
    lines=[
        "MISTRAL_DKR_NUMERICAL_QUALIFICATION=VERIFIED profiles=2891 receipt_sha256="+QUAL_SHA+" candidate_sha256="+CANDIDATE_SHA,
        "MISTRAL_DKR_MATH_POLICY=VERIFIED images=143 receipt_sha256="+MATH_SHA,
        "CANDLE_DKR_TYPED_IMAGE_LOADED target=sm61 format=cubin cubin_sha256="+c+" ptx_sha256="+p,
        "CANDLE_DKR_IMAGE_LOADED family=unary target=sm61 format=cubin cubin_sha256="+nc+" ptx_sha256="+n,
        "MISTRAL_DKR_PROFILE_RESOLVED "+json.dumps(row),
        "DKR_RUNTIME_EVIDENCE "+json.dumps(ev)]
    qualification=dict(profiles=[row,other])
    natives=dict(unary=dict(ptx_sha256=n,cubin_sha256=nc))
    result=trace("\n".join(lines),"cubin",qualification,natives)
    require([r["implementation_id"] for r in result["profiles"]]==["impl.a"],"ambiguous neighbour inherited evidence")
    try:
        trace("\n".join(lines+["MISTRAL_DKR_PROFILE_RESOLVED "+json.dumps(other)]),"cubin",qualification,natives)
    except ValueError:pass
    else:raise AssertionError("ambiguous counter assigned to a logical profile")
    print(PREFIX+"SELF_TEST=PASS numerical_gate=true exact_profile_trace=true gpu=false")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for n in ("scope","candidate","receipt","native-receipt","gguf","historical","previous","template","output"):
        p.add_argument("--"+n,type=Path)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--template-seal",type=Path,help="Original template.sha256; empty file means use embedded GGUF template")
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test();return 0
    require(all(getattr(a,k) is not None for k in
        ("scope","candidate","receipt","native_receipt","gguf","historical","previous","output")),
        "missing inputs")
    require(1<=a.rounds<=5,"rounds must be 1..5")
    # Preserve the named GGUF symlink, not the underlying Hugging Face blob.
    for k in ("scope","candidate","receipt","native_receipt","historical","previous","template"):
        if getattr(a,k) is not None:setattr(a,k,getattr(a,k).resolve(strict=True))
    a.gguf=a.gguf.absolute()
    if a.template_seal is not None:
        require(a.template is None,"use template seal or explicit template, not both")
        seal=a.template_seal.resolve(strict=True).read_text().strip()
        if seal:
            digest,sep,path=seal.partition("  ")
            require(sep and len(digest)==64 and "\n" not in path,"invalid template seal")
            a.template=Path(path).resolve(strict=True)
            require(sha(a.template)==digest,"historical template drift")
    out=a.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(q) and not q.is_relative_to(out)
        for q in (a.scope,a.candidate.parent,a.receipt.parent,a.historical,a.previous.parent)),
        "fresh output separate from evidence required")
    require(command(["git","status","--porcelain","--untracked-files=no"])=="","tracked source dirty")
    out.mkdir(parents=True)
    env=clean_env()
    qualification,native_rows,historical,previous,inputs=preflight(a,out,env)
    report=dict(schema="DKR-R126-S3B2C6C-RUNTIME-MODEL-V1",status="VERIFIED",inputs=inputs,
                revision=command(["git","rev-parse","HEAD"]),trace={},parity={},performance={},
                full_scope_qualified=False,production_promotion_approved=False,paged_qualified=False,
                recurrent_internal_state_qualified=False,all_static_fallback_elimination_proven=False,
                formal_error_bound=False,model_attribution=False)
    def save():
        (out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    save()
    print(PREFIX+"INPUTS=VERIFIED profiles=2891 images=143",flush=True)
    if a.verify_only:
        print(PREFIX+"VERIFY_ONLY=PASS compilation=false gpu_execution=false")
        print("REPORT=",out/"report.json");return 0
    report["status"]="INCOMPLETE";save()
    binary,build_info=build(out,env)
    report["build"]=build_info;save()
    docs={}
    for mode in ("cubin","ptx"):
        doc,meta=run(binary,out,env,a,"trace-"+mode,mode,True)
        docs[mode]=doc
        report["trace"][mode]=dict(trace((out/("trace-"+mode+".log")).read_text(),
                                        mode,qualification,native_rows),**meta)
        save()
    def executed(mode):
        return {(r["operation"],r["implementation_id"],r["target_cc"]) for r in report["trace"][mode]["profiles"]}
    dispatch_exact=executed("cubin")==executed("ptx")
    report["dispatch_profile_set_exact"]=dispatch_exact
    save()
    print(PREFIX+("DISPATCH=PASS" if dispatch_exact else "DISPATCH=REVIEW_REQUIRED")+" profiles_cubin="+str(len(report["trace"]["cubin"]["profiles"]))+
          " profiles_ptx="+str(len(report["trace"]["ptx"]["profiles"])),flush=True)
    comparisons={"ptx_vs_cubin":compare(docs["ptx"],docs["cubin"]),
                 "cubin_vs_previous_r126":compare(docs["cubin"],previous),
                 "cubin_repeat":repeat(docs["cubin"]),"ptx_repeat":repeat(docs["ptx"])}
    for mode,h in historical.items():
        comparisons["historical_"+mode]=compare(docs["cubin"],h)
        comparisons["previous_r126_historical_"+mode]=compare(previous,h)
    report["parity"]=comparisons
    current_exact=all(passed(comparisons[k],"exact") for k in
                      ("ptx_vs_cubin","cubin_repeat","ptx_repeat"))
    previous_exact=passed(comparisons["cubin_vs_previous_r126"],"exact")
    historical_pass=all(passed(comparisons["historical_"+m],"historical_gate") for m in historical)
    report.update(current_exact=current_exact,previous_r126_exact=previous_exact,
                  previous_r126_comparison_diagnostic_only=True,historical_parity_pass=historical_pass)
    save()
    print(PREFIX+"CURRENT_PARITY="+("EXACT" if current_exact else "REVIEW"),flush=True)
    print(PREFIX+"PREVIOUS_R126_PARITY="+("EXACT" if previous_exact else "DIFFERENT")+" diagnostic_only=true",flush=True)
    print(PREFIX+"HISTORICAL_PARITY="+("PASS" if historical_pass else "REVIEW_REQUIRED"),flush=True)
    perf=defaultdict(list)
    untraced_exact=True
    for i in range(a.rounds):
        for mode in (("cubin","ptx") if i%2==0 else ("ptx","cubin")):
            doc,meta=run(binary,out,env,a,f"perf-{i+1}-{mode}",mode,False)
            untraced_exact &= passed(compare(doc,docs[mode]),"exact") and passed(repeat(doc),"exact")
            perf[mode].append(performance(doc,meta))
            report["performance"]=dict(perf);save()
    medians={}
    for mode,rs in perf.items():
        medians[mode]=dict()
        for name in CASES:
            medians[mode][name]={k:statistics.median(g[k] for r in rs for g in r["cases"][name])
                for k in ("avg_prompt_tok_per_sec","avg_compl_tok_per_sec")}
        for k in ("admission_seconds","device_init_seconds","load_seconds","first_raw_request_seconds","process_seconds"):
            medians[mode][k]=statistics.median(r[k] for r in rs)
        peaks=[r["sampled_peak_vram_mib"] for r in rs if r["sampled_peak_vram_mib"] is not None]
        medians[mode]["sampled_peak_vram_mib"]=max(peaks) if peaks else None
    require(sha(binary)==build_info["binary_sha256"] and sha(a.gguf)==inputs["model_sha256"] and
            sha(a.receipt)==QUAL_SHA and sha(a.native_receipt)==NATIVE_SHA and
            sha(a.previous)==inputs["previous_r126_sha256"] and
            sha(a.historical/"static-contiguous.json")==inputs["historical_static_sha256"] and
            sha(a.historical/"external-contiguous.json")==inputs["historical_external_sha256"] and
            (a.template is None or sha(a.template)==inputs["template_sha256"]),"run input drift")
    complete=dispatch_exact and current_exact and historical_pass and untraced_exact
    report.update(status="COMPLETE" if complete else "REVIEW_REQUIRED",passed=complete,
                  performance_medians=medians,untraced_exact=untraced_exact,
                  historical_performance_comparable=False,performance_regression_qualified=False,
                  dispatch_observed=True)
    save()
    print(PREFIX+"PERFORMANCE=MEASURED rounds="+str(a.rounds)+" untraced_exact="+str(untraced_exact).lower())
    print(PREFIX+"MODEL="+("PASS" if complete else "REVIEW_REQUIRED"))
    print("REPORT=",out/"report.json")
    print("REPORT_SHA256=",sha(out/"report.json"))
    return 0 if complete else 4


if __name__=="__main__":
    raise SystemExit(main())
