#!/usr/bin/env python3
"""6D.3B: sealed factorial performance comparison, no automatic promotion."""
import argparse
import ctypes as C
import itertools
import statistics as S
from pathlib import Path
import dkr_r126_s3b2c6d3_policy_screen as screen

L=screen.lab
R=L.replay
M=L.mmq
V=L.row
P="DKR_R126_S3B2C6D3B_"
require=R.require

def events(driver,fs,layout,source,b,k,padded):
    ptr=C.c_void_p
    for name,types in (
        ("cuEventCreate",(C.POINTER(ptr),C.c_uint)),
        ("cuEventRecord",(ptr,ptr)),
        ("cuEventSynchronize",(ptr,)),
        ("cuEventElapsedTime",(C.POINTER(C.c_float),ptr,ptr)),
        ("cuEventDestroy_v2",(ptr,))):
        driver.bind(name,*types)
    x=driver.alloc(len(source));y=None;ev=[]
    try:
        y=driver.alloc(b*(padded//32)*36)
        driver.copy_in(x,source)
        for _ in range(2):
            e=ptr();driver.call("cuEventCreate",C.byref(e),0);ev.append(e)
        if layout=="row":
            args=[V.U64(x),V.U64(y),V.I32(k),V.I32(padded)]
            grid=(padded//256,b,1);block=256
        else:
            args=M.launch_args("A_admitted",x,y,k,padded,b)
            grid=(b,padded//512,1);block=128
        params=(ptr*len(args))(*(C.addressof(a) for a in args))
        def launch(i,n):
            for _ in range(n):
                driver.call("cuLaunchKernel",fs[i][layout],*grid,block,1,1,0,None,params,None)
        for i in range(2):launch(i,100)
        driver.call("cuCtxSynchronize")
        samples=[[],[]]
        for j in range(8):
            for i in ((0,1) if j%2==0 else (1,0)):
                driver.call("cuEventRecord",ev[0],None)
                launch(i,200)
                driver.call("cuEventRecord",ev[1],None)
                driver.call("cuEventSynchronize",ev[1])
                ms=C.c_float()
                driver.call("cuEventElapsedTime",C.byref(ms),*ev)
                samples[i].append(ms.value/200)
        return dict(standard_ms=samples[0],fast_ms=samples[1],
                    ratio=S.median(f/s for s,f in zip(*samples)))
    finally:
        for e in ev:driver.call("cuEventDestroy_v2",e)
        if y is not None:driver.call("cuMemFree_v2",y)
        driver.call("cuMemFree_v2",x)

def summarize(perf):
    return {name:{k:S.median(g[k] for r in perf for g in r["cases"][name])
                  for k in ("avg_prompt_tok_per_sec","avg_compl_tok_per_sec")}
            for name in R.CASES}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for n in ("scope","candidate","receipt","native-receipt","gguf","historical",
              "previous","template","replay","screen","output"):
        p.add_argument("--"+n,type=Path)
    p.add_argument("--rounds",type=int,default=5)
    a=p.parse_args()
    if a.self_test:
        R.self_test()
        print(P+"SELF_TEST=PASS gpu=false");return 0
    require(a.rounds>=3,"at least three rounds")
    for k in ("scope","candidate","receipt","native_receipt","historical","previous","replay","screen"):
        require(getattr(a,k) is not None,"missing "+k)
        setattr(a,k,getattr(a,k).resolve(strict=True))
    require(a.gguf and a.output,"missing model/output")
    a.gguf=a.gguf.absolute()
    if a.template:a.template=a.template.resolve(strict=True)
    out=a.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(q) and not q.is_relative_to(out)
        for q in (a.scope,a.candidate.parent,a.receipt.parent,a.historical,a.previous.parent,a.replay,a.screen.parent)),
        "fresh isolated output required")
    require(R.command(["git","status","--porcelain","--untracked-files=no"])=="","tracked source dirty")
    old=R.read(a.replay/"report.json");sc=R.read(a.screen)
    require(old["schema"]=="DKR-R126-6D2B-DIAGNOSTIC-V1" and old["status"]=="COMPLETE"
            and not old["unexercised_interventions"],"invalid replay")
    require(sc["schema"]=="DKR-R126-6D3-POLICY-SCREEN-V1" and sc["status"]=="SCREEN_COMPLETE"
            and sc["replay_sha256"]==R.sha(a.replay/"report.json"),"screen provenance")
    out.mkdir(parents=True)
    env=R.clean_env()
    qualification,natives,_,previous,inputs=R.preflight(a,out,env)
    require(inputs==old["inputs"],"replay inputs drift")
    report=dict(schema="DKR-R126-6D3B-PERFORMANCE-V1",status="INCOMPLETE",inputs=inputs,
                replay_sha256=R.sha(a.replay/"report.json"),screen_sha256=R.sha(a.screen),
                revision=R.command(["git","rev-parse","HEAD"]),events={},variants={},
                production_promotion_approved=False)
    def save():L.write(out/"report.json",report)
    save()
    aa=screen.images(a.replay,old,"A");dd=screen.images(a.replay,old,"D")
    for family,mod,layouts in (("mmq",M,("d4","ds4")),("mmvq",V,("row",))):
        require(list(aa[family][2])==sc["families"][family]["standard_pair"] and
                list(dd[family][2])==sc["families"][family]["fast_pair"],"screen image drift")
        driver=mod.Driver()
        try:
            fs=[driver.load(*x[:2]) for x in (aa[family],dd[family])]
            cases=[]
            for b,k,layout in itertools.product((17,76) if family=="mmq" else (1,8),(512,768),layouts):
                c=events(driver,fs,layout,mod.inputs(b,k,"ordinary"),b,k,(k+511)//512*512)
                cases.append(dict(batch=b,k=k,layout=layout,**c))
            report["events"][family]=dict(cases=cases,median_ratio=S.median(c["ratio"] for c in cases))
            save()
        finally:driver.close()
    binaries={};refs={};envs={}
    import shutil
    for label in L.MATRIX:
        dest=a.replay/("catalogue-"+label)
        root,rr,mm=L.scope.inventory(dest)
        L.policy.verify_files(root,rr)
        sr=L.receipt(rr,mm)
        v=old["variants"][label]
        require(sr==v["scope"] and R.sha(root/L.policy.FILENAME)==v["math_sha256"],"catalogue drift")
        pp=L.policy.validate(L.policy.load(root,[r for _,r in rr.values()],61),
                             L.policy.image_pairs([r for _,r in rr.values()]),61)
        changed={tuple(x) for x in v["changed_profiles"]}
        work=out/label;work.mkdir()
        e=dict(env,DKR_EMBED_TYPED_DIR=str(root))
        if label!="A":
            e.pop("DKR_EMBED_QUALIFICATION_FILE");e.pop("DKR_EMBED_QUALIFICATION_SHA256")
        binary,info=R.build(work,e)
        saved=work/"model-bin";shutil.copy2(binary,saved)
        require(R.sha(saved)==info["binary_sha256"],"binary copy drift")
        binaries[label]=saved;envs[label]=e
        ref,meta=R.run(saved,work,e,a,"trace-cubin","cubin",True,scope_id=sr["scope_id"])
        idx=L.diagnostic_index(qualification,rr,pp,changed)
        trace=R.trace((work/"trace-cubin.log").read_text(),"cubin",idx,natives,
                      diagnostic_math_sha=v["math_sha256"] if label!="A" else None)
        require(L.executed(trace)==L.executed(v["trace"]),"dispatch drift")
        prior=R.read(a.replay/label/"trace-cubin.json")
        require(R.sha(a.replay/label/"trace-cubin.json")==v["run"]["report_sha256"],"prior trace drift")
        require(R.passed(R.compare(ref,prior),"exact") and R.passed(R.repeat(ref),"exact"),"replay drift")
        refs[label]=ref
        report["variants"][label]=dict(build=info,saved_binary=str(saved),scope_id=sr["scope_id"],
                                       trace=trace,performance=[])
        save()
    labels=list(L.MATRIX)
    for i in range(a.rounds):
        order=labels[i%4:]+labels[:i%4]
        if (i//4)%2:order.reverse()
        for label in order:
            v=report["variants"][label];work=out/label
            require(R.sha(binaries[label])==v["build"]["binary_sha256"],"binary drift")
            doc,meta=R.run(binaries[label],work,envs[label],a,f"perf-{i+1}","cubin",False,
                           scope_id=v["scope_id"])
            require(R.passed(R.compare(doc,refs[label]),"exact") and R.passed(R.repeat(doc),"exact"),
                    "untraced divergence")
            v["performance"].append(R.performance(doc,meta));save()
    for label,v in report["variants"].items():
        v["medians"]=summarize(v["performance"])
        peaks=[r["sampled_peak_vram_mib"] for r in v["performance"] if r["sampled_peak_vram_mib"] is not None]
        v["sampled_peak_vram_mib"]=max(peaks) if peaks else None
    require(R.sha(a.gguf)==inputs["model_sha256"],"model drift")
    report.update(status="COMPLETE",model_performance_measured=True,untraced_exact=True,
                  timing_note="CUDA event stream interval includes possible submission gaps",
                  admission="REVIEW_REQUIRED",all_dtypes_qualified=False)
    save()
    print(P+"COMPLETE production_promotion_approved=false")
    print("REPORT=",out/"report.json")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
