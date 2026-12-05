#!/usr/bin/env python3
"""6D.3 F16 encoder policy decision; reuse sealed 6D.2B images, no promotion."""
import argparse
import itertools
import math
import statistics
import struct
import time
from pathlib import Path
from types import SimpleNamespace
import dkr_r126_s3b2c6d2b_encoder_replay as lab

R=lab.replay
M=lab.mmq
V=lab.row
G=lab.glu
require=R.require
P="DKR_R126_S3B2C6D3_"

def metrics(data,source,b,k,padded,layout):
    xs=[x[0] for x in struct.iter_unpack("<e",source)]
    errors=[]; scale=[]; sums=[]; qdelta=[]
    for i in range(b):
        for j in range(0,k,32):
            x=xs[i*k+j:i*k+j+32]
            a=max(map(abs,x)); ideal=a/127
            if layout=="row":
                d,s,*q=V.fields(data,V.group_offset(i,j,padded))
            else:
                o=((j//128)*b+i)*144; g=(j%128)//32
                if layout=="d4":
                    d=struct.unpack_from("<f",data,o+4*g)[0];s=None
                else:
                    d,s=struct.unpack_from("<2e",data,o+4*g)
                q=struct.unpack_from("<32b",data,o+16+32*g)
            require(math.isfinite(d) and d>=0 and all(-127<=v<=127 for v in q),"invalid quantization")
            scale.append(abs(d-ideal))
            if s is not None:
                require(math.isfinite(s),"invalid sum")
                sums.append(abs(s-math.fsum(x)))
            qdelta.extend(abs(v-V.ideal_q(z,a)) for v,z in zip(q,x))
            errors.extend(abs(d*v-z) for v,z in zip(q,x))
    return dict(rmse=math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
                max_abs=max(errors),scale_max=max(scale),sum_max=max(sums,default=0),
                q_max=max(qdelta),q_differences=sum(v!=0 for v in qdelta))

def images(root,report,label):
    dest=root/("catalogue-"+label)
    _,rr,mm=lab.scope.inventory(dest)
    lab.policy.verify_files(dest,rr)
    require(lab.receipt(rr,mm)==report["variants"][label]["scope"],"scope drift")
    require(R.sha(dest/lab.policy.FILENAME)==report["variants"][label]["math_sha256"],"policy drift")
    pairs=lab.encoder_pairs(rr)
    result={}
    for family,pair in pairs.items():
        p,r=next((p,r) for p,r in rr.values() if lab.pair(r)==pair)
        pt=p.parent/r["artifact"];cu=p.parent/r["cubin_artifact"]
        names=M.typed_entries(pt.read_text()) if family=="mmq" else V.row_entries(pt.read_text(),True)
        result[family]=(cu,names,pair)
    return result

def bench(driver,fn,layout,source,b,k,padded):
    import ctypes as C
    x=driver.alloc(len(source))
    try:
        y=driver.alloc(b*(padded//32)*36)
        try:
            driver.copy_in(x,source)
            if layout=="row":
                args=[V.U64(x),V.U64(y),V.I32(k),V.I32(padded)]
                grid=(padded//256,b,1);block=256
            else:
                args=M.launch_args("A_admitted",x,y,k,padded,b)
                grid=(b,padded//512,1);block=128
            ptrs=(M.P*len(args))(*(C.addressof(a) for a in args))
            def batch(n):
                t=time.perf_counter()
                for _ in range(n):
                    driver.call("cuLaunchKernel",fn,*grid,block,1,1,0,None,ptrs,None)
                driver.call("cuCtxSynchronize")
                return (time.perf_counter()-t)/n
            batch(30)
            return statistics.median(batch(100) for _ in range(5))
        finally:driver.call("cuMemFree_v2",y)
    finally:driver.call("cuMemFree_v2",x)

def decide(cases):
    # Conservative default: no worsening on any tested case, and >3% median
    # launch-inclusive gain. This is a screening rule, not a formal error bound.
    keys=("rmse","max_abs","scale_max","sum_max","q_max","q_differences")
    ok=all(c["fast"][k]<=c["standard"][k] for c in cases for k in keys)
    ratio=statistics.median(c["fast_seconds"]/c["standard_seconds"] for c in cases)
    return dict(numerical_nonworsening=ok,median_time_ratio=ratio,
                candidate="Fast" if ok and ratio<.97 else "Standard")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--replay",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--gguf",type=Path)
    a=p.parse_args()
    if a.self_test:
        src=struct.pack("<32e",*([1]*32))
        packed=struct.pack("<2e32b",1/127,32,*([127]*32))
        m=metrics(packed,src,1,32,32,"row")
        require(m["q_max"]==0 and m["rmse"]<.001,"reference")
        require(decide([dict(fast=m,standard=m,fast_seconds=.9,standard_seconds=1)])["candidate"]=="Fast","decision")
        print(P+"SELF_TEST=PASS gpu=false");return 0
    require(a.replay and a.output and a.gguf,"missing arguments")
    root=a.replay.resolve(strict=True);out=a.output.resolve()
    require(not out.is_relative_to(root) and not root.is_relative_to(out),"overlapping roots")
    doc=R.read(root/"report.json")
    require(doc["schema"]=="DKR-R126-6D2B-DIAGNOSTIC-V1" and doc["status"]=="COMPLETE","incomplete replay")
    require(not doc["unexercised_interventions"],"unexercised intervention")
    require(R.sha(a.gguf)==doc["inputs"]["model_sha256"],"model drift")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-6D3-POLICY-SCREEN-V1",status="INCOMPLETE",
                replay_sha256=R.sha(root/"report.json"),families={},production_promotion_approved=False)
    def save():lab.write(out/"report.json",report)
    save()
    aa=images(root,doc,"A");dd=images(root,doc,"D")
    for family,mod,layouts in (("mmq",M,("d4","ds4")),("mmvq",V,("row",))):
        driver=mod.Driver()
        cases=[]
        try:
            fs=[driver.load(*x[:2]) for x in (aa[family],dd[family])]
            for b,k,layout,pattern in itertools.product((17,76) if family=="mmq" else (1,8),
                    (512,768),layouts,("ordinary","threshold","zero")):
                padded=(k+511)//512*512;src=mod.inputs(b,k,pattern)
                # Existing guarded evaluator expects five variants. For MMQ
                # historical ABI slots cannot be reused: use typed-only adapter.
                names=mod.VARIANTS
                try:
                    mod.VARIANTS=("A_standard","B_fast")
                    if family=="mmq":
                        res=driver.evaluate_plain(fs,layout,src,k,b,padded)
                        for data in res.values():M.check_typed_zero(data,b,k,padded,layout,pattern)
                    else:
                        res=driver.evaluate_row(fs,src,b,k,padded)
                        ref=V.reference(src,b,k,padded,pattern)
                        for data in res.values():V.compare_reference(data,ref,pattern)
                finally:mod.VARIANTS=names
                c=dict(batch=b,k=k,layout=layout,pattern=pattern,
                       standard=metrics(res["A_standard"],src,b,k,padded,layout),
                       fast=metrics(res["B_fast"],src,b,k,padded,layout))
                order=(0,1) if len(cases)%2==0 else (1,0)
                for i in order:
                    c[("standard","fast")[i]+"_seconds"]=bench(driver,fs[i][layout],layout,src,b,k,padded)
                cases.append(c)
                print(P+"CASE="+family+" "+str((b,k,layout,pattern)),flush=True)
        finally:driver.close()
        report["families"][family]=dict(cases=cases,decision=decide(cases),
            standard_pair=aa[family][2],fast_pair=dd[family][2])
        save()
    enabled=tuple(f for f in ("mmq","mmvq") if report["families"][f]["decision"]["candidate"]=="Fast")
    label=next(k for k,v in lab.MATRIX.items() if v==enabled)
    report.update(status="SCREEN_COMPLETE",candidate_variant=label,
                  model_performance_qualified=False,all_dtypes_qualified=False,
                  timing_kind="host launch plus synchronized batch, not CUDA event")
    save()
    print(P+"SCREEN_COMPLETE candidate="+label+" production_promotion_approved=false")
    print("REPORT=",out/"report.json")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
