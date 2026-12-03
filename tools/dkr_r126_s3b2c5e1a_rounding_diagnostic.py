#!/usr/bin/env python3
"""Replay anomalous C.5E.1A cases without compilation.

Preserve the original failed qualification. Diagnose its rounded-reference
metric separately from an interval projected through F16 rounding.
The FP32 error budget is inherited from the original heuristic, not a
certified hardware error bound. No numerical-policy promotion.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import dkr_r126_s3b2c5e1a_rms_residual_oracle as rms
import dkr_r126_s3b2c5c3_mmvq_propagation_oracle as prop

require,sha=rms.require,rms.sha
A,B,S,D,E=rms.VARIANTS
PREVIOUS_SHA="3c0e7f77ae836d59f8b4102194066cbf883a754272148a8a937e5a47373f2172"


def selected(c):
    return (any(d["tolerance_exceeded"] for fs in c["reference"].values() for d in fs.values())
            or any(not d["exact"] for fs in c["comparisons"].values() for d in fs.values()))


def interval(value,budget):
    require(math.isfinite(value) and math.isfinite(budget) and budget>=0,"invalid interval")
    return rms.half(value-budget),rms.half(value+budget)


def raw_reference(data,rows,width,mode,eps1,eps2):
    x,r,w,nw=map(rms.unpack,(data["x"],data["r"],data["w"],data["nw"]))
    scale=rms.unpack(data["scale"])[0] if mode.endswith("scaled") else 1.0
    residual=[];normalized=[];budgets=[];normalizers=[]
    for row in range(rows):
        base=row*width
        xv=x[base:base+width];rv=r[base:base+width]
        inv=1/math.sqrt(math.fsum(t*t for t in xv)/width+eps1)
        v=[(s+t*inv*a)*scale for s,t,a in zip(rv,xv,w)]
        # Same FP32 allowance as original oracle, but apply it before
        # F16 rounding instead of comparing two already-rounded values
        # to an allowance containing a single half-ULP term.
        budgets.extend(2e-6*(abs(s)+abs(t*inv*a))*abs(scale)
                       for s,t,a in zip(rv,xv,w))
        residual.extend(v)
        denom=math.sqrt(math.fsum(t*t for t in v)/width+eps2)
        normalized.extend(rms.half(z)*a/denom for z,a in zip(v,nw))
        normalizers.append(dict(row=row,first_inv=inv,second_denom=denom))
    return residual,budgets,normalized,normalizers


def point(data,index,width):
    return dict(row=index//width,column=index%width,
                value=struct.unpack_from("<e",data,2*index)[0],
                bits="0x%04x"%struct.unpack_from("<H",data,2*index)[0])


def self_test():
    # A true value close to a midpoint can round to either adjacent half
    # after a tiny FP32 perturbation, even though the two half values
    # are one full ULP apart.
    value=1+2**-11-2**-24
    lo,hi=interval(value,2**-22)
    require(lo==1 and hi==1+2**-10,"midpoint interval")
    require(not lo<=1+2**-9<=hi,"two ULP error accepted")
    lo,hi=interval(-value,2**-22)
    require(lo==-(1+2**-10) and hi==-1,"negative midpoint")
    require(interval(0,0)==(0,0),"zero interval")
    print("DKR_R126_S3B2C5E1A_ROUNDING_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for n in ("scope","previous-report","output"):
        parser.add_argument("--"+n,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope and args.previous_report and args.output,"missing arguments")
    prev=args.previous_report.resolve(strict=True)
    require(prev.is_file() and prev.stat().st_size<=16*1024*1024,"report type/size")
    raw=prev.read_bytes()
    require(sha(raw)==PREVIOUS_SHA,"previous report digest mismatch")
    old=json.loads(raw)
    require(old["schema"]=="DKR-R126-S3B2C5E1A-RMS-RESIDUAL-V1" and old["status"]=="COMPLETE"
            and old["baseline_exact"] and old["same_standard_exact"] and not old["same_fast_exact"]
            and not old["scalar_reference_pass"] and len(old["cases"])==544,"previous evidence")
    cases=[(i,c) for i,c in enumerate(old["cases"]) if selected(c)]
    require(len(cases)==105,"anomaly coverage")
    root=args.scope.resolve(strict=True);out=args.output.resolve()
    require(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (root,prev.parent)),
            "overlapping evidence/output roots")
    image=rms.admitted(root)
    require(image[2]==old["admitted"],"admitted image drift")
    images={A:image[:2]}
    for v in (B,S,D,E):
        reused=prop.reused_image(prev,old,v,rms.static_entries if v in (D,E) else rms.typed_entries)
        require(reused[1]==old["builds"][v]["entries"],"entry drift")
        images[v]=reused[:2]
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-S3B2C5E1A-ROUNDING-DIAGNOSTIC-V1",status="INCOMPLETE",
                previous_report_sha256=PREVIOUS_SHA,admitted=image[2],compilation=False,
                original_gate_passed=False,model_attribution=False,formal_error_bound=False,cases=[])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    driver=rms.Driver()
    try:
        functions={v:driver.load(*p) for v,p in images.items()}
        for index,c in cases:
            rows,width,pattern,mode,eps1,eps2,unaligned=map(c.get,
                ("rows","width","pattern","mode","eps1","eps2","unaligned"))
            data=rms.fixture(rows,width,pattern,eps1)
            require({k:sha(d) for k,d in data.items()}==c["input_sha256"],"fixture replay drift")
            outputs=driver.evaluate_rms(functions,data,rows,width,mode,eps1,eps2,unaligned)
            hashes={v:{k:sha(d) for k,d in fs.items()} for v,fs in outputs.items()}
            require(hashes==c["output_sha256"],"GPU output replay drift: "+str(index))
            ref,_=rms.reference(data,rows,width,mode,eps1,eps2)
            residual,budgets,normalized,normalizers=raw_reference(data,rows,width,mode,eps1,eps2)
            require(rms.pack(rms.half(x) for x in residual)==ref["residual"][0],"raw reference drift")
            details={}; historical=[]; counts={}
            for v,fs in outputs.items():
                details[v]=[];counts[v]=dict(original_exceeded=0,interval_exceeded=0,
                                             original_exceeded_inside_interval=0)
                for label,d in fs.items():
                    require(rms.metrics(d,ref[label])==c["reference"][v][label],"metric replay drift")
                    if label!="residual":
                        require(c["reference"][v][label]["tolerance_exceeded"]==0,"unexpected normalized failure")
                        continue
                    for i,(a,b,t,z,budget) in enumerate(zip(rms.unpack(d),rms.unpack(ref[label][0]),
                                                           ref[label][1],residual,budgets)):
                        old_fail=abs(a-b)>t
                        lo,hi=interval(z,budget)
                        new_fail=not lo<=a<=hi
                        counts[v]["original_exceeded"]+=old_fail
                        counts[v]["interval_exceeded"]+=new_fail
                        counts[v]["original_exceeded_inside_interval"]+=old_fail and not new_fail
                        if old_fail or new_fail:
                            details[v].append(dict(**point(d,i,width),ideal_rounded=b,ideal_unrounded=z,
                                original_tolerance=t,fp32_budget=budget,rounded_interval=[lo,hi],
                                original_exceeded=old_fail,interval_exceeded=new_fail,
                                input=struct.unpack_from("<e",data["x"],2*i)[0],
                                skip=struct.unpack_from("<e",data["r"],2*i)[0],
                                weight=struct.unpack_from("<e",data["w"],2*(i%width))[0]))
                require(counts[v]["original_exceeded"]==sum(d["tolerance_exceeded"]
                        for d in c["reference"][v].values()),"original failure count drift")
            for label,d in outputs[B].items():
                other=outputs[D][label]
                for i in range(len(d)//2):
                    if d[2*i:2*i+2]!=other[2*i:2*i+2]:
                        historical.append(dict(label=label,values={v:point(fs[label],i,width)
                            for v,fs in outputs.items()},ideal_unrounded=(residual if label=="residual"
                            else normalized)[i],ideal_rounded=struct.unpack_from("<e",ref[label][0],2*i)[0],
                            residual=point(outputs[B]["residual"],i,width),
                            norm_weight=struct.unpack_from("<e",data["nw"],2*(i%width))[0],
                            cpu_normalizers=normalizers[i//width]))
            report["cases"].append(dict(index=index,rows=rows,width=width,pattern=pattern,
                mode=mode,unaligned=unaligned,output_sha256=hashes,counts=counts,
                rounding_details=details,historical_differences=historical))
            if historical:
                print("HISTORICAL",index,json.dumps(historical),flush=True)
            print("CASE",index,rows,width,pattern,mode,json.dumps(counts),flush=True)
            save()
    finally:
        driver.close()
    totals={v:{k:sum(c["counts"][v][k] for c in report["cases"])
               for k in ("original_exceeded","interval_exceeded","original_exceeded_inside_interval")}
            for v in rms.VARIANTS}
    require(all(v["original_exceeded"]==134 for v in totals.values()),"original total drift")
    historical=[d for c in report["cases"] for d in c["historical_differences"]]
    require(len(historical)==1,"historical difference count")
    report.update(status="COMPLETE",replay_exact=True,totals=totals,historical_differences=historical,
                  diagnostic_selected_cases_only=True)
    save()
    print("DKR_R126_S3B2C5E1A_ROUNDING_REPLAY=EXACT cases=105")
    print("DKR_R126_S3B2C5E1A_ROUNDING_TOTALS="+json.dumps(totals))
    print("DKR_R126_S3B2C5E1A_HISTORICAL_DIVERGENCE=REPRODUCED words=1")
    print("DKR_R126_S3B2C5E1A_ROUNDING_DIAGNOSTIC=COMPLETE original_gate_passed=false")
    print("REPORT=",path)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
