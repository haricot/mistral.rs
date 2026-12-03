#!/usr/bin/env python3
"""Replay C.5C.1 row encoder divergences through qualified SM61 MMVQ.
No compilation. Reuse the two admitted operator CUBINs, typed fast
operator CUBINs from C.5C.2 and typed fast encoder from C.5C.1.
The scalar delta reference is computed from actual packed Q8_1 and GGUF
weights; it is not an emulator of intermediate FP32/F16 rounding.
"""
import argparse
import hashlib
import itertools
import json
import math
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_s3b2c5c2_mmvq_operator_oracle as op

require,sha=glu.require,glu.sha
A,B,F,D,E=glu.VARIANTS
OPERATOR_REPORT_SHA="8bc7c41a002aa0c09450a5803a074286168f3cf6b8914e0e101a10e636184cc2"
BATCH,K,PADDED=8,768,1024
WIDTHS=(64,65,512,2048,4096)
# (batch row, absolute input column, standard q, fast q).
EXPECTED={
    "ordinary": [(3,502,63,64)],
    "zero": [(4,182,63,64)],
    "tiny": [(4,77,64,63)],
    "threshold": [],
    "constant": [],
}


def read_report(path,digest,schema):
    path=path.resolve(strict=True)
    require(path.is_file() and path.stat().st_size<=16*1024*1024,"report size/type")
    raw=path.read_bytes()
    require(sha(raw)==digest,"report digest mismatch: "+str(path))
    doc=json.loads(raw)
    require(doc["schema"]==schema and doc["status"]=="COMPLETE"
            and doc["baseline_exact"] and doc["same_fast_exact"]
            and doc["same_standard_exact"],"previous evidence incomplete")
    return path,doc


def reused_image(report_path,report,name,parse):
    ptx=report_path.parent/(name+".ptx")
    cubin=report_path.parent/(name+".cubin")
    info=report["builds"][name]
    require(not ptx.is_symlink() and not cubin.is_symlink(),"symlink diagnostic image")
    require(ptx.is_file() and cubin.is_file(),"missing diagnostic image: "+name)
    require(sha(ptx.read_bytes())==info["ptx_sha256"] and
            sha(cubin.read_bytes())==info["cubin_sha256"],"diagnostic image drift: "+name)
    names=parse(ptx.read_text())
    return cubin,names,dict(path=str(cubin),ptx_sha256=info["ptx_sha256"],
                             cubin_sha256=info["cubin_sha256"],entries=names)


def changes(a,b,batch,k,padded,pattern):
    require(len(a)==len(b)==batch*(padded//32)*36,"packed geometry")
    result=[]
    for r,col,off,region in row.regions(batch,k,padded,pattern):
        require(a[off:off+4]==b[off:off+4],"scale or sum changed")
        da,sa,*qa=row.fields(a,off)
        db,sb,*qb=row.fields(b,off)
        require(math.isfinite(da) and da>=0 and math.isfinite(sa),"nonfinite row")
        for i,(u,v) in enumerate(zip(qa,qb)):
            if u!=v:
                require(region=="data" and abs(v-u)==1,"unexpected Q8 change")
                result.append(dict(row=r,column=col+i,q_standard=u,q_fast=v,
                                   scale=da,activation_delta=da*(v-u)))
    return result


def signatures(items):
    return [(v["row"],v["column"],v["q_standard"],v["q_fast"]) for v in items]


def scalar_delta(fmt,weights,n,k,batch,items):
    """Delta of the ideal scalar product of the actual dequantized buffers."""
    size=mat.FORMATS[fmt][2]
    stride=k//256*size
    require(len(weights)==n*stride,"weight geometry")
    expected=[0.0]*(n*batch)
    grouped={}
    for item in items:
        r,col=item["row"],item["column"]
        require(0<=r<batch and 0<=col<k,"delta coordinate")
        grouped.setdefault(r,[]).append(item)
    for j in range(n):
        cache={}
        for r,group in grouped.items():
            terms=[]
            for item in group:
                block,col=divmod(item["column"],256)
                if block not in cache:
                    off=j*stride+block*size
                    cache[block]=op.decode_block(fmt,weights[off:off+size])
                terms.append(cache[block][col]*item["activation_delta"])
            expected[r*n+j]=math.fsum(terms)
    return expected


def propagation(a,b,n,batch,items,expected):
    require(len(a)==len(b)==2*n*batch and len(expected)==n*batch,"output geometry")
    affected={v["row"] for v in items}
    rows=[]
    for r in range(batch):
        x=a[2*r*n:2*(r+1)*n]
        y=b[2*r*n:2*(r+1)*n]
        stats=mat.compare(x,y)
        require(r in affected or stats["exact"],"unaffected batch row changed")
        rows.append(dict(row=r,affected=r in affected,**stats))
    observed=[v[0]-u[0] for u,v in zip(struct.iter_unpack("<e",a),struct.iter_unpack("<e",b))]
    residual=[abs(x-y) for x,y in zip(observed,expected)]
    result=mat.compare(a,b)
    result.update(rows=rows,affected_rows=sorted(affected),affected_elements=n*len(affected),
                  expected_nonzero=sum(v!=0 for v in expected),
                  expected_max_abs=max(map(abs,expected)),
                  expected_rmse=math.sqrt(math.fsum(v*v for v in expected)/len(expected)),
                  delta_residual_max_abs=max(residual),
                  delta_residual_rmse=math.sqrt(math.fsum(v*v for v in residual)/len(residual)))
    return result


def self_test():
    for fmt in op.FORMATS:
        w=mat.packed_weights(fmt,2,256,True)
        a=struct.pack("<2e32b",.25,0,*([0]*32))*16
        b=bytearray(a); b[4+7]=1
        items=changes(a,b,1,256,512,"ordinary")
        require(signatures(items)==[(0,7,0,1)],"delta location")
        expected=scalar_delta(fmt,w,2,256,1,items)
        require(expected==[.03125,.03125],"scalar delta")
        x=struct.pack("<2e",1,2);y=struct.pack("<2e",1.03125,2.03125)
        result=propagation(x,y,2,1,items,expected)
        require(result["different_words"]==2 and result["delta_residual_max_abs"]==0,"known propagation")
        bad=bytearray(a);bad[0]=1
        try:
            changes(a,bad,1,256,512,"ordinary")
        except RuntimeError:
            pass
        else:
            raise AssertionError("scale drift accepted")
        try:
            propagation(x,y,1,2,items,[.03125,0.0])
        except RuntimeError:
            pass
        else:
            raise AssertionError("unaffected row change accepted")
    print("DKR_R126_S3B2C5C3_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--scope",type=Path)
    parser.add_argument("--encoder-report",type=Path)
    parser.add_argument("--operator-report",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(all(v is not None for v in (args.scope,args.encoder_report,args.operator_report,args.output)),
            "missing arguments")
    root=args.scope.resolve(strict=True)
    out=args.output.resolve()
    ep,er=read_report(args.encoder_report,op.PREVIOUS_SHA,"DKR-R126-S3B2C5C1-ROW-ENCODER-V1")
    mp,mr=read_report(args.operator_report,OPERATOR_REPORT_SHA,"DKR-R126-S3B2C5C2-MMVQ-OPERATOR-V1")
    require(all(not out.is_relative_to(p) and not p.is_relative_to(out)
                for p in (root,ep.parent,mp.parent)),"overlapping evidence/output roots")
    require(mr["scalar_reference_pass"] and mr["encoder_policy_fixed"] and
            not mr["kernel_math_effect"] and mr["encoder_report_sha256"]==op.PREVIOUS_SHA,
            "operator qualification incomplete")
    enc,images=op.admitted(root)
    require(er["admitted"]==mr["encoder_admitted"]==enc[2] and
            mr["scope_id"]==enc[2]["scope_id"] and mr["receipt_sha256"]==enc[2]["receipt_sha256"],
            "scope/receipt/encoder identity mismatch")
    require(mr["admitted"]=={fmt:v[2] for fmt,v in images.items()},"operator admission drift")
    fast_enc=reused_image(ep,er,F,lambda p:row.row_entries(p,True))
    fast_images={fmt:reused_image(mp,mr,fmt+"_"+F,lambda p:op.typed_entries(p,fmt))
                 for fmt in op.FORMATS}
    old_enc={c["case"]:c for c in er["cases"]}
    old_op={c["case"]:c for c in mr["cases"]}
    require(len(old_enc)==30 and len(old_op)==64,"previous evidence count")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-S3B2C5C3-MMVQ-PROPAGATION-V1",status="INCOMPLETE",
                scope_id=enc[2]["scope_id"],receipt_sha256=enc[2]["receipt_sha256"],
                encoder_report_sha256=op.PREVIOUS_SHA,operator_report_sha256=OPERATOR_REPORT_SHA,
                encoder_admitted=enc[2],admitted=mr["admitted"],
                reused_fast_encoder=fast_enc[2],reused_fast_operators={f:v[2] for f,v in fast_images.items()},
                compilation=False,model_attribution=False,encoder_cases=[],cases=[])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    print("DKR_R126_S3B2C5C3_ADMISSION=VERIFIED reused_cubins=6 compilation=false",flush=True)
    driver=op.Driver()
    try:
        enc_functions={"standard":driver.load(*enc[:2])["row"],
                       "fast":driver.load(*fast_enc[:2])["row"]}
        functions={fmt:{A:driver.load(*images[fmt][:2]),F:driver.load(*fast_images[fmt][:2])}
                   for fmt in op.FORMATS}
        for pattern,wanted in EXPECTED.items():
            source=row.inputs(BATCH,K,pattern)
            name=f"b{BATCH}-k{K}-{pattern}"
            old=old_enc[name]
            packed={label:driver.encode(f,source,BATCH,K,PADDED) for label,f in enc_functions.items()}
            require(sha(source)==old["input_sha256"] and
                    sha(packed["standard"])==old["output_sha256"][A] and
                    sha(packed["fast"])==old["output_sha256"][F],"encoder replay drift: "+name)
            ref=row.reference(source,BATCH,K,PADDED,pattern)
            for data in packed.values():
                row.compare_reference(data,ref,pattern)
            items=changes(packed["standard"],packed["fast"],BATCH,K,PADDED,pattern)
            require(signatures(items)==wanted,"known encoder divergence mismatch: "+name)
            diff=row.diff(packed["standard"],packed["fast"],BATCH,K,PADDED,pattern)
            require(diff==old["comparisons"][B+"__"+F],"encoder differential report drift: "+name)
            report["encoder_cases"].append(dict(case=name,input_sha256=sha(source),
                output_sha256={v:sha(d) for v,d in packed.items()},changes=items))
            save()
            print("ENCODER_REPLAY",name,json.dumps(items),flush=True)
            for fmt,n in itertools.product(op.FORMATS,WIDTHS):
                weights=mat.packed_weights(fmt,n,K,pattern=="constant")
                expected=scalar_delta(fmt,weights,n,K,BATCH,items)
                results={label:driver.evaluate(functions[fmt],fmt,str(BATCH),
                    weights,data,n,BATCH,K,PADDED) for label,data in packed.items()}
                previous_key=f"{fmt}-b{BATCH}-k{K}-n{n}-{pattern}-{BATCH}"
                if previous_key in old_op:
                    prior=old_op[previous_key]
                    require(prior["weights_sha256"]==sha(weights) and
                            prior["encoder_sha256"]==sha(packed["standard"]) and
                            all(sha(results["standard"][v])==prior["output_sha256"][v]
                                for v in (A,F)),"C.5C.2 operator replay drift")
                comp={
                    "encoder_only_standard_kernel":propagation(results["standard"][A],
                        results["fast"][A],n,BATCH,items,expected),
                    "encoder_only_fast_kernel":propagation(results["standard"][F],
                        results["fast"][F],n,BATCH,items,expected),
                    "kernel_only_standard_encoder":mat.compare(results["standard"][A],results["standard"][F]),
                    "kernel_only_fast_encoder":mat.compare(results["fast"][A],results["fast"][F]),
                    "combined":mat.compare(results["standard"][A],results["fast"][F]),
                }
                record=dict(case=previous_key,format=fmt,n=n,batch=BATCH,k=K,pattern=pattern,
                    prior_operator_replayed=previous_key in old_op,
                    weights_sha256=sha(weights),encoder_sha256={v:sha(d) for v,d in packed.items()},
                    output_sha256={label:{v:sha(d) for v,d in values.items()}
                                   for label,values in results.items()},comparisons=comp)
                report["cases"].append(record)
                save()
                p=comp["encoder_only_standard_kernel"]
                print("CASE",previous_key,json.dumps(dict(
                    affected_elements=p["affected_elements"],different_words=p["different_words"],
                    max_abs=p["max_abs"],rmse=p["rmse"],expected_max_abs=p["expected_max_abs"],
                    delta_residual_max_abs=p["delta_residual_max_abs"],
                    kernel_standard_differences=comp["kernel_only_standard_encoder"]["different_words"],
                    kernel_fast_differences=comp["kernel_only_fast_encoder"]["different_words"])),flush=True)
    finally:
        driver.close()
    report["summary"]={}
    for fmt,pattern in itertools.product(op.FORMATS,EXPECTED):
        cases=[c for c in report["cases"] if c["format"]==fmt and c["pattern"]==pattern]
        result={}
        for label in cases[0]["comparisons"]:
            values=[c["comparisons"][label] for c in cases]
            total=sum(v["elements"] for v in values)
            item=dict(cases=len(values),elements=total,exact_cases=sum(v["exact"] for v in values),
                different_words=sum(v["different_words"] for v in values),
                max_abs=max(v["max_abs"] for v in values),
                rmse=math.sqrt(math.fsum(v["rmse"]**2*v["elements"] for v in values)/total))
            if label.startswith("encoder_only"):
                item.update(affected_elements=sum(v["affected_elements"] for v in values),
                    expected_nonzero=sum(v["expected_nonzero"] for v in values),
                    expected_max_abs=max(v["expected_max_abs"] for v in values),
                    delta_residual_max_abs=max(v["delta_residual_max_abs"] for v in values))
            result[label]=item
        report["summary"][fmt+"_"+pattern]=result
        print("SUMMARY",fmt,pattern,json.dumps(result),flush=True)
    cases=report["cases"]
    replayed=sum(c["prior_operator_replayed"] for c in cases)
    require(len(cases)==50 and replayed==8 and sum(len(c["changes"]) for c in report["encoder_cases"])==3,
            "coverage/replay count")
    effect=lambda label:any(not c["comparisons"][label]["exact"] for c in cases)
    report.update(status="COMPLETE",known_encoder_replay=True,prior_operator_replayed=replayed,
                  unaffected_rows_exact=True,encoder_propagation_standard=effect("encoder_only_standard_kernel"),
                  encoder_propagation_fast=effect("encoder_only_fast_kernel"),
                  kernel_effect_standard_input=effect("kernel_only_standard_encoder"),
                  kernel_effect_fast_input=effect("kernel_only_fast_encoder"))
    save()
    print("DKR_R126_S3B2C5C3_ENCODER_REPLAY=EXACT changed_q=3 control_cases=2")
    print("DKR_R126_S3B2C5C3_OPERATOR_REPLAY=EXACT cases="+str(replayed))
    for label,key in (("ENCODER_PROPAGATION_STANDARD","encoder_propagation_standard"),
                      ("ENCODER_PROPAGATION_FAST","encoder_propagation_fast"),
                      ("KERNEL_EFFECT_STANDARD_INPUT","kernel_effect_standard_input"),
                      ("KERNEL_EFFECT_FAST_INPUT","kernel_effect_fast_input")):
        print("DKR_R126_S3B2C5C3_"+label+"="+("OBSERVED" if report[key] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5C3_ORACLE=COMPLETE cases=50 unaffected_rows_exact=true compilation=false model_attribution=false")
    print("REPORT=",path)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
