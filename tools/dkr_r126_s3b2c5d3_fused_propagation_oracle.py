#!/usr/bin/env python3
"""D.3A: Row -> fused QKV/GLU; D.3B: GLU Q8_1 -> MMQ.

No compilation or production mutation. Factorial 2x2 comparisons use
the same packed weights, independently changing encoder and operator
math policies. Interaction is measured as a difference of differences
of the actual F16 values, not attributed to a particular instruction.
"""
import argparse
import itertools
import json
import math
import re
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_s3b2c5c2_mmvq_operator_oracle as op
import dkr_r126_s3b2c5c3_mmvq_propagation_oracle as prop
import dkr_r126_s3b2c5d1_fused_qkv_oracle as qkv
import dkr_r126_s3b2c5d2_fused_glu_oracle as fg
import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope_tools

A,B,F,D,E=glu.VARIANTS
require,sha=glu.require,glu.sha
U64,I32=glu.U64,glu.I32
GLU_REPORT_SHA="4c5cb806a2d85b6963a60338ee59e2d4ecefa86c3766bcef3817c2d086a67719"
PROP_REPORT_SHA="0818004d8eeca754fdfd94f2d201da20dea2632edead930c152a18c3cbdaba64"
BATCH,K,PADDED=8,768,1024
WIDTHS=(64,65,512,2048,4096)
SHAPES=(*qkv.SHAPES,(512,128,128),(2048,512,512),(4096,1024,1024))


def local_report(path,schema):
    # Older C.4/C.5B reports are only present on the qualification host.
    # Record their actual hashes, validate content and replay; do not
    # describe these as independently pre-pinned report digests.
    path=path.resolve(strict=True)
    require(path.is_file() and path.stat().st_size<=16*1024*1024,"report size/type")
    raw=path.read_bytes()
    doc=json.loads(raw)
    require(doc["schema"]==schema and doc["status"]=="COMPLETE","incomplete local report")
    return path,doc,sha(raw)


def image(path,record,name,parse):
    ptx=path.parent/(name+".ptx")
    cubin=path.parent/(name+".cubin")
    require(not ptx.is_symlink() and not cubin.is_symlink(),"diagnostic symlink")
    require(sha(ptx.read_bytes())==record["ptx_sha256"] and
            sha(cubin.read_bytes())==record["cubin_sha256"],"diagnostic image drift: "+name)
    return cubin,parse(ptx.read_text()),dict(path=str(cubin),ptx_sha256=record["ptx_sha256"],
                                         cubin_sha256=record["cubin_sha256"])


def f16(data):
    return [v[0] for v in struct.iter_unpack("<e",data)]


def factorial(ss,sf,fs,ff,n,batch,affected):
    # First letter = encoder, second = operator.
    require(all(len(x)==2*n*batch for x in (ss,sf,fs,ff)),"factorial geometry")
    pairs={"encoder_standard_kernel":(ss,fs),"encoder_fast_kernel":(sf,ff),
           "kernel_standard_input":(ss,sf),"kernel_fast_input":(fs,ff),
           "combined":(ss,ff)}
    comparisons={label:mat.compare(x,y) for label,(x,y) in pairs.items()}
    for label in ("encoder_standard_kernel","encoder_fast_kernel"):
        x,y=pairs[label]
        for r in range(batch):
            require(r in affected or x[2*r*n:2*(r+1)*n]==y[2*r*n:2*(r+1)*n],
                    "encoder changed an unaffected batch row")
        comparisons[label]["affected_elements"]=len(affected)*n
    vals=list(map(f16,(ss,sf,fs,ff)))
    interaction=[(d-c)-(b-a) for a,b,c,d in zip(*vals)]
    return dict(comparisons=comparisons,interaction=dict(
        elements=len(interaction),numeric_differences=sum(x!=0 for x in interaction),
        max_abs=max(map(abs,interaction)),
        rmse=math.sqrt(math.fsum(x*x for x in interaction)/len(interaction))))


def digest_outputs(result):
    return {e:{v:sha(d) for v,d in fs.items()} for e,fs in result.items()}


def summarize(records):
    result={}
    for family in sorted({c["family"] for c in records}):
        rows=[c for c in records if c["family"]==family]
        summary={}
        for label in rows[0]["comparisons"]:
            values=[c["comparisons"][label] for c in rows]
            total=sum(x["elements"] for x in values)
            summary[label]=dict(cases=len(values),elements=total,
                different_words=sum(x["different_words"] for x in values),
                numeric_differences=sum(x["numeric_differences"] for x in values),
                max_abs=max(x["max_abs"] for x in values),
                rmse=math.sqrt(math.fsum(x["rmse"]**2*x["elements"] for x in values)/total))
            if label.startswith("encoder_"):
                summary[label]["affected_elements"]=sum(x["affected_elements"] for x in values)
        values=[c["interaction"] for c in rows]
        total=sum(x["elements"] for x in values)
        summary["interaction"]=dict(elements=total,
            numeric_differences=sum(x["numeric_differences"] for x in values),
            max_abs=max(x["max_abs"] for x in values),
            rmse=math.sqrt(math.fsum(x["rmse"]**2*x["elements"] for x in values)/total))
        result[family]=summary
        print("SUMMARY",family,json.dumps(summary),flush=True)
    return result


def self_test():
    p=lambda *x:struct.pack("<"+"e"*len(x),*x)
    r=factorial(p(1,2),p(1,3),p(2,2),p(4,3),1,2,{0})
    require(r["interaction"]["numeric_differences"]==1 and
            r["interaction"]["max_abs"]==2,"interaction reference")
    require(r["comparisons"]["encoder_standard_kernel"]["different_words"]==1,
            "encoder isolation")
    try:
        factorial(p(1,2),p(1,2),p(2,3),p(2,3),1,2,{0})
    except RuntimeError:
        pass
    else:
        raise AssertionError("unaffected row change accepted")
    require(factorial(p(1),p(1),p(1),p(1),1,1,set())["interaction"]["max_abs"]==0,
            "control")
    print("DKR_R126_S3B2C5D3_SELF_TEST=PASS gpu=false")


def output_root(out,*roots):
    require(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in roots),
            "overlapping evidence/output roots")
    out.mkdir(parents=True,exist_ok=False)


def writer(out,report):
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return path,save


def run_row(args,root,out):
    ep,er=prop.read_report(args.encoder_report,op.PREVIOUS_SHA,"DKR-R126-S3B2C5C1-ROW-ENCODER-V1")
    mp,mr=prop.read_report(args.operator_report,prop.OPERATOR_REPORT_SHA,"DKR-R126-S3B2C5C2-MMVQ-OPERATOR-V1")
    qp,qr=prop.read_report(args.qkv_report,fg.QKV_REPORT_SHA,"DKR-R126-S3B2C5D1-FUSED-QKV-V1")
    gp,gr=prop.read_report(args.glu_report,GLU_REPORT_SHA,"DKR-R126-S3B2C5D2-FUSED-GLU-V1")
    pp,pr,pdigest=local_report(args.propagation_report,"DKR-R126-S3B2C5C3-MMVQ-PROPAGATION-V1")
    require(pdigest==PROP_REPORT_SHA and pr["known_encoder_replay"] and pr["unaffected_rows_exact"],
            "Row propagation evidence drift")
    enc,plain=op.admitted(root)
    fused=fg.admitted(root,enc)
    qi=qkv.admitted(root,enc)
    require(er["admitted"]==mr["encoder_admitted"]==qr["encoder_admitted"]==
            gr["encoder_admitted"]==pr["encoder_admitted"]==enc[2],"encoder drift")
    require(qr["admitted"]==gr["admitted"]=={f:v[2] for f,v in fused.items()} and
            mr["admitted"]==gr["separate_admitted"]=={f:v[2] for f,v in plain.items()},
            "operator drift")
    require(qr["scalar_reference_pass"] and qr["separate_exact"] and qr["packed_rectangular_exact"]
            and not qr["kernel_math_effect"] and gr["scalar_reference_pass"] and gr["kernel_math_effect"],
            "fused qualification incomplete")
    require(len(er["cases"])==30 and len(qr["cases"])==168 and len(gr["cases"])==360
            and len(pr["cases"])==50,"previous coverage")
    fast_enc=prop.reused_image(ep,er,F,lambda p:row.row_entries(p,True))
    fast={f:prop.reused_image(qp,qr,f+"_"+F,lambda p:fg.entries(p,f,True)) for f in op.FORMATS}
    for f in fast:
        require(all(fast[f][2][k]==gr["reused"][f][F][k] for k in ("path","ptx_sha256","cubin_sha256")),
                "GLU/QKV fast image drift")
    output_root(out,root,ep.parent,mp.parent,qp.parent,gp.parent,pp.parent)
    report=dict(schema="DKR-R126-S3B2C5D3A-ROW-FUSED-V1",status="INCOMPLETE",
        scope_id=enc[2]["scope_id"],receipt_sha256=enc[2]["receipt_sha256"],
        encoder_report_sha256=op.PREVIOUS_SHA,operator_report_sha256=prop.OPERATOR_REPORT_SHA,
        qkv_report_sha256=fg.QKV_REPORT_SHA,glu_report_sha256=GLU_REPORT_SHA,
        propagation_report_sha256=PROP_REPORT_SHA,admitted={f:v[2] for f,v in fused.items()},
        fast={f:v[2] for f,v in fast.items()},fast_encoder=fast_enc[2],
        compilation=False,model_attribution=False,encoder_cases=[],cases=[],sensitive_replay=[])
    path,save=writer(out,report)
    save()
    print("DKR_R126_S3B2C5D3A_ADMISSION=VERIFIED compilation=false",flush=True)
    erows={c["case"]:c for c in er["cases"]}
    prows={c["case"]:c for c in pr["encoder_cases"]}
    qrows={(c["format"],c["batch"],c["k"],tuple(c["rows"]),c["pattern"],c["mode"]):c for c in qr["cases"]}
    grows={c["case"]:c for c in gr["cases"]}
    # Both driver subclasses derive from op.Driver and add disjoint methods.
    class Driver(qkv.Driver,fg.Driver):
        pass
    driver=Driver()
    try:
        encf={"standard":driver.load(*enc[:2])["row"],"fast":driver.load(*fast_enc[:2])["row"]}
        qfunc={}; gfunc={}; pfunc={}
        for fmt in op.FORMATS:
            names={**{v: qkv.entry(fmt,v) for v in ("1","2","8")},
                   **{"glu"+str(b):fg.symbol(fmt,b) for b in fg.BATCHES}}
            # One load per physical image, retrieve both symbol families.
            loaded={v:driver.load(p,names) for v,p in ((A,fused[fmt][0]),(F,fast[fmt][0]))}
            qfunc[fmt]={v:{str(b):fs[str(b)] for b in fg.BATCHES} for v,fs in loaded.items()}
            gfunc[fmt]={v:{str(b):fs["glu"+str(b)] for b in fg.BATCHES} for v,fs in loaded.items()}
            pfunc[fmt]={A:driver.load(*plain[fmt][:2])}
        def encode(batch,k,pattern):
            padded=(k+511)//512*512
            source=row.inputs(batch,k,pattern)
            prior=erows[f"b{batch}-k{k}-{pattern}"]
            buffers={v:driver.encode(f,source,batch,k,padded) for v,f in encf.items()}
            require(sha(source)==prior["input_sha256"] and
                    sha(buffers["standard"])==prior["output_sha256"][A] and
                    sha(buffers["fast"])==prior["output_sha256"][F],"encoder replay drift")
            return buffers,padded
        # First reproduce every one of the seven observed D.2 SiLU changes.
        for prior in gr["cases"]:
            if prior["comparisons"][B+"__"+F]["exact"]:
                continue
            fmt,batch,k,n=map(prior.get,("format","batch","k","n"))
            require(prior["fixture"]=="ordinary" and prior["activation"]=="silu","unexpected sensitive case")
            buffers,padded=encode(batch,k,"ordinary")
            w=[fg.scaled_random(fmt,n,k,i) for i in (0,1)]
            y=buffers["standard"]
            actual=driver.fused_glu(gfunc[fmt],fmt,w,y,n,batch,k,padded,0)
            require([sha(x) for x in w]==prior["weights_sha256"] and sha(y)==prior["encoder_sha256"]
                    and all(sha(actual[v])==prior["output_sha256"][v] for v in (A,F)),"D.2 SiLU replay drift")
            report["sensitive_replay"].append(dict(case=prior["case"],output_sha256={v:sha(d) for v,d in actual.items()},
                differences=mat.compare(actual[A],actual[F])["different_words"]))
        require(len(report["sensitive_replay"])==6 and
                sum(c["differences"] for c in report["sensitive_replay"])==7,"sensitive case count")
        save()
        print("DKR_R126_S3B2C5D3A_SILU_REPLAY=EXACT cases=6 changed_words=7",flush=True)
        for pattern,wanted in prop.EXPECTED.items():
            buffers,padded=encode(BATCH,K,pattern)
            items=prop.changes(buffers["standard"],buffers["fast"],BATCH,K,padded,pattern)
            name=f"b{BATCH}-k{K}-{pattern}"
            require(prop.signatures(items)==wanted and items==prows[name]["changes"],"known Row delta drift")
            affected={i["row"] for i in items}
            report["encoder_cases"].append(dict(case=name,changes=items,
                output_sha256={v:sha(d) for v,d in buffers.items()}))
            for fmt in op.FORMATS:
                for rows in SHAPES:
                    weights=qkv.weights_for(fmt,rows,K,pattern=="constant")
                    result={e:driver.fused(qfunc[fmt],fmt,"packed",weights,y,rows,BATCH,K,padded)
                            for e,y in buffers.items()}
                    prior=qrows.get((fmt,BATCH,K,rows,pattern,"packed"))
                    if prior:
                        require([sha(w) for w in weights]==prior["weights_sha256"] and
                                all([sha(x) for x in result["standard"][v]]==prior["output_sha256"][v]
                                    for v in (A,F)),"QKV replay drift")
                    for i,(p,n,w) in enumerate(zip(qkv.PROJECTIONS,rows,weights)):
                        v=lambda e,f:result[e][f][i]
                        metrics=factorial(v("standard",A),v("standard",F),v("fast",A),v("fast",F),
                                          n,BATCH,affected)
                        expected=prop.scalar_delta(fmt,w,n,K,BATCH,items)
                        delta=prop.propagation(v("standard",A),v("fast",A),n,BATCH,items,expected)
                        report["cases"].append(dict(family=fmt+"_qkv_"+p,pattern=pattern,
                            rows=rows,n=n,prior_replayed=prior is not None,weights_sha256=sha(w),
                            output_sha256={e:{f:sha(v(e,f)) for f in (A,F)} for e in buffers},
                            scalar_delta={k:delta[k] for k in ("expected_nonzero","expected_max_abs",
                                "delta_residual_max_abs","delta_residual_rmse")},**metrics))
                    save()
                    print("CASE QKV",fmt,pattern,rows,flush=True)
                for n in WIDTHS:
                    weights=([fg.sweep_weights(fmt,x,K) for x in fg.targets(n)] if pattern=="constant"
                             else [fg.scaled_random(fmt,n,K,i) for i in (0,1)])
                    # Compare propagation also to separately rounded Gate/Up
                    # from admitted plain kernels, without emulating CUDA exp.
                    sep={e:[driver.evaluate(pfunc[fmt],fmt,"8",w,y,n,BATCH,K,padded)[A]
                            for w in weights] for e,y in buffers.items()}
                    for activation in ("relu","silu"):
                        result={e:driver.fused_glu(gfunc[fmt],fmt,weights,y,n,BATCH,K,padded,
                                                  fg.ACTIVATIONS[activation]) for e,y in buffers.items()}
                        fixture="sweep" if pattern=="constant" else pattern
                        prior=grows.get(f"{fmt}-b8-k768-n{n}-{fixture}-{activation}")
                        if prior:
                            require([sha(w) for w in weights]==prior["weights_sha256"] and
                                    all(sha(result["standard"][v])==prior["output_sha256"][v]
                                        for v in (A,F)),"GLU replay drift")
                        metrics=factorial(result["standard"][A],result["standard"][F],
                            result["fast"][A],result["fast"][F],n,BATCH,affected)
                        cpu={e:fg.separate_reference(*v,activation) for e,v in sep.items()}
                        report["cases"].append(dict(family=fmt+"_glu_"+activation,pattern=pattern,n=n,
                            prior_replayed=prior is not None,weights_sha256=[sha(w) for w in weights],
                            output_sha256=digest_outputs(result),
                            separate_reference_delta=mat.compare(cpu["standard"],cpu["fast"]),
                            **metrics))
                        save()
                        print("CASE GLU",fmt,pattern,n,activation,
                              json.dumps({k:v["different_words"] for k,v in metrics["comparisons"].items()}),flush=True)
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==280 and sum(len(c["changes"]) for c in report["encoder_cases"])==3,"coverage")
    require(sum(c["prior_replayed"] for c in cases)==60,"prior replay coverage")
    report.update(status="COMPLETE",unaffected_rows_exact=True,known_encoder_replay=True,
                  summary=summarize(cases))
    save()
    print("DKR_R126_S3B2C5D3A_ORACLE=COMPLETE qkv_projection_cases=180 glu_cases=100 "
          "known_encoder_changes=3 silu_replay_words=7 unaffected_rows_exact=true compilation=false model_attribution=false")
    print("REPORT=",path)
    return 0


def admitted_glu(root,enc):
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    receipt=policy.load(root,rows,61)
    require(receipt is not None,"missing math receipt")
    policies=policy.validate(receipt,policy.image_pairs(rows),61)
    matched=set()
    for layout in ("d4","ds4"):
        key=(f"quant.gguf.glu.{layout}.encode.v1",f"cuda.gguf_glu.{layout}.f16.v1",61)
        path,r=records[key]
        expected=[dict(kind="tensor",name=n,dtype="f16",rank=2,access="read") for n in ("gate","up")]
        expected += [dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="write",
                          representation=f"gguf.q8_1.mmq.{layout}.v1")]
        expected += [dict(kind="scalar",name=n,dtype="i32") for n in ("columns","padded","batch","activation")]
        require(r["entry"]=="dkr_gguf_glu_"+layout+"_f16" and r["arguments"]==expected
                and r["block"]==[128,1,1] and r["shared_mem_bytes"]==0,"GLU encoder ABI")
        pair=(r["sha256"],r["cubin_sha256"])
        require(policies[pair]["math_policy"]==enc[2]["math_policy"],"GLU encoder policy")
        matched.add((path.parent/r["artifact"],path.parent/r["cubin_artifact"],*pair))
    require(len(matched)==1,"one GLU encoder image")
    ptx,cubin,hp,hc=matched.pop()
    require(sha(ptx.read_bytes())==hp and sha(cubin.read_bytes())==hc,"GLU encoder image drift")
    return cubin,glu.typed_entries(ptx.read_text()),dict(path=str(cubin),ptx_sha256=hp,cubin_sha256=hc)


class MmqDriver(mat.Driver):
    def encode_glu(self,fs,layout,gate,up,batch,k,padded):
        size=batch*(padded//128)*144
        allocations=[]
        try:
            for length in (len(gate),len(up),size+2*glu.GUARD):
                allocations.append(self.alloc(length))
            g,u,base=allocations
            self.copy_in(g,gate);self.copy_in(u,up)
            result={}
            for v,funcs in fs.items():
                result[v]=self.repeated(funcs[layout],(batch,padded//512,1),(128,1,1),0,
                    [U64(g),U64(u),U64(base+glu.GUARD),I32(k),I32(padded),I32(batch),I32(0)],base,size)
                require(self.copy_out(g,len(gate))==gate and self.copy_out(u,len(up))==up,"GLU input changed")
            return result
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)

    def multiply(self,fs,fmt,tile,w,y,n,batch,k,padded):
        require(len(w)==n*(k//256)*mat.FORMATS[fmt][2] and len(y)==batch*(padded//128)*144,"MMQ geometry")
        allocations=[]
        physical=y+bytes(mat.OVERREAD)
        size=2*n*batch
        try:
            for length in (len(w),len(physical),size+2*glu.GUARD):
                allocations.append(self.alloc(length))
            wp,yp,base=allocations
            self.copy_in(wp,w);self.copy_in(yp,physical)
            result={}
            for v,funcs in fs.items():
                result[v]=self.repeated(funcs[tile,"full" if n%64==0 else "tail"],
                    (mat.div_up(n,64),mat.div_up(batch,tile),1),(32,8,1),mat.shared(fmt,tile),
                    [U64(wp),U64(yp),U64(base+glu.GUARD),I32(n),I32(batch),I32(k//256)],base,size)
                mat.compare(result[v],result[v])
                require(self.copy_out(wp,len(w))==w and self.copy_out(yp,len(physical))==physical,"MMQ input changed")
            return result
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def mmq_rows(a,b,batch,padded):
    require(len(a)==len(b)==batch*(padded//128)*144,"MMQ layout")
    return {r for plane in range(padded//128) for r in range(batch)
            if a[(plane*batch+r)*144:(plane*batch+r+1)*144]!=
               b[(plane*batch+r)*144:(plane*batch+r+1)*144]}


def run_mmq(args,root,out):
    cp,cr,cd=local_report(args.c4_report,"DKR-R126-S3B2C4-MATH-ORACLE-V1")
    mp,mr,md=local_report(args.mmq_report,"DKR-R126-S3B2C5B-MMQ-OPERATOR-V1")
    enc,mmq=mat.admitted(root)
    current=admitted_glu(root,enc)
    require(mr["scope_id"]==enc[2]["scope_id"] and mr["receipt_sha256"]==enc[2]["receipt_sha256"]
            and mr["encoder_admitted"]==enc[2] and mr["admitted"]=={f:v[2] for f,v in mmq.items()}
            and mr["baseline_exact"] and mr["same_fast_exact"] and mr["same_standard_exact"]
            and mr["known_dot_pass"] and not mr["kernel_math_effect"] and mr["encoder_effect"],
            "MMQ evidence incomplete")
    require(len(cr["cases"])==24 and len(mr["cases"])==32 and
            cr["admitted"]["sha256"]==glu.CUBIN_SHA and cr["admitted"]["ptx_sha256"]==glu.PTX_SHA,
            "C.4 evidence identity")
    for x,y in ((A,B),(F,D),(B,E)):
        require(cr["summary"][x+"__"+y]==dict(data=0,padding=0,zero=0),"C.4 parity")
    for x,y in ((B,F),(D,E),(A,D)):
        require(cr["summary"][x+"__"+y]==dict(data=2302,padding=0,zero=0),"C.4 sensitivity")
    # Verify original admitted image against hardcoded C.4 digests.
    old=glu.admitted(Path(cr["scope"]).resolve(strict=True))
    require(str(old[0])==cr["admitted"]["path"],"C.4 admitted path drift")
    enc_images={v:image(cp,cr[v],v,glu.typed_entries) for v in (B,F)}
    fast={f:prop.reused_image(mp,mr,f+"_"+F,lambda p:mat.typed_entries(p,f)) for f in mat.FORMATS}
    output_root(out,root,cp.parent,mp.parent,Path(cr["scope"]).resolve(strict=True))
    report=dict(schema="DKR-R126-S3B2C5D3B-GLU-MMQ-V1",status="INCOMPLETE",
        scope_id=enc[2]["scope_id"],receipt_sha256=enc[2]["receipt_sha256"],
        c4_report_sha256=cd,mmq_report_sha256=md,prior_reports_independently_pinned=False,
        admitted_encoder=current[2],diagnostic_encoder={v:p[2] for v,p in enc_images.items()},
        admitted_mmq={f:v[2] for f,v in mmq.items()},fast_mmq={f:{k:v[2][k] for k in
            ("path","ptx_sha256","cubin_sha256")} for f,v in fast.items()},
        compilation=False,model_attribution=False,encoder_cases=[],cases=[])
    path,save=writer(out,report)
    save()
    print("DKR_R126_S3B2C5D3B_ADMISSION=VERIFIED compilation=false",flush=True)
    prior={c["case"]:c for c in cr["cases"]}
    driver=MmqDriver()
    try:
        fs={A:driver.load(*current[:2]),"old_admitted":driver.load(*old)}
        fs.update({v:driver.load(*p[:2]) for v,p in enc_images.items()})
        funcs={f:{A:driver.load(*mmq[f][:2]),F:driver.load(*fast[f][:2])} for f in mat.FORMATS}
        for fmt,(_,_,_,layout) in mat.FORMATS.items():
            for batch,k,pattern in itertools.product((17,76),(512,768),("ordinary","threshold","zero")):
                padded=(k+511)//512*512
                g,u=glu.inputs(batch,k,pattern)
                name=f"b{batch}-k{k}-{layout}-{pattern}"
                prev=prior[name]
                y=driver.encode_glu(fs,layout,g,u,batch,k,padded)
                require(sha(g)==prev["gate_sha256"] and sha(u)==prev["up_sha256"]
                        and sha(y["old_admitted"])==prev["output_sha256"][A]
                        and all(sha(y[v])==prev["output_sha256"][v] for v in (B,F)),
                        "C.4 encoder replay drift")
                require(y[A]==y["old_admitted"]==y[B],"rebuilt admitted GLU encoder differs from C.4")
                diff=glu.diff(y[A],y[F],batch,k,padded,layout,pattern)
                require(diff==prev["comparisons"][B+"__"+F],"C.4 differential drift")
                affected=mmq_rows(y[A],y[F],batch,padded)
                report["encoder_cases"].append(dict(case=name,differential=diff,affected_rows=sorted(affected),
                    output_sha256={v:sha(d) for v,d in y.items()}))
                save()
                for n,tile in itertools.product((64,65,512),mat.TILES):
                    w=mat.packed_weights(fmt,n,k)
                    result={e:driver.multiply(funcs[fmt],fmt,tile,w,y[v],n,batch,k,padded)
                            for e,v in (("standard",A),("fast",F))}
                    metrics=factorial(result["standard"][A],result["standard"][F],
                        result["fast"][A],result["fast"][F],n,batch,affected)
                    report["cases"].append(dict(family=fmt+"_mmq_"+layout,pattern=pattern,
                        batch=batch,k=k,n=n,tile=tile,affected_rows=sorted(affected),weights_sha256=sha(w),
                        output_sha256=digest_outputs(result),**metrics))
                    save()
                    print("CASE MMQ",fmt,batch,k,n,tile,pattern,
                          json.dumps({k:v["different_words"] for k,v in metrics["comparisons"].items()}),flush=True)
    finally:
        driver.close()
    require(len(report["encoder_cases"])==24 and len(report["cases"])==144,"coverage")
    report.update(status="COMPLETE",old_new_admitted_encoder_exact=True,unaffected_rows_exact=True,
                  summary=summarize(report["cases"]))
    save()
    print("DKR_R126_S3B2C5D3B_ENCODER_REPLAY=EXACT cases=24 old_new_admitted_exact=true")
    print("DKR_R126_S3B2C5D3B_ORACLE=COMPLETE cases=144 unaffected_rows_exact=true compilation=false model_attribution=false")
    print("REPORT=",path)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--part",choices=("row","mmq"))
    for name in ("scope","encoder-report","operator-report","qkv-report","glu-report",
                 "propagation-report","c4-report","mmq-report","output"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope and args.output and args.part,"--scope/--output/--part required")
    root=args.scope.resolve(strict=True);out=args.output.resolve()
    if args.part=="row":
        require(all((args.encoder_report,args.operator_report,args.qkv_report,args.glu_report,
                     args.propagation_report)),"missing Row evidence")
        return run_row(args,root,out)
    require(args.c4_report and args.mmq_report,"missing GLU/MMQ evidence")
    return run_mmq(args,root,out)


if __name__=="__main__":
    raise SystemExit(main())
