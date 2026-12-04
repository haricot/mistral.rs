#!/usr/bin/env python3
"""C.6A/B candidate: bind numerical evidence to exact profiles and image pairs.

A separate, read-only qualification ledger. Provenance is not qualification;
operator evidence is not model/dispatch qualification. Never change MathPolicy,
admit an alternate image, or infer qualification for adjacent entry points.
The schema is target-neutral; the R1.26 evidence adapter pins the SM61 campaign.
"""
import argparse
from collections import Counter
import json
import itertools
import math
from pathlib import Path
import re

import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope

SCHEMA="DKR-CUDA-NUMERICAL-QUALIFICATION-V1"
PREFIX="DKR_R126_S3B2C6_"
CONSOLIDATION_SHA="6aecafaf88461993b6278db148d2414d5d0180b6fba41c8238b998470d5673ef"
REPLAY_SHA="f6673928a31447d7a2c08f73dde0fc4f33512f7de3b46ff0c26917a8157be848"
NATIVE_RECEIPT_SHA="24588d2c0ee84f3970fea232088e8499a77aaa43f043a62cba54810af6c54a19"
HEX=re.compile(r"[0-9a-f]{64}\Z")
MAX_REPORT=128*1024*1024
A,B,F,D,E=("A_admitted","B_typed_strict","C_typed_fast","D_historical_fast","E_historical_strict")
QUANT={
    "4":("DKR-R126-S3B2C4-MATH-ORACLE-V1",24,None),
    "5A":("DKR-R126-S3B2C5A-MMQ-ENCODER-V1",24,None),
    "5B":("DKR-R126-S3B2C5B-MMQ-OPERATOR-V1",32,None),
    "5C1":("DKR-R126-S3B2C5C1-ROW-ENCODER-V1",30,"8bb23ca517251430f0e077cf70d776101bd046e5082733c2ad38c8e324748882"),
    "5C2":("DKR-R126-S3B2C5C2-MMVQ-OPERATOR-V1",64,"8bc7c41a002aa0c09450a5803a074286168f3cf6b8914e0e101a10e636184cc2"),
    "5C3":("DKR-R126-S3B2C5C3-MMVQ-PROPAGATION-V1",50,None),
    "5D1":("DKR-R126-S3B2C5D1-FUSED-QKV-V1",168,"544b30fc946c42cca5d0cb41413c1f2c6894cc0586f51f2165b53323ba8384cc"),
    "5D2":("DKR-R126-S3B2C5D2-FUSED-GLU-V1",360,None),
}
STATES=("PROVENANCE_ONLY","OPERATOR_EVIDENCE","HISTORICAL_EXCEPTION","REVIEW_REQUIRED")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return policy.digest(raw)


def read_doc(path,expected=None):
    require(path.is_file() and not path.is_symlink(),"invalid evidence file: "+str(path))
    with path.open("rb") as f:
        raw=f.read(MAX_REPORT+1)
    require(len(raw)<=MAX_REPORT,"evidence size limit")
    digest=sha(raw)
    require(expected is None or expected==digest,"evidence digest drift: "+str(path))
    return json.loads(raw,object_pairs_hook=policy.unique),digest


def pair(obj):
    a,b=obj["ptx_sha256"],obj["cubin_sha256"]
    require(isinstance(a,str) and HEX.fullmatch(a) and isinstance(b,str) and HEX.fullmatch(b),"invalid image pair")
    return a,b


def row_pair(row):
    return pair(dict(ptx_sha256=row["sha256"],cubin_sha256=row["cubin_sha256"]))


def claim(key,p,evidence,state,reason,control_exact=None):
    require(state in STATES[1:] and HEX.fullmatch(evidence),"invalid claim")
    return dict(identity=list(key),ptx_sha256=p[0],cubin_sha256=p[1],
                evidence_sha256=evidence,state=state,reason=reason,
                exact_source_reconstruction=control_exact)


def catalogue_rows(records,policies,claims,cc):
    """Pure target-neutral contract projection, with no CUDA calls."""
    grouped={}
    for c in claims:
        k=tuple(c["identity"])
        require(k in records and k[2]==cc,"claim outside catalogue")
        require(pair(c)==row_pair(records[k][1]),"claim image mismatch")
        require(c["state"] in STATES[1:] and HEX.fullmatch(c["evidence_sha256"]),"bad claim state")
        group=grouped.setdefault(k,[])
        require(not any(x["evidence_sha256"]==c["evidence_sha256"] for x in group),
                "duplicate profile/evidence claim")
        group.append(c)
    result=[]
    for k,(_,row) in sorted(records.items()):
        p=row_pair(row)
        require(k[2]==cc and p in policies,"profile provenance missing")
        evidence=sorted(grouped.get(k,[]),key=lambda c:c["evidence_sha256"])
        states={c["state"] for c in evidence}
        # A historical exception can never be hidden by another passing report.
        state=next((s for s in ("HISTORICAL_EXCEPTION","OPERATOR_EVIDENCE","REVIEW_REQUIRED") if s in states),
                   "PROVENANCE_ONLY")
        result.append(dict(operation=k[0],implementation_id=k[1],target_cc=k[2],
            manifest_row_sha256=sha(policy.encoded(row)),entry=row["entry"],
            ptx_sha256=p[0],cubin_sha256=p[1],math_policy=policies[p]["math_policy"],
            state=state,evidence=evidence,production_dispatch_qualified=False,
            alternate_policy_allowed=False))
    return result


def discover(base,overrides,pins):
    # Search only immediate campaign subdirectories, never choose latest.
    candidates={}
    for p in sorted(base.glob("*/report.json")):
        if p.is_symlink() or not p.is_file():
            continue
        with p.open("rb") as f:
            # JSON headers can be sorted; parse only bounded report files.
            raw=f.read(MAX_REPORT+1)
        if len(raw)>MAX_REPORT:
            continue
        try:
            d=json.loads(raw)
        except (ValueError,UnicodeError):
            continue
        schema=d.get("schema") if isinstance(d,dict) else None
        if schema in {x[0] for x in QUANT.values()}:
            candidates.setdefault(schema,[]).append(p)
    docs={}; receipts={}
    for step,(schema,count,pinned) in QUANT.items():
        require(step not in pins or pinned is None or pins[step]==pinned,"cannot override built-in pin")
        expected=pinned or pins.get(step)
        paths=[overrides[step]] if step in overrides else candidates.get(schema,[])
        if expected and len(paths)>1:
            paths=[p for p in paths if sha(p.read_bytes())==expected]
        if not paths:
            receipts[step]=dict(status="MISSING",schema=schema)
            continue
        require(len(paths)==1,"ambiguous "+step+" report; use --quant-report "+step+"=PATH")
        path=paths[0].resolve(strict=True)
        doc,digest=read_doc(path,expected)
        require(doc["schema"]==schema and doc["status"]=="COMPLETE" and
                len(doc["cases"])==count and doc["model_attribution"] is False,
                "quant report schema/status/coverage: "+step)
        docs[step]=doc
        receipts[step]=dict(status="PINNED" if expected else "NEWLY_SEALED_REVIEW_REQUIRED",
            schema=schema,path=str(path),sha256=digest,cases=count)
    return docs,receipts


def qkv_summary(doc):
    """C.5D.1 stores per-case Q/K/V metrics, not a top-level summary."""
    variants=(A,B,F,D,E)
    labels={x+"__"+y for x,y in ((A,B),(B,F),(D,E),(F,D),(B,E),(A,D))}
    projections=("q","k","v")
    shapes=((64,64,64),(65,33,17),(129,31,33))
    expected={(fmt,b,k,pattern,shape,mode)
              for fmt,b,k,pattern,shape in itertools.product(
                  ("q4_k","q6_k"),(1,2,8),(512,768),("ordinary","constant"),shapes)
              for mode in (("rectangular","packed","prefetch") if b==1 else ("rectangular","packed"))}
    cases=doc["cases"]
    def identity(c):
        return c["format"],c["batch"],c["k"],c["pattern"],tuple(c["rows"]),c["mode"]
    require(len(cases)==len(expected)==168 and {identity(c) for c in cases}==expected,
            "QKV case geometry coverage")
    def check(m,n):
        require(type(m["elements"]) is int and m["elements"]==n and
                type(m["different_words"]) is int and
                0<=m["numeric_differences"]<=m["different_words"]<=n and
                m["exact"]==(m["different_words"]==0) and
                math.isfinite(m["max_abs"]) and m["max_abs"]>=0,
                "QKV comparison metric")
    for c in cases:
        require(set(c["comparisons"])==labels and set(c["separate"])==set(projections)
                and set(c["reference"])==set(variants) and set(c["rectangular"])==set(variants),
                "QKV comparison coverage")
        groups=[*c["comparisons"].values(),c["separate"],*c["rectangular"].values()]
        for group in groups:
            require(set(group)==set(projections),"QKV projection coverage")
            for p,n in zip(projections,c["rows"]):
                check(group[p],c["batch"]*n)
        for ref in c["reference"].values():
            require(set(ref)==set(projections),"QKV reference coverage")
            for p,n in zip(projections,c["rows"]):
                require(ref[p]["elements"]==c["batch"]*n and ref[p]["tolerance_exceeded"]==0,
                        "QKV scalar reference gate")
        require(all(c["comparisons"][label][p]["exact"] for label in (A+"__"+B,F+"__"+D,B+"__"+E)
                    for p in projections),"QKV original parity gate")
        require(all(c["separate"][p]["exact"] for p in projections),"QKV separate gate")
        if c["mode"]=="packed":
            require(all(m["exact"] for group in c["rectangular"].values() for m in group.values()),
                    "QKV packed/rectangular gate")
    effect=any(not c["comparisons"][B+"__"+F][p]["exact"] for c in cases for p in projections)
    require(doc["kernel_math_effect"] is effect,"QKV math effect drift")
    def aggregate(ms):
        return dict(cases=len(ms),elements=sum(m["elements"] for m in ms),
                    exact_cases=sum(m["exact"] for m in ms),
                    different_words=sum(m["different_words"] for m in ms),
                    numeric_differences=sum(m["numeric_differences"] for m in ms),
                    max_abs=max(m["max_abs"] for m in ms))
    result={}
    for fmt,mode in itertools.product(("q4_k","q6_k"),("rectangular","packed","prefetch")):
        subset=[c for c in cases if c["format"]==fmt and c["mode"]==mode]
        result[fmt+"_"+mode]={label:{p:aggregate([c["comparisons"][label][p] for c in subset])
                                     for p in projections} for label in sorted(labels)}
    return result


def check_quant(d,receipts,old_info,records,policies,consolidated):
    claims=[]; summaries={}
    def gate(step,*fields):
        require(all(d[step][f] is True for f in fields),"quant gate failed: "+step)
    def linked(step,parent,field):
        require(parent in d and d[step][field]==receipts[parent]["sha256"],"quant parent missing/drift: "+step)
    def scope_info(info):
        require(all(info[k]==old_info[k] for k in ("scope_id","receipt_sha256")),"quant scope drift")
    def add(step,info,keys,build=None,reason="bounded operator evidence"):
        p=pair(info)
        require(p in policies and policies[p]["math_policy"]==info["math_policy"],"quant policy drift: "+step)
        require(keys and all(k in records and row_pair(records[k][1])==p for k in keys),"quant identity/image drift: "+step)
        exact=build is not None and pair(build)==p
        state="OPERATOR_EVIDENCE" if receipts[step]["status"]=="PINNED" else "REVIEW_REQUIRED"
        for k in keys:
            claims.append(claim(k,p,receipts[step]["sha256"],state,reason,exact))
    def keys_for(info,predicate,count):
        p=pair(info)
        keys=[k for k,(_,row) in records.items() if predicate(k) and row_pair(row)==p]
        require(len(keys)==count,"quant profile coverage mismatch")
        return keys
    def variants(fmt,prefix,suffixes,impl_prefix):
        return [(prefix+fmt+"."+s+".v1",impl_prefix+fmt+".f16."+s+".v1",old_info["cc"])
                for s in suffixes]
    def source_build(doc,fmt=None):
        return doc["builds"][(fmt+"_" if fmt else "")+B]
    # Old GLU oracle may predate the current sealed catalogue. Never match by name alone.
    if "4" in d:
        doc=d["4"]
        require(all(c["repeat_exact"] for c in doc["cases"]) and
                not any(doc["summary"][A+"__"+B].values()),"GLU baseline failed")
        info=dict(ptx_sha256=doc["admitted"]["ptx_sha256"],cubin_sha256=doc["admitted"]["sha256"])
        p=pair(info)
        ks=[k for k,(_,r) in records.items() if k[0] in
            ("quant.gguf.glu.d4.encode.v1","quant.gguf.glu.ds4.encode.v1") and row_pair(r)==p]
        summaries["4"]=dict(catalogue_pair_match=len(ks)==2,summary=doc["summary"])
        if len(ks)==2:
            info["math_policy"]=policies[p]["math_policy"]
            add("4",info,ks,doc[B],"historical GLU encoder diagnostic")
        else:
            require(not ks,"partial GLU image match")
    if "5A" in d:
        doc=d["5A"];gate("5A","baseline_exact","same_fast_data_exact","same_standard_data_exact")
        info=doc["admitted"];scope_info(info)
        ks=keys_for(info,lambda k:k[1] in ("cuda.gguf_mmq_encode.d4.f16.v1","cuda.gguf_mmq_encode.ds4.f16.v1"),2)
        add("5A",info,ks,source_build(doc))
        summaries["5A"]=dict(typed_math_effect_data=doc["typed_math_effect_data"],summary=doc["summary"])
    if "5B" in d:
        doc=d["5B"];linked("5B","5A","encoder_report_sha256")
        gate("5B","baseline_exact","known_dot_pass","same_fast_exact","same_standard_exact")
        scope_info(doc);require(doc["encoder_admitted"]==d["5A"]["admitted"],"MMQ encoder drift")
        require(set(doc["admitted"])=={"q4_k","q6_k"},"MMQ formats")
        for fmt,info in doc["admitted"].items():
            ks=variants(fmt,"quant.gguf.mmq.",["x24.full","x24.tail","x40.full","x40.tail"],"cuda.gguf_mmq.")
            add("5B",info,ks,source_build(doc,fmt))
        summaries["5B"]=dict(kernel_math_effect=doc["kernel_math_effect"],encoder_effect=doc["encoder_effect"],summary=doc["summary"])
    if "5C1" in d:
        doc=d["5C1"];gate("5C1","baseline_exact","same_fast_exact","same_standard_exact","zero_padding_valid","constant_reference_pass")
        info=doc["admitted"];scope_info(info)
        ks=[("quant.gguf.q8_1.row.encode.v1","cuda.gguf_q8_1.f16.v1",old_info["cc"])]
        add("5C1",info,ks,source_build(doc))
        summaries["5C1"]=dict(typed_math_effect=doc["typed_math_effect"],summary=doc["summary"])
    if "5C2" in d:
        doc=d["5C2"];linked("5C2","5C1","encoder_report_sha256")
        gate("5C2","baseline_exact","same_fast_exact","same_standard_exact","scalar_reference_pass")
        scope_info(doc);require(doc["encoder_admitted"]==d["5C1"]["admitted"],"MMVQ encoder drift")
        require(set(doc["admitted"])=={"q4_k","q6_k"},"MMVQ formats")
        for fmt,info in doc["admitted"].items():
            ks=variants(fmt,"quant.gguf.mmvq.",["b1","b2","b8","prefetch"],"cuda.gguf_mmvq.")
            add("5C2",info,ks,source_build(doc,fmt))
        summaries["5C2"]=dict(kernel_math_effect=doc["kernel_math_effect"],summary=doc["summary"])
    if "5C3" in d:
        doc=d["5C3"];linked("5C3","5C1","encoder_report_sha256");linked("5C3","5C2","operator_report_sha256")
        gate("5C3","known_encoder_replay","unaffected_rows_exact")
        scope_info(doc)
        require(doc["encoder_admitted"]==d["5C1"]["admitted"] and doc["admitted"]==d["5C2"]["admitted"]
                and doc["prior_operator_replayed"]==8,"propagation evidence drift")
        summaries["5C3"]=dict(encoder_propagation_standard=doc["encoder_propagation_standard"],
            encoder_propagation_fast=doc["encoder_propagation_fast"],
            kernel_effect_standard_input=doc["kernel_effect_standard_input"],
            kernel_effect_fast_input=doc["kernel_effect_fast_input"],summary=doc["summary"],
            supplemental_only=True)
    for step,op,suffixes in (("5D1","qkv",["b1","b2","b8","prefetch"]),("5D2","glu",["b1","b2","b8"])):
        if step not in d:
            continue
        doc=d[step];linked(step,"5C1","encoder_report_sha256");linked(step,"5C2","operator_report_sha256")
        gate(step,"baseline_exact","same_fast_exact","same_standard_exact","scalar_reference_pass")
        scope_info(doc);require(doc["encoder_admitted"]==d["5C1"]["admitted"],"fused encoder drift")
        require(set(doc["admitted"])=={"q4_k","q6_k"},"fused formats")
        if step=="5D1":
            gate(step,"separate_exact","packed_rectangular_exact")
        else:
            linked(step,"5D1","qkv_report_sha256")
            require(doc["admitted"]==d["5D1"]["admitted"] and doc["separate_admitted"]==d["5C2"]["admitted"],"fused dependency drift")
        for fmt,info in doc["admitted"].items():
            ks=variants(fmt,"quant.gguf.mmvq.fused."+op+".",suffixes,"cuda.gguf_mmvq_fused."+op+".")
            add(step,info,ks,source_build(doc if step=="5D1" else d["5D1"],fmt))
        summaries[step]=dict(kernel_math_effect=doc["kernel_math_effect"],
                             summary=qkv_summary(doc) if step=="5D1" else doc["summary"],
                             summary_origin="per_case_qkv" if step=="5D1" else "original_report")
    for step,doc in d.items():
        if "nvcc" in doc:
            require(all(doc[k]==consolidated[k] for k in ("nvcc","ptxas")),"quant compiler drift: "+step)
    return claims,summaries


def build(base,consolidation,overrides,pins):
    import dkr_r126_s3b2c5e3_attention_rotary_oracle as att
    cons,digest=read_doc(consolidation,CONSOLIDATION_SHA)
    require(cons["schema"]=="DKR-R126-S3B2C5E5-NUMERICAL-CONSOLIDATION-V1" and
            cons["status"]=="COMPLETE" and cons["passed"] is True and
            cons["policy_changes"]==0 and cons["full_scope_qualified"] is False and
            cons["original_1a_gate_passed"] is False and cons["historical_exception_preserved"] is True,
            "consolidation gate")
    require(len(cons["report_chain"])==8 and cons["report_chain"]["1A-replay"]["sha256"]==REPLAY_SHA,"replay seal drift")
    for e in cons["report_chain"].values():
        _,actual=read_doc(Path(e["path"]),e["sha256"])
        require(actual==e["sha256"],"evidence chain drift")
    root=base/"embedded-sm61-flashinfer-d128";baseline=base/"embedded-sm61"
    extension=att.extended_admitted(root,baseline,Path(cons["report_chain"]["3A"]["path"]))
    require(extension==cons["extension"],"extension drift")
    root,records,_=scope.inventory(root)
    rows=[r for _,r in records.values()]
    ccs={r["target_cc"] for r in rows};require(len(ccs)==1,"mixed target catalogue")
    cc=ccs.pop()
    policies=policy.validate(policy.load(root,rows,cc),policy.image_pairs(rows),cc)
    claims=[];native=[]
    # 5E scope is pinned by the independently sealed consolidation.
    for image in cons["images"]:
        p=pair(image)
        require(image["target_cc"]==cc and image["promotion_allowed"] is False,"5E image target/promotion drift")
        if image["kind"]=="typed":
            require(p in policies and image["math_policy"]==policies[p]["math_policy"],"5E image policy drift")
            for q in image["qualifications"]:
                for k in map(scope.identity,q["profile_identities"]):
                    state="OPERATOR_EVIDENCE" if q["original_gate_passed"] else "HISTORICAL_EXCEPTION"
                    claims.append(claim(k,p,digest,state,"5E."+q["step"]+" "+image["recommendation"],True))
        else:
            require(image["kind"]=="native","unexpected 5E image kind")
            for q in image["qualifications"]:
                for entry in q["entries"]:
                    native.append(dict(entry=entry,target_cc=cc,ptx_sha256=p[0],cubin_sha256=p[1],
                        math_policy=image["math_policy"],state="OPERATOR_EVIDENCE",
                        evidence_sha256=digest,step=q["step"],recommendation=image["recommendation"],
                        production_dispatch_qualified=False,alternate_policy_allowed=False))
    require(len(claims)==129 and len(native)==12 and len({(n["entry"],n["ptx_sha256"]) for n in native})==12,"5E coverage")
    # Verify actual native files and original native receipt, not just report text.
    r4,_=read_doc(Path(cons["report_chain"]["4"]["path"]),cons["report_chain"]["4"]["sha256"])
    _,_=read_doc(Path(r4["receipt_path"]),NATIVE_RECEIPT_SHA)
    for name,image in r4["images"].items():
        p=pair(image)
        require((sha(Path(image["ptx"]).read_bytes()),sha(Path(image["cubin"]).read_bytes()))==p,"native bytes drift: "+name)
        require(p in {pair(n) for n in native},"native image absent from 5E ledger")
    d,receipts=discover(base,overrides,pins)
    old_info=dict(scope_id=extension["baseline_scope_id"],receipt_sha256=extension["baseline_receipt_sha256"],cc=cc)
    qclaims,summaries=check_quant(d,receipts,old_info,records,policies,cons)
    claims+=qclaims
    profiles=catalogue_rows(records,policies,claims,cc)
    count=dict(Counter(r["state"] for r in profiles))
    evidence={digest:dict(schema=cons["schema"],path=str(consolidation),status="PINNED")}
    evidence.update({r["sha256"]:dict(step=s,**r) for s,r in receipts.items() if "sha256" in r})
    require(all(c["evidence_sha256"] in evidence for r in profiles for c in r["evidence"]),"unresolved evidence digest")
    return dict(schema=SCHEMA,status="CANDIDATE_COMPLETE",target_cc=cc,
        scope_id=extension["scope_id"],math_policy_receipt_sha256=extension["receipt_sha256"],
        consolidation_sha256=digest,profiles=profiles,native_entries=sorted(native,key=lambda x:x["entry"]),
        image_pairs=len(policies),profile_counts=count,quant_reports=receipts,quant_diagnostics=summaries,
        evidence=evidence,policy_changes=0,gpu=False,compilation=False,full_scope_qualified=False,
        production_dispatch_qualified=False,model_attribution=False,formal_error_bound=False,
        performance_qualified=False,per_kernel_policy_qualified=False,
        alternate_policy_allowed=False,embedded_in_production=False)


def self_test():
    from copy import deepcopy
    p=("a"*64,"b"*64);e="c"*64;cc=80
    k=("op.a","impl.a",cc);j=("op.b","impl.b",cc)
    rows={x:(None,dict(entry=x[0],sha256=p[0],cubin_sha256=p[1])) for x in (k,j)}
    pol={p:dict(math_policy=dict(fast_math=False,fmad=True,ftz=False,prec_div=True,prec_sqrt=True))}
    good=claim(k,p,e,"OPERATOR_EVIDENCE","synthetic")
    result=catalogue_rows(rows,pol,[good],cc)
    require([r["state"] for r in result]==["OPERATOR_EVIDENCE","PROVENANCE_ONLY"],"image neighbour inherited qualification")
    ex=claim(k,p,"d"*64,"HISTORICAL_EXCEPTION","synthetic")
    require(catalogue_rows(rows,pol,[good,ex],cc)[0]["state"]=="HISTORICAL_EXCEPTION","exception masked")
    bad=[([good,good],pol,cc),([{**good,"identity":["missing","missing",cc]}],pol,cc),
         ([{**good,"cubin_sha256":"e"*64}],pol,cc),([good],{},cc),([good],pol,61)]
    for claims,policies,target in bad:
        try:
            catalogue_rows(rows,policies,claims,target)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid projection accepted")
    # Reproduce the original 5D1 schema (no top-level summary).
    def metric(n):
        return dict(elements=n,different_words=0,numeric_differences=0,exact=True,max_abs=0.)
    qcases=[]
    for fmt,b,k,pattern,shape in itertools.product(
            ("q4_k","q6_k"),(1,2,8),(512,768),("ordinary","constant"),
            ((64,64,64),(65,33,17),(129,31,33))):
        for mode in (("rectangular","packed","prefetch") if b==1 else ("rectangular","packed")):
            def group():
                return {p:metric(b*n) for p,n in zip(("q","k","v"),shape)}
            qcases.append(dict(format=fmt,batch=b,k=k,pattern=pattern,rows=shape,mode=mode,
                comparisons={x+"__"+y:group() for x,y in ((A,B),(B,F),(D,E),(F,D),(B,E),(A,D))},
                separate=group(),rectangular={v:group() for v in (A,B,F,D,E)},
                reference={v:{p:dict(elements=b*n,tolerance_exceeded=0)
                             for p,n in zip(("q","k","v"),shape)} for v in (A,B,F,D,E)}))
    qdoc=dict(cases=qcases,kernel_math_effect=False)
    summary=qkv_summary(qdoc)
    require(len(summary)==6 and sum(s[A+"__"+B]["q"]["cases"] for s in summary.values())==168,
            "QKV derived summary coverage")
    broken=deepcopy(qdoc)
    broken["cases"][0]["comparisons"][A+"__"+B].pop("v")
    for invalid in (dict(qdoc,cases=qcases[:-1]+[qcases[0]]),broken,
                    dict(qdoc,kernel_math_effect=True)):
        try:
            qkv_summary(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid QKV evidence accepted")
    print(PREFIX+"SELF_TEST=PASS target_neutral=true negative_cases=8 neighbour_inheritance=false qkv_derived_summary=true gpu=false")


def mapping(items,cast):
    result={}
    for item in items:
        step,sep,value=item.partition("=")
        require(sep and step in QUANT and step not in result and value,"invalid or duplicate quant argument")
        result[step]=cast(value)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--base",type=Path)
    parser.add_argument("--consolidation",type=Path)
    parser.add_argument("--quant-report",action="append",default=[],metavar="STEP=PATH")
    parser.add_argument("--pin",action="append",default=[],metavar="STEP=SHA256")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--verify",type=Path,help="Recompute candidate and compare exact bytes")
    a=parser.parse_args()
    if a.self_test:
        self_test();return 0
    require(a.base and a.consolidation and bool(a.output)!=bool(a.verify),"base, consolidation and exactly one output/verify required")
    base=a.base.resolve(strict=True);cons=a.consolidation.resolve(strict=True)
    overrides=mapping(a.quant_report,lambda x:Path(x).resolve(strict=True))
    pins=mapping(a.pin,str);require(all(HEX.fullmatch(v) for v in pins.values()),"invalid pin")
    if a.output:
        out=a.output.resolve()
        protected=[base/"embedded-sm61",base/"embedded-sm61-flashinfer-d128",cons.parent,
                   *[p.parent for p in overrides.values()]]
        require(not out.exists() and out.parent==base and all(not out.is_relative_to(p) and not p.is_relative_to(out)
                    for p in protected),"fresh separate output directory directly below base required")
    result=build(base,cons,overrides,pins)
    raw=policy.encoded(result)
    if a.verify:
        require(a.verify.read_bytes()==raw,"candidate differs from recomputed evidence")
        print(PREFIX+"CANDIDATE_REPLAY=EXACT")
    else:
        out.mkdir(exist_ok=False)
        with (out/"qualification.json").open("xb") as f:
            f.write(raw)
        (out/"qualification.sha256").write_text(sha(raw)+"  qualification.json\n")
        print("REPORT=",out/"qualification.json")
    print(PREFIX+"PROFILE_LEDGER=COMPLETE profiles="+str(len(result["profiles"]))+" images="+str(result["image_pairs"])
          +" counts="+json.dumps(result["profile_counts"],sort_keys=True))
    print(PREFIX+"QUANT_EVIDENCE="+json.dumps({k:v["status"] for k,v in result["quant_reports"].items()},sort_keys=True))
    print(PREFIX+"CANDIDATE=PASS policy_changes=0 production_dispatch_qualified=false gpu=false")
    print("REPORT_SHA256=",sha(raw))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
