#!/usr/bin/env python3
"""C.5E.5: read-only numerical consolidation of the eight 5E reports.

No CUDA context, compiler, model execution or policy change. Keep the failed
1A gate and its bounded replay distinct. All seven previously sealed report
digests are pinned; the previously unsealed replay is checked against its
parent and sealed on this run. No assertion of full catalogue qualification.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import dkr_r126_s3b2c5e1a_rounding_diagnostic as rounding
import dkr_r126_s3b2c5e4_residual_native_oracle as residual

att, native = residual.att, residual.native
conv, add, rms = att.conv, native.add, native.rms
scope, policy = att.scope_tools, att.policy
require, sha = residual.require, residual.sha
PREFIX = "DKR_R126_S3B2C5E5_"
SCHEMA = "DKR-R126-S3B2C5E5-NUMERICAL-CONSOLIDATION-V1"
LAST_SHA = "b0e9323270d272ed5d2cc8287113c19ee9f062263de881e0a95eaf80f42a496c"
# Relative paths are explicit; no latest-report heuristic.
SPECS = {
    "1A": ("rms-residual-oracle-20261203-112931",rounding.PREVIOUS_SHA,
           "RMS-RESIDUAL-V1","COMPLETE",544),
    "1A-replay": ("rms-rounding-diagnostic-20261203-113903",None,
                  "ROUNDING-DIAGNOSTIC-V1","COMPLETE",105),
    "1B": ("add-rms-oracle-20261203-210133",native.PREVIOUS_SHA,
           "ADD-RMS-V1","COMPLETE",267),
    "1C": ("native-rms-oracle-20261203-212242",residual.NATIVE_SHA,
           "NATIVE-RMS-V1","COMPLETE",360),
    "2": ("lfm3-causal-oracle-20261203-215434",att.PREVIOUS_SHA,
          "LFM3-CAUSAL-V1","COMPLETE",132),
    "3A": ("attention-prep-oracle-20261204-092307",att.PREP_REPORT_SHA,
           "ATTENTION-ROTARY-V1","PREP_COMPLETE",1022),
    "3B": ("flashinfer-numerical-oracle-20261204-093808",residual.FLASH_SHA,
           "ATTENTION-ROTARY-V1","FLASHINFER_COMPLETE",1728),
    "4": ("remaining-operators-oracle-20261204-102118",LAST_SHA,
          "RESIDUAL-NATIVE-V1","COMPLETE",1243),
}
PARENT = {"1A-replay":("1A","previous_report_sha256"),
          "1B":("1A","previous_report_sha256"),
          "1C":("1B","previous_report_sha256"),
          "2":("1C","previous_report_sha256"),
          "3A":("2","previous_report_sha256"),
          "3B":("2","previous_report_sha256"),
          "4":("3B","flash_report_sha256")}
FAST = rms.FAST
STANDARD = dict(fast_math=False,fmad=True,ftz=False,prec_div=True,prec_sqrt=True)


def pair(obj):
    return obj["ptx_sha256"],obj["cubin_sha256"]


def metric_leaves(value):
    """Only numeric comparison leaves, never recursively count their diagnostics."""
    if isinstance(value,dict):
        if "different_words" in value and "elements" in value:
            yield value
        else:
            for v in value.values():
                yield from metric_leaves(v)
    elif isinstance(value,list):
        for v in value:
            yield from metric_leaves(v)


def measure(values):
    leaves=[x for v in values for x in metric_leaves(v)]
    require(leaves,"empty comparison metric")
    for x in leaves:
        require(type(x["elements"]) is int and x["elements"]>0
                and 0<=x["different_words"]<=x["elements"]
                and ("numeric_differences" not in x or
                     0<=x["numeric_differences"]<=x["different_words"])
                and x["exact"]==(x["different_words"]==0)
                and math.isfinite(x["max_abs"]) and x["max_abs"]>=0,
                "invalid comparison leaf")
    return dict(metric_records=len(leaves),elements=sum(x["elements"] for x in leaves),
                different_words=sum(x["different_words"] for x in leaves),
                numeric_differences=(sum(x["numeric_differences"] for x in leaves)
                                     if all("numeric_differences" in x for x in leaves) else None),
                max_abs=max(x["max_abs"] for x in leaves),
                exact=all(x["exact"] for x in leaves))


def compare_cases(cases,key,field="comparisons"):
    return measure([c[field][key] for c in cases])


def gate(doc,true=(),false=()):
    require(all(doc[k] is True for k in true) and all(doc[k] is False for k in false),
            "gate mismatch: "+doc.get("schema","unknown"))


def load_reports(base, replay_sha=None):
    docs={}; evidence={}
    for step,(folder,pinned,suffix,status,count) in SPECS.items():
        path=(base/folder/"report.json").resolve(strict=True)
        require(path.is_relative_to(base),"report outside base")
        raw=path.read_bytes()
        digest=sha(raw)
        expected=pinned if pinned is not None else replay_sha
        require(expected is None or digest==expected,"report hash drift: "+step)
        doc=json.loads(raw)
        tag="1A" if step=="1A-replay" else "3" if step in ("3A","3B") else step
        require(doc["schema"]=="DKR-R126-S3B2C5E"+tag+"-"+suffix
                and doc["status"]==status and len(doc["cases"])==count
                and doc["model_attribution"] is False,"report schema/status/count: "+step)
        docs[step]=doc
        evidence[step]=dict(path=str(path),sha256=digest,previously_pinned=pinned is not None,
                            externally_supplied_replay_pin=step=="1A-replay" and replay_sha is not None,
                            cases=count,schema=doc["schema"],status=status)
    for child,(parent,field) in PARENT.items():
        require(docs[child][field]==evidence[parent]["sha256"],"broken evidence chain: "+child)
    require(docs["4"]["native_report_sha256"]==evidence["1C"]["sha256"]
            and docs["3B"]["extension"]["prep_report_sha256"]==evidence["3A"]["sha256"],
            "cross-chain evidence drift")
    for step in SPECS:
        if step!="1A-replay":
            require(all(docs[step][k]==docs["4"][k] for k in ("nvcc","ptxas")),"toolchain drift: "+step)
    return docs,evidence


def check_replay(original,replay):
    gate(original,("baseline_exact","same_standard_exact","repeat_exact"),
         ("same_fast_exact","scalar_reference_pass"))
    gate(replay,("replay_exact","diagnostic_selected_cases_only"),
         ("original_gate_passed","compilation","formal_error_bound"))
    require(replay["admitted"]==original["admitted"],"replay admission drift")
    selected={i for i,c in enumerate(original["cases"]) if rounding.selected(c)}
    cases=replay["cases"]
    require(len(selected)==len(cases)==105 and {c["index"] for c in cases}==selected,
            "replay selected case coverage")
    totals={}
    for v in rms.VARIANTS:
        counts=Counter()
        for c in cases:
            old=original["cases"][c["index"]]
            require(c["output_sha256"]==old["output_sha256"] and
                    all(c[k]==old[k] for k in ("rows","width","pattern","mode","unaligned")),
                    "replay output/geometry drift")
            r=c["counts"][v]
            require(r["original_exceeded"]==sum(m["tolerance_exceeded"] for m in old["reference"][v].values()),
                    "replay original count drift")
            require(r["interval_exceeded"]==0 and r["original_exceeded_inside_interval"]==r["original_exceeded"],
                    "unresolved rounding interval")
            counts.update(r)
        totals[v]=dict(counts)
        require(totals[v]==replay["totals"][v] and totals[v]["original_exceeded"]==134,
                "replay aggregate drift")
    historical=[x for c in cases for x in c["historical_differences"]]
    require(historical==replay["historical_differences"] and len(historical)==1,
            "historical divergence evidence")
    same_fast=compare_cases(original["cases"],rms.B+"__"+rms.D)
    require(same_fast["different_words"]==1,"historical word count drift")
    return dict(original_gate_passed=False,replay_exact=True,selected_cases=105,
                original_exceeded=sum(v["original_exceeded"] for v in totals.values()),
                remaining_interval_exceeded=0,by_variant=totals,
                historical_same_fast=same_fast,historical_differences=historical)


def check_gates(d):
    gate(d["1B"],("baseline_exact","same_fast_exact","same_standard_exact",
                  "residual_reference_exact","scalar_interval_pass","repeat_exact"),
         ("previous_gate_passed","formal_error_bound"))
    gate(d["1C"],("native_cubin_ptx_exact","native_matches_source_standard",
                  "source_policy_provenance","scalar_interval_pass","repeat_exact"))
    gate(d["2"],("passed","baseline_exact","same_fast_exact","same_standard_exact",
                 "partition_exact","state_reference_exact","scalar_numeric_exact",
                 "state_policy_exact","source_policy_provenance","repeat_exact"))
    for step in ("3A","3B"):
        gate(d[step],("phase_passed","baseline_exact","diagnostic_interval_pass",
                      "source_policy_provenance","repeat_exact"),("full_scope_qualified",))
        require(all(c["baseline_exact"] and c["interval_pass"] for c in d[step]["cases"]),
                "attention case gate")
    gate(d["3A"],false=("passed",))
    gate(d["3B"],("passed","attention_rotary_qualified","flashinfer_qualified"))
    require(d["3A"]["case_counts"]=={"prep":1008,"prep_invalid":14}
            and len(d["3A"]["profiles"])==14 and len(d["3B"]["profiles"])==73
            and d["3B"]["case_counts"]=={"direct":864,"partition":864}
            and d["3B"]["direct_vs_split_paired_cases"]==864,"attention coverage drift")
    gate(d["4"],("passed","baseline_exact","admitted_interval_pass",
                 "source_policy_provenance","repeat_exact"),("full_scope_qualified",))
    require(d["4"]["native_profiles"]==11 and d["4"]["cases_count"]==1243
            and all(c["baseline_exact"] and c["admitted_interval_pass"] for c in d["4"]["cases"]),
            "residual native coverage")


def operator_rows(d):
    """Independent comparisons, not a pooled error budget across dtypes."""
    rows=[]
    def emit(step,operator,cases,key,field="comparisons",**extra):
        result=compare_cases(cases,key,field)
        rows.append(dict(step=step,operator=operator,cases=len(cases),fast_vs_standard=result,**extra))
    for step in ("1A","1B"):
        for mode in sorted({c["mode"] for c in d[step]["cases"]}):
            cs=[c for c in d[step]["cases"] if c["mode"]==mode]
            emit(step,mode,cs,rms.B+"__"+rms.S,
                 historical_fast=compare_cases(cs,rms.B+"__"+rms.D),
                 historical_standard=compare_cases(cs,rms.S+"__"+rms.E))
    emit("1C","rmsnorm_f16",d["1C"]["cases"],"C_source_fast__D_source_standard",
         native_ptx_cubin=compare_cases(d["1C"]["cases"],"A_candle_cubin__B_candle_ptx"))
    for component in ("output","state"):
        cs=d["2"]["cases"]
        result=measure([c["comparisons"][conv.B+"__"+conv.S][component] for c in cs])
        rows.append(dict(step="2",operator="lfm3 causal "+component,cases=len(cs),
                         fast_vs_standard=result))
    key=att.B+"__"+att.S
    for step in ("3A","3B"):
        for entry in sorted({c["entry"] for c in d[step]["cases"] if "comparisons" in c}):
            cs=[c for c in d[step]["cases"] if c["entry"]==entry and "comparisons" in c]
            emit(step,entry,cs,key)
            if step=="3B" and cs[0]["family"]=="partition":
                emit(step,entry+"/log2_lse",cs,key,"lse_comparisons")
    partitions=[c for c in d["3B"]["cases"] if c["family"]=="partition"]
    for field in ("fixed_comparisons","pipeline_comparisons"):
        emit("3B","merge/"+field,[c["merge"] for c in partitions],key,field)
    require(all(c["invalid_position_poisoning"] for c in d["3A"]["cases"]
                if c["family"]=="prep_invalid"),"invalid position gate")
    for name in sorted(residual.OPS):
        cs=[c for c in d["4"]["cases"] if c["entry"]==name]
        emit("4",name,cs,residual.F+"__"+residual.S,
             fast_interval_exceeded=sum(c["references"][residual.F]["interval_exceeded"] for c in cs),
             standard_interval_exceeded=sum(c["references"][residual.S]["interval_exceeded"] for c in cs))
        if "rope_cast" in cs[0]:
            cast=[c["rope_cast"] for c in cs]
            require(all(all(c["exact_conversion"].values()) for c in cast),"cast conversion gate")
            emit("4",name+"/F16 propagation",cast,residual.F+"__"+residual.S,
                 fast_interval_exceeded=sum(c["references"][residual.F]["interval_exceeded"] for c in cast),
                 standard_interval_exceeded=sum(c["references"][residual.S]["interval_exceeded"] for c in cast))
    return rows


def image_matrix(d,root,baseline,prep,out):
    ext=att.extended_admitted(root,baseline,prep)
    require(ext==d["3B"]["extension"]==d["4"]["extension"],"extension drift")
    _,records,_=scope.inventory(root)
    rows=[r for _,r in records.values()]
    policies=policy.validate(policy.load(root,rows,61),policy.image_pairs(rows),61)
    images={}
    def add_image(label,kind,step,admitted,builds,fast,standard,keys=None,entries=None):
        p=pair(admitted)
        matches=[name for name in (fast,standard) if pair(builds[name])==p]
        require(matches,"source image not reproduced: "+label)
        # Match the exact catalogue policy, not just numerical agreement.
        declared=admitted.get("math_policy")
        if kind=="typed":
            require(p in policies and policies[p]["math_policy"]==declared,"typed MathPolicy drift")
        else:
            require(matches==[standard],"native source policy drift")
            declared=STANDARD
        require((fast if declared==FAST else standard if declared==STANDARD else None) in matches,
                "image policy/reconstruction mismatch")
        rec=images.setdefault((kind,*p),dict(label=label,kind=kind,target_cc=61,
            ptx_sha256=p[0],cubin_sha256=p[1],math_policy=declared,
            policy_origin="typed_receipt" if kind=="typed" else "native_exact_source_reconstruction",
            recommendation="KEEP_ADMITTED",qualifications=[],promotion_allowed=False))
        require(rec["math_policy"]==declared,"conflicting image policy")
        if keys is not None:
            require(keys and all(k in records and (records[k][1]["sha256"],records[k][1]["cubin_sha256"])==p
                                 for k in keys),"profile/image binding drift")
        rec["qualifications"].append(dict(step=step,matched_controls=matches,
             profile_identities=[dict(zip(("operation","implementation_id","target_cc"),k)) for k in sorted(keys or [])],
             entries=sorted(entries or []),original_gate_passed=step!="1A"))
        if step=="1A":
            rec["recommendation"]="KEEP_ADMITTED_WITH_HISTORICAL_EXCEPTION"
        if kind=="native" and label=="unary":
            rec["recommendation"]="KEEP_STANDARD_FAST_TRIG_INTERVAL_REJECTED"
    # Exact logical identity subsets, not the entire physical image.
    for step,label,prefix in (("1A","rms-variants","cuda.rms_variants.f16."),
                              ("1B","add-rms-norm","cuda.add_rms_norm.f16."),
                              ("2","lfm3-conv","cuda.dkr_lfm3_causal_f16_")):
        doc=d[step];p=pair(doc["admitted"])
        keys=[k for k,(_,r) in records.items() if k[1].startswith(prefix)
              and (r["sha256"],r["cubin_sha256"])==p]
        require(len(keys)=={"1A":4,"1B":34,"2":4}[step],"typed profile coverage: "+step)
        add_image(label,"typed",step,doc["admitted"],doc["builds"],
                  rms.B if step!="2" else conv.B,rms.S if step!="2" else conv.S,
                  keys,[records[k][1]["entry"] for k in keys])
    for step in ("3A","3B"):
        doc=d[step]
        seen=set()
        for image in doc["builds"].values():
            p=(image["admitted_ptx_sha256"],image["admitted_cubin_sha256"])
            keys=[]
            for name in image["names"]:
                row=doc["profiles"][name]
                k=scope.identity(row)
                require(k in records and {a:b for a,b in row.items() if a not in ("pair","family")}==records[k][1],
                        "attention profile drift")
                keys.append(k)
                seen.add(name)
            add_image(image["family"]+(" "+image["define"] if image["define"] else ""),
                      "typed",step,dict(ptx_sha256=p[0],cubin_sha256=p[1],math_policy=image["math_policy"]),
                      image["controls"],att.B,att.S,keys,image["names"])
        require(seen==set(doc["profiles"]),"attention image coverage")
    # Reuse the native receipt verifier; cargo metadata only, no cargo build.
    receipt=Path(d["4"]["receipt_path"]).resolve(strict=True)
    require(sha(receipt.read_bytes())==residual.NATIVE_RECEIPT_SHA,"native receipt drift")
    _,env,info=native.preflight(receipt,out)
    require(info==d["4"]["native_receipt"]==d["1C"]["native_receipt"],"native seal drift")
    add_image("reduce","native","1C",info,d["1C"]["builds"],
              "C_source_fast","D_source_standard",entries=["rmsnorm_f16"])
    manifest=json.loads((Path(env["DKR_EMBED_CUBIN_DIR"])/"manifest.json").read_text())
    for name,image in d["4"]["images"].items():
        row=manifest["families"][name]
        ptx=Path(env["DKR_EMBED_NATIVE_DIR"])/name/(name+".ptx")
        cubin=Path(env["DKR_EMBED_CUBIN_DIR"])/"cubins"/(name+".cubin")
        require(pair(image)==pair(row)==(sha(ptx.read_bytes()),sha(cubin.read_bytes())),
                "native image file drift: "+name)
        add_image(name,"native","4",image,d["4"]["builds"][name],residual.F,residual.S,
                  entries=image["entries"])
    result=sorted(images.values(),key=lambda x:(x["kind"],x["label"]))
    require(Counter(x["kind"] for x in result)=={"typed":7,"native":4},"image coverage")
    typed=sum(len(q["profile_identities"]) for x in result for q in x["qualifications"])
    require(typed==129,"typed logical profile count")
    return ext,result


def self_test():
    m=dict(elements=3,different_words=1,numeric_differences=1,max_abs=0.25,exact=False)
    require(measure([{"x":[m,m]}])["different_words"]==2,"metric sum")
    require(measure([m])["elements"]==3,"leaf count")
    require(measure([{k:v for k,v in m.items() if k!="numeric_differences"}])["numeric_differences"] is None,
            "missing numeric LSE count must remain unknown")
    for invalid in ({**m,"different_words":4},{**m,"exact":True},{**m,"max_abs":float("nan")}):
        try:
            measure([invalid])
        except RuntimeError:
            pass
        else:
            raise RuntimeError("invalid metric accepted")
    require(sum(s[4] for s in SPECS.values())==5401 and len(SPECS)==8,"evidence coverage")
    require(sum(s[1] is not None for s in SPECS.values())==7,"pinned evidence count")
    print(PREFIX+"SELF_TEST=PASS reports=8 pinned=7 negative_cases=3 gpu=false")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--base",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rounding-sha256",help="Optional independently recorded replay digest")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return 0
    require(a.base and a.output,"base and output required")
    base=a.base.resolve(strict=True)
    out=a.output.resolve()
    root=base/"embedded-sm61-flashinfer-d128";baseline=base/"embedded-sm61"
    require(not out.exists() and out.is_relative_to(base)
            and all(not out.is_relative_to(v) and not v.is_relative_to(out)
                    for v in (root,baseline,*(base/s[0] for s in SPECS.values()))),
            "fresh output separate from all evidence required")
    if a.rounding_sha256:
        require(len(a.rounding_sha256)==64 and all(c in "0123456789abcdef" for c in a.rounding_sha256),
                "invalid replay digest")
    d,evidence=load_reports(base,a.rounding_sha256)
    print(PREFIX+"REPORT_CHAIN=VERIFIED reports=8 previously_pinned=7",flush=True)
    replay=check_replay(d["1A"],d["1A-replay"])
    check_gates(d)
    operators=operator_rows(d)
    algorithm=measure([c["direct_vs_split"][att.A] for c in d["3B"]["cases"] if c.get("direct_vs_split")])
    require(algorithm["different_words"]>0,"direct/split diagnostic absent")
    denominator=measure([c["rounded_vs_unrounded_denominator"] for c in d["1B"]["cases"]])
    require(denominator["different_words"]==d["1B"]["alternative_denominator_different_words"],"denominator drift")
    out.mkdir(parents=True,exist_ok=False)
    ext,images=image_matrix(d,root,baseline,Path(evidence["3A"]["path"]),out)
    # Recheck source files are unchanged after evidence validation.
    require(all(sha(Path(e["path"]).read_bytes())==e["sha256"] for e in evidence.values()),"report changed during consolidation")
    receipt=dict(schema=SCHEMA,status="COMPLETE",passed=True,report_chain=evidence,
        extension=ext,nvcc=d["4"]["nvcc"],ptxas=d["4"]["ptxas"],images=images,operators=operators,
        diagnostics=dict(original_rms=replay,add_rms_denominator=denominator,
                         flashinfer_direct_vs_split=algorithm),
        report_cases=5401,campaign_case_records_excluding_replay=5296,
        historical_exception_preserved=True,original_1a_gate_passed=False,
        replay_previously_pinned=False,typed_profiles_covered=129,native_entries_covered=12,
        image_pairs_covered=11,policy_changes=0,compilation=False,gpu=False,
        formal_error_bound=False,model_attribution=False,production_dispatch_qualified=False,
        full_scope_qualified=False,per_kernel_policy_qualified=False,
        exclusions=["pre-5E quantization/model evidence not consolidated by this receipt",
                    "original 1A historical parity exception","nonselected kernels/dtypes/shapes",
                    "cuBLAS, model logits and production dispatch","performance qualification",
                    "no alternative policy promotion"])
    path=out/"report.json"
    raw=(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    digest=sha(raw)
    (out/"report.sha256").write_text(digest+"  report.json\n")
    print(PREFIX+"ROUNDING_REPLAY=VERIFIED original_gate_passed=false historical_words=1")
    print(PREFIX+"IMAGE_MATRIX=VERIFIED typed=7 native=4 typed_profiles=129 native_entries=12")
    print(PREFIX+"CONSOLIDATION=PASS reports=8 cases=5401 replay_cases=105 policy_changes=0 gpu=false")
    print("REPORT=",path)
    print("REPORT_SHA256=",digest)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
