#!/usr/bin/env python3
"""Seal the unchanged SM61 catalogue and bounded LFM3 evidence, not a universal release."""
import argparse
import copy
import json
from pathlib import Path
from collections import Counter
import dkr_r126_s3b2c6d2b_encoder_replay as L

R=L.replay
require=R.require
P="DKR_R126_S3B2C6E_"
COUNTS={"OPERATOR_EVIDENCE":142,"PROVENANCE_ONLY":2729,"REVIEW_REQUIRED":16,"HISTORICAL_EXCEPTION":4}

def gates(c,d,s,p,inputs,dh,sh):
    require(c["schema"]=="DKR-R126-S3B2C6C-RUNTIME-MODEL-V1","runtime schema")
    require(c["status"] in ("COMPLETE","REVIEW_REQUIRED"),"runtime incomplete")
    require(all(c[k] is True for k in ("current_exact","previous_r126_exact","dispatch_profile_set_exact","untraced_exact","dispatch_observed")),"runtime parity")
    require(d["schema"]=="DKR-R126-6D2B-DIAGNOSTIC-V1" and d["status"]=="COMPLETE" and not d["unexercised_interventions"],"replay incomplete")
    require(s["schema"]=="DKR-R126-6D3-POLICY-SCREEN-V1" and s["status"]=="SCREEN_COMPLETE" and s["replay_sha256"]==dh,"screen binding")
    require(p["schema"]=="DKR-R126-6D3B-PERFORMANCE-V1" and p["status"]=="COMPLETE" and p["replay_sha256"]==dh and p["screen_sha256"]==sh,"performance binding")
    require(p["untraced_exact"] is True and p["model_performance_measured"] is True,"performance incomplete")
    # GPU driver identity is part of the original evidence environment.
    require(c["inputs"]==d["inputs"]==p["inputs"]==inputs,"input drift")
    for doc in (c,d,s,p):
        require(doc["production_promotion_approved"] is False,"unexpected promotion")
    require(set(d["variants"])==set(p["variants"])==set(L.MATRIX),"variant coverage")
    require(not d["variants"]["A"]["changed_profiles"],"baseline changed")
    for label in L.MATRIX:
        v=d["variants"][label];w=p["variants"][label]
        require(w["scope_id"]==v["scope"]["scope_id"],"variant scope drift")
        require(L.executed(w["trace"])==L.executed(v["trace"])==L.executed(c["trace"]["cubin"]),"dispatch drift")
        require(len(w["performance"])>=5,"insufficient repetitions")
    require(d["variants"]["A"]["scope"]["scope_id"]==inputs["scope_id"] and d["variants"]["A"]["math_sha256"]==inputs["math_policy_sha256"],"baseline identity")
    require(len(s["families"]["mmq"]["cases"])==24 and len(s["families"]["mmvq"]["cases"])==12,"screen coverage")
    require(len(p["events"]["mmq"]["cases"])==8 and len(p["events"]["mmvq"]["cases"])==4,"event coverage")

def self_test():
    R.self_test()
    # Exercise fail-closed behavior with malformed reports, independently of CUDA.
    for bad in ({}, {"schema":"wrong"}, {"schema":"DKR-R126-S3B2C6C-RUNTIME-MODEL-V1","status":"INCOMPLETE"}):
        try:gates(bad,{}, {}, {}, {}, "", "")
        except (ValueError,KeyError):pass
        else:raise AssertionError("invalid evidence accepted")
    print(P+"SELF_TEST=PASS negative_cases=3 gpu=false")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for n in ("scope","candidate","receipt","native-receipt","gguf","historical","previous","template","runtime","replay","screen","performance","output"):
        parser.add_argument("--"+n,type=Path)
    a=parser.parse_args()
    if a.self_test:self_test();return 0
    for k in ("scope","candidate","receipt","native_receipt","historical","previous","runtime","replay","screen","performance"):
        require(getattr(a,k) is not None,"missing "+k)
        setattr(a,k,getattr(a,k).resolve(strict=True))
    require(a.gguf and a.output,"missing model/output")
    a.gguf=a.gguf.absolute()
    if a.template:a.template=a.template.resolve(strict=True)
    out=a.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(q) and not q.is_relative_to(out)
        for q in (a.scope,a.candidate.parent,a.receipt.parent,a.historical,a.previous.parent,a.runtime.parent,a.replay.parent,a.screen.parent,a.performance.parent)),"fresh isolated output")
    require(R.command(["git","status","--porcelain","--untracked-files=no"])=="","tracked source dirty")
    out.mkdir(parents=True)
    env=R.clean_env()
    qualification,natives,_,_,inputs=R.preflight(a,out,env)
    paths={k:getattr(a,k) for k in ("candidate","receipt","native_receipt","gguf","previous","runtime","replay","screen","performance")}
    paths.update(math_policy=a.scope/L.policy.FILENAME,scope_receipt=a.scope/L.scope.SCOPE_FILENAME)
    hashes={k:R.sha(v) for k,v in paths.items()}
    c,d,s,p=(R.read(paths[k]) for k in ("runtime","replay","screen","performance"))
    gates(c,d,s,p,inputs,hashes["replay"],hashes["screen"])
    root,records,manifests=L.scope.inventory(a.scope)
    rows=[r for _,r in records.values()]
    policies=L.policy.validate(L.policy.load(root,rows,61),L.policy.image_pairs(rows),61)
    require(len(records)==2891 and len(policies)==143,"catalogue coverage")
    counts=dict(Counter(r["state"] for r in qualification["profiles"]))
    require(counts==COUNTS,"qualification state drift")
    pairs=L.encoder_pairs(records)
    require(all(policies[v]["math_policy"]==dict(fast_math=False,fmad=True,ftz=False,prec_div=True,prec_sqrt=True) for v in pairs.values()),"encoder policy drift")
    for f,v in pairs.items():
        require(list(v)==s["families"][f]["standard_pair"],"screen baseline drift")
    # Recheck the retained model executable and exact trace output.
    w=p["variants"]["A"]
    binary=Path(w["saved_binary"]).resolve(strict=True)
    require(R.sha(binary)==w["build"]["binary_sha256"],"retained executable drift")
    trace_path=a.performance.parent/"A"/"trace-cubin.log"
    trace=R.trace(trace_path.read_text(),"cubin",qualification,natives)
    require(trace==w["trace"],"retained trace drift")
    model_path=a.performance.parent/"A"/"trace-cubin.json"
    model=R.read(model_path)
    require(R.passed(R.repeat(model),"exact") and R.passed(R.compare(model,R.read(a.runtime.parent/"trace-cubin.json")),"exact"),"retained model parity")
    L.policy.verify_files(root,records)
    require(all(R.sha(v)==hashes[k] for k,v in paths.items()),"evidence changed")
    paths.update(retained_binary=binary,retained_trace=trace_path,retained_model=model_path)
    hashes.update({k:R.sha(paths[k]) for k in ("retained_binary","retained_trace","retained_model")})
    seal=dict(schema="DKR-R126-6E-RELEASE-SEAL-V1",status="SEALED_BOUNDED",
        revision=R.command(["git","rev-parse","HEAD"]),inputs=inputs,
        evidence={k:dict(path=str(paths[k]),sha256=h) for k,h in hashes.items()},
        profile_counts=counts,image_pairs=143,selected_variant="A",
        encoder_policies={f:policies[v]["math_policy"] for f,v in pairs.items()},
        model_performance=p["variants"]["A"]["medians"],current_exact=True,
        historical_parity_pass=c["historical_parity_pass"],historical_attribution_resolved=False,
        historical_gate_waived_for_bounded_seal=True,production_promotion_approved=False,
        full_scope_qualified=False,all_dtypes_qualified=False,paged_qualified=False,
        recurrent_internal_state_qualified=False,formal_error_bound=False,
        performance_regression_qualified=False,policy_changes=0,gpu_execution=False)
    L.write(out/"release-seal.json",seal)
    (out/"release-summary.md").write_text(
        "# DKR R1.26 SM61 — bounded qualification seal\n\n"
        "Unchanged catalogue: 2891 profiles, 143 image pairs. Variant A retained.\n\n"
        "LFM3 contiguous model evidence: exact current PTX/CUBIN and repeat parity.\n\n"
        "Historical attribution remains unresolved; not a gate for this bounded seal.\n\n"
        "No universal numerical qualification or production promotion.\n\n"
        +"".join(f"- {k}: {v}\n" for k,v in sorted(counts.items())))
    files=[out/"release-seal.json",out/"release-summary.md"]
    (out/"release.sha256").write_text("".join(f"{R.sha(f)}  {f.name}\n" for f in files))
    print(P+"SEALED_BOUNDED profiles=2891 images=143 policy_changes=0 production_promotion_approved=false")
    print("REPORT=",out/"release-seal.json")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
