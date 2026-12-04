#!/usr/bin/env python3
"""Project a sealed qualification candidate to an embedded typed-catalogue receipt.

The candidate hash is supplied independently. Scope and MathPolicy are verified
against the existing immutable artifact root. Native entries and large numerical
diagnostics remain in the original candidate, not in the typed runtime receipt.
No promotion, file mutation in the catalogue, CUDA execution or compilation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import dkr_r126_math_policy as policy
import dkr_r126_model_catalog_scope as scope

SCHEMA="DKR-CUDA-NUMERICAL-QUALIFICATION-EMBEDDED-V1"
CANDIDATE_SCHEMA="DKR-CUDA-NUMERICAL-QUALIFICATION-V1"
PREFIX="DKR_R126_S3B2C6B_"
HEX=re.compile(r"[0-9a-f]{64}\Z")
MAX_BYTES=16*1024*1024
STATES=("HISTORICAL_EXCEPTION","OPERATOR_EVIDENCE","REVIEW_REQUIRED")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(value):
    require(isinstance(value,str) and HEX.fullmatch(value),"invalid SHA-256")
    return value


def read(path):
    require(path.is_file() and not path.is_symlink(),"invalid receipt file")
    with path.open("rb") as f:
        raw=f.read(MAX_BYTES+1)
    require(len(raw)<=MAX_BYTES,"receipt budget")
    return raw


def decode(raw):
    return json.loads(raw,object_pairs_hook=policy.unique)


def pair(row):
    return digest(row["ptx_sha256"]),digest(row["cubin_sha256"])


def project(candidate,candidate_sha,records,policies,receipt,math_sha):
    require(candidate["schema"]==CANDIDATE_SCHEMA and candidate["status"]=="CANDIDATE_COMPLETE",
            "candidate schema/status")
    for flag in ("alternate_policy_allowed","compilation","embedded_in_production","formal_error_bound",
                 "full_scope_qualified","gpu","model_attribution","per_kernel_policy_qualified",
                 "performance_qualified","production_dispatch_qualified"):
        require(candidate[flag] is False,"unexpected candidate promotion: "+flag)
    require(candidate["policy_changes"]==0 and candidate["scope_id"]==receipt["scope_id"] and
            candidate["target_cc"]==receipt["device_cc"] and
            candidate["math_policy_receipt_sha256"]==math_sha,"candidate scope/policy drift")
    require(len(candidate["profiles"])==len(records)==receipt["profile_count"] and
            candidate["image_pairs"]==len(policies),"candidate coverage")
    cc=receipt["device_cc"]
    source=candidate["evidence"]
    used={}
    result=[]
    seen=set()
    for profile in candidate["profiles"]:
        key=scope.identity(profile)
        require(key in records and key not in seen and key[2]==cc,"candidate profile identity")
        seen.add(key)
        row=records[key][1]
        p=pair(profile)
        require(p==(row["sha256"],row["cubin_sha256"]) and profile["entry"]==row["entry"] and
                profile["manifest_row_sha256"]==policy.digest(policy.encoded(row)) and
                profile["math_policy"]==policies[p]["math_policy"],"candidate profile/image/policy drift")
        require(profile["production_dispatch_qualified"] is False and
                profile["alternate_policy_allowed"] is False,"profile promotion")
        claims=[]
        refs=set()
        for c in profile["evidence"]:
            h=digest(c["evidence_sha256"])
            require(h in source and h not in refs and tuple(c["identity"])==key and pair(c)==p,
                    "candidate evidence binding")
            refs.add(h)
            status=source[h]["status"]
            require(status in ("PINNED","NEWLY_SEALED_REVIEW_REQUIRED"),"candidate evidence status")
            require(c["state"] in STATES and
                    (c["state"]=="REVIEW_REQUIRED")== (status=="NEWLY_SEALED_REVIEW_REQUIRED"),
                    "candidate evidence promotion")
            require(type(c["exact_source_reconstruction"]) is bool or c["exact_source_reconstruction"] is None,
                    "invalid reconstruction state")
            used[h]=status
            claims.append(dict(evidence_sha256=h,state=c["state"],
                exact_source_reconstruction=c["exact_source_reconstruction"],reason=c["reason"]))
        states={c["state"] for c in claims}
        state=next((x for x in STATES if x in states),"PROVENANCE_ONLY")
        require(state==profile["state"],"candidate profile state drift")
        result.append(dict(operation=key[0],implementation_id=key[1],target_cc=key[2],
            entry=row["entry"],ptx_sha256=p[0],cubin_sha256=p[1],math_policy=profile["math_policy"],
            state=state,evidence=sorted(claims,key=lambda x:x["evidence_sha256"])))
    require(seen==set(records),"candidate profile coverage mismatch")
    counts=dict(Counter(r["state"] for r in result))
    require(counts==candidate["profile_counts"],"candidate state count drift")
    return dict(schema=SCHEMA,target_cc=cc,scope_id=receipt["scope_id"],
        math_policy_receipt_sha256=digest(math_sha),candidate_sha256=digest(candidate_sha),
        profiles=sorted(result,key=scope.identity),
        evidence=[dict(sha256=h,status=s) for h,s in sorted(used.items())],
        alternate_policy_allowed=False,production_dispatch_qualified=False)


def self_test():
    from copy import deepcopy
    cc=80
    p=("a"*64,"b"*64)
    h="c"*64
    math_sha="d"*64
    receipt=dict(device_cc=cc,scope_id="e"*64,profile_count=2)
    math=dict(fast_math=False,fmad=True,ftz=False,prec_div=True,prec_sqrt=True)
    records={}
    profiles=[]
    for name in ("a","b"):
        key=("op."+name,"impl."+name,cc)
        row=dict(operation=key[0],implementation_id=key[1],target_cc=cc,entry=name,
                 sha256=p[0],cubin_sha256=p[1])
        records[key]=(None,row)
        profiles.append(dict(operation=key[0],implementation_id=key[1],target_cc=cc,
            entry=name,ptx_sha256=p[0],cubin_sha256=p[1],math_policy=math,
            manifest_row_sha256=policy.digest(policy.encoded(row)),
            state="PROVENANCE_ONLY",evidence=[],alternate_policy_allowed=False,
            production_dispatch_qualified=False))
    profiles[0]["state"]="OPERATOR_EVIDENCE"
    profiles[0]["evidence"]=[dict(identity=["op.a","impl.a",cc],ptx_sha256=p[0],cubin_sha256=p[1],
        evidence_sha256=h,state="OPERATOR_EVIDENCE",exact_source_reconstruction=False,reason="synthetic")]
    candidate=dict(schema=CANDIDATE_SCHEMA,status="CANDIDATE_COMPLETE",target_cc=cc,
        scope_id=receipt["scope_id"],math_policy_receipt_sha256=math_sha,image_pairs=1,policy_changes=0,
        profiles=profiles,evidence={h:dict(status="PINNED")},
        profile_counts=dict(OPERATOR_EVIDENCE=1,PROVENANCE_ONLY=1))
    for flag in ("alternate_policy_allowed","compilation","embedded_in_production","formal_error_bound",
                 "full_scope_qualified","gpu","model_attribution","per_kernel_policy_qualified",
                 "performance_qualified","production_dispatch_qualified"):
        candidate[flag]=False
    policies={p:dict(math_policy=math)}
    def verify(doc):
        return project(doc,"f"*64,records,policies,receipt,math_sha)
    result=verify(candidate)
    require([r["state"] for r in result["profiles"]]==["OPERATOR_EVIDENCE","PROVENANCE_ONLY"],
            "neighbour inheritance")
    require(result["profiles"][0]["evidence"][0]["exact_source_reconstruction"] is False,
            "reconstruction flag lost")
    bad=[]
    for mutate in (
        lambda d:d["profiles"][0].update(manifest_row_sha256="0"*64),
        lambda d:d["profiles"][1].update(state="OPERATOR_EVIDENCE"),
        lambda d:d["profiles"][0].update(cubin_sha256="0"*64),
        lambda d:d["profiles"][0].update(math_policy=dict(math,ftz=True)),
        lambda d:d["evidence"][h].update(status="NEWLY_SEALED_REVIEW_REQUIRED"),
        lambda d:d["profiles"][0]["evidence"][0].update(identity=["op.b","impl.b",cc]),
        lambda d:d["profiles"].pop(),
        lambda d:d.update(production_dispatch_qualified=True),
    ):
        d=deepcopy(candidate)
        mutate(d)
        bad.append(d)
    for d in bad:
        try:
            verify(d)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid candidate accepted")
    print(PREFIX+"SELF_TEST=PASS target_neutral=true negative_cases=8 gpu=false")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--scope",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--candidate-sha256")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    require(all((a.scope,a.candidate,a.candidate_sha256,a.output)),"missing scope/candidate/hash/output")
    root,records,manifests=scope.inventory(a.scope)
    out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(root) and not root.is_relative_to(out),
            "fresh output outside catalogue required")
    raw=read(a.candidate)
    require(policy.digest(raw)==digest(a.candidate_sha256),"candidate hash mismatch")
    candidate=decode(raw)
    grouped={}
    for key,(path,_) in records.items():
        grouped.setdefault(path,set()).add(key)
    receipt=decode(read(root/scope.SCOPE_FILENAME))
    cc=receipt["device_cc"]
    require(receipt==scope.scope_receipt(grouped,manifests,cc),"scope receipt drift")
    rows=[r for _,r in records.values()]
    math=read(root/policy.FILENAME)
    policies=policy.validate(decode(math),policy.image_pairs(rows),cc)
    policy.verify_files(root,records)
    embedded=project(candidate,a.candidate_sha256,records,policies,receipt,policy.digest(math))
    data=policy.encoded(embedded)
    require(len(data)<=MAX_BYTES,"projected receipt budget")
    require(read(a.candidate)==raw and read(root/policy.FILENAME)==math,"source evidence changed")
    with out.open("xb") as f:
        f.write(data)
    print(PREFIX+"PROJECTION=PASS profiles="+str(len(embedded["profiles"]))+
          " evidence="+str(len(embedded["evidence"]))+" bytes="+str(len(data))+
          " policy_changes=0 gpu=false")
    print("RECEIPT=",out)
    print("RECEIPT_SHA256=",policy.digest(data))


if __name__=="__main__":
    main()
