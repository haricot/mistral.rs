#!/usr/bin/env python3
"""6D.2B: isolated encoder-image factorial replay, never production qualification."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

import dkr_r126_s3b2c6c_runtime_model as replay
import dkr_r126_s3b2c5a_mmq_encoder_oracle as mmq
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_model_catalog_scope as scope
import dkr_r126_math_policy as policy

P = "DKR_R126_S3B2C6D2B_"
require = replay.require
MATRIX = {"A": (), "B": ("mmq",), "C": ("mmvq",), "D": ("mmq", "mmvq")}


def pair(r):
    return r["sha256"], r["cubin_sha256"]


def write(path, doc):
    path.write_bytes(policy.encoded(doc))


def receipt(records, manifests):
    grouped = {}
    for k, (p, _) in records.items():
        grouped.setdefault(p, set()).add(k)
    return scope.scope_receipt(grouped, manifests, 61)


def encoder_pairs(records):
    result = {}
    for family, prefix in (("mmq", "dkr_mmq_encode_"),
                           ("mmvq", "mmvq_gguf_quantize_q8_1_")):
        selected = [r for _, r in records.values() if r["entry"].startswith(prefix)]
        require(len(selected) == (9 if family == "mmq" else 3), "encoder coverage: "+family)
        pairs = {pair(r) for r in selected}
        require(len(pairs) == 1, "encoder image not unique")
        result[family] = pairs.pop()
        require(all(r["entry"].startswith(prefix) for _, r in records.values()
                    if pair(r) == result[family]), "consumer shares encoder image")
    require(len(set(result.values())) == 2, "encoder images overlap")
    return result


def compile_alternatives(root, records, pairs, out):
    builds = {}
    for family, source, define, check in (
        ("mmq", mmq.SOURCE, "-DDKR_GGUF_MMQ_IMAGE=11", mmq.typed_entries),
        ("mmvq", row.SOURCE, "-DDKR_GGUF_MMVQ_IMAGE=11", lambda p: row.row_entries(p, True)),
    ):
        p, r = next((p,r) for p,r in records.values() if pair(r)==pairs[family])
        original = p.parent/r["artifact"]
        check(original.read_text())
        flags = glu.FLAGS + ["-DALLOW_LEGACY_BF16", define]
        variants = {}
        for fast in (False, True):
            name = family + ("-fast" if fast else "-standard")
            pt, cu, info = glu.compile_image(out, Path(source).resolve(), name,
                                             flags+mmq.math_flags(fast), out/"compile.log")
            check(pt.read_text())
            require(glu.entries(pt.read_text()) == glu.entries(original.read_text()), "ABI drift")
            variants[fast] = (pt, cu, info)
        # Exact reconstruction is mandatory: otherwise compiler/source drift
        # would be a confounder in the Fast Math intervention.
        require((variants[False][2]["ptx_sha256"], variants[False][2]["cubin_sha256"])
                == pairs[family], "standard reconstruction not byte exact: "+family)
        require(variants[True][2]["ptx_sha256"] != pairs[family][0], "no distinct Fast PTX")
        builds[family] = variants[True]
    return builds


def derive(root, dest, records, manifests, policies, pairs, builds, enabled):
    shutil.copytree(root, dest)
    replacements = {pairs[f]: builds[f] for f in enabled}
    changed = set()
    for path, (_, schema, rows) in manifests.items():
        new = copy.deepcopy(rows)
        for r in new:
            old = pair(r)
            if old not in replacements:
                continue
            pt, cu, info = replacements[old]
            folder = dest/path.relative_to(root).parent
            for src, field, digest in ((pt,"artifact","sha256"), (cu,"cubin_artifact","cubin_sha256")):
                # New names avoid overwriting any shared file.
                name = "diagnostic-"+src.name
                (folder/name).write_bytes(src.read_bytes())
                r[field], r[digest] = name, replay.sha(src)
            changed.add(scope.identity(r))
        if new != rows:
            write(dest/path.relative_to(root), {"schema":schema,"profiles":new}
                  if schema==scope.SHARD else new[0])
    _, rr, mm = scope.inventory(dest)
    require(set(rr)==set(records), "profile set drift")
    expected = {k for k,(_,r) in records.items() if pair(r) in replacements}
    require(changed==expected, "unexpected profile changes")
    for k,(_,r) in rr.items():
        old = records[k][1]
        fields = {"artifact","cubin_artifact","sha256","cubin_sha256"} if k in changed else set()
        require({a:v for a,v in r.items() if a not in fields} ==
                {a:v for a,v in old.items() if a not in fields}, "manifest drift")
    pp = {}
    for k,(_,r) in rr.items():
        old = pair(records[k][1])
        new = pair(r)
        item = copy.deepcopy(policies[old])
        if k in changed:
            item.update(ptx_sha256=new[0],cubin_sha256=new[1],
                        math_policy=dict(fast_math=True,fmad=True,ftz=True,prec_div=False,prec_sqrt=False))
        require(new not in pp or pp[new]==item, "policy collision")
        pp[new]=item
    doc = dict(schema=policy.SCHEMA,target_cc=61,producer="cudaforge",
               images=[pp[k] for k in sorted(pp)])
    policy.validate(doc,policy.image_pairs([r for _,r in rr.values()]),61)
    policy.verify_files(dest,rr)
    write(dest/policy.FILENAME,doc)
    sr=receipt(rr,mm)
    write(dest/scope.SCOPE_FILENAME,sr)
    return rr,pp,sr,changed


def diagnostic_index(qualification, records, policies, changed):
    # In-memory trace allowlist only; never serialized as a qualification receipt.
    result=copy.deepcopy(qualification)
    for r in result["profiles"]:
        k=(r["operation"],r["implementation_id"],r["target_cc"])
        if k in changed:
            p=pair(records[k][1])
            r.update(ptx_sha256=p[0],cubin_sha256=p[1],
                     math_policy=policies[p]["math_policy"],state="DIAGNOSTIC_ONLY",evidence=[])
    return result


def executed(trace):
    return {(r["operation"],r["implementation_id"],r["target_cc"]) for r in trace["profiles"]}


def self_test():
    assert MATRIX["D"]==MATRIX["B"]+MATRIX["C"]
    records={}
    for family,prefix,n in (("mmq","dkr_mmq_encode_",9),("mmvq","mmvq_gguf_quantize_q8_1_",3)):
        for i in range(n):
            records[(family,str(i),61)]=(None,dict(entry=prefix+str(i),sha256=family,cubin_sha256=family))
    assert encoder_pairs(records)=={"mmq":("mmq","mmq"),"mmvq":("mmvq","mmvq")}
    records[("consumer","x",61)]=(None,dict(entry="consumer",sha256="mmq",cubin_sha256="mmq"))
    try:
        encoder_pairs(records)
    except ValueError:
        pass
    else:
        raise AssertionError("shared consumer accepted")
    print(P+"SELF_TEST=PASS gpu=false")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--generate-only",action="store_true")
    for n in ("scope","candidate","receipt","native-receipt","gguf","historical","previous","template","output"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return 0
    for k in ("scope","candidate","receipt","native_receipt","historical","previous","template"):
        if k=="template" and a.template is None:
            continue
        require(getattr(a,k) is not None,"missing "+k)
        setattr(a,k,getattr(a,k).resolve(strict=True))
    require(a.gguf is not None and a.output is not None,"missing model/output")
    a.gguf=a.gguf.absolute()
    out=a.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(q) and not q.is_relative_to(out)
        for q in (a.scope,a.candidate.parent,a.receipt.parent,a.historical,a.previous.parent)),
        "fresh isolated output required")
    require(replay.command(["git","status","--porcelain","--untracked-files=no"])=="","tracked source dirty")
    require(not any(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),
            "external compiler flags refused")
    out.mkdir(parents=True)
    env=replay.clean_env()
    qualification,native_rows,historical,previous,inputs=replay.preflight(a,out,env)
    root,records,manifests=scope.inventory(a.scope)
    policies=policy.validate(policy.load(root,[r for _,r in records.values()],61),
                             policy.image_pairs([r for _,r in records.values()]),61)
    pairs=encoder_pairs(records)
    require(all(not policies[x]["math_policy"]["fast_math"] for x in pairs.values()),"baseline not Standard")
    report=dict(schema="DKR-R126-6D2B-DIAGNOSTIC-V1",status="INCOMPLETE",inputs=inputs,
                production_promotion_approved=False,model_attribution=False,variants={},
                revision=replay.command(["git","rev-parse","HEAD"]),
                nvcc=replay.command(["nvcc","--version"]),ptxas=replay.command(["ptxas","--version"]))
    def save():
        write(out/"report.json",report)
    save()
    builds=compile_alternatives(root,records,pairs,out)
    report["alternative_builds"]={k:v[2] for k,v in builds.items()}
    variants={}
    for label,enabled in MATRIX.items():
        dest=out/("catalogue-"+label)
        rr,pp,sr,changed=derive(root,dest,records,manifests,policies,pairs,builds,enabled)
        variants[label]=(dest,rr,pp,sr,changed)
        report["variants"][label]=dict(scope=sr,changed_profiles=sorted(changed),
                                      math_sha256=replay.sha(dest/policy.FILENAME))
        save()
    print(P+"CATALOGUES=PASS variants=4",flush=True)
    if a.generate_only:
        report["status"]="CATALOGUES_ONLY";save();return 0
    docs={}; traces={}
    for label,(dest,rr,pp,sr,changed) in variants.items():
        work=out/label;work.mkdir()
        e=dict(env,DKR_EMBED_TYPED_DIR=str(dest))
        if label!="A":
            e.pop("DKR_EMBED_QUALIFICATION_FILE")
            e.pop("DKR_EMBED_QUALIFICATION_SHA256")
        binary,info=replay.build(work,e)
        doc,meta=replay.run(binary,work,e,a,"trace-cubin","cubin",True,scope_id=sr["scope_id"])
        index=diagnostic_index(qualification,rr,pp,changed)
        trace=replay.trace((work/"trace-cubin.log").read_text(),"cubin",index,native_rows,
                           diagnostic_math_sha=report["variants"][label]["math_sha256"] if label!="A" else None)
        require(replay.passed(replay.repeat(doc),"exact"),"repeat divergence: "+label)
        docs[label]=doc;traces[label]=trace
        v=report["variants"][label]
        v.update(build=info,run=meta,trace=trace,
                 executed_changed_profiles=sorted(executed(trace)&changed),
                 historical={k:replay.compare(doc,h) for k,h in historical.items()},
                 versus_A=replay.compare(doc,docs["A"]))
        v["historical_pass"]=all(replay.passed(x,"historical_gate") for x in v["historical"].values())
        save()
        require(executed(trace)==executed(traces["A"]),"dispatch identity drift: "+label)
        if label=="A":
            require(replay.passed(replay.compare(doc,previous),"exact"),"baseline replay drift")
        print(P+"REPLAY="+label+" historical_pass="+str(v["historical_pass"]).lower(),flush=True)
    policy.verify_files(root,records)
    report["status"]="COMPLETE"
    report["historical_gate_variants"]=[k for k,v in report["variants"].items() if v["historical_pass"]]
    report["unexercised_interventions"]=[k for k in ("B","C","D") if not report["variants"][k]["executed_changed_profiles"]]
    save()
    print(P+"COMPLETE diagnostic_only=true")
    print("REPORT=",out/"report.json")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
