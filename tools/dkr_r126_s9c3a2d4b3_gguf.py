#!/usr/bin/env python3
"""D.4B.3: source-local GGUF encoders, conditional routes, and cumulative closure."""
import argparse
from collections import Counter, defaultdict
import copy
import itertools
import json
from pathlib import Path
import tempfile
import time
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d3b4_quantization as quant
import dkr_r126_s9c3a2d4a_selection as selection
import dkr_r126_s9c3a2d4b1_closure as closure
import dkr_r126_s9c3a2d4b2_flashinfer as flash

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
Q="quant.gguf."
P="mistralrs-quant/src/gguf/"
PINS={P+n+".rs":h for n,h in (
    ("mmvq_dynamic","b83f5f4b22152706a3a3487e8166350220061e40"),
    ("mmq_dynamic","b93a5b28fe387f428f879d1cf90ba4e7a71e0e99"),
    ("moe_dynamic","4a7ce76eba0628835f83368343be02ccbafc8ba3"),
    ("fast_mmq","28c3654ba4d9a8ed32a288a5cfe316aba710bb5e"),
    ("fast_mmvq","76d0e1d57f8a4ab5ac9996cd9f0cb438db56474b"),
    ("cuda","c51df25ae1d39746b932cc472fe80d479c8e0602"),
)}
PINS.update({"kernel-packages/cuda/"+n+"/build.py":h for n,h in (
    ("gguf-mmvq","5b45fb590a855e24d4cfe99c7f12101a6fe96162"),
    ("gguf-mmvq-fused","7a9a6b3757968876768bd010698fd323ae42e43d"),
    ("gguf-mmq","97a43b2692982734fe7e10426beae0dda037c7d5"),
    ("gguf-moe-compact","b9f72bb4bf3622febd57bee216ffe8feb1ff2ff8"),
    ("gguf-gated-mix","06c51ab7b6f828dde41fa0ba1fa9d90782107362"),
    ("gguf-moe-decode","d0cccd4c85e1a5c50f31d234250381eca2035d68"),
    ("gguf-glu-encode","bf13352edf8c6de2821ba733465dae59057728b7"),
    ("gguf-moe-glu-encode","95efcecba9c71f0a59be0811c4f77726401cbba8"),
    ("gguf-grouped-row","173c90dd74a9739c1eec72b313af9f33bb0d927c"),
    ("gguf-residual","cbdc13c5b538a0ce694dacdc6a319d00e7dd4dbd"),
)})
LAYOUT={
    "q4_0":"ds4","q4_1":"ds4","q5_0":"d4","q5_1":"ds4","q8_0":"d4",
    "q2_k":"d2s6","q3_k":"d4","q4_k":"ds4","q5_k":"ds4","q6_k":"d4",
}
ROW="gguf.q8_1.row.v1"
DOMAINS={"mmq_input":["plain","glu"],"compact_input":["plain","glu"],"mix_input":["plain","silu"]}
COUNTS={61:dict(owners=1548,conditional=533,encoders=42,external=22,dispatch=4,helpers=2,total=1618),
        80:dict(owners=779,conditional=0,encoders=3,external=0,dispatch=0,helpers=0,total=782)}
SCHEMA="dkr.r126.s9c3a2d4b3.gguf.v1"

def validate_pins(root):
    flash.validate_pins(root)
    for path,sha in PINS.items():
        require(census.blob((root/path).read_bytes())==sha,"reviewed GGUF source changed: "+path)

def envelope(family,op):
    return dict(mode=selection.ENVELOPE,family=family,operation=op)

def row_encoder():
    return envelope("gguf-mmvq",Q+"q8_1.row.encode.v1")

def q8(row,access,repr_):
    a=[a for a in row["arguments"] if a["name"]=="q8_1"]
    require(len(a)==1,"missing or duplicate q8_1 argument")
    a=a[0]
    require(a["kind"]=="tensor" and a["dtype"]=="u8" and a["rank"]==2
            and a["access"]==access and a.get("representation")==repr_,
            "GGUF scratch ABI mismatch")

def build_rules(index,cc,evidence):
    require(cc in COUNTS,"unsupported target")
    families=defaultdict(set)
    by_op=defaultdict(set)
    for k,r in index.items():
        f=r["family"]
        if f in quant.GGUF_COUNTS:
            require(r["classification"]==selection.ENVELOPE and r["target_cc"]==cc,"GGUF envelope target drift")
            families[f].add(k)
            by_op[f,k[0]].add(k)
    for f,n in quant.GGUF_COUNTS.items():
        expected=0 if cc!=61 and f in quant.SM61_ONLY else n
        require(len(families[f])==expected,"GGUF family count drift: "+f)
    available={k[0] for k in index}
    require(evidence["gguf_encoder_alternatives"]==quant.local_relations(cc,available),"GGUF relation evidence drift")
    roles={}
    rules=[]
    # Track compiled destinations independently of the generic graph oracle.
    expected={}
    def mark(k,role):
        require(k not in roles,"duplicate GGUF role")
        roles[k]=role
    def resolve(s,repr_=None):
        keys=by_op[s["family"],s["operation"]]
        require(keys,"missing GGUF envelope: "+s["operation"])
        if repr_ is not None:
            require(len(keys)==3,"encoder dtype envelope drift")
            dtypes=set()
            for k in keys:
                r=index[k]
                q8(r,"write",repr_)
                inputs=[a for a in r["arguments"] if a["kind"]=="tensor" and a.get("representation") is None
                        and a.get("access")=="read" and a["rank"]==2]
                require(inputs and all(a["dtype"]==inputs[0]["dtype"] for a in inputs),"encoder input ABI mismatch")
                dtypes.add(inputs[0]["dtype"])
            require(dtypes==set(quant.DT),"encoder dtype partition mismatch")
        return set(keys)
    for f,keys in sorted(families.items()):
        for k in sorted(keys):
            op=k[0]
            r=index[k]
            if op==Q+"q8_1.row.encode.v1" or op==Q+"mix.silu.encode.v1" or ".encode." in op:
                # The producer ABI is checked by every applicable consumer.
                mark(k,"encoder")
                continue
            if f=="gguf-moe-compact" and op in {Q+"moe."+n+".v1" for n in ("init","count","prefix","scatter")}:
                mark(k,"dispatch_root")
                continue
            if f=="gguf-moe-compact" and op in {Q+"moe."+n+".v1" for n in ("worklist","fill")}:
                mark(k,"helper")
                continue
            if f=="gguf-grouped-row":
                q8(r,"read",ROW)
                # The API explicitly receives an already encoded input.
                # Do not impose an encoder on this launch without its caller.
                mark(k,"external_preencoded_input")
                continue
            mandatory=[]
            choices=[]
            repr_=ROW
            if f in ("gguf-mmvq","gguf-mmvq-fused","gguf-moe-decode","gguf-residual"):
                mandatory=[row_encoder()]
            elif f in ("gguf-mmq","gguf-moe-compact"):
                parts=op.split(".")
                fmt=parts[3] if f=="gguf-mmq" else parts[4]
                require(fmt in LAYOUT,"unknown GGUF format layout")
                layout=LAYOUT[fmt]
                repr_="gguf.q8_1.mmq."+layout+".v1"
                if f=="gguf-mmq":
                    plain=envelope(f,Q+"q8_1.mmq."+layout+".encode.v1")
                    glu=envelope("gguf-glu-encode",Q+"glu."+layout+".encode.v1")
                    fact="mmq_input"
                else:
                    plain=envelope(f,Q+"moe.encode."+layout+".v1")
                    glu=envelope("gguf-moe-glu-encode",Q+"moe.glu.encode."+layout+".v1")
                    fact="compact_input"
                    mandatory=[envelope(f,Q+"moe."+n+".v1") for n in ("worklist","fill")]
                choices=[dict(fact=fact,cases={"plain":[plain],"glu":[glu]})]
            elif f=="gguf-gated-mix":
                choices=[dict(fact="mix_input",cases={"plain":[row_encoder()],
                    "silu":[envelope(f,Q+"mix.silu.encode.v1")]})]
            else:
                raise ValueError("unclassified GGUF operation: "+op)
            q8(r,"read",repr_)
            base=set()
            for s in mandatory:
                base.update(resolve(s,None if s["operation"].endswith(("worklist.v1","fill.v1")) else repr_))
            cases={}
            for ch in choices:
                cases[ch["fact"]]={v:set().union(*(resolve(s,repr_) for s in ss)) for v,ss in ch["cases"].items()}
                require(not cases[ch["fact"]][next(iter(cases[ch["fact"]]))]&
                    cases[ch["fact"]][next(reversed(cases[ch["fact"]]))],"GGUF alternative overlap")
            mark(k,"owner")
            expected[k]=(base,cases)
            rules.append(dict(owner=closure.identity(k,cc),requires=mandatory,choices=choices))
    # Every profile is accounted for, including standalone producers/helpers.
    counts=Counter(roles.values())
    c=COUNTS[cc]
    require(len(roles)==c["total"] and counts==Counter({k:v for k,v in (
        ("owner",c["owners"]),("encoder",c["encoders"]),("external_preencoded_input",c["external"]),
        ("dispatch_root",c["dispatch"]),("helper",c["helpers"])) if v}),"GGUF semantic role partition drift")
    require(sum(bool(v[1]) for v in expected.values())==c["conditional"],"GGUF conditional count drift")
    return rules,expected,roles

def test_inventory_session():
    # Exercise the actual cache implementation with an isolated Git tree,
    # never modifying the user's Cargo.lock.
    with tempfile.TemporaryDirectory(prefix="dkr-inventory-session-") as tmp:
        root=Path(tmp)
        inventory.git(root,"init","-q")
        (root/"Cargo.lock").write_text("fixture\n")
        inventory.git(root,"add","Cargo.lock")
        inventory.git(root,"-c","user.name=DKR test","-c","user.email=dkr@example.invalid",
            "-c","commit.gpgsign=false","-c","core.hooksPath=/dev/null","commit","-qm","fixture")
        calls=[]
        def compute(p):
            calls.append(p)
            return dict(source_head=inventory.git(p,"rev-parse","HEAD"),**inventory.source_snapshot(p),rows=[1])
        session=inventory.InventorySession()
        a=session.run(root,compute)
        a["rows"].append(2)
        b=session.run(root,compute)
        require(b["rows"]==[1] and len(calls)==1 and session.stats["hits"]==1,"cache alias or recomputation")
        b["rows"].append(3)
        require(session.run(root,compute)["rows"]==[1],"cache hit alias")
        (root/"Cargo.lock").write_text("changed\n")
        try:session.run(root,compute)
        except ValueError as exc:require("changed within inventory session" in str(exc),"wrong cache rejection")
        else:raise AssertionError("cache reused changed Cargo.lock")
        require(inventory.InventorySession().run(root,compute)["rows"]==[1] and len(calls)==2,"cross-session reuse")
    print("DKR_R126_S9C3A2D4B3_CACHE_SELF_TEST=PASS isolated_git=true mutation_isolation=true lock_drift_rejected=true",flush=True)

def target_report(t,cc,limit,flash_report):
    idx=closure.target_index(t)
    evidence=t["relation_evidence"]
    rules,expected,roles=build_rules(idx,cc,evidence)
    domains=DOMAINS if cc==61 else {}
    flash_graph=flash_report["graph"]
    g=closure.graph(cc,domains=domains,rules=flash_graph["rules"]+rules)
    oracle=closure.Oracle(idx,cc,g,limit)
    require(len(oracle.rules)==len(rules)+flash_report["source_dependency_rules"],"cumulative graph owner overlap")
    facts={n:["plain"] for n in domains}
    concrete={n:"plain" for n in domains}
    groups=defaultdict(set)
    # Check every owner, every local case, via two closure algorithms and
    # independently reconstructed destination identities.
    cases=0
    for k,(base,choices) in sorted(expected.items()):
        assignments=[concrete] if not choices else [{**concrete,n:v} for n,opts in choices.items() for v in sorted(opts)]
        for assignment in assignments:
            want={k}|base
            for n,opts in choices.items():want.update(opts[assignment[n]])
            require(oracle.walk({k},assignment)==want and oracle.fixed_point({k},assignment)==want,
                    "GGUF concrete owner closure mismatch")
            cases+=1
        groups[idx[k]["family"],k[0]].add(k)
    require(cases==len(expected)+COUNTS[cc]["conditional"],"GGUF scenario count")
    for (f,op),keys in sorted(groups.items()):
        # Public envelope selection: intentionally keep all reviewed dtypes.
        want=set(keys)
        for k in keys:
            base,choices=expected[k]
            want.update(base)
            for opts in choices.values():want.update(opts["plain"])
        out=oracle.close([envelope(f,op)],facts)
        require(closure.keys_from_requirements(out["requirements"])==want,"public GGUF envelope closure mismatch")
    owners=set(expected)
    roots=[envelope(f,op) for f,op in sorted(groups)]
    all_facts={n:values for n,values in domains.items()}
    out=oracle.close(roots,all_facts)
    want=set(owners)
    for base,choices in expected.values():
        want.update(base)
        for opts in choices.values():
            for keys in opts.values():want.update(keys)
    require(closure.keys_from_requirements(out["requirements"])==want,"all GGUF alternatives union mismatch")
    require(want=={k for k,role in roles.items() if role in ("owner","encoder","helper")},"GGUF reachable role reconciliation")
    # Keep dispatch as explicit route roots and grouped-row as preencoded input.
    for role in ("dispatch_root","external_preencoded_input"):
        for k,r in roles.items():
            if r==role:
                require(k not in oracle.rules,"invented preencoded/dispatch dependency")
    flash_keys={tuple((r["owner"]["operation"],r["owner"]["implementation_id"])) for r in flash_graph["rules"]}
    chosen=min(flash_keys)
    fsel=closure.exact_selector(idx,chosen)
    fmerge=oracle.rules[chosen][0]
    mixed=oracle.close(roots+[fsel],all_facts)
    require(closure.keys_from_requirements(mixed["requirements"])==want|{chosen}|set(fmerge),"mixed FlashInfer/GGUF closure mismatch")
    negatives=0
    def reject(fn,reason=None):
        nonlocal negatives
        try:fn()
        except ValueError as exc:
            if reason:require(reason in str(exc),"wrong negative failure: "+str(exc))
            negatives+=1
        else:raise AssertionError("invalid GGUF fixture admitted")
    k=min(owners)
    row=copy.deepcopy(idx[k])
    next(a for a in row["arguments"] if a["name"]=="q8_1")["representation"]="wrong"
    reject(lambda:build_rules({**idx,k:row},cc,evidence),"scratch ABI mismatch")
    enc=next(k for k in sorted(roles) if roles[k]=="encoder")
    row=copy.deepcopy(idx[enc])
    next(a for a in row["arguments"] if a["name"]=="q8_1")["access"]="read"
    reject(lambda:build_rules({**idx,enc:row},cc,evidence),"scratch ABI mismatch")
    reject(lambda:build_rules({k:r for k,r in idx.items() if k!=enc},cc,evidence),"family count drift")
    bad=copy.deepcopy(evidence);bad["gguf_encoder_alternatives"]=[]
    reject(lambda:build_rules(idx,cc,bad),"relation evidence drift")
    reject(lambda:oracle.close(roots,{**facts,"unknown":["plain"]}),"missing or unknown fact")
    reject(lambda:closure.Oracle(idx,cc,g,1).close([envelope(idx[k]["family"],k[0])],facts),"active logical profile bound")
    if cc==61:
        reject(lambda:oracle.close(roots,{}),"missing or unknown fact")
        reject(lambda:oracle.close(roots,{**facts,"mmq_input":["unknown"]}),"invalid allowed fact")
        bad=copy.deepcopy(g)
        rule=next(r for r in bad["rules"] if r["choices"])
        rule["choices"][0]["cases"].pop("plain")
        reject(lambda:closure.Oracle(idx,cc,bad,limit),"incomplete or unknown choice cases")
    # Export unconditional local dependencies only; conditional relations
    # remain in the typed semantic graph until model facts are available.
    unconditional=[]
    for rule in rules:
        k=rule["owner"]["operation"],rule["owner"]["implementation_id"]
        base,choices=oracle.rules[k]
        if not choices:
            require(base,"empty unconditional rule")
            unconditional.append(dict(profile=rule["owner"],requires=closure.requirements(base)))
    c=COUNTS[cc]
    require(len(unconditional)==c["owners"]-c["conditional"],"unconditional rule count")
    print(f"DKR_R126_S9C3A2D4B3_TARGET cc={cc} gguf_profiles={len(roles)} owners={len(rules)} conditional={c['conditional']} unconditional={len(unconditional)} encoder_profiles={c['encoders']} external_preencoded={c['external']} dispatch_roots={c['dispatch']} helpers={c['helpers']} concrete_cases={cases} envelope_cases={len(groups)} gguf_union={len(want)} combined_rules={len(oracle.rules)} negative_cases={negatives}",flush=True)
    return dict(target_cc=cc,profile_index_sha256=t["profile_index_sha256"],graph=g,
        gguf_rules=len(rules),conditional_rules=c["conditional"],unconditional_rules=len(unconditional),
        gguf_unconditional_profile_dependencies=unconditional,
        flashinfer_profile_dependencies=flash_report["profile_dependencies"],
        graph_sha256=selection.digest(g),concrete_cases=cases,negative_cases=negatives,
        gguf_union_profiles=len(want),roles=[dict(profile=closure.identity(k,cc),role=r) for k,r in sorted(roles.items())],
        external_preencoded_input_requires_caller_evidence=True,dispatch_roots_require_caller_evidence=True,
        activation_dtype_envelopes_conservative=True,conditional_rules_require_model_facts=True)

def preflight(root,targets,flash_reports):
    limit=inventory.limits(root)["logical"]
    reports={cc:target_report(t,int(cc),limit,flash_reports[cc]) for cc,t in sorted(targets.items())}
    total=sum(r["gguf_rules"] for r in reports.values())
    n=sum(r["negative_cases"] for r in reports.values())
    require(total==2327,"GGUF graph rule total drift")
    print(f"DKR_R126_S9C3A2D4B3_PREFLIGHT=PASS targets=2 gguf_rules={total} negative_cases={n} compilation=false",flush=True)
    return reports,n

def run(root,explicit,self_test):
    start=time.perf_counter()
    validate_pins(root)
    test_inventory_session()
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    with inventory.audit_session() as stats:
        if self_test:
            plans=inventory.audit(root)
            require(plans["source_head"]==head and all(plans[k]==v for k,v in snap.items()),"source provenance")
            targets=selection.source_preflight(root,plans)
            pin=None
        else:
            prior=selection.audit(root,explicit)
            require(prior["semantic_contract_complete"] and not prior["full_closure"] and
                prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"prior semantic gate")
            targets=prior["targets"]
            pin=prior["candle_pin"]
            _,n=closure.preflight(root,targets)
            require(n==56,"prior oracle gate")
        flash_reports,n=flash.preflight(root,targets)
        require(n==98,"prior FlashInfer gate")
        reports,n=preflight(root,targets,flash_reports)
        require(stats["misses"]==1 and (self_test or stats["hits"]>0),"inventory session reuse gate")
        cache=dict(stats)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    elapsed=time.perf_counter()-start
    print(f"DKR_R126_S9C3A2D4B3_TIMING inventory_misses={cache['misses']} inventory_hits={cache['hits']} inventory_seconds={cache['inventory_seconds']:.3f} total_seconds={elapsed:.3f} scope=process_session",flush=True)
    return dict(schema=SCHEMA,source_head=head,**snap,candle_pin=pin,reviewed_sources=PINS,
        targets=reports,negative_cases=n,inventory_session=cache,total_seconds=elapsed,
        coverage="gguf_adapter_local_source_closure",source_dependency_rules=1696+2327,
        conditional_rules_require_model_facts=True,production_rules_installed=False,
        dependency_rules_emitted=True,deployable_descriptor_emitted=False,compilation=False,
        native_verified=False,native_resolver_executed=False,consumer_reachability_proven=False,
        real_model_coverage_proven=False,full_closure=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--source-root",type=Path,default=ROOT)
    parser.add_argument("--candle-root",type=Path)
    parser.add_argument("--json-out",type=Path)
    a=parser.parse_args()
    r=run(a.source_root.resolve(),a.candle_root,a.self_test)
    if a.self_test:
        print(f"DKR_R126_S9C3A2D4B3_SELF_TEST=PASS targets=2 negative_cases={r['negative_cases']} gguf_rules=2327")
        return
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4B3_SOURCE=GGUF_ADAPTER_LOCAL_CLOSURE_COMPLETE gguf_rules=2327 dependency_rules_emitted=true production_rules_installed=false compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
