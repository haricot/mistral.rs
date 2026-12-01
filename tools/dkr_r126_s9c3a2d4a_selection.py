#!/usr/bin/env python3
"""D.4A: source-only semantic selection contract, not a deployment descriptor."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3a_requirements as sampling
import dkr_r126_s9c3a2d3b_producers as b1
import dkr_r126_s9c3a2d3b2_adapters as b2
import dkr_r126_s9c3a2d3b3_attention as b3
import dkr_r126_s9c3a2d3b4_quantization as b4
import dkr_r126_s9c3a2d3b5_recurrent as b5
import dkr_r126_s9c3a2d3b6_residual as b6

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
SCOPE="mistralrs-kernel-runtime/src/model_scope.rs"
SCOPE_BLOB="2927e06366ca9c348b407802c814787280a4d618"
EXACT="exact_identity"
ENVELOPE="conservative_envelope"
PRODUCER="producer_only"
CLASSES=(EXACT,ENVELOPE,PRODUCER)
COUNTS={"61":(2229,2310,3),"80":(2329,1503,3)}
SCHEMA="dkr.r126.s9c3a2d4a.semantic.v1"

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()

def validate_scope(root):
    require(b1.blob((root/SCOPE).read_bytes())==SCOPE_BLOB,
            "Rust model_scope contract changed; semantic review required")

def master_rows(target,cc):
    families=defaultdict(dict)
    seen=set()
    for rec in target["inventory"]:
        for row in rec["rows"]:
            o,i,c=inventory.identity(row)
            require(type(c) is int and c==cc and row["min_cc"]<=cc<=row["max_cc"],
                    "master target mismatch")
            require((o,i) not in seen,"duplicate master identity")
            seen.add((o,i))
            families[rec["family"]][o,i]=row
    require(len(seen)==target["logical_profiles"],"master cardinality")
    return families

def classify_reviews(families,cc,routes):
    """Replay independent B.1-B.6 evidence at identity granularity."""
    by_key={key:f for f,rows in families.items() for key in rows}
    keys=set(by_key)
    sets=defaultdict(set,{f:set(rows) for f,rows in families.items()})
    classified={}
    def add(f,ids,kind,phase):
        require(kind in CLASSES,"unknown classification")
        for key in ids:
            require(key in by_key and by_key[key]==f,"wrong or missing family identity: "+str(key))
            require(key not in classified,"classification overlap: "+str(key))
            classified[key]=(kind,phase)
    b1.validate(routes,keys)
    for key in sorted(b1.identities(routes)):
        add(by_key[key],[key],EXACT,"B.1")
    def review(table,phase):
        for f,r in table.items():
            kind=r["kind"]
            require(kind in ("exact_identity_review","exact_identity_geometry_review",
                    "conservative_identity_envelope","conservative_operation_envelope"),"unknown review kind")
            cls=EXACT if kind.startswith("exact_") else ENVELOPE
            add(f,map(tuple,r["profiles"]),cls,phase)
    e,ops=b2.contracts()
    review(b2.reconcile(sets,e,ops),"B.2")
    attention,quarantined,partition=b3.reconcile(families,cc)
    review(attention,"B.3")
    review(b4.reconcile(sets,cc),"B.4")
    review(b5.reconcile(sets,cc),"B.5")
    e,c,p=b6.contracts(cc)
    for kind,table in ((EXACT,e),(ENVELOPE,c),(PRODUCER,p)):
        for f,ids in table.items():
            add(f,ids,kind,"B.6")
    require(set(classified)==keys,"unclassified master identities: "+str(sorted(keys-set(classified))))
    # The complete AFQ source family includes the twelve earlier reviewed profiles.
    b6.check_plans({f:sets[f] for f in b6.full_contract(cc)},cc)
    available={o for o,i in keys}
    evidence=dict(
        sampling_routes=routes,
        flashinfer_partition_merge=partition,
        flashinfer_quarantined_geometries=quarantined,
        gguf_encoder_alternatives=b4.local_relations(cc,available),
        recurrent_local_sequences=b5.local_relations(cc,available),
        residual_local_semantics=b6.relations())
    for relation in partition:
        for field in ("partition","merge"):
            require(classified[tuple(relation[field])][0]==EXACT,"partition relation target not exact")
    return classified,evidence

def reconcile_ledger(families,classified,ledger):
    require(len(ledger)==82 and len({r["family"] for r in ledger})==82,"family ledger drift")
    require(set(f for f,rows in families.items() if rows)<= {r["family"] for r in ledger},"unknown master family")
    for r in ledger:
        f=r["family"]
        own=families.get(f,{})
        counts=Counter(classified[key][0] for key in own)
        require(r["residual_profiles"]==0 and not r["residual_identities"],"unresolved prior family")
        require((counts[EXACT],counts[ENVELOPE],counts[PRODUCER])==
            (r["exact_profiles"],r["conservative_profiles"],r["producer_only_profiles"]),
            "per-family class count drift: "+f)
        require({key for key in own if classified[key][0]==PRODUCER}==
            set(map(tuple,r["producer_only_identities"])),"producer-only identity drift: "+f)

def profile_index(families,classified,cc):
    index={}
    for f,rows in families.items():
        for (o,i),row in rows.items():
            kind,phase=classified[o,i]
            key=(o,i)
            require(key not in index and row["target_cc"]==cc,"index identity collision")
            index[key]=dict(operation=o,implementation_id=i,target_cc=cc,family=f,
                classification=kind,review_phase=phase,
                min_cc=row["min_cc"],max_cc=row["max_cc"],entry=row["entry"],
                block=row["block"],shared_mem_bytes=row["shared_mem_bytes"],arguments=row["arguments"])
    require(set(index)==set(classified),"index coverage")
    return index

def project_requirements(index,cc,selectors):
    """Project explicit reviewed selectors to Rust requirement shape.
    Not a resolver, not an admission gate, and not a model reachability claim.
    An envelope retains its full reviewed family/operation subset, not a wildcard.
    """
    require(type(cc) is int and cc in (61,80),"invalid device target")
    require(isinstance(selectors,list) and selectors,"empty selection intent")
    require(all(row["target_cc"]==cc for row in index.values()),"mixed target index")
    operations=defaultdict(set)
    for s in selectors:
        require(isinstance(s,dict),"invalid selector")
        mode=s.get("mode")
        require(mode in (EXACT,ENVELOPE),"unsupported selector mode")
        fields={"mode","family","operation"}
        if mode==EXACT:fields.add("implementation_id")
        require(set(s)==fields and all(isinstance(s[k],str) and s[k] for k in fields),"invalid selector fields")
        f,o=s["family"],s["operation"]
        if mode==EXACT:
            key=(o,s["implementation_id"])
            row=index.get(key)
            require(row is not None and row["family"]==f and row["classification"]==EXACT,
                "exact selector not admitted")
            operations[o].add(key[1])
        else:
            ids={i for (op,i),row in index.items() if op==o and row["family"]==f and row["classification"]==ENVELOPE}
            require(ids,"empty or unsupported conservative selector")
            operations[o].update(ids)
    require(operations,"empty projected requirements")
    return [dict(operation=o,implementations=sorted(ids)) for o,ids in sorted(operations.items())]

def selectors_for(index):
    exact=[]
    envelopes=set()
    for (o,i),row in sorted(index.items()):
        f=row["family"]
        kind=row["classification"]
        if kind==EXACT:
            exact.append(dict(mode=EXACT,family=f,operation=o,implementation_id=i))
        elif kind==ENVELOPE:
            envelopes.add((f,o))
        else:
            require(kind==PRODUCER,"unknown index class")
    return exact+[dict(mode=ENVELOPE,family=f,operation=o) for f,o in sorted(envelopes)]

def check_projection(index,cc,selectors):
    # This union is an exhaustive selector census only. On Pascal it is
    # intentionally larger than the active runtime budget, so never deploy it.
    requirements=project_requirements(index,cc,selectors)
    keys={(r["operation"],i) for r in requirements for i in r["implementations"]}
    expected={key for key,row in index.items() if row["classification"]!=PRODUCER}
    require(keys==expected,"projection loss or producer-only leakage")
    require(all(r["implementations"] for r in requirements),"wildcard projection")
    return keys

def build_target(root,target,cc,routes,prior=None):
    families=master_rows(target,cc)
    classes,evidence=classify_reviews(families,cc,routes)
    counts=Counter(kind for kind,phase in classes.values())
    require(tuple(counts[c] for c in CLASSES)==COUNTS[str(cc)],"classification totals drift")
    if prior is not None:reconcile_ledger(families,classes,prior["families"])
    index=profile_index(families,classes,cc)
    selectors=selectors_for(index)
    projected=check_projection(index,cc,selectors)
    # Every explicit selector is independently representable; no dependency
    # or alternative is inferred from common names or co-occurrence.
    exact_count=sum(s["mode"]==EXACT for s in selectors)
    env_count=len(selectors)-exact_count
    require(exact_count==counts[EXACT],"exact selector count drift")
    rows=[index[k] for k in sorted(index)]
    excluded=sorted(r["family"] for r in target["families"] if r["logical"]==0)
    print(f"DKR_R126_S9C3A2D4A_TARGET cc={cc} master={len(rows)} exact={counts[EXACT]} conservative={counts[ENVELOPE]} producer_only={counts[PRODUCER]} projected_union={len(projected)} envelope_selectors={env_count} excluded_families={len(excluded)} wildcard_requirements=0",flush=True)
    return dict(target_cc=cc,profiles=rows,profile_index_sha256=digest(rows),
        exact_profiles=counts[EXACT],conservative_profiles=counts[ENVELOPE],producer_only_profiles=counts[PRODUCER],
        selectors=selectors,selector_count=len(selectors),envelope_selector_count=env_count,
        projected_union_profiles=len(projected),excluded_families=excluded,
        relation_evidence=evidence,relations_executable=False,dependency_rules_emitted=False,
        active_scope_fit_proven=False,reachability_proven=False)

def source_preflight(root,plans,prior=None):
    routes=b1.routes(sampling.reviewed_specs((root/sampling.PATH).read_bytes()))
    require(set(plans["targets"])==set(COUNTS),"source target set drift")
    reports={}
    for cc,target in plans["targets"].items():
        reports[cc]=build_target(root,target,int(cc),routes,None if prior is None else prior["targets"][cc])
    print("DKR_R126_S9C3A2D4A_PREFLIGHT=PASS targets=2 source_identity_replay=true wildcard_requirements=0 producer_only_blocked=true compilation=false",flush=True)
    return reports

def audit(root,explicit=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    validate_scope(root)
    plans=inventory.audit(root)
    reports=source_preflight(root,plans)
    prior=b6.audit(root,explicit)
    require(prior["classification_complete"] and not prior["full_closure"],"prior classification gate")
    require(all(r["source_head"]==head and all(r[k]==v for k,v in snap.items()) for r in (prior,plans)),
            "provenance mismatch")
    for cc,t in plans["targets"].items():
        fam=master_rows(t,int(cc))
        classes={(r["operation"],r["implementation_id"]):(r["classification"],r["review_phase"]) for r in reports[cc]["profiles"]}
        reconcile_ledger(fam,classes,prior["targets"][cc]["families"])
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema=SCHEMA,source_head=head,**snap,candle_pin=prior["candle_pin"],
        rust_scope_blob=SCOPE_BLOB,targets=reports,semantic_contract_complete=True,
        target_partition_required=True,producer_only_default_admission=False,
        requirements_are_explicit_allowlists=True,deployable_descriptor_emitted=False,
        coverage="source_semantic_contract_only",compilation=False,native_verified=False,
        dependency_rules_emitted=False,native_resolver_executed=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test(root):
    validate_scope(root)
    negative=0
    def reject(fn):
        nonlocal negative
        try:fn()
        except ValueError:negative+=1
        else:raise AssertionError("invalid fixture admitted")
    for cc in (61,80):
        # Shared operation deliberately mixes exact, envelope and producer-only
        # profiles; an unfiltered OperationRequirement would leak candidates.
        idx={}
        for i,k in (("x",EXACT),("c1",ENVELOPE),("c2",ENVELOPE),("p",PRODUCER)):
            idx["op",i]=dict(family="f",classification=k,target_cc=cc)
        idx["op","other"]=dict(family="g",classification=ENVELOPE,target_cc=cc)
        x=dict(mode=EXACT,family="f",operation="op",implementation_id="x")
        c=dict(mode=ENVELOPE,family="f",operation="op")
        require(project_requirements(idx,cc,[x])==[dict(operation="op",implementations=["x"])],"exact projection")
        require(project_requirements(idx,cc,[c])==[dict(operation="op",implementations=["c1","c2"])],"envelope projection")
        require(project_requirements(idx,cc,[x,c,x])==[dict(operation="op",implementations=["c1","c2","x"])],"union/dedup projection")
        check_projection(idx,cc,selectors_for(idx))
        for bad in ({**x,"implementation_id":"p"},{**x,"implementation_id":"c1"},
                    {**x,"implementation_id":"missing"},{**x,"family":"g"},
                    {**x,"mode":PRODUCER},{**c,"implementations":None},
                    {**c,"operation":"missing"},{**c,"family":"missing"},
                    {**x,"implementation_id":"*"},{**x,"target_cc":cc}):
            reject(lambda:project_requirements(idx,cc,[bad]))
        reject(lambda:project_requirements(idx,cc,[]))
        reject(lambda:project_requirements(idx,80 if cc==61 else 61,[x]))
        reject(lambda:check_projection(idx,cc,[x]))
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    plans=inventory.audit(root)
    source_preflight(root,plans)
    require(plans["source_head"]==head and all(plans[k]==v for k,v in snap.items()),"preflight provenance")
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during self-test")
    print(f"DKR_R126_S9C3A2D4A_SELF_TEST=PASS targets=2 negative_cases={negative} source_identity_replay=true")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--source-root",type=Path,default=ROOT)
    parser.add_argument("--candle-root",type=Path)
    parser.add_argument("--json-out",type=Path)
    a=parser.parse_args()
    root=a.source_root.resolve()
    if a.self_test:self_test(root);return
    r=audit(root,a.candle_root)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4A_SOURCE=SEMANTIC_CONTRACT_COMPLETE compilation=false dependency_rules_emitted=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
