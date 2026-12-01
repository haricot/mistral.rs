#!/usr/bin/env python3
"""D.4B.1: typed finite-scenario closure oracle. No real dependency rules yet."""
import argparse
from collections import defaultdict, deque
import itertools
import math
import re
from pathlib import Path
import json
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d4a_selection as selection

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
SCHEMA="dkr.r126.s9c3a2d4b1.closure.v1"
GRAPH_SCHEMA="dkr.semantic.dependency.graph.v1"
MAX_SCENARIOS=256
MAX_FACTS=32
EXACT=selection.EXACT
ENVELOPE=selection.ENVELOPE
PRODUCER=selection.PRODUCER

def identifier(s):
    return isinstance(s,str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,512}",s) is not None

def identity(key,cc):
    return dict(operation=key[0],implementation_id=key[1],target_cc=cc)

def keys_from_requirements(reqs):
    return {(r["operation"],i) for r in reqs for i in r["implementations"]}

def requirements(keys):
    grouped=defaultdict(set)
    for o,i in keys:grouped[o].add(i)
    return [dict(operation=o,implementations=sorted(ids)) for o,ids in sorted(grouped.items())]

def graph(cc,domains=None,rules=None):
    return dict(schema=GRAPH_SCHEMA,target_cc=cc,fact_domains={} if domains is None else domains,
                rules=[] if rules is None else rules)

def target_index(t):
    rows=t["profiles"]
    require(selection.digest(rows)==t["profile_index_sha256"],"semantic index digest mismatch")
    index={(r["operation"],r["implementation_id"]):r for r in rows}
    require(len(index)==len(rows),"duplicate semantic identity")
    return index

class Oracle:
    """Compile typed selectors, then evaluate one fixed fact assignment at a time.

    No wildcard, implicit fallback, predicate eval, or arbitrary priority choice.
    All declared cases are validated, including unreachable ones.
    Domain values express allowed alternatives, not probabilities.
    """
    def __init__(self,index,cc,g,logical_limit):
        require(type(cc) is int and cc in (61,80),"invalid device target")
        require(type(logical_limit) is int and logical_limit>0,"invalid logical limit")
        require(isinstance(index,dict) and index,"empty master index")
        self.cc=cc
        self.limit=logical_limit
        self.index=index
        for key,row in index.items():
            require(isinstance(key,tuple) and len(key)==2 and all(identifier(s) for s in key),"invalid profile key")
            require((row["operation"],row["implementation_id"])==key and
                type(row["target_cc"]) is int and row["target_cc"]==cc and
                type(row["min_cc"]) is int and type(row["max_cc"]) is int and
                cc==row["min_cc"]<=row["max_cc"]<=255,"incompatible or mixed-target profile")
            require(identifier(row["family"]) and row["classification"] in selection.CLASSES,"invalid profile classification")
        require(isinstance(g,dict) and set(g)=={"schema","target_cc","fact_domains","rules"} and
                g["schema"]==GRAPH_SCHEMA and type(g["target_cc"]) is int and g["target_cc"]==cc,"invalid graph header")
        require(isinstance(g["fact_domains"],dict) and len(g["fact_domains"])<=MAX_FACTS,"invalid fact domains")
        self.domains={}
        for name,values in g["fact_domains"].items():
            require(identifier(name) and isinstance(values,list) and values and
                    all(identifier(v) for v in values) and len(set(values))==len(values),"invalid fact domain")
            self.domains[name]=tuple(sorted(values))
        self.rules={}
        require(isinstance(g["rules"],list),"invalid rules")
        for rule in g["rules"]:
            require(isinstance(rule,dict) and set(rule)=={"owner","requires","choices"},"invalid rule shape")
            owner=self.owner(rule["owner"])
            require(owner not in self.rules,"duplicate dependency owner")
            mandatory=self.expand(rule["requires"],allow_empty=True)
            require(isinstance(rule["choices"],list),"invalid choices")
            choices={}
            for ch in rule["choices"]:
                require(isinstance(ch,dict) and set(ch)=={"fact","cases"},"invalid choice shape")
                name=ch["fact"]
                require(identifier(name) and name in self.domains and name not in choices,"unknown or duplicate choice fact")
                cases=ch["cases"]
                require(isinstance(cases,dict) and set(cases)==set(self.domains[name]),"incomplete or unknown choice cases")
                choices[name]={v:self.expand(req,allow_empty=True) for v,req in cases.items()}
            self.rules[owner]=(mandatory,choices)

    def owner(self,value):
        require(isinstance(value,dict) and set(value)=={"operation","implementation_id","target_cc"} and
                type(value["target_cc"]) is int and value["target_cc"]==self.cc and
                identifier(value["operation"]) and identifier(value["implementation_id"]),"invalid owner identity")
        key=value["operation"],value["implementation_id"]
        require(key in self.index and self.index[key]["classification"]!=PRODUCER,"unknown or blocked owner")
        return key

    def expand(self,selectors,allow_empty=False):
        require(isinstance(selectors,list),"invalid selector list")
        if not selectors:
            require(allow_empty,"empty root selection")
            return frozenset()
        # D.4A supplies exact and conservative envelope semantics; no new
        # implementation matching or narrowing of envelopes here.
        for s in selectors:
            require(isinstance(s,dict) and isinstance(s.get("mode"),str),"invalid selector")
        reqs=selection.project_requirements(self.index,self.cc,selectors)
        keys=keys_from_requirements(reqs)
        require(keys and all(k in self.index and self.index[k]["classification"]!=PRODUCER for k in keys),"blocked dependency")
        return frozenset(keys)

    def assignments(self,facts):
        require(isinstance(facts,dict) and set(facts)==set(self.domains),"missing or unknown fact")
        names=sorted(self.domains)
        options=[]
        for name in names:
            vals=facts[name]
            require(isinstance(vals,list) and vals and all(identifier(v) for v in vals) and
                    len(set(vals))==len(vals) and set(vals)<=set(self.domains[name]),"invalid allowed fact values")
            options.append(sorted(vals))
        require(math.prod(map(len,options))<=MAX_SCENARIOS,"scenario budget exceeded")
        return (dict(zip(names,values)) for values in itertools.product(*options))

    def successors(self,key,assignment):
        mandatory,choices=self.rules.get(key,(frozenset(),{}))
        return set(mandatory).union(*(cases[assignment[name]] for name,cases in choices.items()))

    def bounded(self,keys):
        require(len(keys)<=self.limit,"active logical profile bound")

    def walk(self,seeds,assignment):
        selected=set(seeds)
        self.bounded(selected)
        pending=deque(sorted(selected))
        while pending:
            key=pending.popleft()
            for dep in sorted(self.successors(key,assignment)):
                if dep not in selected:
                    selected.add(dep)
                    self.bounded(selected)
                    pending.append(dep)
        return selected

    def fixed_point(self,seeds,assignment):
        # Independent traversal strategy: scan the entire rule table until
        # stable. Compare to the queue result, including cyclic graphs.
        selected=set(seeds)
        self.bounded(selected)
        while True:
            expanded=set(selected)
            for owner,(mandatory,choices) in self.rules.items():
                if owner in selected:
                    expanded.update(mandatory)
                    for name,cases in choices.items():expanded.update(cases[assignment[name]])
            self.bounded(expanded)
            if expanded==selected:return expanded
            selected=expanded

    def close(self,selectors,facts):
        seeds=self.expand(selectors)
        union=set()
        scenarios=[]
        for assignment in self.assignments(facts):
            reached=self.walk(seeds,assignment)
            require(reached==self.fixed_point(seeds,assignment),"closure algorithm mismatch")
            union.update(reached)
            # Union bound is distinct from the per-scenario bound.
            self.bounded(union)
            scenarios.append(dict(facts=assignment,profiles=[identity(k,self.cc) for k in sorted(reached)]))
        require(union and all(self.index[k]["classification"]!=PRODUCER for k in union),"invalid closure union")
        result=requirements(union)
        require(keys_from_requirements(result)==union and all(r["implementations"] for r in result),"lossy closure projection")
        return dict(target_cc=self.cc,seed_profiles=len(seeds),selected_profiles=len(union),
            scenario_count=len(scenarios),scenarios=scenarios,
            profiles=[identity(k,self.cc) for k in sorted(union)],requirements=result)

def exact_selector(index,key):
    r=index[key]
    return dict(mode=EXACT,family=r["family"],operation=key[0],implementation_id=key[1])

def fixture_index(cc):
    idx={}
    for name in ("a","b","c","d","e","f","g","p","c1","c2"):
        kind=PRODUCER if name=="p" else ENVELOPE if name in ("c1","c2") else EXACT
        op="env" if kind==ENVELOPE else "op."+name
        idx[op,name]=dict(operation=op,implementation_id=name,family="fixture",classification=kind,
            target_cc=cc,min_cc=cc,max_cc=cc)
    return idx

def fixture(cc):
    idx=fixture_index(cc)
    def x(name):return exact_selector(idx,("op."+name,name))
    def rule(name,mandatory,choices):
        return dict(owner=identity(("op."+name,name),cc),requires=mandatory,choices=choices)
    envelope=dict(mode=ENVELOPE,family="fixture",operation="env")
    g=graph(cc,{"mode":["on","off"],"emit":["yes","no"]},[
        rule("a",[x("b"),envelope],[dict(fact="mode",cases={"on":[x("c")],"off":[x("d")]})]),
        rule("b",[x("a")],[]),
        rule("c",[],[dict(fact="mode",cases={"on":[x("e")],"off":[x("f")]}),
                     dict(fact="emit",cases={"yes":[x("g")],"no":[]})])
    ])
    return idx,g,x

def synthetic_tests(cc):
    import copy
    negatives=0
    def reject(fn,message=None):
        nonlocal negatives
        try:fn()
        except ValueError as exc:
            if message is not None:require(message in str(exc),"wrong negative failure: "+str(exc))
            negatives+=1
        else:raise AssertionError("invalid fixture admitted")
    idx,g,x=fixture(cc)
    root=[x("a"),x("a")]
    allowed={"mode":["on","off"],"emit":["yes","no"]}
    oracle=Oracle(idx,cc,g,8)
    r=oracle.close(root,allowed)
    names=lambda rows:{row["implementation_id"] for row in rows}
    base={"a","b","c1","c2"}
    require(r["seed_profiles"]==1 and r["scenario_count"]==4 and r["selected_profiles"]==8,"fixture union cardinality")
    require(names(r["profiles"])==base|{"c","d","e","g"},"correlated branch leakage")
    for sc in r["scenarios"]:
        facts=sc["facts"]
        expected=base|({"d"} if facts["mode"]=="off" else {"c","e"}|({"g"} if facts["emit"]=="yes" else set()))
        require(names(sc["profiles"])==expected,"incorrect concrete scenario")
    require(Oracle(idx,cc,g,7).close(root,{"mode":["on"],"emit":["yes"]})["selected_profiles"]==7,"exact budget boundary")
    require(oracle.close(root,{"mode":["off"],"emit":["no"]})["selected_profiles"]==5,"alternative precision")
    require(oracle.close(root,{"mode":["on"],"emit":["no"]})["selected_profiles"]==6,"conditional stage precision")
    require(oracle.close(root,{"emit":["no","yes"],"mode":["off","on"]})==r,"non-deterministic union")
    # Negative cases cover both direct and indirect admission, including unused branches.
    reject(lambda:oracle.close([],allowed),"empty root")
    reject(lambda:oracle.close([x("p")],allowed))
    reject(lambda:oracle.close([{**x("a"),"implementation_id":"missing"}],allowed))
    reject(lambda:oracle.close([{**x("a"),"implementations":None}],allowed))
    reject(lambda:oracle.close(root,{"mode":["on"]}),"missing or unknown fact")
    reject(lambda:oracle.close(root,{**allowed,"unknown":["yes"]}),"missing or unknown fact")
    reject(lambda:oracle.close(root,{**allowed,"mode":["maybe"]}),"invalid allowed fact")
    reject(lambda:oracle.close(root,{**allowed,"mode":["on","on"]}),"invalid allowed fact")
    reject(lambda:oracle.close(root,{**allowed,"emit":[]}),"invalid allowed fact")
    reject(lambda:Oracle(idx,cc,g,6).close(root,{"mode":["on"],"emit":["yes"]}),"active logical profile bound")
    reject(lambda:Oracle(idx,cc,g,7).close(root,allowed),"active logical profile bound")
    reject(lambda:Oracle(idx,cc,{**g,"target_cc":80 if cc==61 else 61},8),"invalid graph header")
    reject(lambda:Oracle({**idx,("op.a","a"):{**idx["op.a","a"],"target_cc":80 if cc==61 else 61}},cc,g,8),"mixed-target")
    reject(lambda:Oracle({**idx,("op.a","a"):{**idx["op.a","a"],"min_cc":cc+1}},cc,g,8),"incompatible")
    def mutate(fn):
        other=copy.deepcopy(g)
        fn(other)
        return other
    mutations=[
        lambda t:t["rules"].append(copy.deepcopy(t["rules"][0])),
        lambda t:t["rules"][0]["owner"].update(target_cc=80 if cc==61 else 61),
        lambda t:t["rules"][0]["owner"].update(operation="op.missing"),
        lambda t:t["rules"][0]["owner"].update(operation="op.p",implementation_id="p"),
        lambda t:t["rules"][0]["requires"].append(x("p")),
        lambda t:t["rules"][0]["requires"].append({**x("a"),"implementation_id":"absent"}),
        lambda t:t["rules"][2]["choices"][0]["cases"]["off"].append(x("p")),
        lambda t:t["rules"][0]["choices"][0]["cases"].pop("off"),
        lambda t:t["rules"][0]["choices"][0]["cases"].update(maybe=[]),
        lambda t:t["rules"][0]["choices"][0].update(fact="unknown"),
        lambda t:t["rules"][0]["choices"].append(copy.deepcopy(t["rules"][0]["choices"][0])),
        lambda t:t["fact_domains"].update(mode=["on","on"]),
        lambda t:t["rules"][0]["requires"].append(dict(mode=ENVELOPE,family="fixture",operation="op.p"))
    ]
    for mutation in mutations:reject(lambda:Oracle(idx,cc,mutate(mutation),8))
    # No exponential unbounded expansion, even for an otherwise empty graph.
    domains={"f"+str(i):["0","1"] for i in range(9)}
    reject(lambda:Oracle(idx,cc,graph(cc,domains),8).close(root,domains),"scenario budget exceeded")
    return negatives,dict(graph=g,root_selectors=root,allowed_facts=allowed,closure=r)

def probe_source(t,cc,limit):
    idx=target_index(t)
    # D.4B.1 has deliberately no source-derived edges. Existing route
    # requirement lists are seeds; real edges enter D.4B.2 and later.
    oracle=Oracle(idx,cc,graph(cc),limit)
    routes=t["relation_evidence"]["sampling_routes"]
    route_union=set()
    max_route=0
    for route in routes:
        keys=keys_from_requirements(route["requirements"])
        selectors=[exact_selector(idx,k) for k in sorted(keys)]
        result=oracle.close(selectors,{})
        require(keys_from_requirements(result["requirements"])==keys,"seed-only route drift")
        route_union.update(keys)
        max_route=max(max_route,len(keys))
    require(len(routes)==215 and len(route_union)==226,"reviewed route census drift")
    env_selectors=[s for s in t["selectors"] if s["mode"]==ENVELOPE]
    env_union=set()
    max_envelope=0
    for s in env_selectors:
        out=oracle.close([s],{})
        keys=keys_from_requirements(out["requirements"])
        expected={k for k,r in idx.items() if k[0]==s["operation"] and r["family"]==s["family"] and r["classification"]==ENVELOPE}
        require(keys==expected,"envelope seed projection drift")
        env_union.update(keys)
        max_envelope=max(max_envelope,len(keys))
    require(len(env_union)==t["conservative_profiles"] and len(env_selectors)==t["envelope_selector_count"],"envelope census drift")
    blocked=[k for k,r in idx.items() if r["classification"]==PRODUCER]
    require(len(blocked)==3,"producer-only census drift")
    for key in blocked:
        try:oracle.close([exact_selector(idx,key)],{})
        except ValueError:pass
        else:raise AssertionError("source producer-only admitted")
    union=oracle.expand(t["selectors"])
    require(len(union)==t["projected_union_profiles"],"source selectable union drift")
    exceeds=len(union)>limit
    try:
        out=oracle.close(t["selectors"],{})
    except ValueError as exc:
        require(exceeds and "active logical profile bound" in str(exc),"unexpected master union rejection")
    else:
        require(not exceeds and out["selected_profiles"]==len(union),"master union budget drift")
    print(f"DKR_R126_S9C3A2D4B1_TARGET cc={cc} master={len(idx)} route_cases={len(routes)} route_union={len(route_union)} envelope_cases={len(env_selectors)} envelope_union={len(env_union)} producer_only_blocked={len(blocked)} projected_union={len(union)} full_union_budget={'REJECT' if exceeds else 'FIT'} source_dependency_rules=0",flush=True)
    return dict(target_cc=cc,profile_index_sha256=t["profile_index_sha256"],master_profiles=len(idx),
        route_cases=len(routes),route_union_profiles=len(route_union),max_route_profiles=max_route,
        envelope_cases=len(env_selectors),envelope_union_profiles=len(env_union),max_envelope_profiles=max_envelope,
        producer_only_blocked=len(blocked),projected_union_profiles=len(union),full_union_budget_fit=not exceeds,
        logical_limit=limit,source_dependency_rules=0,source_graph=graph(cc),source_relations_promoted=False,
        active_model_scope_fit_proven=False,reachability_proven=False)

def preflight(root,targets):
    limit=inventory.limits(root)["logical"]
    require(set(targets)=={"61","80"},"source target set drift")
    reports={}
    total=0
    for cc,t in sorted(targets.items()):
        n,fixture_report=synthetic_tests(int(cc))
        total+=n
        reports[cc]=probe_source(t,int(cc),limit)
        reports[cc]["synthetic_fixture"]=fixture_report
        reports[cc]["synthetic_negative_cases"]=n
    print(f"DKR_R126_S9C3A2D4B1_PREFLIGHT=PASS targets=2 negative_cases={total} independent_fixed_point=true source_dependency_rules=0 compilation=false",flush=True)
    return reports,total

def audit(root,explicit=None):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=selection.audit(root,explicit)
    require(prior["semantic_contract_complete"] and not prior["full_closure"] and
            prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"prior semantic gate")
    reports,total=preflight(root,prior["targets"])
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    return dict(schema=SCHEMA,source_head=head,**snap,candle_pin=prior["candle_pin"],
        rust_scope_blob=prior["rust_scope_blob"],targets=reports,negative_cases=total,
        closure_oracle_validated=True,scenario_limit=MAX_SCENARIOS,coverage="synthetic_graph_and_source_seed_probes",
        source_dependency_rules=0,dependency_rules_emitted=False,deployable_descriptor_emitted=False,
        compilation=False,native_verified=False,native_resolver_executed=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def self_test(root):
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    selection.validate_scope(root)
    plans=inventory.audit(root)
    require(plans["source_head"]==head and all(plans[k]==v for k,v in snap.items()),"source provenance")
    targets=selection.source_preflight(root,plans)
    _,total=preflight(root,targets)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during self-test")
    print(f"DKR_R126_S9C3A2D4B1_SELF_TEST=PASS targets=2 negative_cases={total} source_seed_probes=true")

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
    print("DKR_R126_S9C3A2D4B1_SOURCE=CLOSURE_ORACLE_COMPLETE source_dependency_rules=0 compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
