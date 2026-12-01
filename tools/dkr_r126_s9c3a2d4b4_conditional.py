#!/usr/bin/env python3
"""D.4B.4: adapter-local recurrent and conditional route closure.

Profile edges express catalogue membership, not launch order. Ordered route
stages and per-invocation facts are kept separate from the graph; no global
cross-product of independent model-layer facts is introduced here.
"""
import argparse
from collections import Counter, defaultdict
import copy
import itertools
import json
from pathlib import Path
import time
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_s9c3a2d3a_requirements as sampling
import dkr_r126_s9c3a2d3b_producers as census
import dkr_r126_s9c3a2d3b5_recurrent as recurrent
import dkr_r126_s9c3a2d3b6_residual as residual
import dkr_r126_s9c3a2d4a_selection as selection
import dkr_r126_s9c3a2d4b1_closure as closure
import dkr_r126_s9c3a2d4b2_flashinfer as flash
import dkr_r126_s9c3a2d4b3_gguf as gguf

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
SCHEMA="dkr.r126.s9c3a2d4b4.conditional.v1"
COUNTS={61:(248,543,19),80:(279,574,22)}
DT=recurrent.DT
HALF=recurrent.HALF
META=("reset","count","scan_tiles","scan_sums","finalize","scatter")
def validate_pins(root):
    gguf.validate_pins(root)
    recurrent.validate_pins(recurrent.REVIEW)
    residual.validate_pins(root)
    pins={**recurrent.REVIEW,**residual.REVIEW,**census.REVIEWED}
    for path,sha in pins.items():
        require(census.blob((root/path).read_bytes())==sha,"reviewed source changed: "+path)
    return pins,sampling.reviewed_specs((root/sampling.PATH).read_bytes())

def nonzero_stages(dtype,n,count,rank,capture):
    require(dtype in residual.NZ and type(capture) is bool,"invalid nonzero dtype/capture")
    require(all(type(x) is int and x>=0 for x in (n,count,rank)) and count<=n,"invalid nonzero geometry facts")
    require(not capture,"nonzero capture unsupported")
    if n==0:return []
    out=[f"tensor.nonzero.count.{dtype}.v1","tensor.nonzero.prefix.v1","host_count"]
    if count*rank>0:out.append(f"tensor.nonzero.emit.{dtype}.v1")
    return out

def softmax_operation(columns):
    require(type(columns) is int and columns>0,"invalid softmax columns")
    block=next((b for b in residual.BLOCKS[:-1] if columns<=b),1024)
    return f"attention.softmax_sinks.b{block}.v1"

def ssm_operation(state):
    require(type(state) is int and 1<=state<=256,"invalid SSM state")
    items=next(i for i in (1,2,4,8) if state<=32*i)
    return f"state_space.ssm_scan_f32.cf{items}.v1"

def tensor_argument(index,key,name,dtype,access,representation=None):
    args=[x for x in index[key]["arguments"] if x["name"]==name]
    require(len(args)==1,"missing linked tensor: "+name)
    x=args[0]
    require(x["kind"]=="tensor" and x["dtype"]==dtype and x["rank"]==1 and
        x["access"] in access and x.get("representation")==representation,"linked tensor ABI mismatch: "+name)

def tensor_link(index,a,b,name,dtype,representation,destination=None):
    tensor_argument(index,a,name,dtype,("write","read_write"),representation)
    tensor_argument(index,b,destination or name,dtype,("read","read_write"),representation)

def family_contracts(index,cc,evidence,specs):
    e,c=recurrent.contracts(cc)
    re,rc,rp=residual.contracts(cc)
    expected={**e,**c,**re,**rc}
    recurrent_keys=set().union(*e.values(),*c.values())
    residual_keys=set().union(*re.values(),*rc.values())
    available=set(index)
    for f,keys in expected.items():
        actual={k for k,r in index.items() if r["family"]==f}
        require(actual==keys,"recurrent/residual family identity drift: "+f)
        require(all(index[k]["classification"]==(selection.EXACT if f in e or f in re else selection.ENVELOPE)
            for k in keys),"review classification drift: "+f)
    producer=set().union(*rp.values())
    require(len(producer)==3 and all(k in index and index[k]["classification"]==selection.PRODUCER for k in producer),
            "AFQ producer-only exclusion drift")
    cases=census.routes(specs)
    census.validate(cases,available)
    require(evidence["sampling_routes"]==cases,"sampling route evidence drift")
    require(evidence["recurrent_local_sequences"]==recurrent.local_relations(cc,{o for o,i in available}),
            "recurrent relation evidence drift")
    require(evidence["residual_local_semantics"]==residual.relations(),"residual relation evidence drift")
    sk=census.identities(cases)
    require(all(index[k]["classification"]==selection.EXACT for k in sk),"sampling route classification")
    reviewed=recurrent_keys|residual_keys|sk
    require(len(recurrent_keys)==COUNTS[cc][0] and len(residual_keys)==69 and len(sk)==226
        and len(reviewed)==COUNTS[cc][1],"reviewed identity partition")
    return reviewed,expected,cases,producer

def construct(index,cc,evidence,specs):
    reviewed,families,sampling_cases,producer=family_contracts(index,cc,evidence,specs)
    op_index=defaultdict(set)
    for key in reviewed:op_index[key[0]].add(key)
    def keys(op):
        out=op_index.get(op,set())
        require(out,"missing reviewed operation: "+op)
        require(len({index[k]["family"] for k in out})==1,"ambiguous reviewed operation")
        return set(out)
    def one(op):
        out=keys(op)
        require(len(out)==1,"operation not a singleton: "+op)
        return next(iter(out))
    def selectors(ks):
        result={}
        for k in sorted(ks):
            r=index[k]
            if r["classification"]==selection.EXACT:s=closure.exact_selector(index,k)
            else:
                require(r["classification"]==selection.ENVELOPE,"blocked local selector")
                s=dict(mode=selection.ENVELOPE,family=r["family"],operation=k[0])
                require(keys(k[0])<=ks,"attempt to narrow conservative operation envelope")
            result[json.dumps(s,sort_keys=True)]=s
        return [result[k] for k in sorted(result)]
    def q(f,tag):return f"quant.{f}.{tag}.v1"
    edges={}
    def edge(a,b):
        x,y=one(a),one(b)
        require(x not in edges and x!=y,"duplicate local owner")
        edges[x]=y
    # Proven same-call mandatory continuations.
    for dt in HALF:
        a,b=q("dense_lora","shrink."+dt),q("dense_lora","expand_add."+dt)
        tensor_link(index,one(a),one(b),"hidden",dt,"dense_lora_hidden.v1")
        edge(a,b)
    for dt in DT:
        a,b=q("routed_simt","grouped_shrink."+dt),q("routed_simt","grouped_expand."+dt)
        tensor_link(index,one(a),one(b),"hidden","f32","routed_lora_hidden.v1")
        edge(a,b)
    meta=[q("routed_metadata",m+".u32") for m in META]
    for a,b,name in zip(meta,meta[1:],("pair_counts","pair_counts","tile_sums","tile_sums","pair_cursors")):
        tensor_link(index,one(a),one(b),name,"u32","routed_lora_"+name+".v1")
        edge(a,b)
    for dt in residual.NZ:
        a,b=f"tensor.nonzero.count.{dt}.v1","tensor.nonzero.prefix.v1"
        emit=f"tensor.nonzero.emit.{dt}.v1"
        tensor_link(index,one(a),one(b),"counts","u32",None,destination="offsets")
        tensor_link(index,one(b),one(emit),"offsets","u32",None)
        tensor_argument(index,one(b),"total","u32",("write",))
        edge(a,b)
    if cc>=80:
        for mode,end in (("native","advance"),("fp8","advance"),("flush","clear")):
            a,b=(f"gdn.spec.deferred.{x}.v1" for x in (mode,end))
            tensor_argument(index,one(a),"cursor","u32",("read",))
            tensor_argument(index,one(b),"cursor","u32",("read_write",))
            edge(a,b)
    require(len(edges)==COUNTS[cc][2],"mandatory edge count")
    rules=[dict(owner=closure.identity(k,cc),requires=selectors({v}),choices=[]) for k,v in sorted(edges.items())]
    cases=[]
    covered=set()
    def add(group,facts,stages,kind="ordered_local_stages",roots=None,**extra):
        # stages are operation strings or exact profile sets. Host-only
        # boundaries do not become fake catalogue identities.
        stage_rows=[]
        want=set()
        for stage in stages:
            if stage=="host_count":
                stage_rows.append(dict(kind="host_scalar_dtoh",requirements=[]))
                continue
            ks=keys(stage) if isinstance(stage,str) else set(stage)
            require(ks and ks<=reviewed,"invalid route stage")
            want.update(ks)
            stage_rows.append(dict(kind="cuda_profile_set",requirements=closure.requirements(ks)))
        initial=want if roots is None else set(roots)
        require(initial<=want,"route root outside stages")
        cases.append(dict(group=group,facts=facts,kind=kind,stages=stage_rows,
            selectors=selectors(initial),requirements=closure.requirements(want),**extra))
        covered.update(want)
    for dt in HALF:
        a,b=q("dense_lora","shrink."+dt),q("dense_lora","expand_add."+dt)
        add("dense_lora",dict(dtype=dt,active_rows="nonempty"),[a,b],roots=keys(a))
    add("dense_lora",dict(active_rows="empty"),[],kind="no_dkr_profile_required")
    add("routed_metadata",dict(mode="build"),meta,roots=keys(meta[0]))
    for dt in DT:
        direct=q("routed_simt","direct."+dt)
        a,b=q("routed_simt","grouped_shrink."+dt),q("routed_simt","grouped_expand."+dt)
        add("routed_lora",dict(dtype=dt,mode="direct"),[direct])
        add("routed_lora",dict(dtype=dt,mode="grouped_simt"),[a,b],roots=keys(a),
            external_precondition="ready routed metadata; build is separately selected")
        if cc==80 and dt in HALF:
            op=q("routed_wmma","grouped."+dt)
            add("routed_lora",dict(dtype=dt,mode="grouped_wmma"),[op],
                external_precondition="ready routed metadata and WMMA admission; SIMT fallback is another route")
    for mode in ("km","vm"):
        add("gdn_checkpoint_commit",dict(layout=mode),["gdn.commit.conv.v1","gdn.commit.rec."+mode+".v1"],
            kind="ordered_conservative_envelopes",activation_and_state_dtype_envelope=True)
    if cc==80:
        for mode,end in (("native","advance"),("fp8","advance"),("flush","clear")):
            a,b=(f"gdn.spec.deferred.{x}.v1" for x in (mode,end))
            add("gdn_deferred",dict(mode=mode),[a,b],roots=keys(a))
    for dt in residual.NZ:
        for label,n,count,rank in (("empty",0,0,2),("zero_count",4,0,2),
                                  ("scalar_rank",1,1,0),("emit",4,2,2)):
            stages=nonzero_stages(dt,n,count,rank,False)
            initial=set()
            if stages:
                initial.update(keys(stages[0]))
                if label=="emit":initial.update(keys(stages[-1]))
            add("nonzero",dict(dtype=dt,case=label,n=n,count=count,rank=rank,capture=False),stages,
                kind="conditional_host_boundary",roots=initial,
                emit_condition="count*rank > 0",capture_supported=False)
    for columns in (1,64,65,128,129,256,257,512,513,1024,1025):
        op=softmax_operation(columns)
        add("softmax_sinks",dict(columns=columns),[op],kind="conservative_dtype_envelope")
    for state in (1,32,33,64,65,128,129,256):
        add("ssm_scan",dict(d_state=state),[ssm_operation(state)],kind="geometry_alternative")
    add("weighted_reduce",dict(weights_dtype="f32",dimensions="nonempty"),["moe.weighted_reduce.v1"],
        kind="conservative_dtype_pair_envelope")
    add("weighted_reduce",dict(weights_dtype="f32",dimensions="empty"),[],kind="no_dkr_profile_required")
    for row in sampling_cases:
        ks=closure.keys_from_requirements(row["requirements"])
        # B.1 producer evidence provides sets; ranked top-k is a conservative
        # union, not an ordered launch list or a guarantee all variants run.
        kind="conservative_route_union" if row["facts"].get("conservative_variants") else "reviewed_route_requirements"
        add(row["group"],row["facts"],[ks],kind=kind)
    # Remaining locally reviewed operations are independent launch envelopes,
    # not assertions about whole-model dispatch, state lifetime, or geometry
    # reachability. Transactions deliberately remain separate phase roots.
    remaining=reviewed-covered
    for op in sorted({k[0] for k in remaining}):
        ks=keys(op)
        require(ks<=remaining,"partial local operation coverage")
        if all(index[k]["classification"]==selection.EXACT for k in ks):
            for k in sorted(ks):
                add("independent_local_operation",dict(operation=op,implementation_id=k[1]),[{k}],
                    kind="reviewed_exact_identity")
        else:
            group="gdn_transaction_phase" if op.startswith("gdn.tx.") else "independent_local_operation"
            add(group,dict(operation=op),[ks],kind="conservative_operation_envelope",
                model_dispatch_evidence_required=True)
    require(covered==reviewed and not covered&producer,"local route coverage mismatch")
    require(len({json.dumps([r["group"],r["facts"]],sort_keys=True) for r in cases})==len(cases),"duplicate route facts")
    return rules,edges,cases,reviewed,producer

def target_report(t,cc,limit,prior,specs):
    index=closure.target_index(t)
    rules,edges,cases,reviewed,producer=construct(index,cc,t["relation_evidence"],specs)
    old=prior["graph"]
    g=closure.graph(cc,domains=old["fact_domains"],rules=old["rules"]+rules)
    oracle=closure.Oracle(index,cc,g,limit)
    require(len(oracle.rules)==len(old["rules"])+len(rules),"cumulative graph owner overlap")
    facts={n:[values[0]] for n,values in g["fact_domains"].items()}
    assignment={n:v[0] for n,v in facts.items()}
    new_dependencies=[]
    for k,v in sorted(edges.items()):
        base,choices=oracle.rules[k]
        require(base=={v} and not choices,"new mandatory edge mismatch")
        want={k};cur=k
        while cur in edges:
            cur=edges[cur]
            require(cur not in want,"unexpected local cycle")
            want.add(cur)
        require(oracle.walk({k},assignment)==want and oracle.fixed_point({k},assignment)==want,
                "local edge transitive closure")
        new_dependencies.append(dict(profile=closure.identity(k,cc),requires=closure.requirements({v})))
    union=set()
    counts=Counter()
    for case in cases:
        expected=closure.keys_from_requirements(case["requirements"])
        if case["selectors"]:
            result=oracle.close(case["selectors"],facts)
            actual=closure.keys_from_requirements(result["requirements"])
            require(actual==expected,"route closure mismatch: "+case["group"]+" "+str(case["facts"]))
        else:
            require(not expected,"empty route lost requirements")
        union.update(expected)
        counts[case["group"]]+=1
    require(union==reviewed and not union&producer,"route union mismatch")
    # Explicitly test the union of possible NonZero outcomes. Host count is
    # not known during model admission; a model permitting Emit needs all
    # three CUDA profiles for the selected dtype.
    for dt in residual.NZ:
        rows=[r for r in cases if r["group"]=="nonzero" and r["facts"]["dtype"]==dt]
        require(len(rows)==4,"nonzero case count")
        expected={k for r in rows for k in closure.keys_from_requirements(r["requirements"])}
        require(len(expected)==3 and {k[0] for k in expected}=={
            f"tensor.nonzero.count.{dt}.v1","tensor.nonzero.prefix.v1",f"tensor.nonzero.emit.{dt}.v1"},"nonzero model union")
    # A mixed request must still reach a FlashInfer merge and a GGUF encoder,
    # plus the new local dependency, with no cross-family leakage.
    local=next(r for r in cases if r["group"]=="dense_lora" and r["selectors"])
    flash_rule=next(r for r in old["rules"] if r["owner"]["operation"].startswith("attention.flashinfer.decode."))
    fkey=flash_rule["owner"]["operation"],flash_rule["owner"]["implementation_id"]
    qkey=next(k for k,r in sorted(index.items()) if r["family"]=="gguf-mmvq" and k[0].startswith("quant.gguf.mmvq."))
    qsel=dict(mode=selection.ENVELOPE,family="gguf-mmvq",operation=qkey[0])
    prior_oracle=closure.Oracle(index,cc,old,limit)
    old_roots=[closure.exact_selector(index,fkey),qsel]
    old_union=closure.keys_from_requirements(prior_oracle.close(old_roots,facts)["requirements"])
    actual=closure.keys_from_requirements(oracle.close(old_roots+local["selectors"],facts)["requirements"])
    require(actual==old_union|closure.keys_from_requirements(local["requirements"]),"mixed cumulative closure mismatch")
    negative=0
    def reject(fn,reason=None):
        nonlocal negative
        try:fn()
        except ValueError as exc:
            if reason:require(reason in str(exc),"wrong negative failure: "+str(exc))
            negative+=1
        else:raise AssertionError("invalid conditional case admitted")
    reject(lambda:nonzero_stages("f32",0,1,2,False),"geometry")
    reject(lambda:nonzero_stages("f32",0,0,2,True),"capture")
    reject(lambda:nonzero_stages("unknown",1,1,1,False),"dtype")
    reject(lambda:nonzero_stages("f32",1,1,-1,False),"geometry")
    reject(lambda:softmax_operation(0),"columns")
    reject(lambda:ssm_operation(257),"state")
    reject(lambda:ssm_operation(0),"state")
    bad=copy.deepcopy(t["relation_evidence"]);bad["recurrent_local_sequences"]=[]
    reject(lambda:construct(index,cc,bad,specs),"relation evidence drift")
    bad=copy.deepcopy(t["relation_evidence"]);bad["sampling_routes"].pop()
    reject(lambda:construct(index,cc,bad,specs),"sampling route evidence drift")
    k=next(k for k in edges if k[0]=="quant.dense_lora.shrink.f16.v1")
    bad=copy.deepcopy(index[k])
    next(a for a in bad["arguments"] if a["name"]=="hidden")["dtype"]="f32"
    reject(lambda:construct({**index,k:bad},cc,t["relation_evidence"],specs),"linked tensor ABI")
    v=edges[k]
    reject(lambda:closure.Oracle({p:r for p,r in index.items() if p!=v},cc,g,limit),"exact selector not admitted")
    reject(lambda:closure.Oracle(index,cc,g,1).close([closure.exact_selector(index,k)],facts),"active logical profile bound")
    p=min(producer)
    reject(lambda:oracle.close([closure.exact_selector(index,p)],facts),"exact selector not admitted")
    if cc==61:
        reject(lambda:oracle.close([dict(mode=selection.EXACT,family="routed-wmma",
            operation="quant.routed_wmma.grouped.f16.v1",implementation_id="cuda.dkr_routed_wmma_grouped_f16.v1")],facts),
            "exact selector not admitted")
        reject(lambda:oracle.close([dict(mode=selection.ENVELOPE,family="gdn-speculative",
            operation="gdn.spec.deferred.native.v1")],facts))
    print(f"DKR_R126_S9C3A2D4B4_TARGET cc={cc} reviewed_profiles={len(reviewed)} route_cases={len(cases)} sampling_routes=215 nonzero_cases=36 mandatory_rules={len(rules)} combined_rules={len(oracle.rules)} route_union={len(union)} negative_cases={negative}",flush=True)
    return dict(target_cc=cc,profile_index_sha256=t["profile_index_sha256"],graph=g,
        graph_sha256=selection.digest(g),route_cases=cases,route_counts=dict(sorted(counts.items())),
        reviewed_profiles=len(reviewed),mandatory_rules=len(rules),combined_rules=len(oracle.rules),
        new_profile_dependencies=new_dependencies,gguf_unconditional_profile_dependencies=prior["gguf_unconditional_profile_dependencies"],
        flashinfer_profile_dependencies=prior["flashinfer_profile_dependencies"],
        negative_cases=negative,route_union_profiles=len(union),
        # Boundary examples above are witnesses. These domains describe the
        # reviewed selector decisions only, after adapter input validation.
        route_fact_contracts=dict(
            nonzero=dict(capture_supported=False,empty_input="no_dkr_profile_required",
                emit_condition="count*rank > 0",count_available="after_host_scalar_dtoh",
                unknown_emit_policy="union_of_possible_outcomes"),
            softmax_sinks=dict(column_tiers=[dict(min_columns=a,max_columns=b,operation=softmax_operation(a))
                for a,b in ((1,64),(65,128),(129,256),(257,512),(513,None))],
                dtype_envelope=True),
            ssm_scan=dict(state_tiers=[dict(min_state=a,max_state=b,operation=ssm_operation(a))
                for a,b in ((1,32),(33,64),(65,128),(129,256))],dtype="f32"),
            routed_lora=dict(metadata_ready_required_for_grouped=True,
                wmma_admitted_dtypes=list(HALF) if cc==80 else [],fallback_is_alternative=True)),
        source_adapter_local_closure=True,route_facts_require_model_extraction=True,
        global_consumer_reachability_proven=False,real_model_coverage_proven=False)

def run(root,explicit,self_test=False,include_profile_index=False):
    started=time.perf_counter()
    pins,specs=validate_pins(root)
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
        gguf_reports,n=gguf.preflight(root,targets,flash_reports)
        require(n==15,"prior GGUF gate")
        limit=inventory.limits(root)["logical"]
        reports={cc:target_report(t,int(cc),limit,gguf_reports[cc],specs) for cc,t in sorted(targets.items())}
        if include_profile_index:
            for cc,t in targets.items():
                # Opt-in offline model extraction consumes the very same
                # index that produced the graph; no second inventory pass.
                reports[cc]["profiles"]=t["profiles"]
        require(stats["misses"]==1 and (self_test or stats["hits"]==6),"inventory session reuse gate")
        cache=dict(stats)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    n=sum(r["negative_cases"] for r in reports.values())
    rules=sum(r["combined_rules"] for r in reports.values())
    require(rules==4064,"cumulative dependency count")
    elapsed=time.perf_counter()-started
    profile=cache["source_plan_cache"]
    print(f"DKR_R126_S9C3A2D4B4_TIMING inventory_misses={cache['misses']} inventory_hits={cache['hits']} plan_hits={profile['hits']} plan_misses={profile['misses']} inventory_seconds={cache['inventory_seconds']:.3f} total_seconds={elapsed:.3f}",flush=True)
    print(f"DKR_R126_S9C3A2D4B4_PREFLIGHT=PASS targets=2 mandatory_rules=41 combined_rules={rules} negative_cases={n} compilation=false",flush=True)
    return dict(schema=SCHEMA,source_head=head,**snap,candle_pin=pin,reviewed_sources=pins,
        targets=reports,inventory_session=cache,total_seconds=elapsed,negative_cases=n,
        source_dependency_rules=rules,coverage="reviewed_adapter_local_routes_and_dependency_graph",
        dependency_rules_emitted=True,production_rules_installed=False,deployable_descriptor_emitted=False,
        compilation=False,native_verified=False,native_resolver_executed=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    r=run(a.source_root.resolve(),a.candle_root,a.self_test)
    if a.self_test:
        print(f"DKR_R126_S9C3A2D4B4_SELF_TEST=PASS targets=2 negative_cases={r['negative_cases']}")
        return
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4B4_SOURCE=REVIEWED_LOCAL_CLOSURE_COMPLETE combined_rules=4064 dependency_rules_emitted=true production_rules_installed=false compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":main()
