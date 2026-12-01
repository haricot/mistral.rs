#!/usr/bin/env python3
"""D.4C.1: typed normalized model facts, evidence references and partial projection.

This is an offline extraction boundary, not a config.json extractor, a device
probe, a kernel selector or a declaration of model coverage. Extractors in
later stages must prove their input facts against the effective loader path.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import time

SCHEMA="DKR-TYPED-MODEL-FACTS-V1"
REPORT="dkr.r126.s9c3a2d4c1.facts.v1"
CAPABILITY="DKR-MODEL-CAPABILITIES-V1"
MAX_INPUT=4*1024*1024
MAX_COMPONENTS=128
MAX_REQUESTS=128
MAX_EVIDENCE=4096
MAX_LIST=512
U32=2**32-1
ROOT=Path(__file__).resolve().parents[1]
PINS={
    "mistralrs-kernel-runtime/src/model_scope.rs":"2927e06366ca9c348b407802c814787280a4d618",
    "mistralrs-core/src/models/qwen3.rs":"a05b32e2db3627483fc5d956ce78683377d44dbc",
    "mistralrs-core/src/models/llama.rs":"4ab51c4deda8dec8d0b72c9c8675cfc678aa920a",
    "mistralrs-core/src/pipeline/normal.rs":"5a9c578198b1fda1dc3b9f696beb12c8433d046b",
    "mistralrs-quant/src/lib.rs":"6953ac60945aba6340e49459bf143c87a852bc2f",
}
KINDS={"checkpoint_config","checkpoint_metadata","effective_config","loader_resolution",
       "device_probe","request_policy","reviewed_source"}
ROLES={"target","draft","encoder","projector","adapter","auxiliary"}
ORIGINS={"synthetic_fixture","external_normalized"}
MODEL_KINDS={"dense_transformer","moe_transformer","hybrid_recurrent","recurrent","other"}
DTYPES={"f16","bf16","f32","f64","fp8_e4m3","fp8_e5m2","i8","u8","i16","i32","i64","u32","u64"}
PHASES={"prefill","decode","verify","embedding","scoring"}
SAMPLERS={"greedy","top_k","top_p","categorical","ranked","rejection","dflash","other"}
MODES={"generation","speculative_generation","embedding","scoring","other"}
CONFIG={"checkpoint_config","checkpoint_metadata"}
CHECKPOINT={"checkpoint_config","checkpoint_metadata"}
LOADER={"loader_resolution"}
EFFECTIVE_CONFIG={"effective_config","loader_resolution"}
POLICY={"request_policy"}
PROBE={"device_probe"}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()

def digest(value):return hashlib.sha256(canonical(value)).hexdigest()

def ident(v):return isinstance(v,str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,512}",v) is not None

def hexsha(v):return isinstance(v,str) and re.fullmatch(r"[0-9a-f]{64}",v) is not None

def string(v,limit=2048):
    return isinstance(v,str) and bool(v.strip()) and len(v)<=limit and not any(ord(c)<32 for c in v)

def pos(v):return type(v) is int and 1<=v<=U32

def boolean(v):return type(v) is bool

def enum(values):return lambda v:isinstance(v,str) and v in values

def members(check):
    return lambda v:isinstance(v,list) and 0<len(v)<=MAX_LIST and all(check(x) for x in v) and len(set(v))==len(v)

def fields(v,expected,label):
    require(isinstance(v,dict) and set(v)==set(expected),"invalid "+label+" fields")

# Each field has a type, a set of admissible evidence kinds, and whether an
# explicit evidenced not-applicable state is allowed. No field defaults.
MODEL={
    "architecture":(ident,CONFIG,False),
    "model_kind":(enum(MODEL_KINDS),CONFIG,False),
    "checkpoint_format":(enum({"safetensors","gguf","uqff","other"}),{"checkpoint_metadata"},False),
    "checkpoint_quantization":(ident,CHECKPOINT,True),
    "hidden_size":(pos,CONFIG,True),
    "intermediate_size":(pos,CONFIG,True),
    "num_hidden_layers":(pos,CONFIG,True),
    "vocab_size":(pos,CONFIG,True),
    "attention_heads":(pos,CONFIG,True),
    "kv_heads":(pos,CONFIG,True),
    "head_dim":(pos,CONFIG,True),
    "max_position_embeddings":(pos,CONFIG,True),
    "sliding_window":(pos,CONFIG,True),
    "qk_norm":(boolean,CONFIG,True),
    "tie_word_embeddings":(boolean,CONFIG,True),
}
# Effective geometry is independent of the checkpoint declaration: overrides
# and loader transformations can change these values. No fallback from MODEL.
EFFECTIVE_GEOMETRY={k:(check,EFFECTIVE_CONFIG,allow_na) for k,(check,_,allow_na) in MODEL.items()
                    if k not in ("checkpoint_format","checkpoint_quantization")}
EFFECTIVE_FIELDS={
    **EFFECTIVE_GEOMETRY,
    "local_attention_heads":(pos,LOADER,True),
    "local_kv_heads":(pos,LOADER,True),
    "activation_dtype":(enum(DTYPES),LOADER,False),
    "weight_formats":(members(ident),LOADER,False),
    "attention_backend":(ident,LOADER,True),
    "kv_cache_dtype":(enum(DTYPES),LOADER,True),
    "kv_cache_layout":(ident,LOADER,True),
    "tensor_parallel_size":(pos,LOADER,False),
    "max_model_len":(pos,LOADER,True),
}
DEVICE={
    "backend":(enum({"cuda","cpu","metal","other"}),PROBE,False),
    "compute_capability":(lambda v:type(v) is int and 50<=v<=255,PROBE,True),
}
REQUEST={
    "phases":(members(enum(PHASES)),POLICY,False),
    "sampling_modes":(members(enum(SAMPLERS)),POLICY,True),
    "max_batch":(pos,POLICY,False),
    "max_query_tokens":(pos,POLICY,False),
    "max_context_tokens":(pos,POLICY,False),
    "cuda_graph":(boolean,POLICY,False),
    "lora":(boolean,POLICY,False),
}

def validate_pins(root):
    for path,sha in PINS.items():
        data=(root/path).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        require(actual==sha,"reviewed source changed: "+path)

def known(value,*evidence):return dict(state="known",value=value,evidence=list(evidence))
def unknown(reason):return dict(state="unknown",reason=reason)
def na(reason,*evidence):return dict(state="not_applicable",reason=reason,evidence=list(evidence))

def state(f):return f["state"]
def value(f):return f["value"] if state(f)=="known" else None

def refs(row,evidence,allowed,label,scope):
    ids=row["evidence"]
    require(members(ident)(ids),"invalid evidence references: "+label)
    require(all(i in evidence for i in ids),"unknown evidence reference: "+label)
    require(all(evidence[i]["scope"]==scope or
        (evidence[i]["kind"]=="reviewed_source" and evidence[i]["scope"]=="shared") for i in ids),
        "evidence scope mismatch: "+label)
    require(any(evidence[i]["kind"] in allowed for i in ids) and
        all(evidence[i]["kind"] in allowed|{"reviewed_source"} for i in ids),
        "inadmissible evidence kind: "+label)

def normalize_fact(f,spec,evidence,label,scope):
    check,allowed,allow_na=spec
    require(isinstance(f,dict),"invalid fact: "+label)
    status=f.get("state")
    if status=="known":
        fields(f,{"state","value","evidence"},label)
        require(check(f["value"]),"invalid fact value: "+label)
        refs(f,evidence,allowed,label,scope)
        result=copy.deepcopy(f)
        if isinstance(result["value"],list):result["value"].sort()
        result["evidence"].sort()
        return result
    if status=="unknown":
        fields(f,{"state","reason"},label)
        require(ident(f["reason"]),"invalid unresolved reason: "+label)
        return dict(f)
    require(status=="not_applicable" and allow_na,"invalid fact state: "+label)
    fields(f,{"state","reason","evidence"},label)
    require(ident(f["reason"]),"invalid not-applicable reason: "+label)
    refs(f,evidence,allowed,label,scope)
    return dict(state=status,reason=f["reason"],evidence=sorted(f["evidence"]))

def normalize_fields(row,spec,evidence,label,scope):
    fields(row,spec,label)
    return {k:normalize_fact(row[k],spec[k],evidence,label+"."+k,scope) for k in sorted(spec)}

def bounded_list(v,maximum,label):
    require(isinstance(v,list) and 0<len(v)<=maximum,"invalid "+label+" count")

def validate_component(c):
    m,e=c["model"],c["effective"]
    for geometry in (m,e):
        if value(geometry["model_kind"]) in ("dense_transformer","moe_transformer"):
            for name in ("hidden_size","intermediate_size","num_hidden_layers","vocab_size",
                         "attention_heads","kv_heads","head_dim","max_position_embeddings"):
                require(state(geometry[name])!="not_applicable","transformer geometry marked not applicable: "+name)
        h,k=value(geometry["attention_heads"]),value(geometry["kv_heads"])
        if h is not None and k is not None:
            require(k<=h and h%k==0,"invalid attention head grouping")
    if value(e["model_kind"]) in ("dense_transformer","moe_transformer"):
        require(state(e["attention_backend"])!="not_applicable","transformer attention marked not applicable")
        require(all(state(e[k])!="not_applicable" for k in ("local_attention_heads","local_kv_heads")),
                "transformer local attention geometry marked not applicable")
    h,k=value(e["local_attention_heads"]),value(e["local_kv_heads"])
    if h is not None and k is not None:
        require(k<=h and h%k==0,"invalid local attention head grouping")
    # Do NOT impose hidden_size == heads*head_dim. Qwen3 permits an explicit
    # head dimension independent of that division. Do NOT infer effective
    # formats, cache dtype, or max length from checkpoint metadata.
    if state(e["kv_cache_layout"])=="not_applicable":
        require(state(e["kv_cache_dtype"])!="known","cache dtype without applicable layout")
    if state(e["kv_cache_dtype"])=="not_applicable":
        require(state(e["kv_cache_layout"])!="known","cache layout without applicable dtype")

def normalize(raw):
    fields(raw,{"schema","origin","model","evidence","device","components","requests"},"model facts")
    require(raw["schema"]==SCHEMA and enum(ORIGINS)(raw["origin"]) and string(raw["model"]),"invalid model facts header")
    bounded_list(raw["evidence"],MAX_EVIDENCE,"evidence")
    evidence={}
    for entry in raw["evidence"]:
        fields(entry,{"id","kind","scope","sha256","locator"},"evidence")
        i=entry["id"]
        require(ident(i) and i not in evidence and enum(KINDS)(entry["kind"]) and string(entry["scope"],530) and hexsha(entry["sha256"])
                and string(entry["locator"]),"invalid or duplicate evidence")
        evidence[i]=dict(entry)
    dev=normalize_fields(raw["device"],DEVICE,evidence,"device","device")
    backend=value(dev["backend"])
    cc=dev["compute_capability"]
    if backend=="cuda":require(state(cc)!="not_applicable","CUDA compute capability not applicable")
    if backend in ("cpu","metal","other"):
        require(state(cc)!="known","non-CUDA device carries CUDA capability")
    if state(cc)=="known":require(backend=="cuda","CUDA capability without known CUDA backend")
    bounded_list(raw["components"],MAX_COMPONENTS,"component")
    components={}
    for c in raw["components"]:
        fields(c,{"id","role","metadata_evidence","model","effective"},"component")
        i=c["id"]
        require(ident(i) and i not in components and enum(ROLES)(c["role"]),"invalid or duplicate component")
        ref=c["metadata_evidence"]
        require(ident(ref) and ref in evidence and evidence[ref]["scope"]=="component."+i and evidence[ref]["kind"] in CHECKPOINT|{"effective_config"},
                "missing component metadata evidence")
        row=dict(id=i,role=c["role"],metadata_evidence=ref,
            model=normalize_fields(c["model"],MODEL,evidence,i+".model","component."+i),
            effective=normalize_fields(c["effective"],EFFECTIVE_FIELDS,evidence,i+".effective","component."+i))
        validate_component(row)
        components[i]=row
    targets=[i for i,c in components.items() if c["role"]=="target"]
    require(len(targets)==1,"exactly one target component required by C.1")
    bounded_list(raw["requests"],MAX_REQUESTS,"request")
    requests={}
    for request in raw["requests"]:
        fields(request,{"id","mode","components","facts"},"request")
        i=request["id"]
        require(ident(i) and i not in requests and enum(MODES)(request["mode"]),"invalid or duplicate request")
        ids=request["components"]
        require(members(ident)(ids) and set(ids)<=set(components) and targets[0] in ids,"invalid request components")
        facts=normalize_fields(request["facts"],REQUEST,evidence,i+".request","request."+i)
        phases=value(facts["phases"])
        if request["mode"]=="speculative_generation":
            require(any(components[x]["role"]=="draft" for x in ids),"speculative request lacks draft component")
            require(phases is None or "verify" in phases,"speculative request lacks verify phase")
        if request["mode"]=="embedding":
            require(phases is None or phases==["embedding"],"invalid embedding phases")
            require(state(facts["sampling_modes"])!="known","embedding request has sampling modes")
        requests[i]=dict(id=i,mode=request["mode"],components=sorted(ids),facts=facts)
    # Require evidence records to be used, preventing ambiguous baggage.
    used=set()
    for c in components.values():
        used.add(c["metadata_evidence"])
        for section in ("model","effective"):
            for f in c[section].values():used.update(f.get("evidence",[]))
    for f in dev.values():used.update(f.get("evidence",[]))
    for r in requests.values():
        for f in r["facts"].values():used.update(f.get("evidence",[]))
    require(used==set(evidence),"unused evidence record")
    return dict(schema=SCHEMA,origin=raw["origin"],model=raw["model"],
        evidence=[evidence[i] for i in sorted(evidence)],device=dev,
        components=[components[i] for i in sorted(components)],requests=[requests[i] for i in sorted(requests)])

def unresolved(facts,prefix):
    return [prefix+"."+name+":"+row["reason"] for name,row in sorted(facts.items()) if state(row)=="unknown"]

def partial_descriptor(raw,index_sha256,expected_cc):
    facts=normalize(raw)
    require(hexsha(index_sha256),"invalid source index digest")
    cc=value(facts["device"]["compute_capability"])
    require(type(expected_cc) is int and expected_cc in (61,80) and cc==expected_cc,
            "device capability does not match reviewed source index")
    evidence={e["id"]:e for e in facts["evidence"]}
    components=[]
    for c in facts["components"]:
        gaps=unresolved(c["model"],"model")+unresolved(c["effective"],"effective")
        gaps.append("component_requirement_extraction_pending")
        components.append(dict(id=c["id"],role=c["role"],
            metadata_sha256=evidence[c["metadata_evidence"]]["sha256"],
            facts=dict(model=c["model"],effective=c["effective"],metadata_evidence=c["metadata_evidence"]),
            requirements=[],unresolved=gaps))
    gaps=unresolved(facts["device"],"device")
    for req in facts["requests"]:gaps.extend(unresolved(req["facts"],"request."+req["id"]))
    gaps.extend(["request_requirement_extraction_pending","model_reachability_unproven"])
    # Rust-shaped *preview*, deliberately partial. The index hash is a
    # source-plan identity, not a verified native catalogue revision.
    return dict(schema=CAPABILITY,model=facts["model"],device_cc=cc,
        catalog_revision="source-index-preview."+index_sha256,components=components,
        request_modes=sorted({r["mode"] for r in facts["requests"]}),
        request_requirements=[],unresolved=gaps,coverage="partial")

def fixture(cc):
    # Synthetic normalized input: no actual Qwen3 or Llama checkpoint is
    # represented by these illustrative dimensions.
    raw=dict(schema=SCHEMA,origin="synthetic_fixture",model="fixture-dense-with-draft",
        evidence=[],device={},components=[],requests=[])
    def evidence(i,kind,scope):
        raw["evidence"].append(dict(id=i,kind=kind,scope=scope,sha256=digest(["synthetic",i,kind,scope,cc]),locator="fixture:"+i))
        return i
    dev=evidence("device","device_probe","device")
    raw["device"]=dict(backend=known("cuda",dev),compute_capability=known(cc,dev))
    for i,arch,role in (("target","Qwen3ForCausalLM","target"),("draft","LlamaForCausalLM","draft")):
        cfg=evidence(i+".config","checkpoint_config","component."+i)
        metadata=evidence(i+".metadata","checkpoint_metadata","component."+i)
        effective_cfg=evidence(i+".effective_config","effective_config","component."+i)
        loader=evidence(i+".loader","loader_resolution","component."+i)
        m={k:unknown("not_extracted") for k in MODEL}
        m.update(architecture=known(arch,cfg),model_kind=known("dense_transformer",cfg),
            checkpoint_format=known("safetensors",metadata),checkpoint_quantization=na("not_declared",cfg),
            hidden_size=known(2560 if role=="target" else 1024,cfg),intermediate_size=known(4096,cfg),
            num_hidden_layers=known(4,cfg),vocab_size=known(32000,cfg),attention_heads=known(32 if role=="target" else 8,cfg),
            kv_heads=known(8 if role=="target" else 2,cfg),head_dim=known(128,cfg),
            max_position_embeddings=known(4096,cfg),sliding_window=na("disabled",cfg),
            qk_norm=known(role=="target",cfg),tie_word_embeddings=known(False,cfg))
        e={k:unknown("loader_fact_not_extracted") for k in EFFECTIVE_FIELDS}
        for name in EFFECTIVE_GEOMETRY:
            f=m[name]
            if state(f)=="known":e[name]=known(f["value"],effective_cfg)
            elif state(f)=="not_applicable":e[name]=na(f["reason"],effective_cfg)
        # Illustrative override, not a claim about a real checkpoint.
        if role=="target":e["max_position_embeddings"]=known(8192,effective_cfg)
        e.update(local_attention_heads=known(32 if role=="target" else 8,loader),
            local_kv_heads=known(8 if role=="target" else 2,loader),activation_dtype=known("f16" if role=="target" else "bf16",loader),
            weight_formats=known(["dense.f16","gguf.q4_k"] if role=="target" else ["dense.bf16"],loader),
            tensor_parallel_size=known(1,loader),max_model_len=known(2048,loader))
        raw["components"].append(dict(id=i,role=role,metadata_evidence=metadata,model=m,effective=e))
    def request(i,mode,ids,phases,samplers):
        policy=evidence(i+".policy","request_policy","request."+i)
        return dict(id=i,mode=mode,components=ids,facts=dict(phases=known(phases,policy),
            sampling_modes=known(samplers,policy),max_batch=known(2,policy),
            max_query_tokens=unknown("request_bound_not_extracted"),max_context_tokens=known(2048,policy),
            cuda_graph=known(False,policy),lora=known(False,policy)))
    raw["requests"]=[request("ordinary","generation",["target"],["prefill","decode"],["greedy","top_k"]),
        request("speculative","speculative_generation",["target","draft"],["prefill","decode","verify"],["rejection"])]
    return raw

def self_test():
    negatives=0
    for cc in (61,80):
        raw=fixture(cc)
        normalized=normalize(raw)
        require(normalize(normalized)==normalized,"normalization not idempotent")
        require(normalized["components"][1]["model"]["head_dim"]["value"]==128,"explicit head dimension lost")
        require(normalized["components"][1]["model"]["hidden_size"]["value"]==2560,"fixture target geometry drift")
        require(value(normalized["components"][1]["model"]["max_position_embeddings"])==4096 and
            value(normalized["components"][1]["effective"]["max_position_embeddings"])==8192,"effective override lost")
        reordered=copy.deepcopy(raw)
        for k in ("evidence","components","requests"):reordered[k].reverse()
        reordered["components"][0]["effective"]["weight_formats"]["value"].reverse()
        require(digest(normalize(reordered))==digest(normalized),"normalization order drift")
        d=partial_descriptor(raw,"a"*64,cc)
        require(d["coverage"]=="partial" and d["request_requirements"]==[] and d["unresolved"]
            and all(c["unresolved"] and c["requirements"]==[] for c in d["components"]),"partial projection promoted")
        require({c["role"] for c in d["components"]}=={"target","draft"},"component role lost")
        # Absent checkpoint quantization is not evidence that effective weights
        # are dense: ISQ and mixed-format loading remain independent facts.
        changed=copy.deepcopy(raw)
        changed["components"][0]["effective"]["weight_formats"]=unknown("not_loaded")
        changed["components"][0]["effective"]["head_dim"]=unknown("effective_geometry_not_loaded")
        nd=partial_descriptor(changed,"a"*64,cc)
        target=next(c for c in nd["components"] if c["role"]=="target")
        require(target["facts"]["effective"]["weight_formats"]["state"]=="unknown"
            and "effective.weight_formats:not_loaded" in target["unresolved"],"unknown weight formats inferred")
        require(state(target["facts"]["effective"]["head_dim"])=="unknown" and
            "effective.head_dim:effective_geometry_not_loaded" in target["unresolved"],"declared geometry substituted for effective geometry")
        def reject(fn,reason):
            nonlocal negatives
            try:fn()
            except ValueError as exc:require(reason in str(exc),"wrong negative failure: "+str(exc));negatives+=1
            else:raise AssertionError("invalid fact admitted: "+reason)
        def mutate(fn,reason):
            bad=copy.deepcopy(raw);fn(bad);reject(lambda:normalize(bad),reason)
        mutate(lambda x:x.update(coverage="declared_complete"),"model facts fields")
        mutate(lambda x:x["components"][0]["model"].pop("head_dim"),"model fields")
        mutate(lambda x:x["components"][0]["model"].update(head_dim=known(True,"target.config")),"fact value")
        mutate(lambda x:x["components"][0]["model"].update(kv_heads=known(7,"target.config")),"head grouping")
        mutate(lambda x:x["components"][0]["model"].update(head_dim=na("absent","target.config")),"geometry marked")
        mutate(lambda x:x["components"][0]["effective"].update(activation_dtype=known("f16","target.config")),"evidence kind")
        mutate(lambda x:x["components"][0]["effective"].update(head_dim=known(128,"target.config")),"evidence kind")
        mutate(lambda x:x["components"][0]["effective"].update(local_kv_heads=known(3,"target.loader")),"local attention head grouping")
        mutate(lambda x:x["components"][0]["effective"].update(weight_formats=known(["dense.f16","dense.f16"],"target.loader")),"fact value")
        mutate(lambda x:x["components"][0]["effective"].update(weight_formats=known(["dense.f16"],"missing")),"unknown evidence")
        mutate(lambda x:x["components"][0]["effective"].update(kv_cache_dtype=known("f16","target.loader"),
            kv_cache_layout=na("no_cache","target.loader")),"cache dtype without")
        mutate(lambda x:x["components"][1].update(role="target"),"exactly one target")
        mutate(lambda x:x["components"][1].update(id="target"),"duplicate component")
        mutate(lambda x:x["components"][0]["effective"].update(activation_dtype=known("bf16","draft.loader")),"evidence scope")
        mutate(lambda x:x["requests"][0]["facts"].update(max_batch=known(2,"speculative.policy")),"evidence scope")
        mutate(lambda x:x["components"][0].update(metadata_evidence="draft.metadata"),"component metadata evidence")
        mutate(lambda x:x["requests"][1].update(components=["target"]),"lacks draft")
        mutate(lambda x:x["requests"][0].update(components=["target","absent"]),"request components")
        mutate(lambda x:x["requests"][1]["facts"].update(phases=known(["decode"],"speculative.policy")),"verify phase")
        mutate(lambda x:x["requests"][0]["facts"].update(cuda_graph=known(1,"ordinary.policy")),"fact value")
        mutate(lambda x:x["device"].update(backend=known("cpu","device")),"non-CUDA")
        mutate(lambda x:x["device"].update(compute_capability=na("absent","device")),"CUDA compute capability")
        mutate(lambda x:x["evidence"][0].update(sha256="0"),"invalid or duplicate evidence")
        mutate(lambda x:x["evidence"].append(copy.deepcopy(x["evidence"][0])),"invalid or duplicate evidence")
        mutate(lambda x:x["evidence"].append(dict(id="unused",kind="reviewed_source",scope="shared",sha256="b"*64,locator="fixture")),"unused evidence")
        reject(lambda:partial_descriptor(raw,"a"*64,80 if cc==61 else 61),"does not match")
        reject(lambda:partial_descriptor(raw,"bad",cc),"source index digest")
    print(f"DKR_R126_S9C3A2D4C1_SELF_TEST=PASS targets=2 negative_cases={negatives} deterministic=true partial_only=true",flush=True)
    return negatives

def read_facts(path):
    def pairs(items):
        d={}
        for k,v in items:
            require(k not in d,"duplicate JSON key: "+k)
            d[k]=v
        return d
    def constant(v):raise ValueError("nonfinite JSON: "+v)
    with path.open("rb") as f:data=f.read(MAX_INPUT+1)
    require(len(data)<=MAX_INPUT,"model facts input exceeds bound")
    return normalize(json.loads(data,object_pairs_hook=pairs,parse_constant=constant))

def audit(root,explicit,input_path):
    import dkr_r126_s9c3a2a_audit as inventory
    import dkr_r126_s9c3a2d4b4_conditional as prior_stage
    started=time.perf_counter()
    validate_pins(root)
    external_facts=read_facts(input_path) if input_path is not None else None
    if external_facts is not None:
        require(external_facts["origin"]=="external_normalized","external input must declare external_normalized origin")
        require(value(external_facts["device"]["compute_capability"]) in (61,80),"external input target not reviewed")
    negative=self_test()
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=prior_stage.run(root,explicit,False)
    require(prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"prior source provenance")
    require(prior["source_dependency_rules"]==4064 and not prior["full_closure"],"D.4B.4 cumulative gate")
    require(set(prior["targets"])=={"61","80"},"reviewed target set drift")
    reports={}
    for cc,row in sorted(prior["targets"].items()):
        facts=normalize(fixture(int(cc)))
        preview=partial_descriptor(facts,row["profile_index_sha256"],int(cc))
        reports[cc]=dict(profile_index_sha256=row["profile_index_sha256"],graph_sha256=row["graph_sha256"],
            normalized_fixture=facts,facts_sha256=digest(facts),partial_descriptor_preview=preview,
            coverage="partial",requirements_extracted=False)
        print(f"DKR_R126_S9C3A2D4C1_TARGET cc={cc} components={len(facts['components'])} requests={len(facts['requests'])} coverage=partial requirements_extracted=false",flush=True)
    external=None
    if external_facts is not None:
        facts=external_facts
        cc=value(facts["device"]["compute_capability"])
        require(str(cc) in reports,"external input target not reviewed")
        external=dict(normalized_facts=facts,facts_sha256=digest(facts),
            partial_descriptor_preview=partial_descriptor(facts,reports[str(cc)]["profile_index_sha256"],cc),
            evidence_content_verified=False,requirements_extracted=False)
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    validate_pins(root)
    elapsed=time.perf_counter()-started
    cache=prior["inventory_session"]
    profile=cache["source_plan_cache"]
    print(f"DKR_R126_S9C3A2D4C1_TIMING inventory_misses={cache['misses']} inventory_hits={cache['hits']} plan_hits={profile['hits']} plan_misses={profile['misses']} total_seconds={elapsed:.3f}",flush=True)
    return dict(schema=REPORT,source_head=head,**snap,reviewed_sources=PINS,
        targets=reports,external_normalized_input=external,negative_cases=negative,
        inventory_session=cache,total_seconds=elapsed,source_dependency_rules=4064,
        extraction_contract_complete=True,model_metadata_extracted=False,
        evidence_content_verified=False,requirements_extracted=False,coverage="partial",
        deployable_descriptor_emitted=False,compilation=False,native_verified=False,
        native_resolver_executed=False,real_model_coverage_proven=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true",help="quick pure Python contract test, no inventory")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--facts-json",type=Path,help="optional external normalized facts, not raw model config")
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    r=audit(a.source_root.resolve(),a.candle_root,a.facts_json)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4C1_SOURCE=EXTRACTION_CONTRACT_COMPLETE coverage=partial requirements_extracted=false deployable_descriptor_emitted=false compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":main()
