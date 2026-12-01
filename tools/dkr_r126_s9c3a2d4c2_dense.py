#!/usr/bin/env python3
"""D.4C.2: local Qwen3/Llama config extraction and conditional source projection.

Reads real config bytes, NOT model weights or effective loader observations.
All projections are explicitly hypothetical single-device dense scenarios.
Do not use the report for native catalogue admission or model execution.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import dkr_r126_s9c3a2d4c1_facts as facts

ROOT=Path(__file__).resolve().parents[1]
require=facts.require
SCHEMA="dkr.r126.s9c3a2d4c2.dense.v1"
ARCH={"qwen3":"Qwen3ForCausalLM","llama":"LlamaForCausalLM"}
DTYPES=("f16","bf16","f32")
PINS={
    **facts.PINS,
    "mistralrs-core/src/layers.rs":"7030b8ee5e013e4aa4816a2257cadb905e0709f2",
    "mistralrs-core/src/ops.rs":"eba154ca745d1381fe8048cfe36d7a513f924088",
    "mistralrs-core/src/cuda/attention_prep_dynamic.rs":"cd9b4724223600146edcd814ff2ea2615267febb",
    "mistralrs-core/src/cuda/add_rms_norm_dynamic.rs":"70ea9babb7cf8bb0806e09bfc8e8fb65ba8af162",
    "mistralrs-quant/src/unquantized/mod.rs":"81bdf747277a457d03d02d1dce04ca067d61a0b3",
    "mistralrs-quant/src/unquantized/dense_gemm_dynamic.rs":"61954ffcde0ebd05276cbd9a19d04d8688687b00",
    "mistralrs-quant/src/gemv/mod.rs":"73b4a801559fbe4f97603a77046918f7ff077022",
    "mistralrs-quant/src/gemv/dynamic.rs":"cc6deeccf9e41120910dedec0acdd445fe0fa9ec",
    "mistralrs-quant/src/rotary/mod.rs":"cd00566e83087f0cbb8707619fc97016123425d1",
    "mistralrs-quant/src/rotary/dynamic.rs":"fec8fd417bd44112a0607262e1abd93a9189fd67",
    "mistralrs-quant/src/embedding/mod.rs":"57e6be61b75d75544297dc47c9706115af98bebf",
    "mistralrs-quant/src/embedding/cuda_dynamic.rs":"742048eb209496afad156b45cd8ba143e1dbfd27",
    "mistralrs-quant/src/utils/ops.rs":"6315f1ce6d34be17565f11be2b25d2ef37746375",
    "mistralrs-quant/src/utils/typed_glu.rs":"61541de7a8b3943254438fd9d27b62cd7fce761d",
    "mistralrs-paged-attn/src/cuda/backend/mod.rs":"49f316da7ae9390eb257356b4827ecec556b33af",
    "mistralrs-paged-attn/src/cuda/backend/flashinfer_hnd_io_dynamic.rs":"c8bfc1d6ce53fcfa87350a6e17331ef059ee957b",
    "mistralrs-paged-attn/src/cuda/backend/flashinfer_decode_dynamic.rs":"76cacfacfd136c4565f990d6dd3e941a933752d8",
}

def verify_sources(root):
    for path,sha in PINS.items():
        data=(root/path).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        require(actual==sha,"reviewed dense source changed: "+path)

def parse_bytes(data):
    require(len(data)<=facts.MAX_INPUT,"config exceeds bound")
    def pairs(items):
        d={}
        for k,v in items:
            require(k not in d,"duplicate config key: "+k)
            d[k]=v
        return d
    def constant(v):raise ValueError("nonfinite config number: "+v)
    obj=json.loads(data,object_pairs_hook=pairs,parse_constant=constant)
    require(isinstance(obj,dict),"config must be an object")
    def finite(v):
        if type(v) is float:require(math.isfinite(v),"nonfinite config number")
        elif isinstance(v,dict):
            for x in v.values():finite(x)
        elif isinstance(v,list):
            for x in v:finite(x)
    finite(obj)
    return obj

def config_geometry(c):
    model=c.get("model_type")
    require(isinstance(model,str) and model in ARCH and c.get("architectures")==[ARCH[model]],
            "unsupported or ambiguous dense architecture")
    for k in ("hidden_size","intermediate_size","num_hidden_layers","vocab_size",
              "num_attention_heads","num_key_value_heads","max_position_embeddings"):
        require(facts.pos(c.get(k)),"invalid config dimension: "+k)
    hidden=c["hidden_size"];heads=c["num_attention_heads"];kv=c["num_key_value_heads"]
    require(kv<=heads and heads%kv==0,"invalid attention grouping")
    explicit=c.get("head_dim")
    if explicit is not None:require(facts.pos(explicit),"invalid explicit head_dim")
    if model=="qwen3" and explicit is not None:
        hd=explicit
        rule="qwen3_explicit"
    else:
        require(hidden%heads==0,"nonintegral derived head_dim")
        hd=hidden//heads
        rule="hidden_div_heads"
    require(hd%2==0,"odd rotary head dimension")
    # Llama's reviewed Rust config does not consume head_dim; flag a
    # conflicting declaration rather than treating it as effective geometry.
    require(model!="llama" or explicit is None or explicit==hd,"llama explicit head_dim conflicts with loader")
    tied=c.get("tie_word_embeddings",False)
    require(type(tied) is bool,"invalid tie_word_embeddings")
    act=c.get("hidden_act")
    require(isinstance(act,str) and facts.ident(act),"invalid hidden_act")
    for k in ("rms_norm_eps","rope_theta"):
        v=c.get(k)
        require(type(v) in (int,float) and math.isfinite(v) and v>0,"invalid "+k)
    window=c.get("sliding_window")
    require(window is None or facts.pos(window),"invalid sliding_window")
    require(model!="llama" or window is None,"llama sliding window not reviewed")
    n=c["num_hidden_layers"]
    if model=="qwen3":
        enabled=c.get("use_sliding_window")
        threshold=c.get("max_window_layers")
        require(type(enabled) is bool and type(threshold) is int and 0<=threshold<=facts.U32,
                "invalid Qwen3 window policy")
        # Same predicate as sliding_window! in the pinned Qwen3 source.
        local_window_layers=max(0,n-threshold) if enabled and window is not None else 0
    else:local_window_layers=0
    quant=c.get("quantization_config")
    require(quant is None or isinstance(quant,dict),"invalid quantization_config")
    method=None
    if quant is not None:
        method=quant.get("quant_method")
        require(method is None or facts.ident(method),"invalid quantization method")
    # This geometry describes the reviewed config interpretation only,
    # before HF overrides, weight-source sanitation or runtime resolution.
    return dict(model_type=model,architecture=ARCH[model],hidden_size=hidden,
        intermediate_size=c["intermediate_size"],num_hidden_layers=n,vocab_size=c["vocab_size"],
        attention_heads=heads,kv_heads=kv,head_dim=hd,head_dim_rule=rule,
        query_width=heads*hd,kv_width=kv*hd,kv_groups=heads//kv,
        max_position_embeddings=c["max_position_embeddings"],qk_norm=model=="qwen3",
        tie_word_embeddings=tied,hidden_act=act,sliding_window=window,
        local_window_layers=local_window_layers,non_window_layers=n-local_window_layers,
        checkpoint_quantization_declared=quant is not None,quantization_method=method,
        checkpoint_dtype_hint=c.get("dtype",c.get("torch_dtype")),
        rope_scaling_declared=c.get("rope_scaling") is not None)

def read_config(path):
    with path.open("rb") as f:data=f.read(facts.MAX_INPUT+1)
    return parse_bytes(data),hashlib.sha256(data).hexdigest()

def normalized_config(g,sha,locator,source_sha,origin="external_normalized"):
    cfg="target.config";src="reviewed.architecture"
    m={k:facts.unknown("not_extracted") for k in facts.MODEL}
    for k in ("architecture","hidden_size","intermediate_size","num_hidden_layers","vocab_size",
              "attention_heads","kv_heads","head_dim","max_position_embeddings","qk_norm","tie_word_embeddings"):
        m[k]=facts.known(g[k],cfg,src)
    m["model_kind"]=facts.known("dense_transformer",cfg,src)
    m["sliding_window"]=facts.known(g["sliding_window"],cfg) if g["sliding_window"] is not None else facts.na("not_declared",cfg)
    if not g["checkpoint_quantization_declared"]:m["checkpoint_quantization"]=facts.na("not_declared",cfg)
    elif g["quantization_method"] is not None:m["checkpoint_quantization"]=facts.known(g["quantization_method"],cfg)
    else:m["checkpoint_quantization"]=facts.unknown("quant_method_not_declared")
    # A config file does not establish checkpoint format, effective geometry,
    # loader dtype, request policy or an observed GPU. Keep these unknown.
    return facts.normalize(dict(schema=facts.SCHEMA,origin=origin,model=g["architecture"],
        evidence=[dict(id=cfg,kind="checkpoint_config",scope="component.target",sha256=sha,locator=locator),
                  dict(id=src,kind="reviewed_source",scope="shared",sha256=source_sha,
                       locator="mistralrs-core/src/models/"+g["model_type"]+".rs")],
        device={k:facts.unknown("not_probed") for k in facts.DEVICE},
        components=[dict(id="target",role="target",metadata_evidence=cfg,model=m,
            effective={k:facts.unknown("loader_not_observed") for k in facts.EFFECTIVE_FIELDS})],
        requests=[dict(id="unresolved",mode="other",components=["target"],
            facts={k:facts.unknown("policy_not_observed") for k in facts.REQUEST})]))

def scenario_intent(g,dt,backend):
    require(dt in DTYPES and backend in ("sdpa","flashinfer_decode"),"invalid scenario")
    require(not g["checkpoint_quantization_declared"],"quantized config deferred to C.3")
    h=g["hidden_size"];hd=g["head_dim"]
    # These are conditional candidate envelopes for the reviewed DKR paths,
    # NOT mandatory claims about actual model execution. DKR GEMM is opt-in,
    # GEMV depends on the controller, device policy, shapes and alignment.
    selected=[
        ("dense-gemm","linear.gemm.plain.t16.v1","opt_in_dense_gemm"),
        ("dense-gemv","linear.gemv.plain.b128.v1","eligible_dense_gemv"),
        ("add-rms-norm",f"tensor.add_rms_norm.scalar.b{32 if h<1024 else 1024}.v1","unaligned_or_scalar_add_rms"),
        ("attention-prep","attention.prep.rotary_pos.v1","indexed_rope_or_qk_fallback"),
        ("attention-prep","attention.prep.rotary.v1","preselected_rope_or_qk_fallback"),
    ]
    if dt in ("f16","bf16") and h%8==0:
        b=min(1024,max(32,((h//8+31)//32)*32))
        selected.append(("add-rms-norm",f"tensor.add_rms_norm.vec8.b{b}.v1","aligned_half_add_rms"))
    if g["qk_norm"]:
        b=1<<(max(32,min(1024,hd))-1).bit_length()
        selected.append(("attention-prep",f"attention.prep.qk_pos.b{b}.v1","admitted_fused_qk_norm_rope"))
    flashes=[]
    if backend=="flashinfer_decode":
        require(hd in (64,128,256,512) and g["kv_groups"] in (1,2,3,4,5,6,7,8,16),
                "FlashInfer unsupported head/group")
        # Include the cache store and all reviewed signed/unsigned metadata
        # gather alternatives. The caller's actual metadata dtype is unknown.
        selected.append(("flashinfer-hnd-io","kv_cache.flashinfer.hnd.store_plain.b256.v1","admitted_hnd_store"))
        for bt in ("i32","u32"):
            for ot in ("i32","u32"):
                selected.append(("flashinfer-hnd-io",f"kv_cache.flashinfer.hnd.gather_plain_{bt}_{ot}.b256.v1",
                    "admitted_hnd_gather_metadata_alternative"))
        windows=[]
        if g["non_window_layers"]:windows.append(0)
        if g["local_window_layers"]:windows.append(1)
        for w in windows:
            for mode in ("direct","partition"):
                suffix=f"d{hd}.g{g['kv_groups']}.w{w}.s0.{mode}.v1"
                flashes.append((f"attention.flashinfer.decode.{suffix}",
                    f"cuda.flashinfer_decode.{dt}.plain.safe2.{suffix}"))
    return selected,flashes

def exact_dense_candidates(g,dt):
    # Both ID widths are admitted by the typed embedding adapter. The
    # effective request's ID dtype is not observed at config extraction.
    result=[]
    for ids in ("u32","i64"):
        tag=f"plain_none_{ids}.{dt}"
        result.append(("embedding-gather",f"quant.embedding.{tag}.v1",
            "cuda.dkr_embedding_"+tag.replace(".","_")+".v1","dense_device_embedding"))
    if g["hidden_act"] in ("silu","swish","gelu","gelu_new","gelu_pytorch_tanh","relu","sigmoid"):
        result.append(("fused-glu",f"quant.glu.pair.{dt}.v1",
            f"cuda.dkr_fused_glu_pair_{dt}.v1","eligible_dense_mlp_pair_or_packed_glu"))
    return result

def projection_shapes(g):
    h,q,k,i,v=(g[k] for k in ("hidden_size","query_width","kv_width","intermediate_size","vocab_size"))
    return [dict(site=site,input_features=a,output_features=b,bias=False) for site,a,b in (
        ("q_proj",h,q),("k_proj",h,k),("v_proj",h,k),("o_proj",q,h),
        ("gate_proj",h,i),("up_proj",h,i),("down_proj",i,h),("lm_head",h,v),
        ("qkv_packed_candidate",h,q+2*k),("gate_up_packed_candidate",h,2*i))]

def project(g,dt,backend,target,cc,limit):
    import dkr_r126_s9c3a2d4a_selection as selection
    import dkr_r126_s9c3a2d4b1_closure as closure
    index=closure.target_index(target)
    graph=target["graph"]
    require(target["graph_sha256"]==selection.digest(graph),"source graph digest mismatch")
    oracle=closure.Oracle(index,cc,graph,limit)
    env,flashes=scenario_intent(g,dt,backend)
    roots=[];reasons=[]
    for family,op,reason in env:
        sel=dict(mode=selection.ENVELOPE,family=family,operation=op)
        roots.append(sel);reasons.append(dict(selector=sel,condition=reason))
    for family,op,impl,reason in exact_dense_candidates(g,dt):
        k=op,impl
        require(k in index and index[k]["family"]==family and
            index[k]["classification"]==selection.EXACT,"missing dense exact candidate: "+str(k))
        sel=closure.exact_selector(index,k)
        roots.append(sel);reasons.append(dict(selector=sel,condition=reason))
    for k in flashes:
        require(k in index and index[k]["family"]=="flashinfer-decode" and
            index[k]["classification"]==selection.EXACT,"FlashInfer geometry unavailable or quarantined: "+str(k))
        sel=closure.exact_selector(index,k)
        roots.append(sel);reasons.append(dict(selector=sel,condition="admitted_flashinfer_decode"))
    seeds=closure.keys_from_requirements(selection.project_requirements(index,cc,roots))
    # No GGUF rule may be reached by this dense-only scenario. Passing all
    # reviewed domains is conservative and avoids choosing unrelated facts.
    assignments={k:list(v) for k,v in graph["fact_domains"].items()}
    closed=oracle.close(roots,assignments)
    final=closure.keys_from_requirements(closed["requirements"])
    merges={(f"attention.flashinfer.merge.d{g['head_dim']}.v1",
             f"cuda.flashinfer_merge.{dt}.d{g['head_dim']}.v1")} if flashes else set()
    require(final==seeds|merges,"unexpected dense local closure")
    require(all(index[k]["classification"]!=selection.PRODUCER for k in final),"producer-only admission")
    families={}
    for k in sorted(final):
        f=index[k]["family"];families[f]=families.get(f,0)+1
    # Explicit gaps remain even when the candidate set fits the logical limit.
    gaps=["effective_loader_configuration","actual_weight_formats_and_dtypes","actual_device_and_feature_policy",
        "projection_dispatch_and_fallbacks","effective_embedding_storage_and_dispatch","mlp_activation_and_fused_projection",
        "prefill_attention_and_mask_dispatch","kv_cache_io_and_layout","request_and_sampling_policy",
        "model_reachability","physical_budget_and_native_admission"]
    return dict(target_cc=cc,scenario=dict(activation_dtype=dt,weight_format="dense_same_dtype",
        tensor_parallel_size=1,attention_backend=backend,cache_dtype=dt,cache_layout="hnd" if flashes else "unresolved",
        config_overrides=False,dkr_paths_enabled=True,phases=["prefill","decode"],hypothetical=True),
        projection_shapes=projection_shapes(g),selectors=roots,selector_conditions=reasons,seed_profiles=len(seeds),selected_profiles=len(final),
        merge_profiles=len(final-seeds),requirements=closed["requirements"],family_counts=families,
        logical_limit=limit,partial_union_fits=True,physical_budget_proven=False,
        unresolved=gaps,coverage="partial",deployable_descriptor_emitted=False)

def fixture(model):
    # Synthetic test values. External configs are always read from bytes.
    c=dict(model_type=model,architectures=[ARCH[model]],hidden_size=2560 if model=="qwen3" else 2048,
        intermediate_size=9728 if model=="qwen3" else 8192,num_hidden_layers=36 if model=="qwen3" else 16,
        vocab_size=151936 if model=="qwen3" else 128256,num_attention_heads=32,
        num_key_value_heads=8,max_position_embeddings=40960,hidden_act="silu",
        rms_norm_eps=1e-6,rope_theta=1000000,tie_word_embeddings=True,torch_dtype="bfloat16")
    if model=="qwen3":c.update(head_dim=128,sliding_window=None,use_sliding_window=False,max_window_layers=36)
    return c

def self_test():
    q=fixture("qwen3");l=fixture("llama")
    qg=config_geometry(q);lg=config_geometry(l)
    require(qg["query_width"]==4096 and qg["hidden_size"]==2560 and qg["kv_width"]==1024,"Qwen3 explicit geometry")
    require(lg["head_dim"]==64 and lg["query_width"]==2048 and not lg["qk_norm"],"Llama geometry")
    normalized=normalized_config(qg,"a"*64,"fixture","b"*64,"synthetic_fixture")
    require(facts.normalize(normalized)==normalized,"C.1 normalization")
    require(all(facts.state(f)=="unknown" for f in normalized["components"][0]["effective"].values()),
            "config falsely promoted to effective facts")
    require(facts.state(normalized["device"]["compute_capability"])=="unknown","device fabricated")
    env,flashes=scenario_intent(qg,"f16","flashinfer_decode")
    require(len(flashes)==2 and all(".d128.g4.w0.s0." in k[0] for k in flashes),"Qwen3 flash geometry")
    require(("add-rms-norm","tensor.add_rms_norm.vec8.b320.v1","aligned_half_add_rms") in env,"Qwen3 vec8 geometry")
    require(any("qk_pos.b128" in op for _,op,_ in env),"Qwen3 QK norm route")
    require(sum(f=="flashinfer-hnd-io" for f,_,_ in env)==5,"HND metadata alternative union")
    require(len(exact_dense_candidates(qg,"f16"))==3,"dense embedding/GLU candidates")
    shapes={r["site"]:(r["input_features"],r["output_features"]) for r in projection_shapes(qg)}
    require(shapes["q_proj"]==(2560,4096) and shapes["o_proj"]==(4096,2560) and shapes["qkv_packed_candidate"]==(2560,6144),"projection dimensions")
    env,flashes=scenario_intent(lg,"f32","sdpa")
    require(not flashes and not any("qk_pos" in op or ".vec8." in op for _,op,_ in env),"Llama/F32 route leakage")
    window=config_geometry({**q,"sliding_window":4096,"use_sliding_window":True,"max_window_layers":20})
    require(window["local_window_layers"]==16 and window["non_window_layers"]==20,"Qwen3 window predicate")
    require(len(scenario_intent(window,"f16","flashinfer_decode")[1])==4,"mixed window route union")
    require(config_geometry({**q,"sliding_window":4096,"use_sliding_window":False})["local_window_layers"]==0,
            "disabled window predicate")
    n=0
    def reject(fn,reason):
        nonlocal n
        try:fn()
        except ValueError as exc:require(reason in str(exc),"wrong negative failure: "+str(exc));n+=1
        else:raise AssertionError("invalid dense fixture admitted")
    reject(lambda:config_geometry({**q,"architectures":["Qwen3MoeForCausalLM"]}),"architecture")
    reject(lambda:config_geometry({**q,"hidden_size":True}),"dimension")
    reject(lambda:config_geometry({**q,"num_key_value_heads":7}),"grouping")
    reject(lambda:config_geometry({**q,"head_dim":-1}),"head_dim")
    reject(lambda:config_geometry({**q,"head_dim":127}),"odd rotary")
    reject(lambda:config_geometry({**l,"head_dim":128}),"conflicts")
    reject(lambda:config_geometry({**l,"hidden_size":2049}),"nonintegral")
    reject(lambda:config_geometry({**q,"max_window_layers":-1}),"window policy")
    reject(lambda:config_geometry({**q,"use_sliding_window":1}),"window policy")
    reject(lambda:config_geometry({**l,"sliding_window":4096}),"not reviewed")
    reject(lambda:config_geometry({**q,"rope_theta":0}),"rope_theta")
    reject(lambda:config_geometry({**q,"tie_word_embeddings":1}),"tie_word")
    reject(lambda:parse_bytes(b'{"x":1,"x":2}'),"duplicate config")
    reject(lambda:parse_bytes(b'{"x":1e999}'),"nonfinite")
    reject(lambda:scenario_intent(config_geometry({**q,"quantization_config":{"quant_method":"fp8"}}),"f16","sdpa"),"C.3")
    reject(lambda:scenario_intent(config_geometry({**q,"head_dim":96}),"f16","flashinfer_decode"),"unsupported head")
    reject(lambda:scenario_intent(qg,"i8","sdpa"),"invalid scenario")
    print(f"DKR_R126_S9C3A2D4C2_SELF_TEST=PASS architectures=2 negative_cases={n} config_only=true",flush=True)
    return n

def audit(root,explicit,paths,dt,backend):
    import dkr_r126_s9c3a2a_audit as inventory
    import dkr_r126_s9c3a2d4b4_conditional as prior_stage
    started=time.perf_counter()
    verify_sources(root)
    n=self_test()
    require(facts.self_test()==54,"C.1 contract gate")
    require(paths,"at least one real --config required")
    require(len(paths)<=16,"too many config inputs")
    models=[]
    for path in paths:
        c,sha=read_config(path)
        g=config_geometry(c)
        # Fail before the expensive cumulative audit on unsupported scenario.
        scenario_intent(g,dt,backend)
        src=root/("mistralrs-core/src/models/"+g["model_type"]+".rs")
        normalized=normalized_config(g,sha,str(path),hashlib.sha256(src.read_bytes()).hexdigest())
        models.append(dict(config_path=str(path),config_sha256=sha,geometry=g,normalized_facts=normalized,
                           facts_sha256=facts.digest(normalized)))
        print(f"DKR_R126_S9C3A2D4C2_CONFIG architecture={g['architecture']} layers={g['num_hidden_layers']} hidden={g['hidden_size']} head_dim={g['head_dim']} kv_groups={g['kv_groups']} qk_norm={str(g['qk_norm']).lower()} sha256={sha}",flush=True)
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    prior=prior_stage.run(root,explicit,False,include_profile_index=True)
    require(prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"prior provenance")
    require(prior["source_dependency_rules"]==4064 and not prior["full_closure"],"D.4B.4 cumulative gate")
    limit=inventory.limits(root)["logical"]
    # Test both architecture paths against the real reviewed source index,
    # even if only one local model configuration was supplied.
    for cc,target in sorted(prior["targets"].items()):
        cc=int(cc)
        for model in ARCH:
            r=project(config_geometry(fixture(model)),"f16","flashinfer_decode",target,cc,limit)
            require(r["merge_profiles"]==1 and r["coverage"]=="partial","fixture closure gate")
    for model in models:
        g=model["geometry"]
        model["projections"]={}
        for cc,target in sorted(prior["targets"].items()):
            r=project(g,dt,backend,target,int(cc),limit)
            model["projections"][cc]=r
            print(f"DKR_R126_S9C3A2D4C2_TARGET architecture={g['architecture']} cc={cc} seeds={r['seed_profiles']} selected={r['selected_profiles']} merge={r['merge_profiles']} logical_limit={limit} coverage=partial hypothetical=true",flush=True)
        require(read_config(Path(model["config_path"]))[1]==model["config_sha256"],"config changed during audit")
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),"source changed during audit")
    verify_sources(root)
    elapsed=time.perf_counter()-started
    cache=prior["inventory_session"];profile=cache["source_plan_cache"]
    print(f"DKR_R126_S9C3A2D4C2_TIMING inventory_misses={cache['misses']} inventory_hits={cache['hits']} plan_hits={profile['hits']} plan_misses={profile['misses']} total_seconds={elapsed:.3f}",flush=True)
    return dict(schema=SCHEMA,source_head=head,**snap,reviewed_sources=PINS,
        source_indices={cc:dict(profile_index_sha256=t["profile_index_sha256"],graph_sha256=t["graph_sha256"])
                        for cc,t in prior["targets"].items()},
        models=models,negative_cases=n,source_dependency_rules=4064,inventory_session=cache,
        total_seconds=elapsed,config_bytes_verified=True,model_metadata_extracted=True,
        effective_loader_observed=False,partial_candidate_requirements_extracted=True,
        coverage="partial",deployable_descriptor_emitted=False,compilation=False,native_verified=False,
        native_resolver_executed=False,real_model_coverage_proven=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true",help="quick pure Python tests, no inventory")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--config",type=Path,action="append",default=[])
    p.add_argument("--scenario-dtype",choices=DTYPES)
    p.add_argument("--attention-scenario",choices=("sdpa","flashinfer_decode"))
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.config or not a.scenario_dtype or not a.attention_scenario:
        p.error("provide --config, --scenario-dtype and --attention-scenario explicitly")
    r=audit(a.source_root.resolve(),a.candle_root,[p.resolve() for p in a.config],a.scenario_dtype,a.attention_scenario)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4C2_SOURCE=DENSE_CONFIG_PROJECTION_COMPLETE coverage=partial effective_loader_observed=false deployable_descriptor_emitted=false compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":
    main()
