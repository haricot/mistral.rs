#!/usr/bin/env python3
"""Cumulative source gate for QSA auxiliary cache and finalization."""
import argparse
from collections import Counter
import copy
import itertools
import json
import math
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, Rust
from dkr_r126_s9c3a1a1_audit import check_closed, check_routes, remaining_kind, BLOCK_GAP
from dkr_r126_s9c3a1a2_audit import check_guards as utils_guards, check_plan as utils_plan, module, require
from dkr_r126_s9c3a1a3_audit import check_guards as nonzero_guards, check_plan as nonzero_plan
from dkr_r126_s9c3a1a4_audit import check_guards as glu_guards, check_plan as glu_plan, bf16, f32
from dkr_r126_s9c3a1a5_audit import check_guards as moe_guards, check_plan as moe_plan
from dkr_r126_s9c3a1b1_audit import check_guards as dflash_guards, check_plan as dflash_plan
from dkr_r126_s9c3a1b2_audit import check_guards as hc_guards, check_plan as hc_plan, half
from dkr_r126_s9c3a1b3a_audit import check_guards as gate_guards, check_plan as gate_plan

from dkr_r126_s9c3a1b3b_audit import check_guards as state_guards, check_plan as state_plan

CORE="mistralrs-core/src/cuda/"
FAMILY=CORE+"qwen4_exp.rs"
NAMES={"qwen4_qsa_aux_write","qwen4_qsa_finalize"}
RESIDUAL={"qwen4_qsa_select","qwen4_qsa_attention"}

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==FAMILY and r["name"] in NAMES]
    require(len(selected)==2 and {r["name"] for r in selected}==NAMES,"QSA cache declaration inventory drift")
    require(all(r["classification"]=="local_cfg_excluded" for r in selected),"QSA cache legacy declaration fence")
    hits=[q for q in refs if q["site"].startswith("mistralrs-core/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(len(hits)==2 and {q["name"] for q in hits}==NAMES,"QSA cache legacy call inventory drift")
    require(all(q["site"].startswith(FAMILY+":") and q["guard"] for q in hits),"QSA cache legacy call fence")
    return len(hits)

def expected_rows(cc):
    def t(n,dt,a="read"):return dict(kind="tensor",name=n,dtype=dt,rank=1,access=a)
    def u(n):return dict(kind="scalar",name=n,dtype="u32")
    rows={}
    def add(op,args,block):
        entry="dkr_qsa_"+op.replace(".","_")
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation="qwen4.qsa.cache."+op+".v1",implementation_id="cuda."+entry+".v1",
            entry=entry,artifact="qsa_cache.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[block,1,1],shared_mem_bytes=0,arguments=args)
    add("claim",[t("routes","i64"),t("claims","i64","read_write")]+[u(n) for n in ("tokens","limit","capacity")],128)
    for mode in ("rect","ragged"):
        args=[t("tables","u32"),t("kv","u32")]
        if mode=="ragged":args += [t(n,"i32") for n in ("seq","local","starts","lengths")]
        add("resolve."+mode,args+[t("routes","i64","write")]+
            [u(n) for n in ("tokens","seqs","qlen","table_width","page_size","ratio","aux_rows","key_rows")],128)
    for dt in ("f16","bf16"):
        add("aux.write."+dt,[t("packed",dt),t("slots","i64"),t("claims","i64"),t("aux",dt,"read_write")]+
            [u(n) for n in ("tokens","aux_rows","width","capacity")],128)
        add("finalize."+dt,[t("aux",dt),t("routes","i64"),t("weight","f32"),t("claims","i64"),t("keys",dt,"read_write")]+
            [u(n) for n in ("tokens","aux_rows","key_rows","ratio","half_rot","width","capacity")]+
            [dict(kind="scalar",name="eps",dtype="f32")],256)
    return rows

def check_plan(rows,cc):
    require(len(rows)==7 and {r["entry"]:r for r in rows}==expected_rows(cc),"QSA cache exact plan mismatch")

def resolve_one(t,tokens,seq,local,starts,lens,kv,tables,page,ratio,aux_rows,key_rows):
    if not 0<=seq<len(lens) or local<0:return -1
    start,n=starts[seq],lens[seq]
    if start<0 or n<0 or start>tokens or n>tokens-start or local>=n or start+local!=t:return -1
    width=len(tables[seq])
    if not n<=kv[seq]<=min(0x7fffffff,width*page):return -1
    end=kv[seq]-n+local+1
    if end<ratio or end%ratio:return -1
    logical=end-ratio
    p,off=divmod(logical,page)
    if p>=width or off+ratio>page:return -1
    physical=tables[seq][p]
    if physical<0:return -1
    first=physical*page+off
    if first>=aux_rows or ratio>aux_rows-first or first%ratio or first//ratio>=key_rows:return -1
    return first

def route_oracle():
    cases=0
    # Compare per-token resolution to independent sequence-major enumeration.
    # Includes holes, empty spans, reordered pages, negative and out-of-range IDs.
    for page in (4,8):
        for ratio in (1,2,4):
            for lengths in ((1,1),(3,2),(0,4),(4,0),(2,5)):
                for gap in (0,2):
                    starts=[0,lengths[0]+gap]
                    tokens=sum(lengths)+gap+1
                    for histories in ((0,0),(3,5),(page,page-1)):
                        kv=[h+n for h,n in zip(histories,lengths)]
                        for tables in ([[2,0,3,1],[1,3,0,2]],[[3,-1,0,1],[7,2,1,0]],[[1,1,1,1],[0,2,3,1]]):
                            aux=4*page;keys=aux//ratio
                            seq=[-1]*tokens;local=[-1]*tokens
                            ref=[-1]*tokens
                            for q,(start,n) in enumerate(zip(starts,lengths)):
                                for j in range(n):
                                    seq[start+j]=q;local[start+j]=j
                                if kv[q]>len(tables[q])*page:continue
                                for end in range(ratio,kv[q]+1,ratio):
                                    if end<=histories[q]:continue
                                    pos=end-ratio
                                    physical=tables[q][pos//page]
                                    if 0<=physical<4:
                                        ref[start+end-histories[q]-1]=physical*page+pos%page
                            got=[resolve_one(t,tokens,seq[t],local[t],starts,lengths,kv,tables,page,ratio,aux,keys)
                                 for t in range(tokens)]
                            require(got==ref,"paged route resolution")
                            cases+=1
    for page in (4,8):
        for ratio in (1,2,4):
            for qlen in (1,2,3,5):
                for seqs in (1,2,3):
                    n=qlen*seqs;starts=[s*qlen for s in range(seqs)];lens=[qlen]*seqs
                    kv=[qlen+s+page for s in range(seqs)]
                    tables=[[2,0,3,1]]*seqs
                    for t in range(n):
                        s,j=divmod(t,qlen)
                        r=resolve_one(t,n,s,j,starts,lens,kv,tables,page,ratio,4*page,4*page//ratio)
                        end=kv[s]-qlen+j+1
                        expect=-1
                        if end%ratio==0 and end>=ratio:
                            p,o=divmod(end-ratio,page)
                            if p<4:expect=tables[s][p]*page+o
                        require(r==expect,"rectangular route")
                        cases+=1
    # Corrupted live lengths, local coordinates and destination capacity.
    for kwargs in (
        dict(seq=-1),dict(seq=1),dict(local=-1),dict(local=1),dict(starts=[-1]),
        dict(starts=[1]),dict(lens=[2]),dict(kv=[0]),dict(kv=[0xffffffff]),
        dict(tables=[[-1]]),dict(tables=[[8]]),dict(key_rows=0)):
        values=dict(t=0,tokens=1,seq=0,local=0,starts=[0],lens=[1],kv=[4],
                    tables=[[0]],page=4,ratio=4,aux_rows=4,key_rows=1)
        values.update(kwargs)
        require(resolve_one(**values)==-1,"invalid page or layout admitted")
        cases+=1
    return cases

def claim_oracle():
    cases=0
    for n in range(1,6):
        capacity=1<<(max(2,2*n)-1).bit_length()
        for routes in itertools.product((-1,0,1,8,16,99),repeat=n):
            for order in (range(n),reversed(range(n))):
                table=[0]*capacity;mask=capacity-1;limit=17
                for i in order:
                    row=routes[i]
                    if not 0<=row<limit:continue
                    key=row+1;b=(key*2654435761)&mask
                    for _ in range(capacity):
                        if table[b]==0:
                            table[b]=(key<<32)|1;break
                        if table[b]>>32==key:
                            table[b]=(key<<32)|2;break
                        b=(b+1)&mask
                    else:raise ValueError("claim table unexpectedly full")
                admitted=[]
                for row in routes:
                    ok=False
                    if 0<=row<limit:
                        key=row+1;b=(key*2654435761)&mask
                        for _ in range(capacity):
                            entry=table[b]
                            if not entry:break
                            if entry>>32==key:
                                ok=(entry&0xffffffff)==1;break
                            b=(b+1)&mask
                    admitted.append(ok)
                counts=Counter(r for r in routes if 0<=r<limit)
                require(admitted==[counts[r]==1 for r in routes],"collision or duplicate claim")
                cases+=1
    return cases

def key_finalize(raw,cos,sin,weight,cast):
    ratio=len(raw)
    pooled=[cast(sum(row[d] for row in raw)/ratio) for d in range(128)]
    inv=1/math.sqrt(sum(x*x for x in pooled)/128+1e-6)
    v=[cast(x*inv*w) for x,w in zip(pooled,weight)]
    half_rot=len(cos)
    out=v.copy()
    for d in range(half_rot):
        out[d]=cast(v[d]*cos[d]-v[d+half_rot]*sin[d])
        out[d+half_rot]=cast(v[d+half_rot]*cos[d]+v[d]*sin[d])
    return out

def numeric_oracle():
    cases=0
    for cast,ratio,half_rot in itertools.product((half,bf16),(1,2,4,8),(0,4,32,64)):
        raw=[[cast(((t*17+d*13)%43-21)/16) for d in range(128)] for t in range(ratio)]
        cos=[cast(math.cos((d+1)/13)) for d in range(half_rot)]
        sin=[cast(math.sin((d+1)/13)) for d in range(half_rot)]
        weight=[f32(0.5+(d%17)/16) for d in range(128)]
        snapshot=copy.deepcopy(raw)
        got=key_finalize(raw,cos,sin,weight,cast)
        # Reconstruct the historical four-components-per-lane warp mapping.
        pooled=[[cast(sum(row[l*4+i] for row in raw)/ratio) for i in range(4)] for l in range(32)]
        flat=[x for lane in pooled for x in lane]
        inv=1/math.sqrt(sum(x*x for x in flat)/128+1e-6)
        v=[[cast(pooled[l][i]*inv*weight[l*4+i]) for i in range(4)] for l in range(32)]
        ref=[]
        for lane in range(32):
            for i in range(4):
                d=lane*4+i;value=v[lane][i]
                partner=v[(lane+(half_rot//4 if d<half_rot else -half_rot//4))%32][i]
                if d<half_rot:value=value*cos[d]-partner*sin[d]
                elif d<2*half_rot:value=value*cos[d-half_rot]+partner*sin[d-half_rot]
                ref.append(cast(value))
        require(got==ref and raw==snapshot,"QSA key math or destructive raw cache")
        cases+=1
        # A reopened compressed group must match a fresh prefill after replacing
        # a suffix; untouched raw rows remain in their original representation.
        for replace in range(1,ratio+1):
            replacement=[[cast(-x) for x in row] for row in raw[-replace:]]
            reopened=copy.deepcopy(raw);reopened[-replace:]=replacement
            fresh=raw[:-replace]+replacement
            require(key_finalize(reopened,cos,sin,weight,cast)==key_finalize(fresh,cos,sin,weight,cast)
                    and raw==snapshot,"rollback reopened group")
            cases+=1
    return cases

def oracle():
    return route_oracle()+claim_oracle()+numeric_oracle()

def self_test():
    rows=[dict(path=FAMILY,name=n,classification="local_cfg_excluded") for n in sorted(NAMES)]
    refs=[dict(site=FAMILY+":1",module="ffi",name=n,scope="library_source",guard=["cfg"]) for n in sorted(NAMES)]
    check_guards(rows,refs);valid=list(expected_rows(61).values());check_plan(valid,61)
    failures=0
    for r,q in ((rows[:-1],refs),(rows+rows[:1],refs),
                ([dict(rows[0],classification="review_legacy_candidate")]+rows[1:],refs),
                (rows,[dict(refs[0],guard=None)]+refs[1:])):
        try:check_guards(r,q)
        except ValueError:failures+=1
        else:raise AssertionError("invalid legacy fence admitted")
    for entry,index,field,value in (
        ("dkr_qsa_claim",1,"access","write"),
        ("dkr_qsa_resolve_rect",0,"dtype","i32"),
        ("dkr_qsa_resolve_ragged",2,"dtype","u32"),
        ("dkr_qsa_aux_write_bf16",3,"access","write"),
        ("dkr_qsa_finalize_f16",2,"dtype","f16"),
        ("dkr_qsa_finalize_bf16",4,"access","read")):
        bad=copy.deepcopy(valid);next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid QSA cache ABI admitted")
    bad=copy.deepcopy(valid);bad[-1]["block"]=[128,1,1]
    try:check_plan(bad,61)
    except ValueError:failures+=1
    else:raise AssertionError("invalid finalization geometry admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] fn old(){ffi::qwen4_qsa_finalize();}',{"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="qwen4_qsa_finalize"),"local fence fixture")
    print(f"DKR_R126_S9C3A1B3C_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root, qsa_read_closed=False, quant_macros_closed=False, hqq_bnb_closed=False, embedding_gather_closed=False, embedding_pack_closed=False, mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"]);check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    for check,n in ((utils_guards,17),(nonzero_guards,36),(glu_guards,14),(moe_guards,5),(hc_guards,5),(gate_guards,1),(state_guards,3)):
        require(check(r["extern_inventory"],r["qualified_ffi_inventory"])==n,"prior tranche drift")
    require(dflash_guards(r["extern_inventory"])==6,"DFlash tranche drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(not any(remaining_kind(x) is not None for x in remain),"group A residual")
    require(not quant_macros_closed or qsa_read_closed,"quant successor requires QSA closure")
    require(not hqq_bnb_closed or quant_macros_closed,"HQQ/BNB successor requires prior quant closure")
    require(not embedding_gather_closed or hqq_bnb_closed,"embedding successor requires HQQ/BNB closure")
    require(not embedding_pack_closed or embedding_gather_closed,"embedding packing successor requires gather closure")
    if embedding_pack_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/embedding/packing.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mistralrs_pack_embedding_rows" and
                closed[0]["classification"]=="module_cfg_excluded","embedding pack successor fence")
    require(not mapped_memory_closed or embedding_pack_closed,"mapped memory successor requires packing closure")
    if mapped_memory_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/cuda_memory.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mapped_memory_prefault" and
                closed[0]["classification"]=="module_cfg_excluded","mapped memory successor fence")
    require(not gptq_reconstruct_closed or mapped_memory_closed,"GPTQ reconstruction successor requires mapped memory closure")
    if gptq_reconstruct_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/gptq/ffi.rs" and x["name"] in ("reconstruct_exllama","reconstruct_gptq")]
        require(len(closed)==2 and {x["name"] for x in closed}=={"reconstruct_exllama","reconstruct_gptq"} and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"GPTQ reconstruction successor fences")
    require(not gptq_gemm_closed or gptq_reconstruct_closed,"GPTQ GEMM successor requires reconstruction closure")
    if gptq_gemm_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/gptq/ffi.rs" and x["name"] in ("gemm_half_q_half_cuda_part","gemm_half_q_half_alt")]
        require(len(closed)==2 and {x["name"] for x in closed}=={"gemm_half_q_half_cuda_part","gemm_half_q_half_alt"} and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"GPTQ direct GEMM successor fences")
    require(not marlin_repack_closed or gptq_gemm_closed,"Marlin repack successor requires GPTQ GEMM closure")
    if marlin_repack_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/gptq/marlin_ffi.rs" and x["name"] in ("gptq_marlin_repack","awq_marlin_repack")]
        require(len(closed)==2 and {x["name"] for x in closed}=={"gptq_marlin_repack","awq_marlin_repack"} and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Marlin repack successor fences")
    require(not marlin_gemm_closed or marlin_repack_closed,"Marlin GEMM successor requires repack closure")
    if marlin_gemm_closed:
        names=set(("marlin_gptq_4bit_f16","marlin_gptq_4bit_bf16","marlin_awq_4bit_f16","marlin_awq_4bit_bf16"))
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/gptq/marlin_ffi.rs" and x["name"] in names]
        require(len(closed)==4 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Marlin GEMM successor fences")
    require(not dense_lora_closed or marlin_gemm_closed,"Dense LoRA successor requires Marlin closure")
    if dense_lora_closed:
        path="mistralrs-quant/src/lora/dynamic/cuda_ffi.rs"
        closed=[x for x in r["extern_inventory"] if x["path"]==path]
        require(len(closed)==2 and {x["name"] for x in closed}=={"launch_dynamic_lora_f16","launch_dynamic_lora_bf16"} and
                all(x["classification"]=="module_cfg_excluded" for x in closed) and path in r["module_exclusions"],"Dense LoRA successor fence")
    require(not routed_metadata_closed or dense_lora_closed,"Routed metadata successor requires dense closure")
    if routed_metadata_closed:
        names={"routed_lora_metadata_workspace_size","launch_routed_lora_build_metadata"}
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/lora/dynamic/moe_cuda_ffi.rs" and x["name"] in names]
        require(len(closed)==2 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Routed metadata successor fences")
    require(not routed_simt_closed or routed_metadata_closed,"Routed SIMT successor requires metadata closure")
    if routed_simt_closed:
        names={f"launch_routed_lora_{op}_{dt}" for op in ("direct","grouped_shrink","grouped_expand") for dt in ("f32","f16","bf16")}
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/lora/dynamic/moe_cuda_ffi.rs" and x["name"] in names]
        require(len(closed)==9 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Routed SIMT successor fences")
    require(not routed_wmma_closed or routed_simt_closed,"Routed WMMA successor requires SIMT closure")
    if routed_wmma_closed:
        names={"launch_routed_lora_grouped_wmma_f16","launch_routed_lora_grouped_wmma_bf16"}
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/lora/dynamic/moe_cuda_ffi.rs" and x["name"] in names]
        require(len(closed)==2 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Routed WMMA successor fences")
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28 if embedding_pack_closed else 29 if embedding_gather_closed else (30 if hqq_bnb_closed else (49 if quant_macros_closed else (51 if qsa_read_closed else 53)))
    if embedding_gather_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]=="mistralrs-quant/src/embedding/cuda.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mistralrs_gather_rows" and
                closed[0]["classification"]=="module_cfg_excluded","embedding gather successor fence")
    if hqq_bnb_closed:
        paths={"mistralrs-quant/src/hqq/ffi.rs":5,"mistralrs-quant/src/hqq/bitpack_ffi.rs":5,"mistralrs-quant/src/bitsandbytes/ffi.rs":9}
        closed=[x for x in r["extern_inventory"] if x["path"] in paths]
        require(len(closed)==19 and all(sum(x["path"]==p for x in closed)==n for p,n in paths.items()) and
                all(x["classification"]=="module_cfg_excluded" for x in closed),"HQQ/BNB successor fences")
    if quant_macros_closed:
        paths={"mistralrs-quant/src/afq/ffi.rs","mistralrs-quant/src/mxfp8/cuda.rs"}
        closed=[x for x in r["extern_inventory"] if x["path"] in paths and x["kind"]=="macro_block"]
        require(len(closed)==2 and {x["path"] for x in closed}==paths and
                all(x["classification"]=="module_cfg_excluded" for x in closed),"quant successor macro fences")
    expected_residual=set() if qsa_read_closed else RESIDUAL
    require(len(remain)==r["review_candidates"]==expected_review,"workspace residual partition")
    core=[x for x in remain if x["path"].startswith(CORE)]
    require(len(core)==len(expected_residual) and all(x["path"]==FAMILY for x in core)
            and {x["name"] for x in core}==expected_residual,"QSA residual partition")
    if qsa_read_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==FAMILY and x["name"] in RESIDUAL]
        require(len(closed)==2 and {x["name"] for x in closed}==RESIDUAL and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"successor declaration fences")
        refs=[x for x in r["qualified_ffi_inventory"] if x["module"]=="ffi" and x["name"] in RESIDUAL
              and x["site"].startswith("mistralrs-core/") and x["scope"]=="library_source"]
        require(len(refs)==2 and {x["name"] for x in refs}==RESIDUAL and
                all(x["guard"] and x["site"].startswith(FAMILY+":") for x in refs),"successor call fences")
    require(len(BLOCK_GAP)==6,"unsupported FP8 ledger drift")
    package=root/"kernel-packages/cuda/qwen4-qsa-cache";build=module(package/"build.py")
    old=[(module(root/"kernel-packages/cuda"/name/"build.py"),check)
         for name,check in (("quant-utils",utils_plan),("nonzero",nonzero_plan),("fused-glu",glu_plan),
                            ("quant-moe",moe_plan),("dflash-context",dflash_plan),("hyper-connection",hc_plan),
                            ("qwen4-ple-gate",gate_plan),("qwen4-ple-state",state_plan))]
    source=(package/"qsa_cache.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        for producer,check in old:check(producer.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==7 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "qwen4-qsa-cache", source: "qsa_cache.cu", fast_math: false }')==1
            and 'pkg.name == "qwen4-qsa-cache"' in builder,"Cudaforge registration")
    ops=(root/FAMILY).read_text()
    require(ops.count("super::qwen4_qsa_cache_dynamic::aux_write(")==1 and
            ops.count("super::qwen4_qsa_cache_dynamic::finalize(")==1,"strict QSA dispatch")
    mod=(root/CORE/"mod.rs").read_text()
    require('#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\nmod qwen4_qsa_cache_dynamic;' in mod,"strict module gate")
    typed=(root/CORE/"qwen4_qsa_cache_dynamic.rs").read_text().split("#[cfg(test)]",1)[0]
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","l.start_offset()","cu_ctx()",
                   "as_cuda_slice_mut::<$ty>()?","device_ptr_mut(&stream)","Access::ReadWrite",
                   "impl InplaceOp3 for Update","dst.inplace_op3","dev.alloc_zeros::<i64>(n)",
                   "checked_next_power_of_two()","Tensor::cat(&[raw,cos,sin],1)","page%ratio!=0",
                   "MAX_TENSOR_BYTES","add(offset,n)?>len","Op::ResolveRagged","Op::ResolveRect",
                   "update(a.block_keys,a.aux,&routes"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed
            and "extern " not in typed,"unexpected legacy or host synchronization")
    for marker in ("atomicCAS(table+b,0ull,first)","atomicCAS(table+b,first,duplicate)",
                   "i<capacity","kv[s]>0x7fffffffu","offset+ratio>page_size",
                   "ratio>uint64_t(aux_rows)-first","first/ratio>=key_rows",
                   "!unique(claims,slot,capacity)","!unique(claims,first,capacity)",
                   "v[i]=f(cast<T>(v[i]/float(ratio)))","v[i]=f(cast<T>(v[i]*inv*weight",
                   "const T *cs=aux+uint64_t(first)*width+128","dst[d]=cast<T>(out)"):
        require(marker in source,"QSA cache kernel marker "+marker)
    require("<<<" not in source and "cudaStream_t" not in source,"static launcher reintroduced")
    return dict(schema="dkr.r126.s9c3a1b3c.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
                guarded=2,guarded_qualified_refs=hits,group_a_remaining=0,group_b_remaining=len(expected_residual),review_remaining=expected_review,
                remaining_families=r["review_families"],remaining_qwen4_symbols=sorted(expected_residual),
                explicit_unsupported_previous=6,unsupported_symbols=sorted(BLOCK_GAP),
                plans=plans,profiles_added=7,images_added=1,projected_master_logical=4384,projected_master_physical_upper=561,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                candle_inplace_write_lock=True,paged_bounds=True,duplicate_destination_writes=False,
                scratch_scales_with_tokens=True,raw_aux_preserved=True,reopen_oracle=True,
                qsa_cache_migrated=True,qsa_attention_migrated=qsa_read_closed,compilation=False,link_qualified=False,
                numeric_qualified=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=Path.cwd())
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    for name in r["remaining_qwen4_symbols"]:
        print(f"DKR_R126_S9C3A1B3C_REMAIN symbol={name}")
    print(f"DKR_R126_S9C3A1B3C_SOURCE=TRANCHE_COMPLETE guarded=2 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=0 group_b_remaining=2 review_remaining=53 profiles_added=7 images_added=1 candle_inplace_write_lock=true paged_bounds=true duplicate_destination_writes=false scratch_scales_with_tokens=true raw_aux_preserved=true qsa_cache_migrated=true qsa_attention_migrated=false explicit_unsupported=6 projected_master_logical=4384 projected_master_physical=561 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
