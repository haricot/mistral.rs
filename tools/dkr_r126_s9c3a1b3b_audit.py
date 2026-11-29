#!/usr/bin/env python3
"""Cumulative source gate for PLE hash/history/convolution, including mutation ABI."""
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

CORE="mistralrs-core/src/cuda/"
FAMILY=CORE+"qwen4_exp.rs"
NAMES={"qwen4_ple_hash","qwen4_ple_hist_update","qwen4_ple_conv"}
RESIDUAL={"qwen4_qsa_aux_write","qwen4_qsa_finalize","qwen4_qsa_select","qwen4_qsa_attention"}
PAD=0xffffffff
MASK=(1<<64)-1

def check_guards(rows,refs):
    selected=[r for r in rows if r["path"]==FAMILY and r["name"] in NAMES]
    require(len(selected)==3 and {r["name"] for r in selected}==NAMES,"PLE state declaration inventory drift")
    require(all(r["classification"]=="local_cfg_excluded" for r in selected),"PLE state legacy declaration fence")
    hits=[q for q in refs if q["site"].startswith("mistralrs-core/") and q["module"]=="ffi"
          and q["name"] in NAMES and q["scope"]=="library_source"]
    require(len(hits)==3 and {q["name"] for q in hits}==NAMES,"PLE state legacy call inventory drift")
    require(all(q["site"].startswith(FAMILY+":") and q["guard"] for q in hits),"PLE state legacy call fence")
    return len(hits)

def expected_rows(cc):
    def t(n,dt,a="read"):return dict(kind="tensor",name=n,dtype=dt,rank=1,access=a)
    def s(n):return dict(kind="scalar",name=n,dtype="u32")
    rows={}
    def add(op,args,block):
        entry="dkr_qwen4_ple_"+op.replace(".","_")
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation="qwen4.ple."+op+".v1",implementation_id="cuda."+entry+".v1",
            entry=entry,artifact="ple_state.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[block,1,1],shared_mem_bytes=0,arguments=args)
    for mode in ("rect","ragged"):
        meta=[t("meta","u32")]
        full=meta+([t("seq","i32"),t("local","i32")] if mode=="ragged" else [])
        common=[s(n) for n in ("tokens_n","seqs","qlen","pool")]
        add("hash."+mode,[t("tokens","u32"),t("history","f32"),t("params","i64")]+full+
            [t("out","i64","write")]+common+[s(n) for n in ("hist_len","ngram","hpn","heads","eos")],128)
        add("history."+mode,[t("tokens","u32")]+meta+[t("history","f32","read_write")]+common+[s("hist_len")],64)
        for dt in ("f16","bf16","f32"):
            source=[t(n,dt) for n in ("normed","gated","residual","weight")]
            tail=full+[t("out",dt,"write")]+common+[s(n) for n in ("channels","kernel","dilation","state_len")]
            add("conv."+mode+"."+dt,source+[t("state",dt)]+tail,256)
            add("conv.stateless."+mode+"."+dt,source+tail,256)
            add("conv.update."+mode+"."+dt,[t("normed",dt)]+meta+[t("state",dt,"read_write")]+
                common+[s("channels"),s("state_len")],256)
    return rows

def check_plan(rows,cc):
    require(len(rows)==22 and {r["entry"]:r for r in rows}==expected_rows(cc),"PLE state exact plan mismatch")

def contexts(tokens,old,t,n,eos):
    result=[tokens[t]]
    cut=False
    for s in range(1,n):
        j=t-s
        v=tokens[j] if j>=0 else old[len(old)+j] if len(old)+j>=0 else None
        cut=cut or v is None or v==eos
        result.append(eos if cut else v)
    return result

def hash_oracle():
    cases=0
    # Compare incremental XOR against historical recomputation for every n-gram.
    # Multipliers deliberately overflow U64 and have their signed high bit set.
    multipliers=[0x8000000000000001,0xffffffffffffffff,7,0xdeadbeef12345678,13,17,19,23]
    eos=9
    for tokens in itertools.product((0,2,9),repeat=4):
        for old in ((None,None),(1,None),(9,2),(4,9),(3,4)):
            for n in (2,3,8):
                for t in range(len(tokens)):
                    c=contexts(tokens,old,t,n,eos)
                    prefix=(c[0]*multipliers[0])&MASK
                    actual=[]
                    for length in range(2,n+1):
                        prefix^=(c[length-1]*multipliers[length-1])&MASK
                        for h in range(2):
                            v=11+2*h+length;off=(length-2)*64+h*17
                            actual.append(prefix%v+off)
                    ref=[]
                    for length in range(2,n+1):
                        mixed=0
                        for x,m in zip(c[:length],multipliers):mixed^=(x*m)&MASK
                        ref.extend(mixed%(11+2*h+length)+(length-2)*64+h*17 for h in range(2))
                    require(actual==ref,"hash overflow or n-gram prefix")
                    cases+=1
    return cases

def update_oracle():
    cases=0
    for slots in itertools.product((0,1,PAD,3),repeat=3):
        for lengths in ((0,0,0),(1,2,3),(3,1,0),(0,5,1)):
            for state_len in (1,2,8,16):
                old=[[100*s+j for j in range(state_len)] for s in range(2)]
                current=[row.copy() for row in old]
                streams=[[1000*s+i for i in range(n)] for s,n in enumerate(lengths)]
                for s in reversed(range(3)): # legal arbitrary CTA schedule
                    slot=slots[s];n=lengths[s]
                    if slot>=2 or slots.count(slot)!=1 or not n:continue
                    current[slot]=[old[slot][n+i] if n+i<state_len else streams[s][n+i-state_len]
                                   for i in range(state_len)]
                ref=[]
                for slot in range(2):
                    owners=[s for s,x in enumerate(slots) if x==slot]
                    ref.append((old[slot]+streams[owners[0]])[-state_len:] if len(owners)==1 else old[slot])
                require(current==ref,"history/state update or duplicate slot guard")
                cases+=1
    return cases

def conv_oracle():
    cases=0
    # Chunk partitioning must not affect causal convolution or final history.
    for cast,channels,kernel,dilation,parts in itertools.product(
        (half,bf16,f32),(1,3),(1,2,4),(1,2,4),((9,),(1,3,5),(2,0,2,5),(1,)*9)):
        state_len=(kernel-1)*dilation
        x=[[cast(((t*13+c*7)%29-14)/8) for c in range(channels)] for t in range(9)]
        w=[[cast(((c*7+k*5)%13-6)/8) for k in range(kernel)] for c in range(channels)]
        state=[[0.]*state_len for _ in range(channels)]
        actual=[];base=0
        for n in parts:
            chunk=x[base:base+n]
            for t in range(n):
                row=[]
                for c in range(channels):
                    acc=0.
                    for k in range(kernel):
                        j=t-(kernel-1-k)*dilation
                        v=chunk[j][c] if j>=0 else state[c][state_len+j] if state_len+j>=0 else 0.
                        acc+=w[c][k]*v
                    row.append(cast(acc/(1+math.exp(-acc))))
                actual.append(row)
            if state_len:
                state=[(state[c]+[v[c] for v in chunk])[-state_len:] for c in range(channels)]
            base+=n
        ref=[]
        for t in range(9):
            row=[]
            for c in range(channels):
                acc=sum(w[c][k]*x[t-(kernel-1-k)*dilation][c]
                        for k in range(kernel) if t-(kernel-1-k)*dilation>=0)
                row.append(cast(acc/(1+math.exp(-acc))))
            ref.append(row)
        require(actual==ref,"causal conv partition dependence")
        for c in range(channels):
            want=([0.]*state_len+[v[c] for v in x])[-state_len:] if state_len else []
            require(state[c]==want,"conv history partition dependence")
        cases+=1
    return cases

def layout_oracle():
    cases=0
    # Rectangular equivalence and ragged token/padding consistency.
    for seqs,q in itertools.product(range(1,5),range(1,5)):
        for t in range(seqs*q):
            s,l=divmod(t,q)
            require(s*q+l==t and 0<=l<q,"rectangular map")
            cases+=1
    for a,b,gap in itertools.product(range(4),range(4),range(3)):
        starts=[0,a+gap];lens=[a,b];total=a+gap+b+1
        seq=[-1]*total;local=[-1]*total
        for s,(start,n) in enumerate(zip(starts,lens)):
            for j in range(n):seq[start+j]=s;local[start+j]=j
        for t in range(total):
            valid=0<=seq[t]<2 and 0<=local[t]<lens[seq[t]] and starts[seq[t]]+local[t]==t
            want=any(start<=t<start+n for start,n in zip(starts,lens))
            require(valid==want,"ragged bounds/padding")
            cases+=1
    return cases

def oracle():
    return hash_oracle()+update_oracle()+conv_oracle()+layout_oracle()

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
        ("dkr_qwen4_ple_hash_rect",2,"dtype","u32"),
        ("dkr_qwen4_ple_history_ragged",2,"access","write"),
        ("dkr_qwen4_ple_conv_update_rect_bf16",2,"access","read"),
        ("dkr_qwen4_ple_conv_ragged_f32",6,"dtype","u32"),
        ("dkr_qwen4_ple_conv_stateless_rect_f16",4,"rank",2)):
        bad=copy.deepcopy(valid);next(r for r in bad if r["entry"]==entry)["arguments"][index][field]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid PLE state ABI admitted")
    bad=copy.deepcopy(valid);bad[0]["block"]=[256,1,1]
    try:check_plan(bad,61)
    except ValueError:failures+=1
    else:raise AssertionError("invalid geometry admitted")
    r=Rust("fixture.rs",'#[cfg(not(feature="strict"))] fn old(){ffi::qwen4_ple_conv();}',{"strict"},{"strict"})
    require(any(r.guard(i) for i,t in enumerate(r.ts) if t=="qwen4_ple_conv"),"local fence fixture")
    print(f"DKR_R126_S9C3A1B3B_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root):
    r=inventory(root)
    require(r["previous_inventory_closed"]==60 and r["previous_inventory_residual"]==0,"prior closure")
    require(sum(r["extern_counts"].values())==491,"baseline extern inventory drift")
    require(r["projected_master_logical"]==4268 and r["projected_master_physical_upper"]==552,"base budget")
    prior=check_closed(r["extern_inventory"],r["qualified_ffi_inventory"]);check_routes(root)
    require(sum(x["declarations"] for x in prior.values())==32,"first tranche drift")
    for check,n in ((utils_guards,17),(nonzero_guards,36),(glu_guards,14),(moe_guards,5),(hc_guards,5),(gate_guards,1)):
        require(check(r["extern_inventory"],r["qualified_ffi_inventory"])==n,"prior tranche drift")
    require(dflash_guards(r["extern_inventory"])==6,"DFlash tranche drift")
    hits=check_guards(r["extern_inventory"],r["qualified_ffi_inventory"])
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(not any(remaining_kind(x) is not None for x in remain),"group A residual")
    require(len(remain)==r["review_candidates"]==55,"workspace residual partition")
    core=[x for x in remain if x["path"].startswith(CORE)]
    require(len(core)==4 and all(x["path"]==FAMILY for x in core)
            and {x["name"] for x in core}==RESIDUAL,"QSA residual partition")
    require(len(BLOCK_GAP)==6,"unsupported FP8 ledger drift")
    package=root/"kernel-packages/cuda/qwen4-ple-state";build=module(package/"build.py")
    old=[(module(root/"kernel-packages/cuda"/name/"build.py"),check)
         for name,check in (("quant-utils",utils_plan),("nonzero",nonzero_plan),("fused-glu",glu_plan),
                            ("quant-moe",moe_plan),("dflash-context",dflash_plan),("hyper-connection",hc_plan),
                            ("qwen4-ple-gate",gate_plan))]
    source=(package/"ple_state.cu").read_text()
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(',source)
    plans={}
    for cc in (61,80):
        for producer,check in old:check(producer.plan(cc),cc)
        rows=build.plan(cc);check_plan(rows,cc)
        require(len(entries)==22 and set(entries)==set(expected_rows(cc)),"CUDA entry inventory")
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "qwen4-ple-state", source: "ple_state.cu", fast_math: false }')==1
            and 'pkg.name == "qwen4-ple-state"' in builder,"Cudaforge registration")
    ops=(root/FAMILY).read_text()
    require(ops.count("super::qwen4_ple_state_dynamic::hash(")==1 and
            ops.count("super::qwen4_ple_state_dynamic::conv(")==1,"strict PLE dispatch")
    mod=(root/CORE/"mod.rs").read_text()
    require('#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\nmod qwen4_ple_state_dynamic;' in mod,"strict module gate")
    model=(root/"mistralrs-core/src/vision_models/qwen4_exp/ple.rs").read_text()
    require("PleHashDeviceParams::new(&hash.ffi()?,&device)?" in model,"hash parameter upload not owned by layer")
    typed=(root/CORE/"qwen4_ple_state_dynamic.rs").read_text().split("#[cfg(test)]",1)[0]
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","prevalidate_launch_with_default_shared",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","l.start_offset()","cu_ctx()",
                   "as_cuda_slice_mut::<$ty>()?","device_ptr_mut(&stream)","Access::ReadWrite",
                   "impl InplaceOp3 for Update","hist.inplace_op3","a.state_pool.inplace_op3",
                   "Tensor::cat(&[slots,&start,&len],0)","else{slots.clone()}","Op::ConvStateless",
                   "MAX_TENSOR_BYTES","add(offset,n)?>len","o.checked_add(v-1)"):
        require(marker in typed,"typed adapter marker "+marker)
    require("ffi::" not in typed and "clone_dtoh(" not in typed and ".synchronize(" not in typed
            and "extern " not in typed,"unexpected legacy or host synchronization")
    for marker in ("local<n&&a+local==t","slot!=PAD&&slot<l.pool","l.meta[i]==slot",
                   "uint64_t(params[n-1])","mixed%v","ctx[s]=cut?eos:tok",
                   "float next[MAX_NGRAM]","float next[MAX_STATE]","fmaf(f(weight",
                   "acc*(1.f/(1.f+__expf(-acc)))","if(!valid)return;"):
        require(marker in source,"PLE state kernel marker "+marker)
    require("<<<" not in source and "cudaStream_t" not in source,"static launcher reintroduced")
    return dict(schema="dkr.r126.s9c3a1b3b.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
                guarded=3,guarded_qualified_refs=hits,group_a_remaining=0,group_b_remaining=4,review_remaining=55,
                remaining_families=r["review_families"],remaining_qwen4_symbols=sorted(RESIDUAL),
                explicit_unsupported_previous=6,unsupported_symbols=sorted(BLOCK_GAP),
                plans=plans,profiles_added=22,images_added=1,projected_master_logical=4377,projected_master_physical_upper=560,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                candle_inplace_write_lock=True,hash_u64_arithmetic=True,hash_params_resident=True,
                rectangular_metadata_upload=False,ragged_packing=True,duplicate_slot_writes=False,
                stateful_ple_migrated=True,qsa_migrated=False,compilation=False,link_qualified=False,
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
        print(f"DKR_R126_S9C3A1B3B_REMAIN symbol={name}")
    print(f"DKR_R126_S9C3A1B3B_SOURCE=TRANCHE_COMPLETE guarded=3 guarded_refs={r['guarded_qualified_refs']} group_a_remaining=0 group_b_remaining=4 review_remaining=55 profiles_added=22 images_added=1 candle_inplace_write_lock=true hash_u64_arithmetic=true hash_params_resident=true rectangular_metadata_upload=false ragged_packing=true duplicate_slot_writes=false stateful_ple_migrated=true qsa_migrated=false explicit_unsupported=6 projected_master_logical=4377 projected_master_physical=560 compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
