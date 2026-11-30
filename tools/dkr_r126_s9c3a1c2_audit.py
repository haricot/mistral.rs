#!/usr/bin/env python3
"""S9C.3A.1C.2: cumulative strict MXFP8/AFQ source gate and CPU oracle.
No compiler or GPU; exact ABI/source checks are not numerical qualification.
"""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import random
import re
import struct
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c1_audit import audit as previous, macro_inventory
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
A="kernel-packages/cuda/afq-dense"
M="kernel-packages/cuda/mxfp8-dense"
DT=("f32","f16","bf16")
WIDTHS=(2,3,4,6,8)
GROUPS=(32,64,128)
AFQ_W="afq_u32_le_bitstream.v1"
AFQ_S="afq_group_scale.v1"
AFQ_B="afq_group_bias.v1"
MX_W="mxfp8_e4m3_group32.v1"
MX_S="mxfp8_e8m0_group32.v1"

def expected(family,cc):
    rows={}
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    def u(names):return [dict(kind="scalar",name=n,dtype="u32") for n in names.split()]
    def add(op,dt,block,args):
        entry=f"dkr_{family}_{op}_{dt}"
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation=f"quant.{family}.{op}.{dt}.v1",implementation_id=f"cuda.{entry}.v1",
            entry=entry,artifact=f"{family}_dense.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=block,shared_mem_bytes=0,arguments=args)
    for dt in DT:
        x=t("input",dt);y=t("output",dt,"write")
        if family=="afq":
            w=t("weight","u32",repr=AFQ_W);s=t("scales",dt,repr=AFQ_S);b=t("biases",dt,repr=AFQ_B)
            add("dequant",dt,[256,1,1],[w,s,b,y]+u("rows cols bits group"))
            add("quant",dt,[256,1,1],[x,t("weight","u32","read_write",AFQ_W),
                t("scales",dt,"write",AFQ_S),t("biases",dt,"write",AFQ_B)]+u("rows cols bits group"))
            for op,block in (("qmv",[256,1,1]),("qmm",[32,32,1])):
                add(op,dt,block,[x,w,s,b,y]+u("m n k bits group"))
            add("routed",dt,[256,1,1],[x,w,s,b,t("ids","u32"),y]+u("tokens topk input_routes experts n k bits group"))
        else:
            require(family=="mxfp8","unexpected family")
            w=t("weight","fp8_e4m3",repr=MX_W);s=t("scales","u8",repr=MX_S)
            add("quantize",dt,[128,1,1],[x,y]+u("elements"))
            add("packed",dt,[128,1,1],[x,t("output","fp8_e4m3","write",MX_W),t("scales","u8","write",MX_S)]+u("elements"))
            add("dequantize",dt,[128,1,1],[w,s,y]+u("elements"))
            for op,block in (("dense",[128,1,1]),("vector4",[256,1,1]),("vector8",[256,1,1])):
                add(op,dt,block,[x,w,s,y]+u("m n k"))
            if cc>=80 and dt!="f32":add("wmma",dt,[128,1,1],[x,w,s,y]+u("m n k"))
    return rows

def check_plan(rows,family,cc):
    want=expected(family,cc)
    require(len(rows)==len(want) and {r["entry"]:r for r in rows}==want,"exact quant manifest matrix drift")

def check_cuda(source,family,cc):
    # WMMA entries are removed below SM80 at preprocessing, not stubbed.
    if cc<80:
        source=re.sub(r'#if __CUDA_ARCH__ >= 800\nextern "C" __global__ void dkr_mxfp8_wmma_[\s\S]*?\n#endif\n',"",source)
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"unparsed native parameter "+a)
            const,ty,ptr,n=m.groups()
            dt={"float":"f32","__half":"f16","__nv_bfloat16":"bf16","uint32_t":"u32","uint8_t":"u8"}[ty]
            if family=="mxfp8" and ptr and dt=="u8" and n in ("weight","output"):dt="fp8_e4m3"
            access="read" if const else "write"
            if family=="afq" and "_quant_" in name and n=="weight":access="read_write"
            found.append((n,dt,access if ptr else None))
        entries[name]=found
    want={n:[(a["name"],a["dtype"],a.get("access")) for a in row["arguments"]] for n,row in expected(family,cc).items()}
    require(entries==want,"named CUDA ABI matrix drift")
    require("<<<" not in source and "cudaStream_t" not in source and "cudaMemset" not in source,"legacy host launcher reintroduced")

def pack(codes,bits):
    words=[0]*(len(codes)*bits//32)
    for i,code in enumerate(codes):
        off=i*bits;word=off//32;shift=off%32
        words[word]|=(code<<shift)&0xffffffff
        if shift+bits>32:words[word+1]|=code>>(32-shift)
    return words

def unpack(words,bits,i):
    off=i*bits;shift=off%32;word=off//32
    v=words[word]>>shift
    if shift+bits>32:v|=words[word+1]<<(32-shift)
    return v&((1<<bits)-1)

def round_away(x):return math.floor(x+0.5) if x>=0 else math.ceil(x-0.5)
def afq_quant(xs,bits):
    lo=min(xs);hi=max(xs);levels=(1<<bits)-1;span=hi-lo
    if bits in (3,6):
        scale=1. if abs(span)<1e-12 else span/levels
        codes=[max(0,min(levels,round_away((x-lo)/scale))) for x in xs]
    else:
        span=max(span,1e-7);scale=span/levels
        codes=[max(0,min(levels,round_away((x-lo)*(levels/span)))) for x in xs]
    return pack(codes,bits),scale,lo

def f32(v):return struct.unpack("<f",struct.pack("<f",v))[0]
def mx_exp(v):
    bits=struct.unpack("<I",struct.pack("<f",max(abs(v),2.**-126)))[0]
    return min(127,max(-127,(bits>>23)-135+int((bits&0x7fffff)>0x600000)))
def e4m3(b):
    exponent=(b>>3)&15;mantissa=b&7
    if exponent==15 and mantissa==7:return math.nan
    v=math.ldexp(mantissa/8.,-6) if exponent==0 else math.ldexp(1.+mantissa/8.,exponent-7)
    return -v if b&128 else v
def e8m0(b):return math.nan if b==255 else math.ldexp(1.,b-127)

def oracle():
    rng=random.Random(126312);cases=0
    for bits,group in itertools.product(WIDTHS,GROUPS):
        for rows in (1,2,7):
            for mode in ("random","max","alternating","zero"):
                mask=(1<<bits)-1;n=rows*group
                codes=[rng.randrange(mask+1) if mode=="random" else mask if mode=="max" else
                    mask*(i%2) if mode=="alternating" else 0 for i in range(n)]
                words=pack(codes,bits)
                ref=sum(v<<(i*bits) for i,v in enumerate(codes)).to_bytes(n*bits//8,"little")
                require(b"".join(w.to_bytes(4,"little") for w in words)==ref,"AFQ packed word/byte stream parity")
                require([unpack(words,bits,i) for i in range(n)]==codes,"AFQ cross-word decoding")
                cases+=1
        for xs in ([1.25]*group,[0.]*group,[float(i-group//2) for i in range(group)],
                   [rng.uniform(-4,4) for _ in range(group)]):
            words,scale,bias=afq_quant(xs,bits)
            require(scale>0 and bias==min(xs),"AFQ group constants")
            recon=[unpack(words,bits,i)*scale+bias for i in range(group)]
            require(max(abs(x-y) for x,y in zip(xs,recon))<=scale/2+1e-12,"AFQ affine error bound")
            if bits in (3,6) and max(xs)==min(xs):require(scale==1.,"AFQ historical constant rule")
            cases+=1
        # Direct routed projection vs independent dense affine reference.
        experts=3;n=5;k=group
        codes=[rng.randrange(1<<bits) for _ in range(experts*n*k)]
        words=pack(codes,bits);sc=[rng.uniform(.1,.9) for _ in range(experts*n)];bs=[rng.uniform(-1,1) for _ in sc]
        for expert in (0,1,2,3,0xffffffff):
            x=[rng.uniform(-1,1) for _ in range(k)]
            got=[];ref=[]
            for col in range(n):
                base=(expert*n+col)*k
                if expert>=experts:got.append(0.);ref.append(0.);continue
                g=expert*n+col
                got.append(sum(x[d]*(unpack(words,bits,base+d)*sc[g]+bs[g]) for d in range(k)))
                dense=[c*sc[g]+bs[g] for c in codes[base:base+k]]
                ref.append(sum(a*b for a,b in zip(x,dense)))
            require(got==ref,"AFQ routed address or bounds");cases+=1
    # E8M0 scale boundary around exact 448*2^e (including adjacent f32).
    for exponent in range(-120,120):
        boundary=f32(math.ldexp(448.,exponent))
        if not math.isfinite(boundary):continue
        word=struct.unpack("<I",struct.pack("<f",boundary))[0]
        for delta in (-1,0,1):
            value=struct.unpack("<f",struct.pack("<I",word+delta))[0]
            ref=next((e for e in range(-127,128) if max(value,2.**-126)<=math.ldexp(448.,e)),127)
            require(mx_exp(value)==ref,"MXFP8 448 boundary")
            cases+=1
    for b in range(256):
        v=e4m3(b)
        for s in (0,1,126,127,128,254,255):
            if b in (127,255) or s==255:require(math.isnan(v*e8m0(s)),"OCP NaN")
            else:
                scale=e8m0(s);require(scale>0 and (v==0 or math.copysign(1,v*scale)==math.copysign(1,v)),"MXFP8 scale/sign")
            cases+=1
    require(e4m3(126)==448. and e8m0(0)==2.**-127,"MXFP8 endpoint")
    return cases

def self_test():
    failures=0
    for fam,cc in itertools.product(("afq","mxfp8"),(61,80)):
        rows=list(expected(fam,cc).values());check_plan(rows,fam,cc)
        bads=[rows[:-1],rows+[rows[0]],list(expected(fam,80 if cc==61 else 61).values())]
        for key,value in (("dtype","i32"),("access","write"),("representation","wrong.v1")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=value;bads.append(bad)
        for bad in bads:
            try:check_plan(bad,fam,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid profile admitted")
    print(f"DKR_R126_S9C3A1C2_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,hqq_bnb_closed=False,embedding_gather_closed=False, embedding_pack_closed=False, mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,quant_macros_closed=True,hqq_bnb_closed=hqq_bnb_closed,embedding_gather_closed=embedding_gather_closed,embedding_pack_closed=embedding_pack_closed,mapped_memory_closed=mapped_memory_closed,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28 if embedding_pack_closed else 29 if embedding_gather_closed else (30 if hqq_bnb_closed else 49)
    require(prior["review_remaining"]==expected_review and prior["custom_records_remaining"]==expected_review-2,"residual closure partition")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"source inventory drift")
    macro=macro_inventory(root)
    afq_refs=[x for x in r["qualified_ffi_inventory"] if x["name"].startswith("afq_") and x["module"]=="ffi" and x["scope"]=="library_source"]
    expected_refs={n for n in macro["afq"] if not n.startswith("afq_qmm_")}
    require(len(afq_refs)==117 and {x["name"] for x in afq_refs}==expected_refs and
        all(x["site"].startswith(Q+"afq/ops.rs:") and x["guard"] for x in afq_refs),"AFQ qualified legacy call fences")
    require(Q+"mxfp8/cuda.rs" in r["module_exclusions"] and Q+"afq/ffi.rs" in r["module_exclusions"],"legacy module fence evidence")
    plans={}
    for family,pkg in (("afq",A),("mxfp8",M)):
        builder=module(root/pkg/"build.py")
        source=(root/pkg/(family+"_dense.cu")).read_text()
        for cc in (61,80):
            rows=builder.plan(cc);check_plan(rows,family,cc);check_cuda(source,family,cc)
            plans[f"{family}.sm{cc}"]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
                requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    afq=(root/A/"afq_dense.cu").read_text();mx=(root/M/"mxfp8_dense.cu").read_text()
    for marker in ("afq_quantize_cross_word","fabsf(range)<1e-12f?1.0f","shift+bits>32",
                   "atomicOr(dst+offset/32+1","expert>=experts","switch(bits)","switch(group)",
                   "extract_3bit(reinterpret_cast<const uint8_t*>","extract_6bit(reinterpret_cast<const uint8_t*>"):
        require(marker in afq,"AFQ device marker "+marker)
    require(mx.count('#if __CUDA_ARCH__ >= 800\nextern "C" __global__ void dkr_mxfp8_wmma_')==2 and
            "kFp8MaxMantissa" in mx and "e8m0_to_float_ocp" in mx,"MXFP8 native capability/scale contract")
    b=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    for p,s in (("afq-dense","afq_dense.cu"),("mxfp8-dense","mxfp8_dense.cu")):
        require(b.count(f'Package {{ name: "{p}", source: "{s}", fast_math: false }}')==1,"Cudaforge registration")
    require("mistralrs-quant/kernels/afq/afq_utils.cuh" in b and "mistralrs-quant/kernels/common/fp_codecs.cuh" in b,"Cudaforge header fingerprint")
    h=(root/Q/"typed_quant_launch.rs").read_text()
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","LaunchPlanCache<Key,PrevalidatedLaunchPlan>",
                   "prevalidate_launch_with_default_shared","l.start_offset()","cu_ctx()","device_ptr_mut(&stream)",
                   "MAX_TENSOR_BYTES","dev.alloc_zeros::<u32>(n)","Access::ReadWrite","drop(out_guards)","drop(guards)",
                   'p%4!=0'):
        require(marker in h,"typed launch marker "+marker)
    ar=(root/Q/"afq/dynamic.rs").read_text();mr=(root/Q/"mxfp8/cuda_dynamic.rs").read_text()
    require(all(x not in h+ar+mr for x in ("ffi::","clone_dtoh(", ".synchronize(", "to_vec1::<","cudaStream_t")),"legacy/host readback in typed route")
    require('use super::dynamic as cuda_backend;' in (root/Q/"afq/ops.rs").read_text(),"strict AFQ adapter selection")
    require('#[path = "cuda_dynamic.rs"]' in (root/Q/"mxfp8/mod.rs").read_text(),"strict MXFP8 adapter selection")
    require('crate::afq::dynamic::routed(x,ids,weights,bits,group)' in (root/Q/"routed_gemv/dynamic.rs").read_text(),"strict AFQ routed selection")
    require('try_routed_gather(input, indices, &routed)' in (root/Q/"mxfp8/mod.rs").read_text(),"existing routed MXFP8")
    require('AFQ non-transposed matmul requires separate typed signature' in ar and
            'MXFP8 routed signature not admitted by typed catalogue' in (root/Q/"mxfp8/mod.rs").read_text(),"explicit unsupported routes")
    return dict(schema="dkr.r126.s9c3a1c2.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_macro_blocks=2,guarded_afq_refs=117,historical_symbols=156,review_remaining=expected_review,custom_remaining=expected_review-2,
        vendor_pending_link=2,profiles_added_sm61=33,profiles_added_sm80=35,images_added=2,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+33,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+2,active_limits=prior["active_limits"],
        model_scope_fit_proven=False,afq_cross_word_quantize=True,afq_routed=True,mxfp8_routed_reused=True,
        qmm_producer_only=True,explicit_unsupported_previous=prior["explicit_unsupported_previous"],
        explicit_unsupported_new=["AFQ non-transposed CUDA matmul","MXFP8 routed signatures outside typed admission"],
        oracle_cases=oracle(),compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
    print(f"DKR_R126_S9C3A1C2_SOURCE=TRANCHE_COMPLETE guarded_macro_blocks=2 guarded_afq_refs=117 historical_symbols=156 review_remaining=49 custom_remaining=47 vendor_pending_link=2 profiles_added_sm61=33 profiles_added_sm80=35 images_added=2 oracle_cases={r['oracle_cases']} afq_cross_word_quantize=true afq_routed=true mxfp8_routed_reused=true qmm_producer_only=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
