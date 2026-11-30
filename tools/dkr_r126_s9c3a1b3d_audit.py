#!/usr/bin/env python3
"""Cumulative source gate and independent algorithmic QSA read oracle."""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import random
import re
import struct
from dkr_r126_s9c3a1b3c_audit import audit as previous, RESIDUAL
from dkr_r126_s9c3a1a2_audit import module, require

PKG="kernel-packages/cuda/qwen4-qsa-read"
CORE="mistralrs-core/src/cuda/"
DTYPES={"__half":"f16","__nv_bfloat16":"bf16","float":"f32","uint32_t":"u32","int32_t":"i32","int64_t":"i64"}

def expected(cc):
    rows={}
    def add(tag,block,spec):
        args=[]
        for x in spec.split():
            name,dt,*access=x.split(":")
            args.append(dict(kind="tensor",name=name,dtype=dt,rank=1,access=access[0])
                        if access else dict(kind="scalar",name=name,dtype=dt))
        entry="dkr_qsa_read_"+tag.replace(".","_")
        rows[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation="qwen4.qsa.read."+tag+".v1",implementation_id="cuda."+entry+".v1",
            entry=entry,artifact="qsa_read.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[block,1,1],shared_mem_bytes=0,arguments=args)
    geo="tokens:u32 seqs:u32 qlen:u32 table_width:u32 page_size:u32"
    add("resolve.rect",128,"tables:u32:read kv:u32:read routes:i64:write "+geo)
    add("resolve.ragged",128,"tables:u32:read kv:u32:read seq:i32:read local:i32:read starts:i32:read lengths:i32:read routes:i64:write "+geo)
    add("topk",1024,"scores:f32:read routes:i64:read tables:u32:read packed:i32:write tokens:u32 score_stride:u32 ratio:u32 topk:u32 table_width:u32 page_size:u32 key_rows:u32")
    for dt in ("f16","bf16"):
        for mode in ("direct","staged"):
            add("score."+mode+"."+dt,128,
                f"q:{dt}:read keys:{dt}:read routes:i64:read tables:u32:read scores:f32:write "+
                "score_stride:u32 n_heads:u32 ratio:u32 topk:u32 table_width:u32 page_size:u32 key_rows:u32")
        for mode,kind in itertools.product(("dense","sparse"),("direct","split")):
            spec=f"q:{dt}:read k:{dt}:read v:{dt}:read routes:i64:read tables:u32:read "
            if mode=="sparse":spec+="selected:i32:read n_selected:i32:read "
            spec+=f"out:{dt}:write " if kind=="direct" else "partial:f32:write "
            add("attention."+mode+"."+kind+"."+dt,128,spec+
                "tokens:u32 topk:u32 ratio:u32 n_q_heads:u32 n_kv_heads:u32 items_per_split:u32 scale:f32 flashinfer_layout:u32 table_width:u32 page_size:u32 pages:u32")
        add("reduce."+dt,256,f"partial:f32:read out:{dt}:write rows:u32 splits:u32")
    return rows

def check_plan(rows,cc):
    require(len(rows)==17 and {r["entry"]:r for r in rows}==expected(cc),"QSA read exact plan mismatch")

def check_cuda(source,rows):
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+(?:__launch_bounds__\(\w+\)\s+)?void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate CUDA entry")
        found=[]
        for arg in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*(?:__restrict__\s+)?)?(\w+)\s*',arg)
            require(m is not None,"unparsed CUDA argument "+arg)
            const,dt,ptr,n=m.groups()
            require(dt in DTYPES,"unknown CUDA dtype "+dt)
            found.append(dict(kind="tensor",name=n,dtype=DTYPES[dt],rank=1,access="read" if const else "write")
                         if ptr else dict(kind="scalar",name=n,dtype=DTYPES[dt]))
        entries[name]=found
    require(entries=={r["entry"]:r["arguments"] for r in rows},"CUDA named ABI drift")
    require("<<<" not in source and "cudaStream_t" not in source and "Q4Tokens" not in source and "Q4Paged" not in source,
            "legacy ABI reintroduced")

def ordered(x):
    if math.isnan(x):return 0
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    return (bits^0xffffffff) if bits&0x80000000 else bits^0x80000000

def radix_select(scores,k):
    if len(scores)<=k:return list(range(len(scores)))
    keys=[ordered(x) for x in scores]
    prefix=mask=0;remaining=k
    for shift in (24,16,8,0):
        hist=[0]*256
        for key in keys:
            if key&mask==prefix:hist[(key>>shift)&255]+=1
        above=0
        for digit in range(255,-1,-1):
            if above<remaining<=above+hist[digit]:
                remaining-=above;prefix|=digit<<shift;mask|=255<<shift;break
            above+=hist[digit]
        else:raise AssertionError("no radix threshold")
    result=[]
    for i,key in enumerate(keys):
        if key>prefix:result.append(i)
        elif key==prefix and remaining:
            result.append(i);remaining-=1
    return result

def items(pos,ratio,selection):
    if pos<0:return []
    n=pos+1;nb=n//ratio
    if selection is None:return list(range(n))
    return [b*ratio+d for b in selection if 0<=b<nb for d in range(ratio)]+list(range(nb*ratio,n))

def slot(tables,p,page,pages):
    if p<0 or p//page>=len(tables):return None
    b=tables[p//page]
    if not 0<=b<pages:return None
    return b,p%page

def offsets(b,h,off,d,heads,page,hnd):
    base=b*heads+h
    if hnd:
        i=(base*page+off)*256+d
        return i,i
    return ((base*32+d//8)*page+off)*8+d%8,(base*256+d)*page+off

def online(values,parts):
    width=len(values[0][1]) if values else 8
    stride=(len(values)+parts-1)//parts
    partial=[]
    for s in range(parts):
        m=-math.inf;z=0.;a=[0.]*width
        for x,v in values[s*stride:(s+1)*stride]:
            new=max(m,x);c=math.exp(m-new);w=math.exp(x-new)
            z=z*c+w;a=[x*c+y*w for x,y in zip(a,v)];m=new
        partial.append((m,z,a))
    finite=[p for p in partial if p[1]>0]
    if not finite:return [0.]*width
    m=max(p[0] for p in finite)
    z=sum(s*math.exp(x-m) for x,s,_ in finite)
    return [sum(a[d]*math.exp(x-m) for x,_,a in finite)/z for d in range(width)]

def oracle():
    rng=random.Random(1263134);cases=0
    for size in (0,1,2,7,31,32,129,1023,1024,1025,2049):
        for trial in range(8):
            scores=[rng.choice([float("nan"),-math.inf,-0.,0.,1.,1.,math.inf,rng.uniform(-8,8)]) for _ in range(size)]
            for k in sorted({1,3,17,max(1,size//2),max(1,size),size+1}):
                ref=sorted(sorted(range(size),key=lambda j:(-ordered(scores[j]),j))[:k])
                require(radix_select(scores,k)==ref,"radix threshold or tie ordering");cases+=1
    for page,ratio in ((8,1),(8,2),(8,4),(16,8),(32,16)):
        for length in range(0,3*page+1):
            blocks=length//ratio
            selected=list(range(0,blocks,2))
            expected_items=[i for i in range(length) if i//ratio in selected or i>=blocks*ratio]
            require(items(length-1,ratio,selected)==expected_items,"causal sparse tail")
            require(items(length-1,ratio,list(range(blocks)))==list(range(length)),"identity equivalence")
            require(items(length-1,ratio,None)==list(range(length)),"dense equivalence")
            # Deliberately scrambled physical pages, plus invalid page IDs.
            for table in ([2,0,1],[2,99,-1]):
                for i in expected_items:
                    s=slot(table,i,page,3)
                    require(s is None or 0<=s[0]*page+s[1]<3*page,"physical route escaped")
            cases+=1
    for hnd,page in itertools.product((False,True),(1,8,16)):
        seen_k=set();seen_v=set()
        for b,h,off,d in itertools.product(range(2),range(2),range(page),range(256)):
            k,v=offsets(b,h,off,d,2,page,hnd)
            require(0<=k<4*page*256 and 0<=v<4*page*256,"cache addressing bounds")
            seen_k.add(k);seen_v.add(v)
        require(len(seen_k)==len(seen_v)==4*page*256,"cache address bijection")
        cases+=1
    for n in (0,1,3,19,65,257):
        values=[(rng.uniform(-90,90),[rng.uniform(-2,2) for _ in range(8)]) for _ in range(n)]
        if values:
            m=max(x for x,_ in values);weights=[math.exp(x-m) for x,_ in values]
            ref=[sum(w*v[d] for w,(_,v) in zip(weights,values))/sum(weights) for d in range(8)]
        else:ref=[0.]*8
        for splits in (1,2,3,8,32):
            require(all(abs(a-b)<1e-12 for a,b in zip(online(values,splits),ref)),"split merge oracle");cases+=1
    return cases

def self_test():
    rows=list(expected(61).values());check_plan(rows,61)
    failures=0
    for entry,index,key,value in (
        ("dkr_qsa_read_topk",3,"access","read"),
        ("dkr_qsa_read_score_direct_f16",0,"dtype","bf16"),
        ("dkr_qsa_read_attention_sparse_split_bf16",7,"dtype","bf16"),
        ("dkr_qsa_read_reduce_f16",0,"rank",2)):
        bad=copy.deepcopy(rows)
        next(r for r in bad if r["entry"]==entry)["arguments"][index][key]=value
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid ABI accepted")
    for bad in (rows[:-1],rows+[rows[0]],list(expected(80).values())):
        try:check_plan(bad,61)
        except ValueError:failures+=1
        else:raise AssertionError("invalid catalogue admitted")
    print(f"DKR_R126_S9C3A1B3D_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root, quant_macros_closed=False, hqq_bnb_closed=False, embedding_gather_closed=False, embedding_pack_closed=False, mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,qsa_read_closed=True,quant_macros_closed=quant_macros_closed,hqq_bnb_closed=hqq_bnb_closed,embedding_gather_closed=embedding_gather_closed,embedding_pack_closed=embedding_pack_closed,mapped_memory_closed=mapped_memory_closed,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28 if embedding_pack_closed else 29 if embedding_gather_closed else (30 if hqq_bnb_closed else (49 if quant_macros_closed else 51))
    require(prior["group_a_remaining"]==prior["group_b_remaining"]==0 and prior["review_remaining"]==expected_review,
            "QSA read residual closure")
    build=module(root/PKG/"build.py")
    source=(root/PKG/"qsa_read.cu").read_text()
    plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,rows)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(r["arguments"]) for r in rows),
            requirements=[dict(operation=r["operation"],implementation_id=r["implementation_id"],target_cc=cc) for r in rows])
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require(builder.count('Package { name: "qwen4-qsa-read", source: "qsa_read.cu", fast_math: false }')==1
            and 'pkg.name == "qwen4-qsa-read"' in builder,"Cudaforge registration")
    ops=(root/CORE/"qwen4_exp.rs").read_text()
    for marker in ('super::qwen4_qsa_read_dynamic::select(', 'super::qwen4_qsa_read_dynamic::attend(',
                   '#[cfg(all(feature = "cutile", not(feature = "dkr-static-closure-probe")))]',
                   '#[cfg(any(not(feature = "cutile"), feature = "dkr-static-closure-probe"))]'):
        require(marker in ops,"strict QSA route "+marker)
    require('#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\nmod qwen4_qsa_read_dynamic;' in
            (root/CORE/"mod.rs").read_text(),"module gate")
    adapter=(root/CORE/"qwen4_qsa_read_dynamic.rs").read_text()
    for marker in ("p.manifest.arguments!=params","p.manifest.entry!=entry","LaunchPlanCache<Key,PrevalidatedLaunchPlan>",
                   "prevalidate_launch_with_default_shared","l.start_offset()","cu_ctx()","device_ptr_mut(&stream)",
                   "add(offset,n)?>len","MAX_TENSOR_BYTES","page%ratio!=0","heads/kv_heads>16",
                   "stride>(i32::MAX as usize)-1024","force_contiguous()","dev.alloc_zeros::<f32>(n)",
                   "Op::DenseDirect","Op::DenseSplit","Op::SparseDirect","Op::SparseSplit","Op::Reduce"):
        require(marker in adapter,"typed adapter marker "+marker)
    require(not any(x in adapter for x in ("ffi::","clone_dtoh(", ".synchronize(", "Access::ReadWrite")),
            "legacy or mutation in typed read path")
    for marker in ("kv[s]>0x7fffffffu","row<key_rows","nb > score_stride","atomicExch(&bad,1)",
                   "Scan(scan_storage).ExclusiveSum","above + min(ties, want_eq)","count<=topk&&count<=nb",
                   "blk<pages","valid[j] ? __expf","partial+uint64_t(rows)*splits*Q4_ATTN_HEAD_DIM"):
        require(marker in source,"QSA read kernel marker "+marker)
    return dict(schema="dkr.r126.s9c3a1b3d.source.v1",source_head=prior["source_head"],status="SOURCE_TRANCHE_COMPLETE",
                guarded=2,group_a_remaining=0,group_b_remaining=0,review_remaining=expected_review,profiles_added=17,images_added=1,
                plans=plans,oracle_cases=oracle(),projected_master_logical=prior["projected_master_logical"]+17,
                projected_master_physical_upper=prior["projected_master_physical_upper"]+1,
                active_limits=dict(logical=4096,physical=512),model_scope_fit_proven=False,
                explicit_unsupported_previous=prior["explicit_unsupported_previous"],unsupported_symbols=prior["unsupported_symbols"],
                qsa_cache_migrated=True,qsa_attention_migrated=True,cuda_named_abi_checked=True,
                compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
    print(f"DKR_R126_S9C3A1B3D_SOURCE=TRANCHE_COMPLETE guarded=2 group_a_remaining=0 group_b_remaining=0 review_remaining=51 profiles_added=17 images_added=1 oracle_cases={r['oracle_cases']} qsa_attention_migrated=true explicit_unsupported=6 projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
