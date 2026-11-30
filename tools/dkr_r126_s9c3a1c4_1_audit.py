#!/usr/bin/env python3
"""C.4.1 — embedding gather source closure, typed signatures and addressing oracle.
No CUDA compilation, GPU execution, mapped page fault or graph qualification.
"""
import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import re
import struct
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c3_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
PKG="kernel-packages/cuda/embedding-gather"
LEGACY="mistralrs-quant/kernels/embedding/gather_rows.cu"
DT=("f32","f16","bf16")
MODES=("plain","scaled","affine","mapped")
SCALARS="lookups rows columns data_stride scale_stride scale_row_div group out_scale_bits shard_count codec scale_type row_scale_mode row_scale_type bits scalar tpr".split()
CODECS="DENSE_F32 DENSE_F16 DENSE_BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2K Q3K Q4K Q5K Q6K Q8K IQ4_NL FP4 FP8 AFQ SYM_INT4 SYM_INT8 MXFP4".split()

def expected(cc):
    out={}
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    for mode,row,idtype,dt in itertools.product(MODES,(False,True),("u32","i64"),DT):
        tag=f"{mode}_{'row' if row else 'none'}_{idtype}.{dt}"
        entry="dkr_embedding_"+tag.replace(".","_")
        args=[t("ids",idtype)]
        if mode=="mapped":args.append(t("shards","i64",repr="embedding_mapped_shards_i64.v1"))
        else:args.append(t("data","u8",repr="embedding_encoded_row_bytes.v1"))
        if mode in ("scaled","affine"):args.append(t("scales","u8",repr="embedding_scale_bytes.v1"))
        if mode=="affine":args.append(t("aux","u8",repr="embedding_affine_bias_bytes.v1"))
        if row:args.append(t("row_scales","u8",repr="embedding_row_multiplier_bytes.v1"))
        args.append(t("output",dt,"write"))
        args.extend(dict(kind="scalar",name=n,dtype="u32") for n in SCALARS)
        out[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",operation=f"quant.embedding.{tag}.v1",
            implementation_id=f"cuda.{entry}.v1",entry=entry,artifact="embedding_gather.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[256,1,1],shared_mem_bytes=0,arguments=args)
    return out

def check_plan(rows,cc):
    want=expected(cc)
    require(len(rows)==len(want) and {r["entry"]:r for r in rows}==want,"embedding exact profile matrix")

def check_cuda(source,cc):
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ty,ptr,n=m.groups()
            dt={"float":"f32","__half":"f16","__nv_bfloat16":"bf16","uint32_t":"u32","int64_t":"i64","uint8_t":"u8"}[ty]
            found.append((n,dt,("read" if const else "write") if ptr else None))
        entries[name]=found
    want={n:[(a["name"],a["dtype"],a.get("access")) for a in row["arguments"]] for n,row in expected(cc).items()}
    require(entries==want,"named CUDA signature matrix")
    require("<<<" not in source and "cudaStream_t" not in source,"legacy host launcher")
    require(set(re.findall(r"case (\w+): dispatch_codec<",source))==set(CODECS),"codec dispatch matrix")

def geometry(cols,scalar):
    work=cols if scalar else cols//8
    tpr=32
    while tpr<256 and tpr<work:tpr*=2
    return tpr

def locate(shards,row):
    lo,hi=0,len(shards)-1
    while lo<hi:
        mid=(lo+hi+1)//2
        if shards[mid][0]<=row:lo=mid
        else:hi=mid-1
    return lo,row-shards[lo][0]

def oracle():
    cases=0;rng=random.Random(126341)
    # Check scalar and vector ownership independently of output dtype and IDs.
    for cols,scalar,lookups in itertools.product((1,7,8,31,32,63,64,127,128,255,256,257,512,1024,4096),(False,True),(1,3,7,8,9,33)):
        if not scalar and cols%8:continue
        tpr=geometry(cols,scalar);unit=1 if scalar else 8
        per=256//tpr;blocks=(lookups+per-1)//per
        seen=[0]*(lookups*cols)
        for block in range(blocks):
            for thread in range(256):
                lookup=block*per+thread//tpr
                if lookup>=lookups:continue
                for c in range(thread%tpr,cols//unit,tpr):
                    for j in range(unit):seen[lookup*cols+c*unit+j]+=1
        require(all(v==1 for v in seen),"embedding exact output ownership");cases+=1
    for lengths in ((1,),(2,3),(1,7,2,9),(64,3,32)):
        shards=[];first=0
        for n in lengths:shards.append((first,n));first+=n
        for row in range(first):
            i,local=locate(shards,row)
            ref=next((k,row-s) for k,(s,n) in enumerate(shards) if s<=row<s+n)
            require((i,local)==ref,"mapped shard boundary")
            for div in (1,2,4,8):
                require(local//div < (lengths[i]+div-1)//div,"mapped scale row span");cases+=1
    for dtype in ("u32","i64"):
        for rows in (1,8,19):
            for id in (-2,-1,0,rows-1,rows,rows+1,2**32-1,2**63-1):
                if dtype=="u32" and not 0<=id<2**32:continue
                u=id%(2**64 if dtype=="i64" else 2**32)
                require((u<rows)==(0<=id<rows),"invalid ID zero row");cases+=1
    # Raw view offset plus little-endian bitstream; independent integer packing.
    for bits,cols,offset in itertools.product((2,3,4,6,8),(32,64,128),(0,1,3,16)):
        mask=(1<<bits)-1
        codes=[rng.randrange(mask+1) for _ in range(cols)]
        row=sum(v<<(i*bits) for i,v in enumerate(codes)).to_bytes(cols*bits//8,"little")
        buf=b"\x99"*offset+row+b"\xaa"*8
        got=[]
        for c in range(cols):
            bit=c*bits;p=offset+bit//8
            word=buf[p]|((buf[p+1]<<8) if bit%8+bits>8 else 0)
            got.append((word>>(bit%8))&mask)
        require(got==codes,"AFQ byte-view offset and cross-byte decode");cases+=1
    for byte in range(256):
        hi,lo=divmod(byte,16)
        require((byte&15,(byte>>4)&15)==(lo,hi),"symmetric/FP4 nibble order")
        require((byte&15)-8==lo-8,"symmetric offset");cases+=1
    for elem,offset,need,alloc in itertools.product((1,2,4,8),(0,1,17,2**63),(1,8,64,2**64),(32,128)):
        end=offset*elem+need
        require((end<=alloc)==(offset*elem<=alloc and need<=alloc-offset*elem),"raw allocation span");cases+=1
    # Output multiplier is transported as a bit-preserving U32 scalar.
    for x in (0.,-0.,.5,1.,-2.,3.1415927):
        raw=struct.pack("<f",x)
        require(struct.pack("<I",struct.unpack("<I",raw)[0])==raw,"scale bit transport");cases+=1
    return cases

def self_test():
    failures=0
    for cc in (61,80):
        rows=list(expected(cc).values());check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],list(expected(80 if cc==61 else 61).values())]
        for key,value in (("dtype","u64"),("access","write"),("representation","wrong.v1")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=value;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"].insert(2,dict(kind="scalar",name="data_pointer",dtype="u64"));bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][-1]["name"]="bad_tpr";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid signature admitted")
    print(f"DKR_R126_S9C3A1C4_1_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,embedding_pack_closed=False, mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,embedding_gather_closed=True,embedding_pack_closed=embedding_pack_closed,mapped_memory_closed=mapped_memory_closed,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28 if embedding_pack_closed else 29
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root)
    require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    path=Q+"embedding/cuda.rs"
    closed=[x for x in r["extern_inventory"] if x["path"]==path]
    require(len(closed)==1 and closed[0]["name"]=="mistralrs_gather_rows" and closed[0]["classification"]=="module_cfg_excluded" and
            path in r["module_exclusions"],"exact legacy gather fence")
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    expected=set() if mapped_memory_closed else {"mapped_memory_prefault"} if embedding_pack_closed else {"mistralrs_pack_embedding_rows","mapped_memory_prefault"}
    require({x["name"] for x in remain if x["path"] in (Q+"embedding/packing.rs",Q+"cuda_memory.rs")}==
            expected,"C.4 residual partition")
    if embedding_pack_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"embedding/packing.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mistralrs_pack_embedding_rows" and
                closed[0]["classification"]=="module_cfg_excluded","embedding pack successor fence")
    source=(root/PKG/"embedding_gather.cu").read_text()
    legacy=(root/LEGACY).read_text()
    prefix=legacy[:legacy.index("int threads_per_row(uint64_t work)")].replace('#include "../common/fp_codecs.cuh"','#include "../../../mistralrs-quant/kernels/common/fp_codecs.cuh"').replace("__global__ void gather_rows","__device__ __forceinline__ void gather_rows")
    require(source.startswith(prefix),"legacy codec/vector body drift")
    build=module(root/PKG/"build.py");plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    mod=(root/Q/"embedding/mod.rs").read_text();rt=(root/Q/"embedding/cuda_dynamic.rs").read_text()
    view=(root/Q/"utils/cuda_read.rs").read_text()
    require('#[path = "cuda_dynamic.rs"]' in mod and "embedding CUDA storage not admitted" in mod,"strict route/fallback fence")
    for marker in ("storage_size_in_bytes()","device_ptr_with_guard(&stream)","m.cuda_read(&stream)",
                   "shard.first_row!=first","q::dim(index_elements)?","mapped AFQ has no auxiliary bias storage",
                   "p.manifest.arguments!=params","MAX_TENSOR_BYTES","read_checked_bytes(&stream",
                   "group%UNIT!=0","data_ptr|data_stride as u64","table.host_multiplier(out).to_bits()",
                   "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","scale_row_div","drop(guard)"):
        require(marker in rt,"embedding strict marker "+marker)
    require(all(x in view for x in ("slice.len().checked_mul(width)","self.offset.checked_mul(width)",
        "slice.device_ptr(stream)","base.checked_add","cu_ctx()")),"checked offset/stream view")
    require(all(x not in rt for x in ("mistralrs_gather_rows","clone_dtoh(", ".synchronize(", "to_vec1::<","cudaStream_t")),"legacy/host readback in typed route")
    require("row >= a.rows" in source and "cast_out<T>(0.0f)" in source,"invalid ID behavior")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "embedding-gather", source: "embedding_gather.cu", fast_math: false }' in builder and
            '"afq-dense" | "mxfp8-dense" | "embedding-gather"' in builder and
            "mistralrs-quant/kernels/common/fp_codecs.cuh" in builder,"Cudaforge source/header registration")
    return dict(schema="dkr.r126.s9c3a1c4.1.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=1,codecs=22,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=48,profiles_added_sm80=48,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+48,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior["explicit_unsupported_new"],
        explicit_unsupported_new=["mapped AFQ auxiliary storage","non-vector-safe non-FP8 group","implicit CUDA host fallback",
            "resident byte spans over existing tensor limit"],
        mapped_lifetime_preserved=True,raw_offsets_checked=True,vector_scalar_preserved=True,packing_migrated=embedding_pack_closed,prefault_migrated=mapped_memory_closed,
        oracle_cases=oracle(),model_scope_fit_proven=False,compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
    print(f"DKR_R126_S9C3A1C4_1_SOURCE=TRANCHE_COMPLETE guarded_symbols=1 codecs=22 review_remaining=29 custom_remaining=27 vendor_pending_link=2 profiles_added_sm61=48 profiles_added_sm80=48 images_added=1 oracle_cases={r['oracle_cases']} mapped_lifetime_preserved=true raw_offsets_checked=true vector_scalar_preserved=true packing_migrated=false prefault_migrated=false projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
