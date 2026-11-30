#!/usr/bin/env python3
"""C.4.2 — symmetric embedding packing, source ABI, locked destinations and oracle.
The oracle is CPU-only; no native compilation, GPU parity or performance claim.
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
from dkr_r126_s9c3a1c4_1_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
PKG="kernel-packages/cuda/embedding-pack"
DT=("f32","f16","bf16")
SCALE="embedding_sym_group32_f16_scale.v1"
LIMIT=1<<30

def expected(cc):
    out={}
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    def u(name):return dict(kind="scalar",name=name,dtype="u32")
    def add(op,dt,args):
        entry=f"dkr_embedding_pack_{op}_{dt}"
        out[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation=f"quant.embedding_pack.{op}.{dt}.v1",implementation_id=f"cuda.{entry}.v1",
            entry=entry,artifact="embedding_pack.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[256,1,1],shared_mem_bytes=0,arguments=args)
    for dt in DT:
        add("scale",dt,[t("source",dt),t("scales","f16","write",SCALE),u("groups"),u("bits")])
        for bits in (4,8):
            add(f"int{bits}",dt,[t("source",dt),t("scales","f16","read",SCALE),
                t("data","u8","write",f"embedding_sym_int{bits}_group32.v1"),u("groups")])
    return out

def check_plan(rows,cc):
    want=expected(cc)
    require(len(rows)==len(want) and {r["entry"]:r for r in rows}==want,"packing exact profile matrix")

def check_cuda(source,cc):
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ty,ptr,n=m.groups()
            dt={"float":"f32","__half":"f16","__nv_bfloat16":"bf16","uint32_t":"u32","uint8_t":"u8"}[ty]
            found.append((n,dt,("read" if const else "write") if ptr else None))
        entries[name]=found
    want={n:[(a["name"],a["dtype"],a.get("access")) for a in row["arguments"]] for n,row in expected(cc).items()}
    require(entries==want,"named CUDA signature matrix")
    require("<<<" not in source and "cudaStream_t" not in source,"legacy host launcher")

def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]
def f16(x):return struct.unpack("<e",struct.pack("<e",x))[0]
def bf16(x):
    w=struct.unpack("<I",struct.pack("<f",x))[0]
    w=(w+0x7fff+((w>>16)&1))&0xffff0000
    return struct.unpack("<f",struct.pack("<I",w))[0]
def rounded(x,dt):return {"f32":f32,"f16":f16,"bf16":bf16}[dt](x)
def round_away(x):return math.floor(x+0.5) if x>=0 else math.ceil(x-0.5)
def scale_pass(values,bits):
    return f16(f32(max(abs(x) for x in values)/(127 if bits==8 else 7)))
def pack_pass(values,scale,bits):
    limit=127 if bits==8 else 7
    inv=f32(1/scale) if scale>0 else 0.
    q=[max(-limit,min(limit,round_away(f32(x*inv)))) for x in values]
    if bits==8:return bytes(v&255 for v in q)
    return bytes((a+8)|((b+8)<<4) for a,b in zip(q[::2],q[1::2]))
def legacy_ref(values,bits):
    bound=127 if bits==8 else 7
    # Warp reduction tree, independent from the separate maximum above.
    a=[abs(v) for v in values]
    for step in (16,8,4,2,1):a=[max(a[i],a[i^step]) for i in range(32)]
    d=f16(f32(a[0]/bound))
    reciprocal=f32(1./d) if d>0 else 0.
    ints=[]
    for v in values:
        z=f32(v*reciprocal)
        magnitude=math.floor(abs(z)+.5)
        code=int(math.copysign(magnitude,z))
        ints.append(min(bound,max(-bound,code)))
    if bits==8:encoded=bytes((v+256)%256 for v in ints)
    else:encoded=bytes((ints[i]+8)+16*(ints[i+1]+8) for i in range(0,32,2))
    return d,encoded,ints

def oracle():
    cases=0;rng=random.Random(126342)
    for dt,bits in itertools.product(DT,(4,8)):
        limit=7 if bits==4 else 127
        patterns=[[0.]*32,[limit,-limit,.5,-.5,1.5,-1.5,0.,2.]*4,
            [(-1)**i*2.**-24 for i in range(32)],[(-1)**i*2.**-30 for i in range(32)],
            [(-1)**i*float(i) for i in range(32)]]
        for amplitude in (.001,.1,1.,7.,127.,1000.):
            for _ in range(32):patterns.append([rng.uniform(-amplitude,amplitude) for _ in range(32)])
        for p in patterns:
            v=[rounded(x,dt) for x in p]
            scale=scale_pass(v,bits);encoded=pack_pass(v,scale,bits)
            d,ref,ints=legacy_ref(v,bits)
            require(struct.pack("<e",scale)==struct.pack("<e",d) and encoded==ref,"two-pass legacy parity oracle")
            if bits==8:decoded=[b if b<128 else b-256 for b in encoded]
            else:decoded=[q-8 for b in encoded for q in (b&15,b>>4)]
            require(decoded==ints and len(encoded)==32*bits//8,"gather-compatible signed/nibble representation")
            require(all(-limit<=q<=limit for q in decoded),"symmetric range")
            cases+=1
        require(pack_pass([0.]*32,0.,bits)==bytes([0 if bits==8 else 0x88])*(32*bits//8),"zero group representation")
        cases+=1
    for groups,bits,offset in itertools.product((1,7,8,9,15,16,17,257),(4,8),(0,1,3,11)):
        width=32*bits//8
        data=[0]*(offset+groups*width+5);scales=[0]*(offset+groups+5)
        for block in range((groups+7)//8):
            for warp in range(8):
                group=block*8+warp
                if group>=groups:continue
                scales[offset+group]+=1
                for lane in range(32):
                    if bits==4 and lane%2:continue
                    data[offset+group*width+(lane if bits==8 else lane//2)]+=1
        require(data==[0]*offset+[1]*(groups*width)+[0]*5 and scales==[0]*offset+[1]*groups+[0]*5,"tail warp and destination offset")
        cases+=1
    for source,packed in itertools.product((64,128,8192,16384),(18,34,2176,4352)):
        rows=min(1<<20,(2<<30)//(2*source+3*packed),(2<<30)//(source+packed))
        require(rows*(source+packed)<=LIMIT,"existing chunk budget implies typed aggregate bound")
        cases+=1
    return cases

def self_test():
    failures=0
    for cc in (61,80):
        rows=list(expected(cc).values());check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],list(expected(80 if cc==61 else 61).values())]
        for key,value in (("dtype","u64"),("access","write"),("representation","wrong.v1")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=value;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][1]["access"]="read";bads.append(bad)
        bad=copy.deepcopy(rows);bad[1]["arguments"][1]["access"]="write";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid packing profile admitted")
    print(f"DKR_R126_S9C3A1C4_2_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,embedding_pack_closed=True,mapped_memory_closed=mapped_memory_closed,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    path=Q+"embedding/packing.rs"
    closed=[x for x in r["extern_inventory"] if x["path"]==path]
    require(len(closed)==1 and closed[0]["name"]=="mistralrs_pack_embedding_rows" and closed[0]["classification"]=="module_cfg_excluded" and
            path in r["module_exclusions"],"exact legacy packing fence")
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    expected=set() if mapped_memory_closed else {"mapped_memory_prefault"}
    require({x["name"] for x in remain if x["path"]==Q+"cuda_memory.rs"}==expected,"prefault residual partition")
    if mapped_memory_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"cuda_memory.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mapped_memory_prefault" and
                closed[0]["classification"]=="module_cfg_excluded","mapped memory successor fence")
    source=(root/PKG/"embedding_pack.cu").read_text();build=module(root/PKG/"build.py");plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    for marker in ("kGroup=32","kWarps=8","if(group>=groups)return","__shfl_xor_sync(0xffffffff,amax,offset)",
                   "__float2half_rn(__fdiv_rn(amax,qmax))","__half2float(scales[group])","__fdiv_rn(1.0f,d)",
                   "roundf(__fmul_rn(value,inv))","(uint8_t)(signed char)q","(q+8)|((next+8)<<4)"):
        require(marker in source,"packing numeric marker "+marker)
    mod=(root/Q/"embedding/mod.rs").read_text();rt=(root/Q/"embedding/packing_dynamic.rs").read_text()
    require('#[path = "packing_dynamic.rs"]' in mod,"strict module fence")
    runtime=rt.split("#[cfg(test)]",1)[0]
    for marker in ("impl InplaceOp2 for ScaleOp","impl InplaceOp3 for PackOp",
                   "scales.inplace_op2(source,","data.inplace_op3(source,scales,","device_ptr_mut(stream)",
                   "dst:&mut CudaStorage","l.start_offset().checked_add(n)","base.checked_add","s.stream().context().cu_ctx()",
                   "MAX_TENSOR_BYTES","p.manifest.arguments!=params","LaunchPlanCache<Key,PrevalidatedLaunchPlan>"):
        require(marker in runtime,"packing locked runtime marker "+marker)
    require(all(x not in runtime for x in ("mistralrs_pack_embedding_rows","clone_dtoh(", ".synchronize(", "to_vec1::<","cudaStream_t",
                "Tensor::empty","Tensor::zeros","dev.alloc","as *mut")),"temporary/legacy/readback/forged write")
    require("typed_pack_narrowed_views_and_ties" in rt and "source.narrow(0,1,1)" in rt and "data.narrow(0,1,1)" in rt and
            "scales.narrow(0,1,1)" in rt,"GPU offset regression staged")
    storage=(root/Q/"embedding/storage.rs").read_text()
    require("2 * source_row_bytes + 3 * packed_row_bytes" in storage and "RESIDENT_RESERVE_BYTES / workspace_bytes" in storage and
            "data.narrow(0, start_row, chunk_rows)" in storage and "scales.narrow(0, start_row, chunk_rows)" in storage,
            "existing chunk/direct write contract")
    gather=(root/"kernel-packages/cuda/embedding-gather/embedding_gather.cu").read_text()
    require("reinterpret_cast<const int8_t *>(r.data)[col + i]" in gather and
            "static_cast<int>((i & 1) ? (byte >> 4) : (byte & 15)) - 8" in gather,"gather decoder compatibility")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "embedding-pack", source: "embedding_pack.cu", fast_math: false }' in builder and
            'pkg.name == "embedding-pack"' in builder,"Cudaforge registration")
    return dict(schema="dkr.r126.s9c3a1c4.2.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=1,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=9,profiles_added_sm80=9,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+9,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior["explicit_unsupported_new"],
        direct_output_views=True,destination_write_locks=True,temporary_device_allocation=False,passes=2,
        gpu_offset_test_staged=True,packing_migrated=True,prefault_migrated=mapped_memory_closed,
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
    print(f"DKR_R126_S9C3A1C4_2_SOURCE=TRANCHE_COMPLETE guarded_symbols=1 review_remaining=28 custom_remaining=26 vendor_pending_link=2 profiles_added_sm61=9 profiles_added_sm80=9 images_added=1 oracle_cases={r['oracle_cases']} direct_output_views=true destination_write_locks=true temporary_device_allocation=false passes=2 gpu_offset_test_staged=true packing_migrated=true prefault_migrated=false projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
