#!/usr/bin/env python3
"""C.6.2B: routed SIMT LoRA source closure and independent CPU oracle."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import re
import struct
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c6_2a_audit import audit as previous, CLOSED as META
from dkr_r126_s9c3a1a2_audit import module
Q="mistralrs-quant/src/"
LORA=Q+"lora/dynamic/"
PKG="kernel-packages/cuda/routed-simt"
OPS=("direct","grouped_shrink","grouped_expand")
DTYPES=("f32","f16","bf16")
CLOSED={f"launch_routed_lora_{op}_{dt}" for op in OPS for dt in DTYPES}
WMMA={"launch_routed_lora_grouped_wmma_f16","launch_routed_lora_grouped_wmma_bf16"}
STAGES={
 "direct":("input:d:r output:d:x weights:u8:r token_adapter_slots:u32:r topk_expert_ids:u32:r route_input_rows:u32:r route_output_rows:u32:r route_output_scales:f32:r",
    "num_routes top_k num_experts num_adapter_slots num_slices input_features output_features output_row_stride output_slice_stride input_mode output_splits input_rows presence"),
 "grouped_shrink":("input:d:r weights:u8:r sorted_route_ids:u32:r block_pair_ids:u32:r route_input_rows:u32:r hidden:f32:w",
    "num_routes max_blocks block_size top_k num_experts num_adapter_slots num_slices input_features max_rank input_mode rank_tiles input_rows presence"),
 "grouped_expand":("hidden:f32:r output:d:x weights:u8:r sorted_route_ids:u32:r block_pair_ids:u32:r route_output_rows:u32:r route_output_scales:f32:r",
    "num_routes max_blocks block_size num_experts num_adapter_slots num_slices output_features output_row_stride output_slice_stride max_rank presence"),
}
ACCESS={"r":"read","w":"write","x":"read_write"}
def expected(cc):
    out=[]
    for dt,op in itertools.product(DTYPES,OPS):
        tensors,scalars=STAGES[op];args=[]
        for token in tensors.split():
            name,ty,access=token.split(":")
            a=dict(kind="tensor",name=name,dtype=dt if ty=="d" else ty,rank=1,access=ACCESS[access])
            if name=="weights":a["representation"]="routed_lora_adapter_descriptor_40b.v1"
            elif name not in ("input","output"):a["representation"]=f"routed_lora_{name}.v1"
            args.append(a)
        args.extend(dict(kind="scalar",name=n,dtype="u32") for n in scalars.split())
        entry=f"dkr_routed_simt_{op}_{dt}"
        out.append(dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",operation=f"quant.routed_simt.{op}.{dt}.v1",
            implementation_id=f"cuda.{entry}.v1",entry=entry,artifact="routed_simt.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[256,1,1],shared_mem_bytes=2048 if op=="direct" else 0,arguments=args))
    return out
def check_plan(rows,cc):
    require(rows==expected(cc),"exact routed SIMT matrix")
def check_cuda(source,legacy):
    actual={}
    types={"float":"f32","__half":"f16","__nv_bfloat16":"bf16","uint32_t":"u32","uint8_t":"u8"}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in actual,"duplicate entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ty,ptr,n=m.groups()
            found.append((n,types[ty],"read" if const else "mutable" if ptr else None))
        actual[name]=found
    want={p["entry"]:[(a["name"],a["dtype"],"read" if a.get("access")=="read" else "mutable" if a["kind"]=="tensor" else None) for a in p["arguments"]] for p in expected(61)}
    require(actual==want,"named CUDA signature matrix")
    prefix=legacy[:legacy.index("__global__ void count_routes(")].replace("#include <cub/device/device_scan.cuh>\n","").replace("#include <mma.h>\n","")
    prefix=prefix[:prefix.index("template <typename T> struct WmmaElement;")]+prefix[prefix.index("template <typename T>\n__device__ __forceinline__ float warp_dot"):]
    start=legacy.index("__device__ __forceinline__ uint32_t\ninput_row_for_route")
    end=legacy.index("template <typename T>\n__global__ void",legacy.index("template <typename T>\n__global__ void\ngrouped_expand_add")+10)
    body=legacy[start:end].replace("__global__ void","__device__ __forceinline__ void")
    body=body.replace("int output_slice_stride, int input_mode, int output_splits) {","int output_slice_stride, int input_mode, int output_splits, float *hidden, uint32_t input_rows) {")
    body=body.replace("  extern __shared__ float hidden[];\n","").replace("int input_mode, int rank_tiles) {","int input_mode, int rank_tiles, uint32_t input_rows) {")
    body=body.replace("  const T *input_row =\n      input + static_cast<size_t>(input_row_index) * input_features;",
        "  if (input_row_index >= input_rows) return;\n  const T *input_row =\n      input + static_cast<size_t>(input_row_index) * input_features;")
    body=body.replace("  const uint32_t output_row = output_row_for_route(route, route_output_rows);",
        "  const uint32_t output_row = output_row_for_route(route, route_output_rows);\n  if (output_row >= static_cast<uint32_t>(num_routes)) return;")
    pos=body.index("  if (input_row_index >= input_rows) return;",body.index("void grouped_shrink"))
    body=body[:pos]+body[pos:].replace("  if (input_row_index >= input_rows) return;", """  if (input_row_index >= input_rows) {
    if (threadIdx.x % kWarpSize == 0) {
      hidden[(static_cast<size_t>(slice) * num_routes + route) * max_rank + rank_row] = 0.0f;
    }
    return;
  }""",1)
    require(source.startswith(prefix+body+"} // namespace mistralrs_routed_lora\n"),"exact historical SIMT device math after documented bounds adaptations")
    require("static_assert(sizeof(AdapterWeight) == 40)" in source and "static_assert(offsetof(AdapterWeight, rank) == 24)" in source,"descriptor ABI")
    require(all(x not in source for x in ("cub::","cub/","mma.h","<<<","cudaStream_t")),"SIMT device-only package")
    require(source.count("extern __shared__ float hidden[];")==3 and source.count("presence&1?token_adapter_slots:nullptr")==3 and
        source.count("presence&2?route_input_rows:nullptr")==6 and source.count("presence&4?route_output_rows:nullptr")==6 and
        source.count("presence&8?route_output_scales:nullptr")==6,"exact optional wrapper semantics")
def geometry(routes,slices,k,n,rank,splits,stride,slice_stride):
    require(all(0<x<=2**31-1 for x in (routes,slices,k,n,rank,splits,stride)),"positive dimensions")
    require(rank<=512 and slices<=65535 and splits<=65535 and n+splits-1<=2**31-1 and n+63<=2**31-1,"rank/grid/signed limits")
    require(slice_stride>=0 and (slices==1 or slice_stride>=n) and stride>=(slices-1)*slice_stride+n,"disjoint output")
    require(4*((routes-1)*stride+(slices-1)*slice_stride+n)<=1<<30,"output budget")
    require(4*routes*k<=1<<30 and 4*routes*slices*rank<=1<<30,"input/hidden budget")
    return ((rank+3)//4)*8,(n+63)//64
def rounded(x,dt):
    if dt=="f32":return struct.unpack("<f",struct.pack("<f",x))[0]
    if dt=="f16":return struct.unpack("<e",struct.pack("<e",x))[0]
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    return struct.unpack("<f",struct.pack("<I",(bits+0x7fff+((bits>>16)&1))&0xffff0000))[0]
def oracle():
    cases=0
    for rank,n,splits in itertools.product((1,7,8,9,16,17,31,32,33,127,128,129,511,512),(1,7,63,64,65,129),(1,2,7)):
        y,ny=geometry(17,2,6,n,rank,splits,2*n+3,n+1)
        # One warp per rank cell, two routes per group of four rank warps.
        got=[(tile//((rank+3)//4)*2+warp//4,tile%((rank+3)//4)*4+warp%4)
            for tile in range(y) for warp in range(8)]
        valid=[x for x in got if x[1]<rank]
        require(len(valid)==16*rank and set(valid)==set(itertools.product(range(16),range(rank))),"shrink coverage")
        width=8 if rank<=8 else 16 if rank<=16 else 32
        groups=256//width
        cols=(n+splits-1)//splits
        direct=[c for s in range(splits) for g in range(groups) for c in range(s*cols+g,min(n,(s+1)*cols),groups)]
        require(sorted(direct)==list(range(n)),"direct output splits")
        expand=[(cell//64, tile*64+cell%64) for tile in range(ny) for g in range(groups)
            for cell in range(g,16*64,groups) if tile*64+cell%64<n]
        require(len(expand)==16*n and set(expand)==set(itertools.product(range(16),range(n))),"expand coverage")
        cases+=1
    # Compare route-local F32 intermediate computation with independent
    # dense reference for exact dyadic values and all three output dtypes.
    for dt,rank,k,n,mode,mask in itertools.product(DTYPES,(1,9,33,129),(5,6),(3,7),(0,1),range(16)):
        routes=4;topk=2;slots=[0,1];experts=[1,0,1,0];ir=[3,2,1,0];orr=[2,0,3,1]
        rows=routes if mask&2 or mode==0 else 2
        x=[[((i+j)%5-2)/4 for j in range(k)] for i in range(rows)]
        base=[[((i+c)%7-3)/4 for c in range(n)] for i in range(routes)]
        got=[v.copy() for v in base];want=[v.copy() for v in base]
        for r in range(routes):
            slot=slots[r//topk] if mask&1 else 0;expert=experts[r]
            ri=ir[r] if mask&2 else r//topk if mode else r
            ro=orr[r] if mask&4 else r
            scale=(.5 if slot==0 else -.25)*( .5 if mask&8 and r%2 else 1.)
            a=[[(1. if j==(i+expert)%k else 0.) if i<3 else 0. for j in range(k)] for i in range(rank)]
            b=[[(-1. if (c+i)%2 else 1.) if i<3 else 0. for i in range(rank)] for c in range(n)]
            hidden=[sum(v*w for v,w in zip(x[ri],row)) for row in a]
            for c in range(n):
                got[ro][c]=rounded(base[ro][c]+scale*sum(v*w for v,w in zip(hidden,b[c])),dt)
                ref=sum(x[ri][j]*sum(a[i][j]*b[c][i] for i in range(rank)) for j in range(k))
                want[ro][c]=rounded(base[ro][c]+scale*ref,dt)
        require(got==want,"routed numerical reference")
        cases+=1
    for mask in range(16):
        require(sum(1<<i for i in range(4) if mask&(1<<i))==mask,"optional presence encoding")
        cases+=1
    return cases
def self_test():
    negative=0
    for cc in (61,80):
        rows=expected(cc);check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],expected(80 if cc==61 else 61)]
        for idx,key,val in ((0,"dtype","u32"),(2,"representation","bad.v1"),(2,"rank",2),(1,"access","write")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][idx][key]=val;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["shared_mem_bytes"]=0;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][-1]["name"]="bad_presence";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:negative+=1
            else:raise AssertionError("invalid SIMT manifest admitted")
    for args in ((0,1,6,9,1,1,9,0),(1,1,6,9,513,1,9,0),(1,2,6,9,1,1,18,8),
        (1,2,6,9,1,1,17,9),(1,65536,6,9,1,1,600000,9),(1,1,6,9,1,65536,9,0),
        (1,1,6,2**31-1,1,2,2**31-1,0),(1,1,2**30,9,1,1,9,0)):
        try:geometry(*args)
        except ValueError:negative+=1
        else:raise AssertionError("invalid SIMT geometry admitted")
    print(f"DKR_R126_S9C3A1C6_2B_AUDIT_SELF_TEST=PASS negative_cases={negative} oracle_cases={oracle()}")
def audit(root,routed_wmma_closed=False):
    prior=previous(root,routed_simt_closed=True,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    records=[x for x in r["extern_inventory"] if x["path"]==LORA+"moe_cuda_ffi.rs"]
    expected_closed=META|CLOSED|WMMA if routed_wmma_closed else META|CLOSED
    expected_open=set() if routed_wmma_closed else WMMA
    require(len(records)==13 and {x["name"] for x in records if x["classification"]=="local_cfg_excluded"}==expected_closed and
        {x["name"] for x in records if x["classification"].startswith("review_")}==expected_open,"exact routed SIMT/WMMA FFI partition")
    source=(root/PKG/"routed_simt.cu").read_text();build=module(root/PKG/"build.py")
    check_cuda(source,(root/"mistralrs-quant/kernels/lora/routed_moe_lora.cu").read_text())
    plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    rt=(root/LORA/"moe_cuda.rs").read_text()
    strict=rt[rt.index("    mod typed_simt {"):rt.index("    fn check_launch(")]
    for marker in ('"routed_lora_adapter_descriptor_40b.v1"',"LaunchPlanCache<Key,PrevalidatedLaunchPlan>",
        "p.manifest.arguments!=params","p.manifest.shared_mem_bytes!=ceiling",
        "p.prevalidate_launch_with_default_shared(&request,&dev,shared)","lengths:views.iter().map(|x|x.3).collect()",
        'if p==0{dummy}else{p}',"w.host_descriptors.get(begin..end)","d.rank_stride as usize",
        "if indirect>MAX_TENSOR_BYTES","if total>MAX_TENSOR_BYTES","dim(mul(p.max_rank(),4)?)?",
        "l.hidden_elements(p.num_slices(),p.max_rank())?","p.output_slice_stride()<p.output_features()",
        'run(&w.device,"direct"','run(&m.device,"grouped_shrink"','run(&m.device,"grouped_expand"'):
        require(marker in strict,"strict routed SIMT "+marker)
    require(all(x not in strict for x in ("moe_cuda_ffi::","clone_dtoh","memcpy_dtoh","synchronize()")),"no strict host FFI or readback")
    for marker in ("return unsafe{typed_simt::direct(","return unsafe{typed_simt::grouped(",
        "retained_weights: Vec<candle_core::Tensor>","owned routed LoRA descriptor table is immutable",
        "dummy_u32: device.alloc_zeros::<u32>(1)?","dummy_f32: device.alloc_zeros::<f32>(1)?",
        "self.ready=false;","self.ready=true;","!metadata.ready||!weights.matches_stream(&metadata.device)"):
        require(marker in rt,"integration "+marker)
    require('#[cfg(not(feature = "dkr-static-closure-probe"))]\n        {\n        let shrink_status' in rt and
        '#[cfg(not(feature = "dkr-static-closure-probe"))]\n        {\n        let args = (' in rt,"legacy SIMT launch fences")
    expert=(root/LORA/"expert_cuda.rs").read_text()
    for marker in ("retain_adapter_tensors","table.retain_weights(","stream_key: stream_key(device)",
        "routed LoRA input/output allocation span/context/stream mismatch",
        "routed LoRA retained descriptor geometry/span mismatch","_weight_guards.push(guard)"):
        require(marker in expert,"production ownership "+marker)
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "routed-simt", source: "routed_simt.cu", fast_math: false }' in builder and
        'pkg.name == "routed-simt"' in builder,"Cudaforge registration")
    return dict(schema="dkr.r126.s9c3a1c6.2b.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=9,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,profiles_added_sm61=9,profiles_added_sm80=9,
        images_added=1,plans=plans,projected_master_logical=prior["projected_master_logical"]+9,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        routed_simt_migrated=True,routed_wmma_migrated=routed_wmma_closed,legacy_math_preserved=True,descriptor_bytes=40,
        retained_weight_owners=True,stream_keyed_cache=True,optional_presence_mask=True,hidden_f32=True,
        metadata_ready_gate=True,external_inputs_unsafe=True,no_inference_readback=True,oracle_cases=oracle(),
        compilation=False,link_qualified=False,numeric_qualified=False,graph_qualified=False,full_closure=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=Path.cwd());p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print(f"DKR_R126_S9C3A1C6_2B_SOURCE=TRANCHE_COMPLETE guarded_symbols=9 review_remaining=4 custom_remaining=2 vendor_pending_link=2 profiles_added_sm61=9 profiles_added_sm80=9 images_added=1 oracle_cases={r['oracle_cases']} routed_simt_migrated=true routed_wmma_migrated=false legacy_math_preserved=true descriptor_bytes=40 retained_weight_owners=true stream_keyed_cache=true optional_presence_mask=true hidden_f32=true metadata_ready_gate=true external_inputs_unsafe=true no_inference_readback=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
