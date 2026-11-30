#!/usr/bin/env python3
"""C.6.2C: exact routed WMMA ABI, tile geometry, rounding and source closure."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import re
import struct
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c6_2b_audit import audit as previous, META, CLOSED as SIMT, WMMA
from dkr_r126_s9c3a1a2_audit import module
Q="mistralrs-quant/src/"
LORA=Q+"lora/dynamic/"
PKG="kernel-packages/cuda/routed-wmma"
TENSORS="input:d:r output:d:x weights:u8:r sorted_route_ids:u32:r block_pair_ids:u32:r route_input_rows:u32:r route_output_rows:u32:r route_output_scales:f32:r"
SCALARS="num_routes max_blocks top_k num_experts num_adapter_slots num_slices input_features output_features output_row_stride output_slice_stride input_mode output_splits input_rows presence"
def expected(cc):
    if cc<80:return []
    out=[]
    for dt in ("f16","bf16"):
        args=[]
        for token in TENSORS.split():
            name,ty,access=token.split(":")
            a=dict(kind="tensor",name=name,dtype=dt if ty=="d" else ty,rank=1,access="read_write" if access=="x" else "read")
            if name=="weights":a["representation"]="routed_lora_adapter_descriptor_40b.v1"
            elif name not in ("input","output"):a["representation"]=f"routed_lora_{name}.v1"
            args.append(a)
        args.extend(dict(kind="scalar",name=n,dtype="u32") for n in SCALARS.split())
        entry=f"dkr_routed_wmma_grouped_{dt}"
        out.append(dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",operation=f"quant.routed_wmma.grouped.{dt}.v1",
            implementation_id=f"cuda.{entry}.v1",entry=entry,artifact="routed_wmma.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[256,1,1],shared_mem_bytes=16384,arguments=args))
    return out
def check_plan(rows,cc):
    require(rows==expected(cc),"exact routed WMMA ABI and architecture matrix")
def check_cuda(source,legacy):
    prefix=legacy[:legacy.index("__global__ void count_routes(")].replace("#include <cub/device/device_scan.cuh>\n","")
    prefix=prefix.replace("namespace mistralrs_routed_lora {","#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800\n#error Routed WMMA requires SM80 or newer\n#endif\n\nnamespace mistralrs_routed_lora {")
    prefix+=legacy[legacy.index("__device__ __forceinline__ uint32_t\ninput_row_for_route"):legacy.index("template <typename T>\n__global__ void\nfused_direct")]
    body=legacy[legacy.index("template <typename T>\n__global__ void\ngrouped_fused_wmma"):legacy.index("inline int status_code(")]
    body=body.replace("__global__ void","__device__ __forceinline__ void")
    body=body.replace("int output_slice_stride, int input_mode, int output_splits) {","int output_slice_stride, int input_mode, int output_splits, unsigned char *shared_raw, uint32_t input_rows) {")
    body=body.replace("  extern __shared__ __align__(16) unsigned char shared_raw[];\n","")
    body=body.replace("        value =\n            input[static_cast<size_t>(input_row) * input_features + input_col];","        if (input_row < input_rows) {\n          value = input[static_cast<size_t>(input_row) * input_features + input_col];\n        }")
    body=body.replace("          output_row_for_route(route, route_output_rows);\n      T *output_ptr","          output_row_for_route(route, route_output_rows);\n      if (output_row >= static_cast<uint32_t>(num_routes)) continue;\n      T *output_ptr")
    require(source.startswith(prefix+body+"} // namespace mistralrs_routed_lora\n"),"legacy WMMA device math drift")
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
    want={p["entry"]:[(a["name"],a["dtype"],"read" if a.get("access")=="read" else "mutable" if a["kind"]=="tensor" else None) for a in p["arguments"]] for p in expected(80)}
    require(actual==want,"named CUDA signature matrix")
    require(source.count("extern __shared__ __align__(32) unsigned char shared_raw[];")==2 and
            source.count("presence&2?route_input_rows:nullptr")==2 and source.count("presence&4?route_output_rows:nullptr")==2 and
            source.count("presence&8?route_output_scales:nullptr")==2,"aligned shared memory and optional wrapper")
    require(all(x not in source for x in ("cub/","cub::","<<<","cudaStream_t")),"device only")
def shared(rank):
    require(1<=rank<=128,"WMMA rank")
    rp=(rank+15)//16*16
    # Shrink: input tile, eight A tiles, FP32 hidden. Expand: padded
    # dtype hidden, eight B tiles, eight FP32 output tiles.
    x=(0,512);a=(512,4608);hf=(4608,4608+16*rp*4)
    h=(0,16*rp*2);b=(4096,8192);y=(8192,16384)
    require(x[1]<=a[0] and a[1]<=hf[0] and hf[1]<=12800,"shrink layout")
    require(h[1]<=hf[0] and h[1]<=b[0] and b[1]<=y[0] and y[1]==16384,"nonoverlap of conversion and expand")
    for warp in range(rp//16):
        require((hf[0]+warp*16*4)%32==0 and (h[0]+warp*16*2)%32==0,"WMMA rank fragment alignment")
    for warp in range(8):
        require((a[0]+warp*512)%32==0 and (b[0]+warp*512)%32==0 and (y[0]+warp*1024)%32==0,"WMMA warp fragment alignment")
    require(rp*2%32==0 and rp*4%32==0,"leading dimension alignment")
    return rp
def columns(n,splits):
    require(0<n<=2**31-1 and 1<=splits<=65535 and n+splits*128<=2**31-1,"WMMA signed output geometry")
    owners=[]
    for s in range(splits):
        for warp in range(8):
            for start in range((s*8+warp)*16,n,splits*128):
                owners.extend(range(start,min(start+16,n)))
    require(sorted(owners)==list(range(n)),"exclusive output tile ownership")
def round_dtype(x,dt):
    if dt=="f16":return struct.unpack("<e",struct.pack("<e",x))[0]
    v=struct.unpack("<I",struct.pack("<f",x))[0]
    return struct.unpack("<f",struct.pack("<I",(v+0x7fff+((v>>16)&1))&0xffff0000))[0]
def oracle():
    cases=0
    for rank in range(1,129):
        require(shared(rank)==16*((rank+15)//16),"rank pad")
        cases+=1
    for n,s in itertools.product((1,15,16,17,127,128,129,255,256,257,4097),(1,2,3,4,8,17)):
        columns(n,s);cases+=1
    # Compare zero-padded tensor tile multiplication against an independent
    # scalar reference for exact dyadic inputs. Intermediate rounding is
    # intentionally different from grouped SIMT.
    for dt,r,k,n in itertools.product(("f16","bf16"),(1,15,16,17,31,32,63,64,127,128),(1,15,16,17,33),(1,17,129)):
        rp=shared(r);kp=(k+15)//16*16
        x=[((i%7)-3)/4 if i<k else 0. for i in range(kp)]
        a=[[((j+i)%5-2)/4 if j<r and i<k else 0. for i in range(kp)] for j in range(rp)]
        h=[round_dtype(sum(sum(x[i]*a[j][i] for i in range(start,start+16)) for start in range(0,kp,16)),dt) for j in range(rp)]
        ref=[round_dtype(sum(x[i]*a[j][i] for i in range(k)),dt) for j in range(r)]
        require(h[:r]==ref and all(v==0 for v in h[r:]),"shrink tile padding/rounding")
        for c in range(n):
            b=[((c+j)%3-1)/2 if j<r else 0. for j in range(rp)]
            v=sum(sum(h[j]*b[j] for j in range(start,start+16)) for start in range(0,rp,16))
            want=sum(ref[j]*b[j] for j in range(r))
            require(round_dtype(1.+.25*v,dt)==round_dtype(1.+.25*want,dt),"expand tile padding and scale")
        cases+=1
    for dt,eps in (("f16",2**-11),("bf16",2**-8)):
        require(round_dtype(1.+eps,dt)==1.,"intermediate tie-to-even")
        require(round_dtype(round_dtype(1.+eps,dt)*2-2,dt)==0. and round_dtype((1.+eps)*2-2,dt)!=0.,"WMMA/SIMT rounding boundary")
        cases+=2
    for present,rank,dt,limit in itertools.product((False,True),(1,128,129,512),("f32","f16","bf16"),(0,16383,16384,49152)):
        eligible=present and rank<=128 and dt in ("f16","bf16") and limit>=16384
        require(eligible==(present and rank in (1,128) and dt!="f32" and limit in (16384,49152)),"catalog selection truth table")
        cases+=1
    return cases
def self_test():
    negative=0
    rows=expected(80);check_plan(rows,80);check_plan([],61)
    bads=[(rows,61),([],80),(rows[:-1],80),(rows+[rows[0]],80)]
    for idx,key,val in ((0,"dtype","f32"),(2,"representation","bad.v1"),(2,"rank",2),(1,"access","write")):
        bad=copy.deepcopy(rows);bad[0]["arguments"][idx][key]=val;bads.append((bad,80))
    bad=copy.deepcopy(rows);bad[0]["shared_mem_bytes"]=12800;bads.append((bad,80))
    bad=copy.deepcopy(rows);bad[0]["arguments"][-1]["name"]="bad_presence";bads.append((bad,80))
    for bad,cc in bads:
        try:check_plan(bad,cc)
        except ValueError:negative+=1
        else:raise AssertionError("invalid WMMA ABI admitted")
    for rank in (0,129,512):
        try:shared(rank)
        except ValueError:negative+=1
        else:raise AssertionError("invalid WMMA rank admitted")
    for n,s in ((0,1),(1,0),(1,65536),(2**31-1,1)):
        try:columns(n,s)
        except ValueError:negative+=1
        else:raise AssertionError("invalid WMMA grid admitted")
    print(f"DKR_R126_S9C3A1C6_2C_AUDIT_SELF_TEST=PASS negative_cases={negative} oracle_cases={oracle()}")
def audit(root):
    prior=previous(root,routed_wmma_closed=True)
    require(prior["review_remaining"]==2 and prior["custom_remaining"]==0,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==2,"inventory drift")
    records=[x for x in r["extern_inventory"] if x["path"]==LORA+"moe_cuda_ffi.rs"]
    require(len(records)==13 and {x["name"] for x in records}==META|SIMT|WMMA and
        all(x["classification"]=="local_cfg_excluded" for x in records),"all routed FFI fenced")
    residual=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(len(residual)==2 and {x["name"] for x in residual}=={"cudaProfilerStart","cudaProfilerStop"},"only vendor profiler API remains")
    source=(root/PKG/"routed_wmma.cu").read_text();build=module(root/PKG/"build.py")
    check_cuda(source,(root/"mistralrs-quant/kernels/lora/routed_moe_lora.cu").read_text())
    plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc)
        require(build.images(cc)==([1] if cc>=80 else []),"image architecture gate")
        plans[str(cc)]=dict(profiles=len(rows),images=len(build.images(cc)),max_args=max((len(p["arguments"]) for p in rows),default=0),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    rt=(root/LORA/"moe_cuda.rs").read_text()
    strict=rt[rt.index("    mod typed_simt {"):rt.index("    fn check_launch(")]
    for marker in ('"grouped_wmma"=>("routed_wmma","grouped",16384)','supports_operation_on_device(&format!("quant.routed_wmma.grouped.{tag}.v1")',
        "p.max_rank()>ROUTED_LORA_WMMA_RANK_CAP","l.block_size()!=16","p.num_slices()>65535","Ok(limit>=16384)",
        "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK","p.manifest.arguments!=params",
        "p.prevalidate_launch_with_default_shared(&request,&dev,shared)","spans(w,l,p,a.weight_slice_offset,dt,a.route_input_rows)?",
        'run(&m.device,"grouped_wmma",dt,tag','16384,&views,&scalars'):
        require(marker in strict,"strict WMMA "+marker)
    require(all(x not in strict for x in ("sm80_or_newer","has_bf16_mma","moe_cuda_ffi::","clone_dtoh","synchronize()")),"strict dispatch is catalogue driven")
    for marker in ('#[cfg(not(feature = "dkr-static-closure-probe"))]\n        sm80_or_newer: bool,',
        '#[cfg(not(feature = "dkr-static-closure-probe"))]\n                sm80_or_newer: info.has_bf16_mma(),',
        '#[cfg(not(feature = "dkr-static-closure-probe"))]\n        if weights.supports_wmma(launch.projection)',
        "if typed_simt::wmma_available(weights,metadata.layout,launch.projection,launch.dtype)?",
        "return unsafe{typed_simt::wmma(","return unsafe{typed_simt::grouped(","typed_routed_wmma_rounding_and_tails",
        "input:xp,hidden:0,output:yp"):
        require(marker in rt,"integration "+marker)
    require(rt.index("if typed_simt::wmma_available(")<rt.index("return unsafe{typed_simt::grouped("),"fallback before launch")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "routed-wmma", source: "routed_wmma.cu", fast_math: false }' in builder and
        'if pkg.name == "routed-wmma" && cc < 80' in builder,"Cudaforge architecture gate")
    return dict(schema="dkr.r126.s9c3a1c6.2c.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=2,review_remaining=2,custom_remaining=0,vendor_pending_link=2,profiles_added_sm61=0,images_added_sm61=0,
        profiles_added_sm80=2,images_added_sm80=1,plans=plans,projected_master_logical=prior["projected_master_logical"],
        projected_master_physical_upper=prior["projected_master_physical_upper"],active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        routed_wmma_migrated=True,custom_ffi_source_closed=True,legacy_math_preserved=True,catalog_admission=True,
        simt_fallback_before_launch=True,shared_bytes=16384,shared_alignment=32,intermediate_dtype_rounding=True,
        descriptor_owners_reused=True,gpu_tests_staged=True,oracle_cases=oracle(),compilation=False,link_qualified=False,
        numeric_qualified=False,graph_qualified=False,full_closure=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=Path.cwd());p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print(f"DKR_R126_S9C3A1C6_2C_SOURCE=TRANCHE_COMPLETE guarded_symbols=2 review_remaining=2 custom_remaining=0 vendor_pending_link=2 profiles_added_sm61=0 images_added_sm61=0 profiles_added_sm80=2 images_added_sm80=1 oracle_cases={r['oracle_cases']} routed_wmma_migrated=true custom_ffi_source_closed=true legacy_math_preserved=true catalog_admission=true simt_fallback_before_launch=true shared_bytes=16384 shared_alignment=32 intermediate_dtype_rounding=true descriptor_owners_reused=true gpu_tests_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
