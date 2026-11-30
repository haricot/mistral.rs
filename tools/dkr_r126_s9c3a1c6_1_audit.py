#!/usr/bin/env python3
"""C.6.1 — Dense LoRA typed source closure; CPU model, not CUDA execution."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import re
import struct
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c5_3b_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
PKG="kernel-packages/cuda/dense-lora"
LORA=Q+"lora/dynamic/"
CLOSED={"launch_dynamic_lora_f16","launch_dynamic_lora_bf16"}
ROWS="dense_lora_selected_rows_u32.v1"
HIDDEN="dense_lora_hidden.v1"
LIMIT=1<<30

def expected(cc):
    out=[]
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    def u(*names):return [dict(kind="scalar",name=n,dtype="u32") for n in names]
    for dt in ("f16","bf16"):
        row=t("row_indices","u32",repr=ROWS)
        for op,args in (
            ("shrink",[t("input",dt),t("a",dt),row,t("hidden",dt,"write",HIDDEN)]+u("input_features","rank","rows")),
            ("expand_add",[t("b",dt),row,t("hidden",dt,repr=HIDDEN),t("output",dt,"read_write")]+u("output_features","rank","scale_bits","output_blocks","rows"))):
            entry=f"dkr_dense_lora_{op}_{dt}"
            out.append(dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",operation=f"quant.dense_lora.{op}.{dt}.v1",
                implementation_id=f"cuda.{entry}.v1",entry=entry,artifact="dense_lora.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
                block=[256,1,1],shared_mem_bytes=0,arguments=args))
    return out

def check_plan(rows,cc):
    require(rows==expected(cc),"exact dense LoRA profile matrix")

def legacy_math(source,legacy):
    device=legacy[:legacy.index("template <typename T>\nint launch(")]
    device=device.replace("__global__ void shrink(","__device__ __forceinline__ void shrink(")
    device=device.replace("T *__restrict__ hidden, int input_features, int rank) {",
                          "T *__restrict__ hidden, int input_features, int rank, uint32_t rows, float *warp_sums) {")
    device=device.replace("  const uint32_t input_row = row_indices[selected_row];",
        """  const uint32_t input_row = row_indices[selected_row];
  // CTA-uniform bounds guard for the internally constructed route.
  if (input_row >= rows) {
    if (threadIdx.x == 0) hidden[block] = PairOps<T>::from_float(0.0f);
    return;
  }""")
    device=device.replace("  __shared__ float warp_sums[kWarps];\n","")
    device=device.replace("__global__ void\nexpand_add(","__device__ __forceinline__ void\nexpand_add(")
    device=device.replace("int output_features, int rank, float scale, int output_blocks) {",
                          "int output_features, int rank, float scale, int output_blocks, uint32_t rows) {")
    device=device.replace("    const uint32_t output_row = row_indices[selected_row];",
                          "    const uint32_t output_row = row_indices[selected_row];\n    if (output_row >= rows) return;")
    device+="} // namespace mistralrs_dynamic_lora\n"
    require(source.startswith(device),"legacy reduction and rounding body drift")
    require("<<<" not in source and "cudaStream_t" not in source,"no native host launcher")

def check_cuda(source,cc):
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ty,ptr,n=m.groups()
            dt={"__half":"f16","__nv_bfloat16":"bf16","uint32_t":"u32"}[ty]
            access=("read" if const else "read_write" if n=="output" else "write") if ptr else None
            found.append((n,dt,access))
        entries[name]=found
    want={p["entry"]:[(a["name"],a["dtype"],a.get("access")) for a in p["arguments"]] for p in expected(cc)}
    require(entries==want,"named CUDA signature matrix")
    require(source.count("__uint_as_float(scale_bits)")==2 and source.count("__shared__ float warp_sums[mistralrs_dynamic_lora::kWarps]")==2,
        "bit-preserving scale transport and static shared reduction")
    require(source.count("mistralrs_dynamic_lora::shrink(input,a,row_indices,hidden,int(input_features),int(rank),rows,warp_sums)")==2 and
            source.count("mistralrs_dynamic_lora::expand_add(b,row_indices,hidden,output,int(output_features),int(rank),__uint_as_float(scale_bits),int(output_blocks),rows)")==2,
        "exact typed wrapper argument order")

def geometry(rows,k,n,rank,active):
    require(0<rows<=2**31-1 and 0<k<=2**31-1 and k%2==0 and 0<n<=2**31-1 and
            1<=rank<=128 and 0<active<=rows,"dense LoRA geometry")
    ob=(n+7)//8;hidden=active*rank
    require(hidden<=2**31-1 and active*ob<=2**31-1,"signed grid")
    require(2*(rows*k+rank*k+hidden)+4*active<=LIMIT and
            2*(rank*n+hidden+rows*n)+4*active<=LIMIT,"aggregate byte budget")
    return hidden,active*ob

def valid_route(ids,rows):
    return bool(ids) and all(0<=i<rows for i in ids) and all(a<b for a,b in zip(ids,ids[1:]))

def rounded(x,dt):
    if dt=="f16":return struct.unpack("<e",struct.pack("<e",x))[0]
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack("<f",struct.pack("<I",bits))[0]

def warp_reduce(v):
    v=list(v)
    for offset in (16,8,4,2,1):
        v=[x+(v[i+offset] if i+offset<32 else x) for i,x in enumerate(v)]
    return v[0]

def shrink(x,a,dt):
    # Recreate lane/warp partition with exact dyadic inputs so FP32
    # reduction-order sensitivity is not confused with dtype rounding.
    lanes=[sum(x[2*p]*a[2*p]+x[2*p+1]*a[2*p+1] for p in range(t,len(x)//2,256)) for t in range(256)]
    warps=[warp_reduce(lanes[w:w+32]) for w in range(0,256,32)]
    return rounded(warp_reduce(warps+[0.]*24),dt)

def expand(h,b,base,scale,dt):
    lanes=[sum(h[j]*b[j] for j in range(t,len(h),32)) for t in range(32)]
    delta=rounded(warp_reduce(lanes),dt)
    scale=rounded(scale,dt)
    if scale!=1.:delta=rounded(delta*scale,dt)
    return rounded(base+delta,dt)

def oracle():
    cases=0
    # Exact ownership of all shrink cells and expand outputs, including
    # ranks above a warp and N tails. Check one CTA per selected row/rank
    # and one warp per selected row/output column.
    for rows,k,n,rank in itertools.product((1,3,7),(2,6,514),(1,7,8,9,65),(1,3,31,32,33,127,128)):
        active=(rows+1)//2
        h,e=geometry(rows,k,n,rank,active)
        require([(b//rank,b%rank) for b in range(h)]==list(itertools.product(range(active),range(rank))),"shrink coverage")
        ob=(n+7)//8
        got=[(b//ob,(b%ob)*8+w) for b in range(e) for w in range(8) if (b%ob)*8+w<n]
        require(got==list(itertools.product(range(active),range(n))),"expand tail coverage")
        cases+=1
    # Slots derived from immutable host enumeration must be disjoint;
    # every base-only row stays unmodified.
    rng=random.Random(126361)
    for rows in range(1,9):
        for _ in range(64):
            slots=[rng.choice((None,0,1,7)) for _ in range(rows)]
            groups=[[i for i,s in enumerate(slots) if s==slot] for slot in (0,1,7)]
            active=[i for g in groups for i in g]
            require(len(set(active))==len(active) and sorted(active)==[i for i,s in enumerate(slots) if s is not None],"route ownership")
            require(all(valid_route(g,rows) for g in groups if g),"per-slot monotonic route")
            cases+=1
    for dt,rank,k,n,scale in itertools.product(("f16","bf16"),(1,3,33,128),(6,514),(3,9),(1.,.5,-.25)):
        rows=4;ids=[0,3]
        x=[[((r+j)%5-2)/4 for j in range(k)] for r in range(rows)]
        a=[[(1. if j==r%k else 0.) if r<3 else 0. for j in range(k)] for r in range(rank)]
        b=[[(-1. if (c+j)%2 else 1.) if j<3 else 0. for j in range(rank)] for c in range(n)]
        base=[[((r+c)%5-2)/4 for c in range(n)] for r in range(rows)]
        got=[row.copy() for row in base];want=[row.copy() for row in base]
        for r in ids:
            hidden=[shrink(x[r],aa,dt) for aa in a]
            reference=[rounded(sum(xx*aa for xx,aa in zip(x[r],ar)),dt) for ar in a]
            require(hidden==reference,"paired shrink FP32 reduction")
            for c in range(n):
                got[r][c]=expand(hidden,b[c],base[r][c],scale,dt)
                delta=rounded(sum(v*w for v,w in zip(reference,b[c])),dt)
                want[r][c]=rounded(base[r][c]+rounded(delta*rounded(scale,dt),dt),dt)
        require(got==want and got[1:3]==base[1:3],"two-pass LoRA and inactive rows")
        cases+=1
    # Distinguish the historical hidden/delta/scale rounding boundaries
    # from a single final conversion of the entire expression.
    for dt,eps in (("f16",2**-11),("bf16",2**-8)):
        require(shrink([1.,1.],[1.,eps],dt)==1.,"hidden tie-to-even")
        require(expand([1.,1.],[1.,eps],0.,1.,dt)==1.,"delta tie-to-even")
        require(expand([1.],[1.],0.,1.+eps,dt)==1.,"scale tie-to-even")
        cases+=3
        for scale in (-2.,-0.,.5,1.,1.+eps,2.):
            bits=struct.unpack("<I",struct.pack("<f",rounded(scale,dt)))[0]
            require(struct.pack("<I",bits)==struct.pack("<f",rounded(scale,dt)),"exact scale bits")
            cases+=1
    return cases

def self_test():
    negative=0
    for cc in (61,80):
        rows=expected(cc);check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],expected(80 if cc==61 else 61)]
        for idx,key,val in ((0,"dtype","f32"),(2,"representation","bad.v1"),(2,"rank",2),(3,"access","read_write")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][idx][key]=val;bads.append(bad)
        bad=copy.deepcopy(rows);bad[1]["arguments"][3]["access"]="write";bads.append(bad)
        bad=copy.deepcopy(rows);bad[1]["arguments"][6]["dtype"]="f32";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:negative+=1
            else:raise AssertionError("invalid dense LoRA profile admitted")
    for args in ((0,6,9,1,1),(3,5,9,1,1),(3,6,0,1,1),(3,6,9,0,1),(3,6,9,129,1),
                 (3,6,9,1,0),(3,6,9,1,4),(2**31,6,9,1,1),(65536,65536,9,128,65536),(1,6,2**30,128,1)):
        try:geometry(*args)
        except ValueError:negative+=1
        else:raise AssertionError("invalid dense LoRA geometry admitted")
    for ids,rows in (([],3),([0,0],3),([2,1],3),([-1],3),([3],3)):
        require(not valid_route(ids,rows),"invalid route admitted");negative+=1
    print(f"DKR_R126_S9C3A1C6_1_AUDIT_SELF_TEST=PASS negative_cases={negative} oracle_cases={oracle()}")

def audit(root,routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,dense_lora_closed=True,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    path=LORA+"cuda_ffi.rs"
    closed=[x for x in r["extern_inventory"] if x["path"]==path]
    require(len(closed)==2 and {x["name"] for x in closed}==CLOSED and
            all(x["classification"]=="module_cfg_excluded" for x in closed) and path in r["module_exclusions"],"exact dense LoRA module fence")
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(len([x for x in remain if x["path"]==LORA+"moe_cuda_ffi.rs"])==(0 if routed_wmma_closed else 2 if routed_simt_closed else 11 if routed_metadata_closed else 13),"routed MoE LoRA residual partition")
    source=(root/PKG/"dense_lora.cu").read_text();build=module(root/PKG/"build.py")
    legacy_math(source,(root/"mistralrs-quant/kernels/lora/dynamic_lora.cu").read_text())
    plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    mod=(root/LORA/"mod.rs").read_text()
    require('#[cfg(all(feature = "cuda", not(feature = "dkr-static-closure-probe")))]\nmod cuda_ffi;' in mod and
            '#[cfg(feature = "cuda")]\nmod moe_cuda_ffi;' in mod,"dense and routed module partition")
    rt=(root/LORA/"cuda.rs").read_text()
    strict=rt[rt.index('#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]\nfn run_cuda'):rt.index("pub(crate) fn try_add_delta_cuda(")]
    require('#[cfg(all(feature = "cuda", not(feature = "dkr-static-closure-probe")))]\nfn run_cuda' in rt and
            rt.count('#[cfg(not(feature = "dkr-static-closure-probe"))]\n    unsafe fn launch')==3,"legacy launch fences")
    for marker in ('q::check(input, dev, dtype, input.dims())?', 'q::check(base_output, dev, dtype, base_output.dims())?',
        'active > plan.rows','MAX_CUDA_LORA_RANK','q::dim(hidden)?','q::dim(q::mul(active, output_blocks)?)?',
        'shrink_bytes > MAX_TENSOR_BYTES || expand_bytes > MAX_TENSOR_BYTES',
        'end > base_slice.len()','base_slice.stream().context().cu_ctx()','base_slice.stream().cu_stream()',
        'q::Output::new("hidden", dtype, hidden_len, Some(HIDDEN))',
        'q::from_tensors("dense_lora", "shrink"','T::rounded_scale(adapter.scale).to_bits()',
        'q::dense_lora_expand_private(dtype, dev, &expand_inputs, output, output_len',
        'q::tensor(output, Shape::from(base_output.dims()))'):
        require(marker in strict,"strict dense LoRA "+marker)
    require(strict.count("device.memcpy_dtod(")==1 and strict.index("device.memcpy_dtod(")<strict.index("let shrink_inputs") and
        all(x not in strict for x in ("to_vec","to_device","cuda_ffi::","Tensor::cat","index_add","device_ptr_mut")),
        "one private base copy, no host readback or unlocked tensor mutation")
    require("execution.dense_row_indices(*slot, input.device())?" in rt and "typed_dense_lora_rank_tails_and_private_output" in rt and
            "cuda_prefill_and_decode_match_reference_for_mixed_slots" in rt,"strict route and GPU fixture")
    execution=(root/LORA/"execution.rs").read_text()
    route=execution[execution.index("pub(super) fn dense_row_indices("):execution.index("    pub fn insert(")]
    for marker in ("stream.context().cu_ctx() as usize, stream.cu_stream() as usize, slot",
        "rows.windows(2).any(|p| p[0] >= p[1])","self.row_slots.get(r).copied().flatten() != Some(slot)",
        "u32::try_from(r)","Tensor::from_vec(ids, rows.len(), device)?","cache.insert(key, indices.clone())"):
        require(marker in route,"private route cache "+marker)
    require("rows_by_slot.entry(*slot).or_default().push(row)" in execution and "dense_row_indices: Mutex<HashMap<(usize, usize, LoraSlotId), Tensor>>" in execution,
        "route provenance and stream-aware ownership")
    helper=(root/Q/"typed_quant_launch.rs").read_text()
    require('existing.is_some()&&(family!="dense_lora"||op!="expand_add"' in helper and
            'if let Some(storage)=existing.take()' in helper and 'result.push(storage);\n            continue;' in helper and
            'launch_inner("dense_lora","expand_add",dt,device,&views,&outputs,scalars,grid,[256,1,1],0,Some(output))' in helper and
            'Output::zero_activation("output",dt,n,None)' in helper and
            'dense LoRA pair pointer alignment' in helper and 'dense LoRA private output length' in helper and
            'typed quant output allocation context/stream mismatch' in helper and 'drop(out_guards)' in helper and 'drop(guards)' in helper,
        "private read-write output and checked pointer lifetime")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "dense-lora", source: "dense_lora.cu", fast_math: false }' in builder and
            'pkg.name == "dense-lora"' in builder,"Cudaforge registration")
    return dict(schema="dkr.r126.s9c3a1c6.1.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=2,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=4,profiles_added_sm80=4,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+4,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        dense_lora_migrated=True,routed_lora_migrated=False,legacy_math_preserved=True,rank_scalar=True,
        single_base_copy=True,private_read_write_output=True,stream_keyed_route_cache=True,route_ownership_checked=True,
        scale_bits_preserved=True,no_inference_readback=True,gpu_tests_staged=True,oracle_cases=oracle(),
        compilation=False,link_qualified=False,numeric_qualified=False,graph_qualified=False,full_closure=False)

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
    print(f"DKR_R126_S9C3A1C6_1_SOURCE=TRANCHE_COMPLETE guarded_symbols=2 review_remaining=15 custom_remaining=13 vendor_pending_link=2 profiles_added_sm61=4 profiles_added_sm80=4 images_added=1 oracle_cases={r['oracle_cases']} dense_lora_migrated=true routed_lora_migrated=false legacy_math_preserved=true rank_scalar=true single_base_copy=true private_read_write_output=true stream_keyed_route_cache=true route_ownership_checked=true scale_bits_preserved=true no_inference_readback=true gpu_tests_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
