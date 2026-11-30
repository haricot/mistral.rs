#!/usr/bin/env python3
"""C.5.3A: Marlin producer matrix and strict repack closure, not GEMM closure."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import re
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c5_2_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
PKG="kernel-packages/cuda/marlin"
LEGACY="mistralrs-quant/kernels/marlin"
GEOMETRIES=((128,128,256),(256,64,256),(128,64,128),(64,128,128))
REPACK={"gptq_marlin_repack","awq_marlin_repack"}
GEMM={"marlin_gptq_4bit_f16","marlin_gptq_4bit_bf16","marlin_awq_4bit_f16","marlin_awq_4bit_bf16"}

def tensor(name,dt,access="read",repr=None):
    r=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
    if repr is not None:r["representation"]=repr
    return r
def scalars(*names):return [dict(kind="scalar",name=n,dtype="u32") for n in names]
def prof(cc,family,tag,threads,args,shared):
    entry="dkr_"+family+"_"+tag.replace(".","_")
    return dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
        operation=f"quant.{family}.{tag}.v1",implementation_id=f"cuda.{entry}.v1",
        entry=entry,artifact="marlin.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
        block=[threads,1,1],shared_mem_bytes=shared,arguments=args)

def expected(cc):
    if cc<80:return {}
    out={i:[] for i in range(1,6)}
    for image,(mode,dt) in enumerate(itertools.product(("gptq","awq"),("f16","bf16")),1):
        for (tn,tk,threads),m,g in itertools.product(GEOMETRIES,range(1,5),(-1,64,128)):
            groups=1 if g==-1 else (tk+g-1)//g
            scales=groups*tn*8
            zp=scales//4 if mode=="awq" else 0
            pipe=4*(16*m*tk*2+tk*tn//2)
            red=max(threads*128,tn//64*32*m*64)
            if (pipe+red)*100>=95*(98304-scales-zp):continue
            tag=f"{mode}_m{m}_n{tn}_k{tk}_g{'col' if g==-1 else g}.{dt}"
            args=[tensor("activation",dt),tensor("weight","i32",repr="marlin_weight_int4_tile16x64_i32.v1"),
                tensor("scales",dt,repr="marlin_scale_col_permuted.v1" if g==-1 else "marlin_scale_group_permuted.v1")]
            if mode=="awq":args.append(tensor("zeros","i32",repr="marlin_awq_zero_int4_interleaved_i32.v1"))
            args.extend([tensor("output",dt,"read_write"),tensor("locks","u32","read_write","marlin_stripe_locks_u32.v1")])
            args.extend(scalars("m","n","k","groups"))
            out[image].append(prof(cc,"marlin",tag,threads,args,98304))
    for mode,bits in itertools.product(("gptq","awq"),(4,8)):
        for perm,dt in itertools.product((False,True) if mode=="gptq" else (False,),("i32","u32")):
            pack=32//bits
            args=[tensor("weight",dt,repr=f"{mode}_weight_{bits}bit_{dt}.v1")]
            if perm:args.append(tensor("permutation","u32",repr="marlin_k_permutation_u32.v1"))
            args.append(tensor("output",dt,"write",f"marlin_weight_int{bits}_tile16x64_{dt}.v1"))
            args.extend(scalars("k","n"))
            # Independent byte calculation: eight stages of logical elements.
            stage_words=(16 if perm else 16//pack)*64 if mode=="gptq" else 16*64//pack
            shared=8*stage_words*4+(16*4 if perm else 0)
            out[5].append(prof(cc,"marlin_repack",f"{mode}{bits}{'_perm' if perm else ''}.{dt}",256,args,shared))
    return out

def check_plan(rows,cc,image=None):
    exp=expected(cc)
    want=exp[image] if image is not None else [x for i in exp for x in exp[i]]
    require(rows==want,"exact Marlin profile matrix")

def legacy_device(root):
    src=(root/LEGACY/"marlin_kernel.cuh").read_text()
    dev=src[:src.index("// 8 warps are a good choice")]
    dev=dev.replace('#include "marlin/marlin_dtypes.cuh"','#include "../../../mistralrs-quant/kernels/marlin/marlin/marlin_dtypes.cuh"')
    dev=dev.replace("__global__ void\nMarlin(","__device__ __forceinline__ void\nMarlin(")
    dev=dev.replace("int *locks // extra global storage for barrier synchronization",
                    "int *locks, // extra global storage for barrier synchronization\n       int4 *sh")
    dev=dev.replace("  extern __shared__ int4 sh[];\n","")+"\n#endif // MARLIN_CUDA_KERNEL_CUH\n"
    require(dev==(root/PKG/"marlin_device.cuh").read_text(),"exact GEMM device extraction")
    src=(root/LEGACY/"marlin_repack.cu").read_text()
    r=src[:src.index("template <int const num_threads")]
    r=re.sub(r'#include "(marlin/[^"]+)"',r'#include "../../../mistralrs-quant/kernels/marlin/\1"',r)
    r+=src[src.index("template <int const num_threads"):src.index("#define CALL_IF2")]
    r+=src[src.index("template <int const num_threads, int const num_bits>\n"):src.index("#define CALL_IF3")]
    r=r.replace("__global__ void\n","__device__ __forceinline__ void\n")
    r=r.replace("int size_n) {","int size_n, int4 *sh) {").replace("  extern __shared__ int4 sh[];\n","")
    require(r==(root/PKG/"marlin_repack_device.cuh").read_text(),"exact repack device extraction")
    require(all(x not in dev+r for x in ("<<<","cudaStream_t","cudaFuncSetAttribute","cudaDeviceGetAttribute")),
            "device-only producers")
    require("mma.sync.aligned.m16n8k16" in dev and "barrier_acquire(&locks[slice_col]" in dev,
            "original tensor core and lock semantics retained")

def check_cuda(source,cc):
    groups=expected(cc)
    actual={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in actual,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ty,ptr,n=m.groups()
            dt={"half":"f16","nv_bfloat16":"bf16","int32_t":"i32","uint32_t":"u32"}[ty]
            access=("read" if const else ("read_write" if name.startswith("dkr_marlin_") and not name.startswith("dkr_marlin_repack_") else "write")) if ptr else None
            found.append((n,dt,access))
        actual[name]=found
    want={p["entry"]:[(a["name"],a["dtype"],a.get("access")) for a in p["arguments"]] for rows in groups.values() for p in rows}
    require(actual==want,"named CUDA signature matrix")
    require("__CUDA_ARCH__ < 800" in source and "DKR_MARLIN_IMAGE" in source and "<<<" not in source,"native capability/shard fences")
    for image,rows in groups.items():
        marker=f"#if DKR_MARLIN_IMAGE == {image}\n"
        section=source[source.index(marker)+len(marker):source.index("#endif",source.index(marker))]
        require(set(re.findall(r'extern "C" __global__ void (\w+)',section))=={p["entry"] for p in rows},"exact native physical shard")

def packed_ref(matrix,bits,mode):
    k=len(matrix);n=len(matrix[0]);pack=32//bits
    undo=(0,4,1,5,2,6,3,7) if bits==4 else (0,2,1,3)
    words=[0]*(k*n//pack)
    for r in range(k):
        for c in range(n):
            if mode=="gptq":word=r//pack*n+c;shift=(r%pack)*bits
            else:word=r*(n//pack)+c//pack;shift=undo[c%pack]*bits
            words[word]|=matrix[r][c]<<shift
    return words
def decode_checkpoint(words,r,c,n,bits,mode):
    pack=32//bits;mask=(1<<bits)-1
    if mode=="gptq":return (words[r//pack*n+c]>>((r%pack)*bits))&mask
    pos=(c%pack)//2+(c%2)*(pack//2)
    return (words[r*(n//pack)+c//pack]>>(pos*bits))&mask
def repack_ref(words,k,n,bits,mode,perm):
    pack=32//bits;out=[None]*(k*n//pack)
    for kt,nt,lane,warp in itertools.product(range(k//16),range(n//64),range(32),range(4)):
        row=(lane%4)*2;col=warp*16+lane//4
        vals=[]
        for delta in (0,8):
            for dr in (0,1,8,9):
                r=kt*16+row+dr
                r=perm[r] if perm is not None else r
                vals.append(decode_checkpoint(words,r,nt*64+col+delta,n,bits,mode))
        base=(kt*(n//64)+nt)*16*64//pack
        if bits==4:
            i=base+lane*4+warp
            require(out[i] is None,"unique packed word owner")
            out[i]=sum(vals[j]<<(4*s) for s,j in enumerate((0,2,4,6,1,3,5,7)))
        else:
            for pair in (0,1):
                i=base+lane*8+warp*2+pair
                require(out[i] is None,"unique packed word owner")
                out[i]=sum(vals[4*pair+j]<<(8*s) for s,j in enumerate((0,2,1,3)))
    require(all(x is not None for x in out),"complete packed words")
    return out
def unpack_marlin(words,k,n,bits):
    # Inverse ownership map derived from the output word index, not the
    # producer loop. Reconstruct each logical tile coordinate exactly once.
    pack=32//bits;tile_words=16*64//pack
    mat=[[None]*n for _ in range(k)]
    for idx,word in enumerate(words):
        tile,off=divmod(idx,tile_words);kt,nt=divmod(tile,n//64)
        if bits==4:lane,warp=divmod(off,4)
        else:lane,w=divmod(off,8);warp,pair=divmod(w,2)
        for slot in range(pack):
            if bits==4:
                delta_c=8*((slot//2)%2)
                delta_r=8*(slot%2)+(slot//4)
            else:
                delta_c=8*pair
                delta_r=8*(slot%2)+(slot//2)
            r=kt*16+2*(lane%4)+delta_r
            c=nt*64+warp*16+lane//4+delta_c
            require(mat[r][c] is None,"inverse tile bijection")
            mat[r][c]=(word>>(bits*slot))&((1<<bits)-1)
    return mat
def oracle():
    cases=0;rng=random.Random(126353)
    for mode,bits,(k,n) in itertools.product(("gptq","awq"),(4,8),((16,64),(32,64),(32,128),(64,192))):
        for _ in range(8):
            matrix=[[rng.randrange(1<<bits) for _ in range(n)] for _ in range(k)]
            words=packed_ref(matrix,bits,mode)
            for perm in (None,rng.sample(range(k),k)) if mode=="gptq" else (None,):
                out=repack_ref(words,k,n,bits,mode,perm)
                want=matrix if perm is None else [matrix[r] for r in perm]
                require(unpack_marlin(out,k,n,bits)==want,"Marlin packed layout oracle")
                cases+=1
    for cc in (61,70,75,80,86,87,89,90,100,120):
        p=expected(cc)
        require((not p)==(cc<80),"architecture gate")
        if p:
            require([len(p[i]) for i in range(1,6)]==[33,33,33,33,12],"geometry matrix")
            require(max(r["shared_mem_bytes"] for r in p[5])==32832,"repack shared ceiling")
            require(all(r["shared_mem_bytes"]==98304 for i in range(1,5) for r in p[i]),"GEMM shared ceiling")
        cases+=1
    for k,n,bits in itertools.product((16,32,64,128,4096),(64,128,192,4096),(4,8)):
        pack=32//bits
        require((k//pack//2)*(n*2)==k*n//pack,"legacy packed output shape")
        require((k//16)*(n//64)*(16*64//pack)==k*n//pack,"complete tile count")
        cases+=1
    return cases

def self_test():
    failures=0
    for cc in (80,86):
        rows=[r for rr in expected(cc).values() for r in rr];check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]]]
        for key,val in (("dtype","u32"),("access","write"),("representation","bad.v1"),("rank",2)):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=val;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["shared_mem_bytes"]=0;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["min_cc"]=61;bads.append(bad)
        bad=copy.deepcopy(rows);bad[-1]["arguments"][-1]["name"]="bad_n";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid Marlin profile admitted")
        try:check_plan(rows,61)
        except ValueError:failures+=1
        else:raise AssertionError("SM61 admitted Marlin")
    print(f"DKR_R126_S9C3A1C5_3A_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,marlin_repack_closed=True,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    records=[x for x in r["extern_inventory"] if x["path"]==Q+"gptq/marlin_ffi.rs"]
    expected_closed=REPACK|GEMM if marlin_gemm_closed else REPACK
    expected_open=set() if marlin_gemm_closed else GEMM
    require(len(records)==6 and {x["name"] for x in records if x["classification"]=="local_cfg_excluded"}==expected_closed and
            {x["name"] for x in records if x["classification"].startswith("review_")}==expected_open,"repack/GEMM exact FFI partition")
    legacy_device(root)
    source=(root/PKG/"marlin.cu").read_text();build=module(root/PKG/"build.py")
    require(build.images(61)==[] and build.plan(61)==[],"no fake SM61 Marlin")
    for cc in (80,86):
        check_plan(build.plan(cc),cc);check_cuda(source,cc)
        for i in range(1,6):check_plan(build.plan(cc,i),cc,i)
    plans={str(cc):dict(profiles=len(build.plan(cc)),images=len(build.images(cc)),max_args=max((len(p["arguments"]) for p in build.plan(cc)),default=0),
        requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in build.plan(cc)]) for cc in (61,80)}
    backend=(root/Q/"gptq/marlin_backend.rs").read_text()
    rt=(root/Q/"gptq/marlin_repack_dynamic.rs").read_text()
    require("super::marlin_repack_dynamic::repack(" in backend and
            '#[cfg(not(feature = "dkr-static-closure-probe"))]\nimpl candle::CustomOp1 for MarlinRepack' in backend,
            "strict repack route")
    for marker in ("k%16!=0","n%64!=0","AWQ repack does not accept a K permutation","validate_perm(&values,k)?",
            "Tensor::from_vec(values,k,device)?","MAX_TENSOR_BYTES","q::dim(k/16)?","q::from_tensors_with_shared(\"marlin_repack\"",
            "q::tensor(out.remove(0),(k/pack/2,q::mul(n,2)?))","typed_marlin_repack_all_variants"):
        require(marker in rt,"repack adapter "+marker)
    helper=(root/Q/"typed_quant_launch.rs").read_text()
    require('family=="marlin_repack"' in helper and "Marlin repack int4 effective pointer alignment" in helper and
            "Marlin repack output int4 pointer alignment" in helper and "max_dynamic_shared_mem_bytes:key.shared" in helper and
            "p.manifest.shared_mem_bytes!=key.shared" in helper and "prevalidate_launch_with_default_shared(&request,device,key.shared)" in helper,
            "typed dynamic shared and alignment")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "marlin", source: "marlin.cu", fast_math: false }' in builder and
            'pkg.name == "marlin" && cc < 80' in builder and 'format!("-DDKR_MARLIN_IMAGE={id}")' in builder,
            "Cudaforge native architecture gate")
    return dict(schema="dkr.r126.s9c3a1c5.3a.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=2,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=0,images_added_sm61=0,profiles_added_sm80=144,images_added_sm80=5,plans=plans,
        projected_master_logical=prior["projected_master_logical"],projected_master_physical_upper=prior["projected_master_physical_upper"],
        active_limits=prior["active_limits"],explicit_unsupported_previous=prior["explicit_unsupported_previous"],
        prior_new_gaps=prior.get("prior_new_gaps",[]),marlin_repack_migrated=True,marlin_gemm_producer_staged=True,
        marlin_gemm_migrated=marlin_gemm_closed,model_loader_switched=marlin_gemm_closed,legacy_device_bodies_preserved=True,
        shared_memory_exact_repack=True,sm61_marlin_profiles=0,gpu_repack_test_staged=True,oracle_cases=oracle(),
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
    print(f"DKR_R126_S9C3A1C5_3A_SOURCE=TRANCHE_COMPLETE guarded_symbols=2 review_remaining=21 custom_remaining=19 vendor_pending_link=2 profiles_added_sm61=0 images_added_sm61=0 profiles_added_sm80=144 images_added_sm80=5 oracle_cases={r['oracle_cases']} marlin_repack_migrated=true marlin_gemm_producer_staged=true marlin_gemm_migrated=false model_loader_switched=false legacy_device_bodies_preserved=true shared_memory_exact_repack=true gpu_repack_test_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
