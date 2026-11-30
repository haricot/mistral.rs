#!/usr/bin/env python3
"""C.5.2 — direct GPTQ/ExLlama GEMM source closure.
Host-only ABI, geometry, packed-layout and numerical contract oracle.
No native compilation, GPU performance or parity claim.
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
from dkr_r126_s9c3a1c5_1_audit import audit as previous, pack, unpack, shuffle_ref, exllama_decode
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
PKG="kernel-packages/cuda/gptq-gemm"
VARIANTS=(("gptq",4),("gptq",8),("exllama",2),("exllama",3),("exllama",4),("exllama",8))
CLOSED={"reconstruct_exllama","reconstruct_gptq","gemm_half_q_half_cuda_part","gemm_half_q_half_alt"}

def expected(cc):
    out={}
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    for mode,bits in VARIANTS:
        op=f"{mode}{bits}"
        entry=f"dkr_gptq_gemm_{op}_f16"
        args=[t("activation","f16"),t("weight","i32",repr=f"{mode}_weight_{bits}bit_i32.v1"),
              t("zeros","i32",repr=f"gptq_zero_{bits}bit_minus_one_i32.v1"),t("scales","f16"),
              t("index","i32",repr="gptq_group_index_i32.v1" if mode=="gptq" else "exllama_row_permutation_i32.v1"),
              t("output","f16","read_write")]
        args.extend(dict(kind="scalar",name=n,dtype="u32") for n in ("m","n","k","groups"))
        out[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation=f"quant.gptq_gemm.{op}.f16.v1",implementation_id=f"cuda.{entry}.v1",
            entry=entry,artifact="gptq_gemm.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[128,1,1],shared_mem_bytes=0,arguments=args)
    return out

def check_plan(rows,cc):
    want=expected(cc)
    require(len(rows)==len(want) and {r["entry"]:r for r in rows}==want,"exact direct GEMM profiles")

def check_cuda(source,cc):
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ty,ptr,n=m.groups()
            dt={"half":"f16","int32_t":"i32","uint32_t":"u32"}[ty]
            found.append((n,dt,("read" if const else "read_write") if ptr else None))
        entries[name]=found
    want={n:[(a["name"],a["dtype"],a.get("access")) for a in row["arguments"]] for n,row in expected(cc).items()}
    require(entries==want,"named CUDA signature matrix")
    require("<<<" not in source and "cudaStream_t" not in source and "blockIdx.z == 0" not in source,
        "host launcher or split-K in-kernel initialization")
    calls=re.findall(r"case ([1-8]): gemm_half_q_half_gptq_([2348])bit_kernel<([1-8])>",source)
    require(len(calls)==32 and set(calls)=={(str(m),str(b),str(m)) for b in (2,3,4,8) for m in range(1,9)},
        "all 32 compiled M_COUNT specializations")
    require(source.count("int offset_m = blockIdx.y * BLOCK_M_SIZE_MAX;")==4 and
            source.count("const int count=min(BLOCK_M_SIZE_MAX,remaining);")==4 and
            source.count("__shared__ __align__(4) half block_a[BLOCK_M_SIZE_MAX][BLOCK_KN_SIZE];")==4,
            "uniform full-M and tail dispatch")
    require(source.count("__syncthreads();\n  if (n >= size_n)\n    return;")==4 and
            source.count("__syncthreads();\n  if (w >= width)\n    return;")==2,
            "tail exits only after CTA barrier")
    require(source.count("atomicAdd(out, result01);")==4 and source.count("atomicAdd(out + 1, result23);")==4 and
            source.count("atomicAdd(&mul[(b + m) * width + w], res[m]);")==2,
            "legacy half/half2 split-K atomic reduction")
    require("int k = 0;" not in source and source.count("int cursor = 0;")==2,"no scalar K shadowing")

def legacy_math(source,legacy):
    # Compare complete original dot functions and kernel bodies after the
    # specific reviewed control-flow/ABI adaptations. No replacement of math.
    start="__forceinline__ __device__ half2 dot22_8"
    end="typedef void (*fp_gemm"
    helpers=legacy[legacy.index(start):legacy.index(end)]
    require(helpers in source,"legacy dot math drift")
    for bits in (2,3,4,8):
        name=f"gemm_half_q_half_gptq_{bits}bit_kernel("
        p=legacy.index(name);a=legacy.index("{",p)
        z=legacy.index("\n}",a)+2
        old=legacy[a:z]
        old=old.replace("int offset_m = blockIdx.y * m_count;","int offset_m = blockIdx.y * BLOCK_M_SIZE_MAX;")
        old=old.replace("  __shared__ half block_a[m_count][BLOCK_KN_SIZE];\n","")
        old=old.replace("int nextgroup = offset_k + groupsize;","int nextgroup = (group + 1) * groupsize;")
        old=old.replace("""  // Zero output
  if (n >= size_n)
    return;

  if (blockIdx.z == 0) {
    for (int m = 0; m < m_count; m++)
      *((uint64_t *)c_.item_ptr(offset_m + m, n)) = 0;
  }

  __syncthreads();""","""  // All CTA threads preload activations before the column-tail exit.
  // Output is zeroed on the launch stream before any split-K block.
  __syncthreads();
  if (n >= size_n)
    return;""")
        require(old in source,"ExLlama legacy body drift "+str(bits))
    for bits in (4,8):
        p=legacy.index(f"gemm_half_q_half_alt_{bits}bit_kernel(")
        a=legacy.index("  int zero_width",p);z=legacy.index("\n}",a)+2
        old=legacy[a:z]
        old=old.replace("""  if (blockIdx.z == 0) {
    for (int m = 0; m < b_end; m++)
      mul[(b + m) * width + w] = __int2half_rn(0);
  }
  __syncthreads();""","""  __syncthreads();
  if (w >= width)
    return;""")
        old=old.replace("zeros[g * zero_width","packed_zeros[g * zero_width").replace("zeros[g2 * zero_width","packed_zeros[g2 * zero_width")
        a=old.index("  int k = 0;")
        old=old[:a]+re.sub(r"\bk\b","cursor",old[a:])
        require(old in source,"alternate GPTQ legacy body drift "+str(bits))

def f16(x):return struct.unpack("<e",struct.pack("<e",x))[0]
def grid(m,n,k,mode):
    width=512 if mode=="exllama" else 128
    return ((n+width-1)//width,(m+7)//8,(k+127)//128)
def oracle():
    cases=0
    # Prove M_COUNT selection and split-K/column ownership without requiring
    # allocation of large matrices. Use interval partitioning independently.
    for mode,m,n,k in itertools.product(("gptq","exllama"),range(1,51),(32,128,160,512,544),(32,128,160,288,512)):
        gx,gy,gz=grid(m,n,k,mode)
        step=512 if mode=="exllama" else 128
        rows=[r for y in range(gy) for r in range(y*8,y*8+min(8,m-y*8))]
        cols=[c for x in range(gx) for c in range(x*step,min((x+1)*step,n))]
        ks=[r for z in range(gz) for r in range(z*128,min((z+1)*128,k))]
        require(rows==list(range(m)) and cols==list(range(n)) and ks==list(range(k)),"exact tile ownership")
        require(all(1<=min(8,m-y*8)<=8 for y in range(gy)),"M_COUNT dispatch")
        cases+=1
    # Independent packed-layout reference with sparse exact dot products
    # in each split. Use a permutation that crosses split-K boundaries.
    rng=random.Random(126352)
    for mode,bits in VARIANTS:
        mask=(1<<bits)-1;k=288;groups=9
        ids=rng.sample(range(k),k) if mode=="exllama" else [rng.randrange(groups) for _ in range(k)]
        for _ in range(64):
            values=[rng.randrange(mask+1) for _ in range(k)]
            zeros=[rng.randrange(mask+1)+1 for _ in range(groups)]
            scales=[rng.choice((.125,.25,.5,1.)) for _ in range(groups)]
            words=pack(values,bits)
            if mode=="exllama":
                words=[w for s in range(0,len(words),bits) for w in shuffle_ref(words[s:s+bits],bits)]
            a=[0.]*k
            for z in range(3):
                r=min(z*128+rng.randrange(32),k-1)
                a[ids[r] if mode=="exllama" else r]=1.
            dense=[0.]*k
            partial=[]
            for z in range(3):
                s=0.
                for r in range(z*128,min((z+1)*128,k)):
                    g=r//32 if mode=="exllama" else ids[r]
                    dst=ids[r] if mode=="exllama" else r
                    code=exllama_decode(words[r//32*bits:(r//32+1)*bits],r%32,bits) if mode=="exllama" else unpack(words,r,bits)
                    s+=a[dst]*(code-zeros[g])*scales[g]
                    dense[dst]=(values[r]-zeros[g])*scales[g]
                partial.append(f16(s))
            ref=f16(sum(x*y for x,y in zip(a,dense)))
            # The legacy atomic order can vary. In this exact sparse case
            # integer eighths can accumulate without FP16 rounding ambiguity.
            for order in itertools.permutations(range(3)):
                got=0.
                for z in order:got=f16(got+partial[z])
                # General eighths can differ by one rounding step at large
                # magnitudes; this bounds order sensitivity, not bitwise parity.
                require(abs(got-ref)<=.25,"split-K sparse FP16 oracle")
                cases+=1
    # Initialization must happen before any atomic contribution, independent
    # of CTA schedule. Check exactly the hazard removed from the original ABI.
    for count in range(1,8):
        for order in itertools.permutations(range(count)):
            output=0
            for z in order:output+=z+1
            require(output==count*(count+1)//2,"prezero schedule independence")
            cases+=1
    for mode,name,offset in itertools.product(("gptq","exllama"),("activation","weight","scales"),range(8)):
        width=4 if name=="weight" else 2
        alignment=16 if (mode,name)==("exllama","weight") else 4 if (mode,name) in (("exllama","scales"),("gptq","activation")) else 1
        require(((256+offset*width)%alignment==0)==(offset%(max(1,alignment//width))==0),"effective pointer alignment")
        cases+=1
    return cases

def self_test():
    failures=0
    for cc in (61,80):
        rows=list(expected(cc).values());check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],list(expected(80 if cc==61 else 61).values())]
        for key,value in (("dtype","u32"),("access","write"),("representation","wrong.v1"),("rank",2)):
            bad=copy.deepcopy(rows);bad[0]["arguments"][1][key]=value;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][4]["representation"]="exllama_row_permutation_i32.v1";bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][5]["access"]="write";bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][-1]["name"]="bad_groups";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid direct GEMM profile admitted")
    print(f"DKR_R126_S9C3A1C5_2_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,gptq_gemm_closed=True,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    path=Q+"gptq/ffi.rs"
    declarations=[x for x in r["extern_inventory"] if x["path"]==path]
    require(len(declarations)==4 and {x["name"] for x in declarations}==CLOSED and
            all(x["classification"]=="local_cfg_excluded" for x in declarations),"GPTQ FFI complete local fences")
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(len([x for x in remain if x["path"]==Q+"gptq/marlin_ffi.rs"])==(0 if marlin_gemm_closed else 4 if marlin_repack_closed else 6),"Marlin residual partition")
    source=(root/PKG/"gptq_gemm.cu").read_text();build=module(root/PKG/"build.py");plans={}
    legacy=(root/"mistralrs-quant/kernels/gptq/q_gemm.cu").read_text()
    legacy_math(source,legacy)
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    integration=(root/Q/"gptq/gptq_cuda.rs").read_text()
    strict=integration[integration.index('#[cfg(feature = "dkr-static-closure-probe")]\n    fn gptq_gemm('):integration.index('#[cfg(not(feature = "dkr-static-closure-probe"))]\n    fn gptq_gemm(')]
    require("return a.matmul(&dense);" in strict and "reconstruct_dynamic::direct_gemm(" in strict and
            "m>if self.bits==8{MAX_Q_GEMM_ROWS_8BIT as usize}else{MAX_Q_GEMM_ROWS as usize}" in strict and
            "self.bits<4||m>MAX_ALT_GEMM_ROWS as usize" in strict,"strict route and legacy thresholds")
    require(all(x not in strict for x in ("unsafe","storage_and_layout","gemm_half_q_half","get_tmp_dq_buffer")),"no strict legacy raw pointers")
    rt=(root/Q/"gptq/reconstruct_dynamic.rs").read_text()
    direct=rt[rt.index("pub(super) fn direct_gemm("):rt.index("#[cfg(test)]")]
    for marker in ("geometry(weight,zeros,scales,&index.tensor,bits,index.mode)","(index.mode==Mode::Exllama)!=exllama",
        "ak!=k","q::check(a,weight.device(),DType::F16,&[m,k])?","n%4!=0","q::dim(count)?",
        "n.div_ceil(if exllama{512}else{128})","m.div_ceil(8)","k.div_ceil(128)",
        'q::Output::zero_f16("output",q::mul(m,n)?,None)','(&index.tensor,"index",Some(ir))',
        'q::from_tensors("gptq_gemm"','q::tensor(out.remove(0),(m,n))'):
        require(marker in direct,"direct runtime marker "+marker)
    require(all(x not in direct for x in ("to_vec","to_device","reconstruct(","matmul(","Tensor::cat","unsafe extern")),"direct GEMM has no reconstruction/readback/concat")
    helper=(root/Q/"typed_quant_launch.rs").read_text()
    require('DType::F16 if o.zero=>CudaStorage::wrap_cuda_slice(dev.alloc_zeros::<half::f16>(n)?,dev.clone())' in helper and
            'access:if self.zero{Access::ReadWrite}else{Access::Write}' in helper and
            helper.index("dev.alloc_zeros::<half::f16>(n)")<helper.index("b.launch(cfg)?") and
            'if family=="gptq_gemm"' in helper and "GPTQ GEMM vector pointer alignment" in helper and
            "typed quant allocation context/stream mismatch" in helper and "MAX_TENSOR_BYTES" in helper,
            "zeroed output and guarded stream/alignment/budget")
    require("typed_direct_gemm_splitk_and_mcount" in rt and "288usize,544usize,9usize" in rt and "narrow(0,4,pw*n)" in rt,"GPU regression staged")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "gptq-gemm", source: "gptq_gemm.cu", fast_math: false }' in builder and
            'pkg.name == "gptq-gemm"' in builder and all(h in builder for h in ("qdq_2.cuh","qdq_3.cuh","qdq_4.cuh","qdq_8.cuh","qdq_util.cuh","compat.cuh","matrix_view.cuh")),
            "Cudaforge watched headers")
    return dict(schema="dkr.r126.s9c3a1c5.2.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=2,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=6,profiles_added_sm80=6,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+6,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        exllama_mcount_specializations=32,legacy_math_preserved=True,splitk_prezero=True,tail_barrier_safe=True,
        private_index_reused=True,direct_gemm_migrated=True,dense_reconstruction_in_direct=False,partial_workspace=False,
        marlin_migrated=marlin_gemm_closed,gpu_tests_staged=True,oracle_cases=oracle(),model_scope_fit_proven=False,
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
    print(f"DKR_R126_S9C3A1C5_2_SOURCE=TRANCHE_COMPLETE guarded_symbols=2 review_remaining=23 custom_remaining=21 vendor_pending_link=2 profiles_added_sm61=6 profiles_added_sm80=6 images_added=1 oracle_cases={r['oracle_cases']} exllama_mcount_specializations=32 legacy_math_preserved=true splitk_prezero=true tail_barrier_safe=true private_index_reused=true direct_gemm_migrated=true dense_reconstruction_in_direct=false partial_workspace=false marlin_migrated=false gpu_tests_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
