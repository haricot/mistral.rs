#!/usr/bin/env python3
"""C.5.1 — GPTQ and ExLlama reconstruction source closure.
Independent CPU packing/index/geometry oracle, not device execution.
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
from dkr_r126_s9c3a1c4_3_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
PKG="kernel-packages/cuda/gptq-reconstruct"
WIDTHS=(2,3,4,8)
MODES=("gptq","exllama")
CLOSED={"reconstruct_exllama","reconstruct_gptq"}
OPEN={"gemm_half_q_half_cuda_part","gemm_half_q_half_alt"}

def expected(cc):
    out={}
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    for mode,bits in itertools.product(MODES,WIDTHS):
        op=f"{mode}{bits}"
        entry=f"dkr_gptq_reconstruct_{op}_f16"
        args=[t("weight","i32",repr=f"{mode}_weight_{bits}bit_i32.v1"),
              t("zeros","i32",repr=f"gptq_zero_{bits}bit_minus_one_i32.v1"),
              t("scales","f16"),
              t("index","i32",repr="gptq_group_index_i32.v1" if mode=="gptq" else "exllama_row_permutation_i32.v1"),
              t("output","f16","write")]
        args.extend(dict(kind="scalar",name=n,dtype="u32") for n in ("k","n","groups"))
        out[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation=f"quant.gptq_reconstruct.{op}.f16.v1",implementation_id=f"cuda.{entry}.v1",
            entry=entry,artifact="gptq_reconstruct.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[128,1,1],shared_mem_bytes=0,arguments=args)
    return out

def check_plan(rows,cc):
    want=expected(cc)
    require(len(rows)==len(want) and {r["entry"]:r for r in rows}==want,"exact reconstruction profiles")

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
            found.append((n,dt,("read" if const else "write") if ptr else None))
        entries[name]=found
    want={n:[(a["name"],a["dtype"],a.get("access")) for a in row["arguments"]] for n,row in expected(cc).items()}
    require(entries==want,"named CUDA signature matrix")
    require("<<<" not in source and "cudaStream_t" not in source and "__syncthreads" not in source,
        "host launcher or divergent barrier")
    for mode,bits in itertools.product(MODES,WIDTHS):
        require(f"{mode}<{bits}>(weight,zeros,scales,index,output,k,n,groups)" in source,"native specialization")
    for marker in ("if(shift+Bits>32)","uint32_t(p[(bit/32+1)*stride])<<(32-shift)",
        "uint32_t(g)>=groups","code<Bits>(zeros+uint64_t(g)*zw,column,1))+1",
        "__hmul(__int2half_rn(q-z)","row/(k/groups)","row/32*Bits",
        "dequant_2bit_16","dequant_3bit_32","dequant_4bit_8_prep_zero","dequant_4bit_8_gptq","dequant_8bit_8",
        "__hmul2(scale,dq[j])","index[row+2*j]","uint32_t(lo)<k","uint32_t(hi)<k"):
        require(marker in source,"native reconstruction marker "+marker)

def f16(x):return struct.unpack("<e",struct.pack("<e",x))[0]
def pack(values,bits):
    v=sum(q<<(i*bits) for i,q in enumerate(values))
    return [(v>>(32*j))&0xffffffff for j in range(len(values)*bits//32)]
def unpack(words,i,bits):
    b=i*bits;w,s=divmod(b,32)
    v=words[w]>>s
    if s+bits>32:v|=words[w+1]<<(32-s)
    return v&((1<<bits)-1)
def shuffle_ref(words,bits):
    # Independent reference of the legacy qdq shuffle routines on one tile.
    if bits==8:return list(words)
    if bits in (2,4):
        out=[]
        for word in words:
            z=0
            for i in range(16//bits):
                a=(word>>(2*i*bits))&((1<<bits)-1)
                b=(word>>((2*i+1)*bits))&((1<<bits)-1)
                z|=(a<<(i*bits))|(b<<(16+i*bits))
            out.append(z)
        return out
    a,b,c=words;d=c>>26
    c=((c<<4)|(b>>28))&0xffffffff
    b=((b<<2)|(a>>30))&0xffffffff
    out=[]
    for j,w in enumerate((a,b,c)):
        z=0
        for i in range(5):
            z|=((w>>(i*6))&7)<<(i*3)
            z|=((w>>(i*6+3))&7)<<(i*3+16)
        z|=((d>>j)&1)<<15
        z|=((d>>(j+3))&1)<<31
        out.append(z)
    return out
def exllama_decode(words,i,bits):
    if bits==8:return unpack(words,i,bits)
    if bits==3 and i>=30:
        return sum(((w>>(15+16*(i-30)))&1)<<b for b,w in enumerate(words))
    width=10 if bits==3 else 32//bits
    word,j=divmod(i,width)
    return (words[word]>>(j//2*bits+16*(j%2)))&((1<<bits)-1)
def valid_index(values,groups,mode):
    if mode=="gptq":return all(0<=v<groups for v in values)
    return sorted(values)==list(range(len(values)))

def oracle():
    cases=0;rng=random.Random(126351)
    for bits in WIDTHS:
        mask=(1<<bits)-1
        vectors=[[0]*32,[mask]*32,list(i&mask for i in range(32))]
        for i in range(32):
            for value in (1,mask):
                v=[0]*32;v[i]=value;vectors.append(v)
        vectors.extend([rng.randrange(mask+1) for _ in range(32)] for _ in range(128))
        for values in vectors:
            words=pack(values,bits)
            require([unpack(words,i,bits) for i in range(32)]==values,"GPTQ cross-word packing")
            shuffled=shuffle_ref(words,bits)
            require([exllama_decode(shuffled,i,bits) for i in range(32)]==values,"ExLlama shuffled layout")
            cases+=2
        # Reconstruct a matrix with arbitrary group index or a row permutation.
        for k,n,groups in ((32,32,1),(64,32,2),(128,64,2),(256,32,1)):
            for mode in MODES:
                ids=[rng.randrange(groups) for _ in range(k)] if mode=="gptq" else rng.sample(range(k),k)
                require(valid_index(ids,groups,mode),"valid index")
                values=[[rng.randrange(mask+1) for _ in range(n)] for _ in range(k)]
                zero=[[rng.randrange(mask+1) for _ in range(n)] for _ in range(groups)]
                scales=[[f16(rng.choice((0.,.0625,.5,1.,2.,.003))) for _ in range(n)] for _ in range(groups)]
                packed=[pack([values[r][c] for r in range(k)],bits) for c in range(n)]
                zwords=[pack(row,bits) for row in zero]
                if mode=="exllama":
                    packed=[[w for start in range(0,len(words),bits) for w in shuffle_ref(words[start:start+bits],bits)] for words in packed]
                got=[[None]*n for _ in range(k)];ref=[[None]*n for _ in range(k)]
                tile=32 if mode=="exllama" or bits==3 else 32//bits
                for row in range(0,k,tile):
                    for column in range(n):
                        for r in range(row,row+tile):
                            g=ids[r] if mode=="gptq" else r//(k//groups)
                            dst=r if mode=="gptq" else ids[r]
                            q=unpack(packed[column],r,bits) if mode=="gptq" else exllama_decode(packed[column][r//32*bits:(r//32+1)*bits],r%32,bits)
                            z=unpack(zwords[g],column,bits)+1
                            require(got[dst][column] is None,"unique output ownership")
                            got[dst][column]=f16((q-z)*scales[g][column])
                            ref[dst][column]=f16((values[r][column]-zero[g][column]-1)*scales[g][column])
                require(got==ref and all(all(x is not None for x in row) for row in got),"reconstruction oracle")
                cases+=1
    for vals,g,mode,want in (([0,0,1,1],2,"gptq",True),([0,-1],2,"gptq",False),
            ([0,2],2,"gptq",False),([3,1,0,2],2,"exllama",True),([0,0,1,1],2,"exllama",False),
            ([0,1,2,-1],2,"exllama",False),([0,1,2,4],2,"exllama",False)):
        require(valid_index(vals,g,mode)==want,"index admission");cases+=1
    for k,n,bits in itertools.product((32,64,128,256),(32,64,128,160,544),WIDTHS):
        tile=32 if bits==3 else 32//bits
        require(k%tile==0 and k*bits//32*32==k*bits and n*bits//32*32==n*bits,"packed dimensions")
        require(((n+127)//128)*128>=n,"column tail geometry");cases+=1
    return cases

def self_test():
    failures=0
    for cc in (61,80):
        rows=list(expected(cc).values());check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],list(expected(80 if cc==61 else 61).values())]
        for key,value in (("dtype","u32"),("access","write"),("representation","wrong.v1"),("rank",2)):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=value;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][3]["representation"]="exllama_row_permutation_i32.v1";bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][4]["access"]="read";bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][-1]["name"]="bad_groups";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid reconstruction profile admitted")
    print(f"DKR_R126_S9C3A1C5_1_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,gptq_reconstruct_closed=True,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    path=Q+"gptq/ffi.rs"
    declarations=[x for x in r["extern_inventory"] if x["path"]==path]
    expected_closed=CLOSED|OPEN if gptq_gemm_closed else CLOSED
    expected_open=set() if gptq_gemm_closed else OPEN
    require(len(declarations)==4 and {x["name"] for x in declarations if x["classification"]=="local_cfg_excluded"}==expected_closed and
            {x["name"] for x in declarations if x["classification"].startswith("review_")}==expected_open,"exact reconstruction/direct GEMM partition")
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(len([x for x in remain if x["path"]==Q+"gptq/marlin_ffi.rs"])==(0 if marlin_gemm_closed else 4 if marlin_repack_closed else 6),"Marlin residual partition")
    source=(root/PKG/"gptq_reconstruct.cu").read_text();build=module(root/PKG/"build.py");plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    mod=(root/Q/"gptq/mod.rs").read_text();rt=(root/Q/"gptq/reconstruct_dynamic.rs").read_text()
    integration=(root/Q/"gptq/gptq_cuda.rs").read_text()
    require("mod reconstruct_dynamic;" in mod and "reconstruct_dynamic::reconstruct(" in integration and
            "return a.matmul(&dense);" in integration and integration.index("return a.matmul(&dense);")<integration.index("let (a, a_l) = a.storage_and_layout()"),
            "typed early dispatch before legacy pointers")
    require('#[cfg(not(feature = "dkr-static-closure-probe"))]\nuse super::ffi::{reconstruct_exllama, reconstruct_gptq};' in integration and
            '#[cfg(not(feature = "dkr-static-closure-probe"))]\nthread_local!' in integration and
            ("#[cfg(not(feature = \"dkr-static-closure-probe\"))]\n    fn gptq_gemm(" in integration
             if gptq_gemm_closed else "strict GPTQ reconstruction must use typed dispatch" in integration),"legacy cache/import fences")
    require("reconstruct_dynamic::packed_words(in_dim,3)?" in integration and "reconstruct_dynamic::packed_words(out_dim,3)?" in integration and
            "(scale_and_zero_size, packed_n)" in integration,"three-bit loader shapes")
    for marker in ("struct ReconstructionIndex","validate_index(&values,groups,mode)?","Tensor::from_vec(values,k,weight.device())?",
        "index.to_device(&Device::Cpu)?.to_vec1::<i32>()?","seen[i]","v as usize>=groups",
        "q::check(weight,device,DType::I32,&[pw,n])?","q::check(zeros,device,DType::I32,&[groups,pz])?",
        "q::check(scales,device,DType::F16,&[groups,n])?","(k/groups)%32!=0",
        "q::Output::new(\"output\",DType::F16,q::mul(k,n)?,None)",
        "q::from_tensors(\"gptq_reconstruct\"","q::tensor(out.remove(0),(k,n))"):
        require(marker in rt,"runtime marker "+marker)
    runtime=rt[rt.index("pub(super) fn reconstruct("):rt.index("#[cfg(test)]")]
    require(all(x not in runtime for x in ("to_vec","to_device","unsafe extern","get_tmp_dq_buffer","cudaStream_t")),"no inference readback or legacy reconstruction ABI")
    require("typed_gptq_reconstruction_all_widths" in rt and "typed_exllama_shuffled_permutation_all_widths" in rt,"GPU tests staged")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "gptq-reconstruct", source: "gptq_reconstruct.cu", fast_math: false }' in builder and
            'pkg.name == "gptq-reconstruct"' in builder and all(h in builder for h in ("qdq_2.cuh","qdq_3.cuh","qdq_4.cuh","qdq_8.cuh","qdq_util.cuh")),"Cudaforge watched headers")
    return dict(schema="dkr.r126.s9c3a1c5.1.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=2,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=8,profiles_added_sm80=8,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+8,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        gptq_crossword3=True,exllama_shuffled=True,private_index_snapshot=True,index_validated_on_admission=True,
        fresh_dense_output=True,typed_reconstruction=True,direct_gemm_migrated=gptq_gemm_closed,marlin_migrated=marlin_gemm_closed,
        gpu_tests_staged=True,oracle_cases=oracle(),model_scope_fit_proven=False,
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
    print(f"DKR_R126_S9C3A1C5_1_SOURCE=TRANCHE_COMPLETE guarded_symbols=2 review_remaining=25 custom_remaining=23 vendor_pending_link=2 profiles_added_sm61=8 profiles_added_sm80=8 images_added=1 oracle_cases={r['oracle_cases']} gptq_crossword3=true exllama_shuffled=true private_index_snapshot=true index_validated_on_admission=true fresh_dense_output=true typed_reconstruction=true direct_gemm_migrated=false marlin_migrated=false gpu_tests_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
