#!/usr/bin/env python3
"""S9C.3A.1C.3 cumulative HQQ/BNB closure: source, named ABI and CPU oracle.
No compiler or GPU; no numerical or performance qualification claim.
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
from dkr_r126_s9c3a_audit import audit as inventory, require, Rust
from dkr_r126_s9c3a1c2_audit import audit as previous
from dkr_r126_s9c3a1c1_audit import macro_inventory
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
K="mistralrs-quant/kernels/"
H="kernel-packages/cuda/hqq"
B="kernel-packages/cuda/bitsandbytes"
DT=("f32","f16","bf16")
WIDTHS=(1,2,3,4,8)
BLOCKS=(64,128,256,512,1024,2048,4096)
BYTE="hqq_plane_msb_u8.v1"
WORD="hqq_plane_msb_i32_3bit.v1"
SCALE="hqq_column_scale.v1"
ZERO="hqq_column_zero.v1"

def expected(family,cc):
    out={}
    def t(name,dt,access="read",repr=None):
        d=dict(kind="tensor",name=name,dtype=dt,rank=1,access=access)
        if repr is not None:d["representation"]=repr
        return d
    def u(names):return [dict(kind="scalar",name=n,dtype="u32") for n in names.split()]
    def add(op,dt,args):
        entry=f"dkr_{family}_{op}_{dt}"
        out[entry]=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
            operation=f"quant.{family}.{op}.{dt}.v1",implementation_id=f"cuda.{entry}.v1",
            entry=entry,artifact=f"{family}.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[256,1,1],shared_mem_bytes=0,arguments=args)
    if family=="hqq":
        add("pack","u8",[t("input","u8"),t("output","u8","write",BYTE)]+u("packed bits"))
        add("pack","u32",[t("input","u32"),t("output","i32","write",WORD)]+u("packed"))
        for dt in DT:
            for wd,repr in (("u8",BYTE),("i32",WORD)):
                add("dequant_"+wd,dt,[t("weight",wd,repr=repr),t("scales",dt,repr=SCALE),
                    t("zeros",dt,repr=ZERO),t("output",dt,"write")]+u("packed width bits" if wd=="u8" else "packed width"))
    else:
        require(family=="bnb","unknown family")
        for dt,mode in itertools.product(DT,("int8","fp4","nf4")):
            repr=f"bnb_{mode}_{'code_index' if mode=='int8' else 'msb_nibble'}.v1"
            args=[t("input","u8",repr=repr),t("absmax","f32",repr="bnb_block_absmax.v1")]
            if mode=="int8":args.append(t("code","f32",repr="bnb_int8_codebook.v1"))
            add(mode,dt,args+[t("output",dt,"write")]+u("elements blocksize"))
    return out

def check_plan(rows,family,cc):
    want=expected(family,cc)
    require(len(rows)==len(want) and {r["entry"]:r for r in rows}==want,"exact HQQ/BNB manifest drift")

def check_cuda(source,family,cc):
    entries={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in entries,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?(\w+)\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"unparsed native argument "+a)
            const,ty,ptr,n=m.groups()
            dt={"float":"f32","__half":"f16","__nv_bfloat16":"bf16","uint32_t":"u32","int32_t":"i32","uint8_t":"u8"}[ty]
            found.append((n,dt,("read" if const else "write") if ptr else None))
        entries[name]=found
    want={n:[(a["name"],a["dtype"],a.get("access")) for a in r["arguments"]] for n,r in expected(family,cc).items()}
    require(entries==want,"named CUDA signature drift")
    require("<<<" not in source and "cudaStream_t" not in source and "cudaMemset" not in source,"legacy host launcher")

def factor(bits):return 10 if bits==3 else 8//bits
def pack_planes(codes,bits,packed):
    f=factor(bits)
    return [sum((codes[i+j*packed]&((1<<bits)-1))<<(bits*(f-j-1)) for j in range(f)) for i in range(packed)]
def unpack_planes(words,bits):
    f=factor(bits)
    return [(v>>(bits*(f-j-1)))&((1<<bits)-1) for j in range(f) for v in words]
def rounded(x,dt):
    if dt=="f32":return struct.unpack("<f",struct.pack("<f",x))[0]
    if dt=="f16":return struct.unpack("<e",struct.pack("<e",x))[0]
    word=struct.unpack("<I",struct.pack("<f",x))[0]
    word=(word+0x7fff+((word>>16)&1))&0xffff0000
    return struct.unpack("<f",struct.pack("<I",word))[0]

NF4=(-1.,-.6961928009986877,-.5250730514526367,-.39491748809814453,-.28444138169288635,
     -.18477343022823334,-.09105003625154495,0.,.07958029955625534,.16093020141124725,
     .24611230194568634,.33791524171829224,.44070982933044434,.5626170039176941,.7229568362236023,1.)
FP4=(0.,.005208333333, .66666667,1.,.33333333,.5,.16666667,.25)

def decode(mode,code,scale,book):
    if mode=="int8":return book[code]*scale
    if mode=="nf4":return NF4[code]*scale
    return FP4[code&7]*scale*(-1. if code&8 else 1.)

def oracle():
    rng=random.Random(126313);cases=0
    for bits in WIDTHS:
        f=factor(bits);mask=(1<<bits)-1
        # Exact byte reconstruction for all 256 codes; 3-bit is a 30-bit word.
        words=list(range(256)) if bits!=3 else [0,0x3fffffff,0x12492492]+[rng.randrange(1<<30) for _ in range(253)]
        for word in words:
            ref=[int(format(word,f"0{f*bits}b")[j*bits:(j+1)*bits],2) for j in range(f)]
            require(unpack_planes([word],bits)==ref and pack_planes(ref,bits,1)==[word],"HQQ codeword roundtrip")
            cases+=1
        for h,w in ((1,1),(3,7),(9,33)):
            packed=h*w
            codes=[rng.randrange(mask+1) for _ in range(packed*f)]
            words=pack_planes(codes,bits,packed)
            ref=[]
            for i in range(packed):
                codeword="".join(format(codes[i+j*packed],f"0{bits}b") for j in range(f))
                ref.append(int(codeword,2))
            require(words==ref and unpack_planes(words,bits)==codes,"HQQ plane addressing")
            cases+=1
            for dt in DT:
                s=[rounded(rng.uniform(.01,2.),dt) for _ in range(w)]
                z=[rounded(rng.uniform(-2.,8.),dt) for _ in range(w)]
                got=[rounded(rounded(code-z[i%w],dt)*s[i%w],dt) for i,code in enumerate(unpack_planes(words,bits))]
                ref=[]
                for plane in range(f):
                    for row in range(h):
                        for col in range(w):
                            code=codes[plane*packed+row*w+col]
                            ref.append(rounded(rounded(code-z[col],dt)*s[col],dt))
                require(got==ref,"HQQ staged dtype arithmetic")
                cases+=1
    # Distinguish the rounded subtraction from a single final rounding.
    for dt in ("f16","bf16"):
        witnesses=0
        for _ in range(128):
            code=rng.randrange(16);z=rounded(rng.uniform(-1,15),dt);s=rounded(rng.uniform(.01,2),dt)
            staged=rounded(rounded(code-z,dt)*s,dt)
            fused=rounded((code-z)*s,dt)
            witnesses+=staged!=fused;cases+=1
        require(witnesses>0,"HQQ intermediate rounding witness")
    require(NF4[7]==0. and NF4[0]==-1. and NF4[15]==1.,"NF4 endpoints")
    require(math.copysign(1.,decode("fp4",8,1.,[]))<0.,"FP4 signed zero")
    require(FP4[1]!=.5 and FP4[3]==1.,"BNB FP4 is not E2M1")
    book=[(i-127)/128. for i in range(256)]
    for mode,block,dt in itertools.product(("int8","fp4","nf4"),BLOCKS,DT):
        for n in (1,block-1,block,block+1,2*block+3):
            bytes_count=n if mode=="int8" else (n+1)//2
            data=[rng.randrange(256) for _ in range(bytes_count)]
            scales=[rng.uniform(.01,3) for _ in range((n+block-1)//block)]
            got=[]
            for i,p in enumerate(data):
                if mode=="int8":got.append(rounded(decode(mode,p,scales[i//block],book),dt))
                else:
                    got.append(rounded(decode(mode,p>>4,scales[(2*i)//block],book),dt))
                    if 2*i+1<n:got.append(rounded(decode(mode,p&15,scales[(2*i)//block],book),dt))
            ref=[rounded(decode(mode,data[i] if mode=="int8" else
                ((data[i//2]>>4) if i%2==0 else (data[i//2]&15)),scales[i//block],book),dt) for i in range(n)]
            require(got==ref and len(got)==n,"BNB nibble/scale/tail oracle")
            cases+=1
    for mode in ("fp4","nf4"):
        for byte in range(256):
            hi,lo=divmod(byte,16)
            got=[decode(mode,byte>>4,1.,book),decode(mode,byte&15,1.,book)]
            require(got==[decode(mode,hi,1.,book),decode(mode,lo,1.,book)],"BNB exhaustive packed byte order")
            cases+=1
    return cases

def self_test():
    failures=0
    for family,cc in itertools.product(("hqq","bnb"),(61,80)):
        rows=list(expected(family,cc).values());check_plan(rows,family,cc)
        bads=[rows[:-1],rows+[rows[0]],list(expected(family,80 if cc==61 else 61).values())]
        for key,value in (("dtype","u64"),("access","write"),("representation","wrong.v1")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=value;bads.append(bad)
        for bad in bads:
            try:check_plan(bad,family,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid profile admitted")
    print(f"DKR_R126_S9C3A1C3_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,embedding_gather_closed=False, embedding_pack_closed=False, mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,hqq_bnb_closed=True,embedding_gather_closed=embedding_gather_closed,embedding_pack_closed=embedding_pack_closed,mapped_memory_closed=mapped_memory_closed,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28 if embedding_pack_closed else 29 if embedding_gather_closed else 30
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    macro=macro_inventory(root)
    require(len(macro["hqq"])==15,"HQQ macro matrix")
    paths={Q+"hqq/ffi.rs",Q+"hqq/bitpack_ffi.rs",Q+"bitsandbytes/ffi.rs"}
    require(paths<=set(r["module_exclusions"]),"HQQ/BNB module exclusions")
    decls=[x for x in r["extern_inventory"] if x["path"] in paths]
    pack={f"launch_pack_{b}bit_kernel" for b in WIDTHS}
    bnb={f"dequantize_blockwise_{d}_{mode}" for d,mode in itertools.product(DT,("int8","fp4","nf4"))}
    require(len(decls)==19 and all(x["classification"]=="module_cfg_excluded" for x in decls),"exact residual declarations")
    require({x["name"] for x in decls if x["kind"]=="symbol"}==pack|bnb and
            sum(x["kind"]=="macro_block" for x in decls)==5,"exact residual partition")
    refs=[x for x in r["qualified_ffi_inventory"] if x["scope"]=="library_source" and
          ((x["module"]=="bitpack_ffi" and x["name"] in pack) or (x["module"]=="ffi" and x["name"] in bnb))]
    require(len(refs)==14 and {x["name"] for x in refs}==pack|bnb and
            all(x["guard"] and x["site"].startswith((Q+"hqq/mod.rs:",Q+"bitsandbytes/op.rs:")) for x in refs),
            "legacy qualified call fences")
    hm=(root/Q/"hqq/mod.rs").read_text()
    # Independently inspect all 15 macro invocations in the legacy function.
    # Rust's lexical inventory cannot resolve paste-generated symbol names.
    parser=Rust(Q+"hqq/mod.rs",hm,{"cuda","dkr-static-closure-probe"},{"cuda","dkr-static-closure-probe"})
    sites=[i for i,t in enumerate(parser.ts) if t=="dequant_for_dtype" and parser.ts[i+1:i+2]==["!"]]
    require(len(sites)==15 and all(parser.guard(i) for i in sites),"HQQ legacy macro call fences")
    require(set(re.findall(r"return dynamic::pack\(&\w+, (\d+)\)",hm))==set(map(str,WIDTHS)) and
            "dynamic::dequantize(&self.w_q,&self.scales,&self.zeros,bits)" in hm and
            "inner.narrow(0,0,self.cfg.group_size.into())?" in hm,"HQQ strict dispatch/padding")
    bm=(root/Q/"bitsandbytes/op.rs").read_text()
    require("super::dynamic::dequantize(input_s,input_l,absmax_s,absmax_l,code_s,code_l," in bm,"BNB strict dispatch")
    plans={}
    for family,pkg in (("hqq",H),("bnb",B)):
        build=module(root/pkg/"build.py");source=(root/pkg/(family+".cu")).read_text()
        for cc in (61,80):
            rows=build.plan(cc);check_plan(rows,family,cc);check_cuda(source,family,cc)
            plans[f"{family}.sm{cc}"]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
                requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    h=(root/H/"hqq.cu").read_text();b=(root/B/"bnb.cu").read_text()
    for marker in ("const T difference=static_cast<T>","static_cast<float>(difference)*static_cast<float>(scale)",
                   "uint64_t(plane)*packed","27-3*plane","8-Bits*(plane+1)"):
        require(marker in h,"HQQ device semantic marker "+marker)
    legacy=(root/K/"bitsandbytes/dequant.cu").read_text()
    original=legacy[legacy.index("__device__ float dDequantizeFP4Tree"):legacy.index("template <typename T, int TILE_SIZE")]
    require(original in b,"BNB legacy CUDA codebook changed")
    for marker in ("if(i>=elements)return;","if(i+1<elements)","absmax[i/blocksize]","code[input[i]]","packed>>4","packed&15"):
        require(marker in b,"BNB tail/codebook marker "+marker)
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    for pkg,src in (("hqq","hqq.cu"),("bitsandbytes","bnb.cu")):
        require(builder.count(f'Package {{ name: "{pkg}", source: "{src}", fast_math: false }}')==1 and
                f'pkg.name == "{pkg}"' in builder,"Cudaforge registration")
    helper=(root/Q/"typed_quant_launch.rs").read_text()
    require(all(x in helper for x in ('family=="hqq" && op=="pack"',"DType::I32=>Ok(ElementType::I32)",
        "DType::I32=>read!(i32)","DType::I32=>alloc!(i32)","DType::I32=>write!(i32)",
        "p.manifest.arguments!=params","MAX_TENSOR_BYTES","drop(out_guards)","drop(guards)")),"typed helper drift")
    hr=(root/Q/"hqq/dynamic.rs").read_text();br=(root/Q/"bitsandbytes/dynamic.rs").read_text()
    require(all(x not in hr+br for x in ("ffi::","clone_dtoh(", ".synchronize(", "to_vec1::<","cudaStream_t")),"legacy/host readback in typed route")
    require("h%f!=0" in hr and "q::count(scales.dims())?!=w" in hr and
            "q::count(zeros.dims())?!=w" in hr,"HQQ geometry")
    require("SUPPORTED_BLOCKSIZE.contains(&blocksize)" in br and "n.div_ceil(2)" in br and
            "n.div_ceil(blocksize)" in br and "q::count(cl.dims())? < 256" in br,"BNB geometry")
    return dict(schema="dkr.r126.s9c3a1c3.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_macro_blocks=5,guarded_symbols=14,guarded_literal_refs=14,guarded_macro_refs=15,
        historical_symbols=29,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=17,profiles_added_sm80=17,images_added=2,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+17,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+2,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],
        prior_new_gaps=prior["explicit_unsupported_new"],
        explicit_unsupported_new=["BNB empty output","HQQ incomplete non-3-bit planes","typed same-context/same-stream policy remains"],
        hqq_plane_layout=True,bnb_tail_safe=True,bnb_codebooks_preserved=True,
        model_scope_fit_proven=False,oracle_cases=oracle(),compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
    print(f"DKR_R126_S9C3A1C3_SOURCE=TRANCHE_COMPLETE guarded_macro_blocks=5 guarded_symbols=14 guarded_literal_refs=14 guarded_macro_refs=15 historical_symbols=29 review_remaining=30 custom_remaining=28 vendor_pending_link=2 profiles_added_sm61=17 profiles_added_sm80=17 images_added=2 oracle_cases={r['oracle_cases']} hqq_plane_layout=true bnb_tail_safe=true bnb_codebooks_preserved=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
