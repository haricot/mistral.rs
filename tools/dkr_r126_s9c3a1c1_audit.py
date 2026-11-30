#!/usr/bin/env python3
"""S9C.3A.1C.1: exact residual ABI classification, not a closure or admission gate."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, Rust, require
from dkr_r126_s9c3a1b3d_audit import audit as previous

Q="mistralrs-quant/src/"
K="mistralrs-quant/kernels/"
CLI="mistralrs-cli/src/commands/bench.rs"
DT=("f32","f16","bf16")
# Policy is per exact path and symbol, never a prefix-based vendor allowlist.
RULES={}
def add(path,names,family,kind,next_step,native,reuse):
    for name in names:
        key=(path,name)
        require(key not in RULES,"duplicate policy key")
        RULES[key]=dict(family=family,kind=kind,next_step=next_step,native_sources=native,reuse_candidate=reuse)
def local(path,names,family,step,native,reuse="none_proven",kind="custom_kernel"):
    add(Q+path,names,family,kind,step,[K+p for p in native],reuse)
local("bitsandbytes/ffi.rs",["dequantize_blockwise_"+d+"_"+t for d in DT for t in ("int8","fp4","nf4")],
      "bitsandbytes","C.3",["bitsandbytes/dequant.cu"],"dequant launch infrastructure only; codebook and absmax differ")
local("hqq/bitpack_ffi.rs",[f"launch_pack_{b}bit_kernel" for b in (1,2,3,4,8)],
      "hqq","C.3",["hqq/hqq_bitpack.cu"],"bitpacking layout must be independently qualified")
local("gptq/ffi.rs",["reconstruct_exllama","reconstruct_gptq","gemm_half_q_half_cuda_part","gemm_half_q_half_alt"],
      "gptq_exllama","C.5",["gptq/q_gemm.cu"],"packed affine representation not interchangeable with GGUF")
local("gptq/marlin_ffi.rs",["marlin_"+fmt+"_4bit_"+d for fmt in ("gptq","awq") for d in ("f16","bf16")]+
      ["gptq_marlin_repack","awq_marlin_repack"],"gptq_marlin","C.5",
      ["marlin/marlin_matmul_f16.cu","marlin/marlin_matmul_bf16.cu","marlin/marlin_matmul_awq_f16.cu",
       "marlin/marlin_matmul_awq_bf16.cu","marlin/marlin_repack.cu"],
      "provider-specific layouts and SM80+ backend; do not admit dummy launchers")
local("lora/dynamic/cuda_ffi.rs",["launch_dynamic_lora_"+d for d in ("f16","bf16")],
      "dynamic_lora_dense","C.6",["lora/dynamic_lora.cu"],"dense GEMV/GEMM building blocks only; preserve adapter routing and accumulation")
local("lora/dynamic/moe_cuda_ffi.rs",["launch_routed_lora_build_metadata"]+
      ["launch_routed_lora_"+op+"_"+d for op in ("direct","grouped_shrink","grouped_expand") for d in DT]+
      ["launch_routed_lora_grouped_wmma_"+d for d in ("f16","bf16")],
      "dynamic_lora_routed","C.6",["lora/routed_moe_lora.cu"],
      "typed MoE routing/reduction candidate; adapter-slot semantics and WMMA admission differ")
local("lora/dynamic/moe_cuda_ffi.rs",["routed_lora_metadata_workspace_size"],
      "dynamic_lora_routed","C.6",["lora/routed_moe_lora.cu"],"checked host workspace sizing; no GPU entry",
      kind="local_host_helper")
local("embedding/cuda.rs",["mistralrs_gather_rows"],"embedding","C.4",["embedding/gather_rows.cu"],
      "indexed-copy infrastructure only; codec decoding and mapped storage lifetime differ")
local("embedding/packing.rs",["mistralrs_pack_embedding_rows"],"embedding","C.4",["embedding/pack_rows.cu"],
      "symmetric INT4/INT8 group packing; not NVFP4/MXFP4")
local("cuda_memory.rs",["mapped_memory_prefault"],"mapped_memory","C.4",["memory/mapped.cu"],
      "mapped host memory lifetime and synchronization contract; not ordinary tensor ABI",
      kind="local_mixed_host_device")
add(CLI,["cudaProfilerStart","cudaProfilerStop"],"cuda_profiler","vendor_runtime_api","3B",[],
    "CUDA runtime API; resolve dependency/link and status contract, no custom kernel profile")
MACROS={
    Q+"afq/ffi.rs":dict(family="afq",count=1,expanded=144,next_step="C.2",
        native_sources=[K+"afq/afq.cu",K+"afq/afq_gemm.cu"],
        reuse_candidate="routed-quant launch infrastructure only; Afq codec currently returns None"),
    Q+"hqq/ffi.rs":dict(family="hqq",count=5,expanded=15,next_step="C.3",
        native_sources=[K+"hqq/hqq.cu"],reuse_candidate="bitpacking/affine infrastructure; HQQ semantics not proven"),
    Q+"mxfp8/cuda.rs":dict(family="mxfp8",count=1,expanded=12,next_step="C.2",
        native_sources=[K+"mxfp8/mxfp8.cu"],reuse_candidate="existing routed MXFP8 E4M3/E8M0; not proof for dense quant/dequant"),
}
EXPECTED_FAMILIES={"afq":1,"hqq":10,"bitsandbytes":9,"gptq_exllama":4,"gptq_marlin":6,
    "dynamic_lora_dense":2,"dynamic_lora_routed":13,"embedding":2,"mapped_memory":1,
    "mxfp8":1,"cuda_profiler":2}
EXPECTED_KINDS={"custom_kernel":40,"custom_kernel_macro":7,"local_host_helper":1,
    "local_mixed_host_device":1,"vendor_runtime_api":2}

def classify(rows):
    out=[];seen=set();blocks=Counter()
    for r in rows:
        path=r["path"];name=r["name"];kind=r["kind"]
        require(r["classification"].startswith("review_") and r["abi"]=='"C"', "unexpected ABI/classification")
        if kind=="macro_block":
            require(name is None and path in MACROS,"unknown residual macro block "+path)
            blocks[path]+=1;policy=MACROS[path]
            evidence={k:v for k,v in policy.items() if k not in ("count","expanded")}
            evidence["kind"]="custom_kernel_macro"
        else:
            key=(path,name)
            require(kind=="symbol" and key in RULES and key not in seen and r["link_name"]==name,
                    "unknown, duplicate or aliased residual symbol "+str(key))
            seen.add(key);evidence=RULES[key]
        require((r["classification"]=="review_external_abi")==(evidence["kind"]=="vendor_runtime_api"),
                "unexpected component classification "+path)
        out.append(dict(record=r,policy=dict(evidence),closed=False,qualified=False))
    require(seen==set(RULES),"missing exact residual symbols")
    require(blocks==Counter({p:x["count"] for p,x in MACROS.items()}),"macro block partition drift")
    require(len(out)==51 and Counter(x["policy"]["family"] for x in out)==Counter(EXPECTED_FAMILIES),"residual family partition")
    require(Counter(x["policy"]["kind"] for x in out)==Counter(EXPECTED_KINDS),"residual kind partition")
    require(len({x["record"]["site"] for x in out})==len(out),"duplicate residual sites")
    return out

def macro_inventory(root):
    # Explicit invocation inventory, not rustc expansion or native symbol proof.
    result={}
    afq=(root/Q/"afq/ffi.rs").read_text()
    matches=re.findall(r"^\s*(dequant_kernel_power_of_2|dequant_kernel_3bit|dequant_kernel_6bit|quant_kernel|qmv_kernel_power_of_2|qmv_kernel_3bit|qmv_kernel_6bit|qmm_kernel)!\(([^()]*)\);",afq,re.M)
    actual=set()
    for op,args in matches:
        parts=[x.strip() for x in args.split(",")]
        if op.endswith(("3bit","6bit")):
            require(len(parts)==3,"AFQ special packing arguments");b=int(op[-4]);g,d,p=parts
        else:
            require(len(parts)==4,"AFQ packing arguments");b,g,d,p=parts;b=int(b)
        require(d==p,"AFQ dtype/postfix mismatch")
        if op.startswith("dequant_kernel"):f="dequantize"
        elif op.startswith("qmv_kernel"):f="qmv"
        elif op=="quant_kernel":f="quantize"
        else:f="qmm"
        require(op.endswith(("3bit","6bit")) or b in (2,4,8),"AFQ unexpected packing variant")
        actual.add(f"afq_{f}_{b}bit_gs{g}_{d}")
    expect={f"afq_{f}_{b}bit_gs{g}_{d}" for f in ("dequantize","qmv","quantize","qmm")
            for b in ((2,3,4,6,8) if f in ("dequantize","qmv") else (2,4,8))
            for g in (32,64,128) for d in DT}
    require(len(matches)==len(actual)==144 and actual==expect,"AFQ invocation matrix drift")
    result["afq"]=sorted(actual)
    hqq=(root/Q/"hqq/ffi.rs").read_text()
    matches=re.findall(r"^\s*dequant_kernel!\((\w+),\s*(\w+),\s*(\w+)\);",hqq,re.M)
    expected={(("i32" if b==3 else "u8"),d,f"{b}bit_{'32' if b==3 else 'u8'}_kernel_{d}") for b in (1,2,3,4,8) for d in DT}
    require(len(matches)==15 and set(matches)==expected,"HQQ invocation matrix drift")
    result["hqq"]=sorted("dequantize_"+p for _,_,p in matches)
    mx=(root/Q/"mxfp8/cuda.rs").read_text()
    calls=re.findall(r"^\s*ffi!\(([^()]*)\);",mx,re.M)
    actual=[]
    for call in calls:
        parts=[x.strip() for x in call.split(",")]
        require(len(parts)==5 and parts[0] in DT,"MXFP8 macro invocation")
        d=parts[0];require(parts[1:]==[f"mxfp8_{op}_{d}" for op in ("quantize","quantize_packed","dequantize","matmul")],
                          "MXFP8 invocation ABI drift")
        actual.extend(parts[1:])
    require(len(calls)==3 and len(set(actual))==12,"MXFP8 invocation matrix drift")
    result["mxfp8"]=sorted(actual)
    require(sum(map(len,result.values()))==171,"macro expansion estimate")
    return result

def fixture():
    rows=[]
    for (p,n),policy in RULES.items():
        rows.append(dict(path=p,name=n,link_name=n,kind="symbol",abi='"C"',site=p+":"+str(len(rows)+1),
            classification="review_external_abi" if policy["kind"]=="vendor_runtime_api" else "review_legacy_candidate"))
    for p,policy in MACROS.items():
        for _ in range(policy["count"]):
            rows.append(dict(path=p,name=None,link_name=None,kind="macro_block",abi='"C"',
                site=p+":"+str(len(rows)+1),classification="review_legacy_candidate"))
    return rows

def self_test():
    rows=fixture();classify(rows)
    bads=[rows[:-1],rows+[rows[0]]]
    for k,v in (("path","unknown.rs"),("name","unreviewed"),("link_name","other"),("abi",'"Rust"'),
                ("classification","review_external_abi"),("kind","static")):
        bad=copy.deepcopy(rows);bad[0][k]=v;bads.append(bad)
    bad=copy.deepcopy(rows);bad[-1]["path"]=Q+"afq/ffi.rs";bads.append(bad)
    bad=copy.deepcopy(rows);bad[1]["site"]=bad[0]["site"];bads.append(bad)
    bad=copy.deepcopy(rows);i=next(i for i,x in enumerate(bad) if x["path"]==CLI);bad[i]["classification"]="review_legacy_candidate";bads.append(bad)
    for bad in bads:
        try:classify(bad)
        except ValueError:pass
        else:raise AssertionError("invalid residual policy admitted")
    print(f"DKR_R126_S9C3A1C1_SELF_TEST=PASS negative_cases={len(bads)} records={len(rows)}")

def audit(root, quant_macros_closed=False, hqq_bnb_closed=False, embedding_gather_closed=False, embedding_pack_closed=False, mapped_memory_closed=False, gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,quant_macros_closed=quant_macros_closed,hqq_bnb_closed=hqq_bnb_closed,embedding_gather_closed=embedding_gather_closed,embedding_pack_closed=embedding_pack_closed,mapped_memory_closed=mapped_memory_closed,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27 if mapped_memory_closed else 28 if embedding_pack_closed else 29 if embedding_gather_closed else (30 if hqq_bnb_closed else (49 if quant_macros_closed else 51))
    require(prior["group_a_remaining"]==prior["group_b_remaining"]==0 and prior["review_remaining"]==expected_review,
            "prior source closure drift")
    r=inventory(root)
    require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    rows=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    if quant_macros_closed:
        # Replay the historical policy against the exact two now-excluded rows;
        # do not silently drop them or waive future provider evidence.
        paths={Q+"afq/ffi.rs",Q+"mxfp8/cuda.rs"}
        closed=[x for x in r["extern_inventory"] if x["path"] in paths and x["kind"]=="macro_block"]
        require(len(closed)==2 and {x["path"] for x in closed}==paths and
                all(x["classification"]=="module_cfg_excluded" for x in closed),"quant successor macro fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if hqq_bnb_closed:
        paths={Q+"hqq/ffi.rs":5,Q+"hqq/bitpack_ffi.rs":5,Q+"bitsandbytes/ffi.rs":9}
        closed=[x for x in r["extern_inventory"] if x["path"] in paths]
        require(len(closed)==19 and all(sum(x["path"]==p for x in closed)==n for p,n in paths.items()) and
                all(x["classification"]=="module_cfg_excluded" for x in closed),"HQQ/BNB successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if embedding_gather_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"embedding/cuda.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mistralrs_gather_rows" and
                closed[0]["classification"]=="module_cfg_excluded","embedding gather successor fence")
        rows += [dict(closed[0],classification="review_legacy_candidate")]
    if embedding_pack_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"embedding/packing.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mistralrs_pack_embedding_rows" and
                closed[0]["classification"]=="module_cfg_excluded","embedding pack successor fence")
        rows += [dict(closed[0],classification="review_legacy_candidate")]
    if mapped_memory_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"cuda_memory.rs"]
        require(len(closed)==1 and closed[0]["name"]=="mapped_memory_prefault" and
                closed[0]["classification"]=="module_cfg_excluded","mapped memory successor fence")
        rows += [dict(closed[0],classification="review_legacy_candidate")]
    if gptq_reconstruct_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"gptq/ffi.rs" and x["name"] in ("reconstruct_exllama","reconstruct_gptq")]
        require(len(closed)==2 and {x["name"] for x in closed}=={"reconstruct_exllama","reconstruct_gptq"} and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"GPTQ reconstruction successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if gptq_gemm_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"gptq/ffi.rs" and x["name"] in ("gemm_half_q_half_cuda_part","gemm_half_q_half_alt")]
        require(len(closed)==2 and {x["name"] for x in closed}=={"gemm_half_q_half_cuda_part","gemm_half_q_half_alt"} and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"GPTQ direct GEMM successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if marlin_repack_closed:
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"gptq/marlin_ffi.rs" and x["name"] in ("gptq_marlin_repack","awq_marlin_repack")]
        require(len(closed)==2 and {x["name"] for x in closed}=={"gptq_marlin_repack","awq_marlin_repack"} and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Marlin repack successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if marlin_gemm_closed:
        names=set(("marlin_gptq_4bit_f16","marlin_gptq_4bit_bf16","marlin_awq_4bit_f16","marlin_awq_4bit_bf16"))
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"gptq/marlin_ffi.rs" and x["name"] in names]
        require(len(closed)==4 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Marlin GEMM successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if dense_lora_closed:
        path=Q+"lora/dynamic/cuda_ffi.rs"
        closed=[x for x in r["extern_inventory"] if x["path"]==path]
        require(len(closed)==2 and {x["name"] for x in closed}=={"launch_dynamic_lora_f16","launch_dynamic_lora_bf16"} and
                all(x["classification"]=="module_cfg_excluded" for x in closed),"Dense LoRA successor fence")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if routed_metadata_closed:
        names={"routed_lora_metadata_workspace_size","launch_routed_lora_build_metadata"}
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"lora/dynamic/moe_cuda_ffi.rs" and x["name"] in names]
        require(len(closed)==2 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Routed metadata successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if routed_simt_closed:
        names={f"launch_routed_lora_{op}_{dt}" for op in ("direct","grouped_shrink","grouped_expand") for dt in ("f32","f16","bf16")}
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"lora/dynamic/moe_cuda_ffi.rs" and x["name"] in names]
        require(len(closed)==9 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Routed SIMT successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    if routed_wmma_closed:
        names={"launch_routed_lora_grouped_wmma_f16","launch_routed_lora_grouped_wmma_bf16"}
        closed=[x for x in r["extern_inventory"] if x["path"]==Q+"lora/dynamic/moe_cuda_ffi.rs" and x["name"] in names]
        require(len(closed)==2 and {x["name"] for x in closed}==names and
                all(x["classification"]=="local_cfg_excluded" for x in closed),"Routed WMMA successor fences")
        rows += [dict(x,classification="review_legacy_candidate") for x in closed]
    classified=classify(rows)
    macro_symbols=macro_inventory(root)
    native_paths=set(r["native_source_inventory"])
    for item in classified:
        require(set(item["policy"]["native_sources"])<=native_paths,"missing tracked producer source")
    # Positive/negative reuse evidence: existing typed support is codec-specific.
    routed=(root/Q/"routed_gemv/dynamic.rs").read_text()
    require('RoutedCodec::Afq { .. } => return Ok(None)' in routed and 'mxfp8_e4m3_group32.v1' in routed
            and 'mxfp8_e8m0_group32.v1' in routed,"routed codec reuse evidence drift")
    require('cudaStreamSynchronize' in (root/K/"memory/mapped.cu").read_text(),"mapped memory synchronization contract drift")
    require('size_t routed_lora_metadata_workspace_size' in (root/K/"lora/routed_moe_lora.cu").read_text(),"host helper contract drift")
    vendor=(root/CLI).read_text()
    require('cudaProfilerStart()' in vendor and 'cudaProfilerStop()' in vendor,"profiler API source drift")
    # All rows remain open; vendor classification does not waive actual link evidence.
    return dict(schema="dkr.r126.s9c3a1c1.source.v1",source_head=r["source_head"],
        status="CLASSIFICATION_COMPLETE",records=classified,families=EXPECTED_FAMILIES,kinds=EXPECTED_KINDS,
        macro_symbol_candidates=macro_symbols,macro_candidate_count=sum(map(len,macro_symbols.values())),
        literal_records=len(RULES),expanded_candidate_estimate=len(RULES)+sum(map(len,macro_symbols.values())),
        review_remaining=expected_review,custom_records_remaining=expected_review-2,vendor_records_pending_link=2,unknown_records=0,
        profiles_added=0,images_added=0,projected_master_logical=prior["projected_master_logical"],
        projected_master_physical_upper=prior["projected_master_physical_upper"],active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],cargo_lock_dirty=r["cargo_lock_dirty"],
        classification_only=True,compilation=False,link_qualified=False,numeric_qualified=False,full_closure=False)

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
    for f,n in sorted(r["families"].items()):print(f"DKR_R126_S9C3A1C1_FAMILY family={f} records={n}")
    for k,n in sorted(r["kinds"].items()):print(f"DKR_R126_S9C3A1C1_KIND kind={k} records={n}")
    print(f"DKR_R126_S9C3A1C1_SOURCE=CLASSIFICATION_COMPLETE records=51 literal=44 macro_blocks=7 macro_candidates={r['macro_candidate_count']} expanded_estimate={r['expanded_candidate_estimate']} custom_remaining=49 vendor_pending_link=2 unknown=0 review_remaining=51 profiles_added=0 images_added=0 projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
