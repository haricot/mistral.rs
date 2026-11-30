#!/usr/bin/env python3
"""C.4.3: source closure of synchronous borrowed ATS page touching.
CPU geometry/state-machine oracle only; no native compile, ATS or graph evidence.
"""
import argparse
import copy
import itertools
import json
from pathlib import Path
import re
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c4_2_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module

Q="mistralrs-quant/src/"
R="mistralrs-kernel-runtime/src/"
PKG="kernel-packages/cuda/mapped-memory"
STRIDE=4096
THREADS=256
MAX_BLOCKS=4096
LIMIT=1<<30
REPR="ats_borrowed_host_bytes.v1"

def expected(cc):
    return [dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
        operation="memory.mapped.touch_pages.v1",implementation_id="cuda.dkr_mapped_memory_touch_pages.v1",
        entry="dkr_mapped_memory_touch_pages",artifact="mapped_memory.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
        block=[256,1,1],shared_mem_bytes=0,arguments=[
            dict(kind="tensor",name="data",dtype="u8",rank=1,access="read",representation=REPR),
            dict(kind="scalar",name="bytes",dtype="u32")])]

def check_plan(rows,cc):
    require(rows==expected(cc),"exact ATS read-only profile")

def check_cuda(source):
    entries=re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source)
    require(len(entries)==1 and entries[0][0]=="dkr_mapped_memory_touch_pages" and
        re.fullmatch(r'\s*const uint8_t\s*\*\s*data\s*,\s*uint32_t\s+bytes\s*',entries[0][1]),"named ATS native signature")
    for marker in ("kStride=4096","uint64_t(blockIdx.x)*blockDim.x+threadIdx.x",
                   "uint64_t(blockDim.x)*gridDim.x*kStride","offset<bytes;offset+=step",
                   "const volatile uint8_t *address=data+offset","(void)*address",
                   "thread==0 && bytes!=0","const volatile uint8_t *last=data+bytes-1","(void)*last"):
        require(marker in source,"native page-touch marker "+marker)
    require("<<<" not in source and "cudaStream_t" not in source and "cudaMemcpy" not in source,
        "host launcher/copy forbidden")

def geometry(n):
    require(0<n<=LIMIT,"chunk byte budget")
    return min(MAX_BLOCKS,((n+STRIDE-1)//STRIDE+THREADS-1)//THREADS)

def chunks(n):
    while n:
        x=min(n,LIMIT)
        yield x
        n-=x

def policy(cuda,pageable,ats,empty,capture):
    if not cuda:return "unsupported"
    if not pageable or not ats:return "unsupported"
    if empty:return "probe"
    if capture:return "reject"
    return "touch"

def completion(launch,stream,context):
    if not stream and not context:return "abort"
    if not launch or not stream:return "error"
    return "ok"

def oracle():
    cases=0
    # Compare device grid-stride traversal with independently generated page
    # sample indices. Include final-byte touch and unaligned slice starts.
    for n,start in itertools.product((1,2,4095,4096,4097,8191,8192,8193,
        256*4096-1,256*4096,256*4096+1,17*256*4096+17),(0,1,31,4095)):
        g=geometry(n);threads=g*THREADS
        actual=set()
        for t in range(threads):
            actual.update(range(t*STRIDE,n,threads*STRIDE))
        actual.add(n-1)
        want=set(range(0,n,STRIDE))|{n-1}
        require(actual==want and min(actual)==0 and max(actual)==n-1,"page offsets")
        physical={ (start+x)//STRIDE for x in actual}
        require(physical==set(range(start//STRIDE,(start+n-1)//STRIDE+1)),"unaligned physical page coverage")
        cases+=1
    for n in (0,1,LIMIT-1,LIMIT,LIMIT+1,LIMIT+4096,2*LIMIT,2*LIMIT+1,7*LIMIT+17):
        parts=list(chunks(n))
        require(sum(parts)==n and all(0<x<=LIMIT for x in parts) and
                all(x%STRIDE==0 for x in parts[:-1]),"bounded contiguous chunks")
        for p in parts:
            g=geometry(p);require(1<=g<=MAX_BLOCKS and p<2**32,"bounded launch")
        cases+=1
    for cuda,pageable,ats,empty,capture in itertools.product((False,True),repeat=5):
        got=policy(cuda,pageable,ats,empty,capture)
        require((got=="touch")==(cuda and pageable and ats and not empty and not capture),"admission")
        require((got=="probe")==(cuda and pageable and ats and empty),"empty capability probe")
        require((got=="reject")==(cuda and pageable and ats and not empty and capture),"capture rejection")
        cases+=1
    for launch,stream,context in itertools.product((False,True),repeat=3):
        got=completion(launch,stream,context)
        require((got=="abort")==(not stream and not context),"unconfirmed borrow lifetime")
        require((got=="ok")==(launch and stream),"completed launch")
        require((got=="error")==((stream or context) and not(launch and stream)),"drained error")
        cases+=1
    return cases

def self_test():
    failures=0
    for cc in (61,80):
        rows=expected(cc);check_plan(rows,cc)
        bads=[[],rows+rows,expected(80 if cc==61 else 61)]
        for key,value in (("dtype","u64"),("access","write"),("representation","wrong.v1"),("rank",2)):
            bad=copy.deepcopy(rows);bad[0]["arguments"][0][key]=value;bads.append(bad)
        bad=copy.deepcopy(rows);bad[0]["arguments"][1]["dtype"]="u64";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:failures+=1
            else:raise AssertionError("invalid ATS signature admitted")
    print(f"DKR_R126_S9C3A1C4_3_AUDIT_SELF_TEST=PASS negative_cases={failures} oracle_cases={oracle()}")

def audit(root,gptq_reconstruct_closed=False, gptq_gemm_closed=False, marlin_repack_closed=False, marlin_gemm_closed=False, dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,mapped_memory_closed=True,gptq_reconstruct_closed=gptq_reconstruct_closed,gptq_gemm_closed=gptq_gemm_closed,marlin_repack_closed=marlin_repack_closed,marlin_gemm_closed=marlin_gemm_closed,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17 if marlin_gemm_closed else 21 if marlin_repack_closed else 23 if gptq_gemm_closed else 25 if gptq_reconstruct_closed else 27
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    path=Q+"cuda_memory.rs"
    closed=[x for x in r["extern_inventory"] if x["path"]==path]
    require(len(closed)==1 and closed[0]["name"]=="mapped_memory_prefault" and
            closed[0]["classification"]=="module_cfg_excluded" and path in r["module_exclusions"],"exact legacy prefault fence")
    remain=[x for x in r["extern_inventory"] if x["classification"].startswith("review_")]
    require(not any(x["path"] in (path,Q+"embedding/cuda.rs",Q+"embedding/packing.rs") for x in remain),"C.4 residual closure")
    source=(root/PKG/"mapped_memory.cu").read_text();build=module(root/PKG/"build.py");plans={}
    check_cuda(source)
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=2,
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    mod=(root/Q/"lib.rs").read_text();wrapper=(root/Q/"cuda_memory_dynamic.rs").read_text()
    rt=(root/R/"mapped_memory.rs").read_text();lib=(root/R/"lib.rs").read_text()
    require('#[path = "cuda_memory_dynamic.rs"]' in mod and "pub mod mapped_memory;" in lib,"strict/runtime module fences")
    require("mistralrs_kernel_runtime::mapped_memory::prefault_mapped_memory(bytes,device,crate::dkr_cuda::catalog)" in wrapper,
        "strict route")
    require("mapped_prefault_rejects_capture_of_borrowed_memory" in wrapper,"ATS regression retained")
    policy_src=rt[rt.index("pub fn prefault_mapped_memory<'a>"):rt.index("#[cfg(test)]")]
    ordered=["let Device::Cuda(cuda)=device else{return Ok(false)}","context.bind_to_thread()",
        "CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,","CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,",
        "if context.attribute(attr).map_err(err)?!=1{return Ok(false)}","if bytes.is_empty(){return Ok(true)}",
        "outside_capture(&caller)?","let catalog=catalog()?","caller.synchronize()","context.new_stream()",
        "bytes.chunks(CHUNK_BYTES)","chunk.iter().step_by(STRIDE)","chunk[chunk.len()-1]","touch_chunk(chunk,device,&private,catalog)?"]
    pos=-1
    for marker in ordered:
        new=policy_src.find(marker,pos+1);require(new>pos,"host admission order "+marker);pos=new
    for marker in ("CU_STREAM_CAPTURE_STATUS_NONE","result::stream::is_capturing",
        "const CHUNK_BYTES:usize=(MAX_TENSOR_BYTES/STRIDE)*STRIDE","pointer.checked_add(u64::from(count))",
        "access:Access::Read","p.manifest.arguments!=params","memory.mapped.touch_pages.v1",
        "stream.context().cu_ctx()!=device.as_cuda_device()?.cuda_stream().context().cu_ctx()",
        "outside_capture(stream)?","Completion{stream,armed:true}","let drained=completion.drain();",
        "launched?;","drained?;","impl Drop for Completion","self.stream.synchronize()",
        "self.stream.context().synchronize().is_err()","std::process::abort()"):
        require(marker in rt,"mapped service marker "+marker)
    require(rt.index("let drained=completion.drain();")<rt.index("launched?;")<rt.index("drained?;"),"drain even on launch error")
    runtime=rt.split("#[cfg(test)]",1)[0]
    require(all(x not in runtime for x in ("unsafe extern","cudaMemcpy","cuMemPrefetchAsync","cuMemHostRegister","alloc_zeros",
        "Tensor::empty","Tensor::from_vec","SM61","sm61")),"no static ABI, migration, allocation or CC policy")
    legacy=(root/Q/"cuda_memory.rs").read_text()
    native=(root/"mistralrs-quant/kernels/memory/mapped.cu").read_text()
    require("mapped_memory_prefault(" in legacy and "prefault_mapped_pages<<<" in native and
        "cudaStreamSynchronize(s)" in native,"historical GPU touch evidence")
    builder=(root/R/"bin/dkr_package_builder.rs").read_text()
    require('Package { name: "mapped-memory", source: "mapped_memory.cu", fast_math: false }' in builder and
        'pkg.name == "mapped-memory"' in builder,"Cudaforge registration")
    return dict(schema="dkr.r126.s9c3a1c4.3.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=1,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=1,profiles_added_sm80=1,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+1,
        projected_master_physical_upper=prior["projected_master_physical_upper"]+1,active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],
        prior_new_gaps=prior.get("prior_new_gaps",[]),
        c4_source_complete=True,prefault_migrated=True,host_service=True,device_touch_preserved=True,
        capability_gated=True,private_stream=True,borrow_completion_guard=True,fail_stop_unconfirmed_completion=True,
        chunk_budget_preserved=True,ats_hardware_qualified=False,graph_qualified=False,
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
    print(f"DKR_R126_S9C3A1C4_3_SOURCE=TRANCHE_COMPLETE guarded_symbols=1 review_remaining=27 custom_remaining=25 vendor_pending_link=2 profiles_added_sm61=1 profiles_added_sm80=1 images_added=1 oracle_cases={r['oracle_cases']} c4_source_complete=true prefault_migrated=true host_service=true device_touch_preserved=true capability_gated=true private_stream=true borrow_completion_guard=true fail_stop_unconfirmed_completion=true chunk_budget_preserved=true ats_hardware_qualified=false graph_qualified=false projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
