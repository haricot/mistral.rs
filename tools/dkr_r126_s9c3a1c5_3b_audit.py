#!/usr/bin/env python3
"""C.5.3B: Marlin exact catalog admission and independent stripe scheduler.
Source evidence and CPU oracle, not native compilation or GPU qualification.
"""
import argparse
import itertools
import json
from pathlib import Path
import random
import re
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c5_3a_audit import audit as previous, expected, GEMM, REPACK

Q="mistralrs-quant/src/"
R="mistralrs-kernel-runtime/src/"
PKG="kernel-packages/cuda/marlin"
SHARED=98304
MAX_PAR=16

def table():
    rows=expected(80)
    out={}
    for i in (1,3):
        for p in rows[i]:
            op=p["operation"].split(".")[2]
            mode,mb,tn,tk,g=re.fullmatch(r"(gptq|awq)_m(\d+)_n(\d+)_k(\d+)_g(col|64|128)",op).groups()
            out[op]=(mode=="awq",int(mb),int(tn),int(tk),-1 if g=="col" else int(g),p["block"][0])
    return out

def group_tag(k,groups):
    if k<=0 or groups<=0 or k%groups:return None
    if groups==1:return -1
    return k//groups if k//groups in (64,128) else None

def tiles(k,n,groups,awq,available=None):
    g=group_tag(k,groups)
    return {op:t for op,t in table().items() if t[0]==awq and t[4]==g and k%t[3]==0 and n%t[2]==0 and (available is None or op in available)}

def choose(available,left):
    options=[]
    for op,t in available.items():
        awq,mb,tn,tk,g,threads=t
        cap=mb*16
        if left<=cap:
            if (left+15)//16!=mb:continue
            m,par=left,1
        else:
            par=min(left//cap,MAX_PAR);m=cap*par
        options.append(((m,(-tn,-tk) if left<=16 else (tn,tk)),op,m,par))
    require(bool(options),"no M tile")
    _,op,m,par=max(options)
    return op,m,par

def geometry(k,n,groups,t,m,par):
    _,mb,tn,tk,g,_=t
    require(m>0 and 1<=par<=MAX_PAR and k%tk==0 and n%tn==0,"tile geometry")
    require((par==1 and (m+15)//16==mb) or (par>1 and m==mb*16*par),"M parallel geometry")
    require(group_tag(k,groups)==g,"group tag")
    kt,nt=k//tk,n//tn
    if g>=tk:require(kt%(g//tk)==0,"group rounding")
    grid=nt*par
    require(0<kt*grid+max(kt,grid)<=2**31-1,"signed ceil bounds")
    return kt,nt,grid

def original_stripes(k,n,groups,t,m,par):
    # Recompute the actual legacy stripe formulas, including group rounding
    # and the init_slice count/index calculations. No scheduling assumptions.
    kt,nt,grid=geometry(k,n,groups,t,m,par)
    g,tk=t[4],t[3]
    div=lambda a,b:(a+b-1)//b
    iters=div(kt*nt*par,grid)
    if g>=tk:iters=(g//tk)*div(iters,g//tk)
    require(iters==kt,"one full K tile stripe")
    covered=set()
    for block in range(grid):
        row=(iters*block)%kt;col=(iters*block)//kt
        count=min(iters*(block+1)-(kt*col+row),kt-row)
        first=iters*div(kt*col,iters)
        slices=1;index=0
        if first<=kt*(col+1):
            off=first-kt*col;slices=div(kt-off,iters)+(off>0)
            delta=iters*block-first
            index=slices-1 if delta<0 or (off==0 and delta==0) else slices-1-delta//iters-(off>0)
        require(row==0 and count==kt and slices==1 and index==0,"legacy inter-CTA lock branch unreachable")
        require(col not in covered and col<nt*par,"unique output stripe")
        covered.add(col)
        next_iters=iters*(block+1)-kt*(col+1)
        require(next_iters==0,"no next stripe")
    require(covered==set(range(nt*par)),"full output ownership")

def symmetric(z,ids,k,n,groups):
    return groups>0 and k%groups==0 and len(ids)==k and len(z)==groups*(n//8) and all(v==0x77777777 for v in z) and ids==[i//(k//groups) for i in range(k)]

def awq_pack(logical):
    order=(0,2,4,6,1,3,5,7)
    return [sum(logical[i+j]<<(s*4) for s,j in enumerate(order)) for i in range(0,len(logical),8)]

def awq_convert(words,n):
    # Model the Rust word-index implementation independently of the oracle
    # below (which unpacks, transposes, and then repacks logical matrices).
    undo=(0,4,1,5,2,6,3,7);order=(0,2,4,6,1,3,5,7)
    result=[]
    for g in range(len(words)//(n//8)):
        for tile in range(n//64):
            for w in range(8):
                out=0
                for slot,i in enumerate(order):
                    pos=w*8+i;col=tile*64+pos//8+8*(pos%8)
                    code=(words[g*(n//8)+col//8]>>(4*undo[col%8]))&15
                    out|=code<<(4*slot)
                result.append(out)
    return result

def oracle():
    cases=0
    # Exercise every compatible profile, all real single-tile M tails and
    # parallel M, including the 64/128 group rounding boundary.
    for op,t in table().items():
        awq,mb,tn,tk,g,_=t
        for kn,nn in itertools.product((1,2,3,8),(1,3,17)):
            k=tk*kn;n=tn*nn
            if g>0 and k%g:continue
            groups=1 if g==-1 else k//g
            if group_tag(k,groups)!=g:continue
            for m,par in ((16*mb-15,1),(16*mb,1),(32*mb,2),(256*mb,16)):
                original_stripes(k,n,groups,t,m,par)
                cases+=1
    for awq,k,n,g in itertools.product((False,True),(128,256,512),(64,128,256,768),(-1,64,128)):
        groups=1 if g==-1 else k//g
        ts=tiles(k,n,groups,awq)
        if not any(t[1]==1 for t in ts.values()):continue
        # A scoped catalog may contain only one M=1 profile: still complete.
        one={next(op for op,t in ts.items() if t[1]==1):next(t for t in ts.values() if t[1]==1)}
        for avail in (ts,one):
            for m in (1,15,16,17,31,32,33,63,64,65,255,256,257,1023,1024,1025,2049):
                left=m
                while left:
                    op,r,p=choose(avail,left)
                    geometry(k,n,groups,avail[op],r,p)
                    require(0<r<=left,"positive M partition")
                    left-=r
                cases+=1
    rng=random.Random(1263532)
    for groups,n in itertools.product((1,2,7),(64,128,320)):
        for _ in range(16):
            raw=[rng.randrange(16) for _ in range(groups*n)]
            words=awq_pack(raw)
            # Matrix transpose within every 8x8 logical zero tile.
            want=[]
            for start in range(0,len(raw),64):
                tile=[raw[start+i:start+i+8] for i in range(0,64,8)]
                want.extend(awq_pack([v for col in zip(*tile) for v in col]))
            require(awq_convert(words,n)==want,"AWQ grouped zero permutation")
            cases+=1
    for k,n,groups in ((128,64,2),(256,128,4),(256,128,1)):
        z=[0x77777777]*(groups*n//8);ids=[i//(k//groups) for i in range(k)]
        require(symmetric(z,ids,k,n,groups),"canonical symmetric GPTQ")
        for bit in range(32):
            zz=z.copy();zz[0]^=1<<bit
            require(not symmetric(zz,ids,k,n,groups),"noncanonical packed zero")
            cases+=1
        for idx in (0,k//2,k-1):
            bad=ids.copy();bad[idx]=groups
            require(not symmetric(z,bad,k,n,groups),"noncanonical group")
            cases+=1
    return cases

def self_test():
    negative=0
    t=table()["gptq_m1_n128_k128_g64"]
    for k,n,g,m,p in ((255,128,4,16,1),(256,129,4,16,1),(256,128,3,16,1),
        (256,128,4,0,1),(256,128,4,17,1),(256,128,4,17,2),(256,128,4,16,0),
        (256,128,4,272,17),(256,128,2,16,1),(256,128,1,16,1)):
        try:geometry(k,n,g,t,m,p)
        except ValueError:negative+=1
        else:raise AssertionError("invalid independent stripe admitted")
    try:choose({},1)
    except ValueError:negative+=1
    else:raise AssertionError("missing catalog admitted")
    print(f"DKR_R126_S9C3A1C5_3B_AUDIT_SELF_TEST=PASS negative_cases={negative} oracle_cases={oracle()}")

def audit(root,dense_lora_closed=False, routed_metadata_closed=False, routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,marlin_gemm_closed=True,dense_lora_closed=dense_lora_closed,routed_metadata_closed=routed_metadata_closed,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13 if routed_metadata_closed else 15 if dense_lora_closed else 17
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    records=[x for x in r["extern_inventory"] if x["path"]==Q+"gptq/marlin_ffi.rs"]
    require(len(records)==6 and {x["name"] for x in records}==REPACK|GEMM and
        all(x["classification"]=="local_cfg_excluded" for x in records),"six exact legacy Marlin fences")
    rt=(root/Q/"gptq/marlin_dynamic.rs").read_text()
    actual={}
    for op,awq,mb,tn,tk,g,threads in re.findall(r'Tile\{op:"([^"]+)",awq:(true|false),mb:(\d+),tn:(\d+),tk:(\d+),g:(-?\d+),threads:(\d+)\}',rt):
        require(op not in actual,"duplicate scheduler tile")
        actual[op]=(awq=="true",int(mb),int(tn),int(tk),int(g),int(threads))
    require(actual==table(),"scheduler table exactly equals 132 typed GEMM profiles (both dtypes)")
    for marker in ('supports_operation_on_device','if !tiles.iter().any(|t|t.mb==1)','CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN',
        '0x77777777','g as usize==i/(k/groups)','let undo=[0usize,4,1,5,2,6,3,7]',
        'let interleave=[0usize,2,4,6,1,3,5,7]','tile*64+pos/8+8*(pos%8)',
        'if group>0&&group as usize>=t.tk&&kt%(group as usize/t.tk)!=0',
        'let grid=q::mul(nt,par)?','checked_add(grid.max(kt))','q::dim(q::mul(kt,grid)?',
        'q::check(w,w.device(),DType::I32,&[k/16,self.n*2])?',
        'q::Output::zero_activation("output",self.dtype','q::Output::zero_u32("locks",grid[0] as usize',
        'q::from_tensors_with_shared("marlin",tile.op','typed_marlin_gemm_reference_four_families'):
        require(marker in rt,"scheduler/admission "+marker)
    require("HAVE_MARLIN_KERNELS" not in rt and "cfg!(has_marlin_kernels)" not in rt and
            "unsafe extern" not in rt,"no compile-time architecture or raw FFI")
    forward=rt[rt.index("pub(super) fn forward("):rt.index("#[cfg(test)]")]
    require("to_vec" not in forward and "to_device" not in forward and "repack(" not in forward,"no inference readback or repack")
    device=(root/PKG/"marlin_device.cuh").read_text()
    for marker in ("int iters = div_ceil(k_tiles * n_tiles * parallel, gridDim.x);",
        "int slice_row = (iters * blockIdx.x) % k_tiles;","int slice_col_par = (iters * blockIdx.x) / k_tiles;",
        "if (slice_count > 1)","barrier_acquire(&locks[slice_col], slice_idx);"):
        require(marker in device,"legacy stripe formula "+marker)
    helper=(root/Q/"typed_quant_launch.rs").read_text()
    require('if key.family=="marlin"' in helper and 'p.prevalidate_launch_with_optin(&request,device)' in helper and
            'p.persistent_grid_x(key.grid[0],device)' in helper and
            'Marlin GEMM effective pointer alignment' in helper and 'Marlin GEMM output pointer alignment' in helper and
            'dev.alloc_zeros::<half::bf16>(n)' in helper and 'drop(out_guards)' in helper and 'drop(guards)' in helper,
            "typed launch opt-in, actual occupancy and guarded private outputs")
    cache=(root/R/"universal_cuda.rs").read_text()
    require("pub fn supports_operation_on_device" in cache and "m.target_cc == cc" in cache and "cc == scope.device_cc" in cache,
            "verified device catalog metadata query")
    loader=(root/Q/"gptq/gptq_cuda.rs").read_text()
    require('#[cfg(not(feature = "dkr-static-closure-probe"))]\nuse super::{marlin_ffi::HAVE_MARLIN_KERNELS,marlin_backend::marlin_matmul};' in loader and
            '#[cfg(not(feature = "dkr-static-closure-probe"))]\n    let marlin_compatible = *bits == MARLIN_BITS && HAVE_MARLIN_KERNELS;' in loader,
            "legacy compile gate excluded from strict loader")
    for marker in ('vec!["B","s"]','marlin_dynamic::candidates(vb.device()','marlin_dynamic::repack_available(vb.device()',
        "Prepacked AWQ without explicit Marlin zero layout is unsupported","let perm:Option<Tensor>=None;",
        "marlin_dynamic::raw_gptq_eligible(","marlin_dynamic::convert_awq_zeros(",
        "Some(Admission::admit(","plan.forward(&x,&self.q_weight,&self.scales,self.qzeros.as_ref())",
        "AWQ has no admitted SIMT route","workspace: None"):
        require(marker in loader,"loader admission "+marker)
    require(loader.index("marlin_dynamic::raw_gptq_eligible(")<loader.index("let qweight = if marlin_compatible"),
            "eligibility before destructive repack")
    backend=(root/Q/"gptq/marlin_backend.rs").read_text()
    require('#[cfg(not(feature = "dkr-static-closure-probe"))]\nimpl candle::CustomOp3 for MarlinMatMul' in backend and
            '#[cfg(not(feature = "dkr-static-closure-probe"))]\npub fn marlin_matmul(' in backend,"legacy GEMM launcher excluded")
    return dict(schema="dkr.r126.s9c3a1c5.3b.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=4,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=0,images_added_sm61=0,profiles_added_sm80=0,images_added_sm80=0,
        reused_marlin_profiles=144,reused_marlin_gemm_profiles=132,projected_master_logical=prior["projected_master_logical"],
        projected_master_physical_upper=prior["projected_master_physical_upper"],active_limits=prior["active_limits"],
        explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        c5_source_complete=True,marlin_gemm_migrated=True,model_loader_switched=True,catalog_admission=True,
        full_k_independent_stripes=True,inter_cta_wait_unreachable=True,legacy_splitk_enabled=False,
        optin_occupancy_checked=True,private_locks=True,symmetric_gptq_gate=True,awq_zero_layout=True,
        noncanonical_gptq_simt_fallback=True,prepacked_awq_supported=False,gpu_tests_staged=True,oracle_cases=oracle(),
        compilation=False,link_qualified=False,numeric_qualified=False,performance_qualified=False,full_closure=False)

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
    print(f"DKR_R126_S9C3A1C5_3B_SOURCE=TRANCHE_COMPLETE guarded_symbols=4 review_remaining=17 custom_remaining=15 vendor_pending_link=2 profiles_added_sm61=0 images_added_sm61=0 profiles_added_sm80=0 images_added_sm80=0 reused_marlin_gemm_profiles=132 oracle_cases={r['oracle_cases']} c5_source_complete=true marlin_gemm_migrated=true model_loader_switched=true catalog_admission=true full_k_independent_stripes=true inter_cta_wait_unreachable=true legacy_splitk_enabled=false optin_occupancy_checked=true private_locks=true symmetric_gptq_gate=true awq_zero_layout=true noncanonical_gptq_simt_fallback=true gpu_tests_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
