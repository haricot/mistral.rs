#!/usr/bin/env python3
"""C.6.2A: routed metadata typed scan, workspace and FFI closure; host evidence only."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import re
from dkr_r126_s9c3a_audit import audit as inventory, require
from dkr_r126_s9c3a1c6_1_audit import audit as previous
from dkr_r126_s9c3a1a2_audit import module
Q="mistralrs-quant/src/"
LORA=Q+"lora/dynamic/"
PKG="kernel-packages/cuda/routed-metadata"
CLOSED={"routed_lora_metadata_workspace_size","launch_routed_lora_build_metadata"}
INVALID=2**32-1
LIMIT=1<<30
TILE=256
BLOCK=16
# Independently specified stage ABI. r=read, w=write, x=read_write.
STAGES=[
    ("reset","pair_counts:w sorted_route_ids:w block_pair_ids:w num_active_routes:w num_padded_routes:w","pairs padded blocks"),
    ("count","token_adapter_slots:r topk_expert_ids:r route_pair_ids:w pair_counts:x num_active_routes:x","routes top_k experts slots"),
    ("scan_tiles","pair_counts:r pair_offsets:w tile_sums:w","pairs"),
    ("scan_sums","tile_sums:x","tiles"),
    ("finalize","pair_counts:r tile_sums:r pair_offsets:x pair_cursors:w block_pair_ids:x num_padded_routes:w","pairs blocks"),
    ("scatter","route_pair_ids:r pair_offsets:r pair_cursors:x sorted_route_ids:x","routes padded"),
]
ACCESS={"r":"read","w":"write","x":"read_write"}
def expected(cc):
    out=[]
    for op,tensors,scalars in STAGES:
        args=[]
        for token in tensors.split():
            name,access=token.split(":")
            args.append(dict(kind="tensor",name=name,dtype="u32",rank=1,access=ACCESS[access],representation=f"routed_lora_{name}.v1"))
        args.extend(dict(kind="scalar",name=n,dtype="u32") for n in scalars.split())
        entry=f"dkr_routed_metadata_{op}_u32"
        out.append(dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",operation=f"quant.routed_metadata.{op}.u32.v1",
            implementation_id=f"cuda.{entry}.v1",entry=entry,artifact="routed_metadata.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
            block=[256,1,1],shared_mem_bytes=0,arguments=args))
    return out
def check_plan(rows,cc):
    require(rows==expected(cc),"exact routed metadata profile matrix")
def check_cuda(source,cc):
    actual={}
    for name,args in re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)',source):
        require(name not in actual,"duplicate native entry")
        found=[]
        for a in args.split(","):
            m=re.fullmatch(r'\s*(const\s+)?uint32_t\s*(\*\s*)?(\w+)\s*',a)
            require(m is not None,"native parameter "+a)
            const,ptr,n=m.groups()
            found.append((n,"read" if const else "mutable" if ptr else None))
        actual[name]=found
    want={p["entry"]:[(a["name"],"read" if a.get("access")=="read" else "mutable" if a["kind"]=="tensor" else None) for a in p["arguments"]] for p in expected(cc)}
    require(actual==want,"named CUDA signature matrix")
    require(all(x not in source for x in ("cub/","cub::","<<<","cudaStream_t","cudaMemsetAsync","atomicCAS","__threadfence")),"device only, no inter-CTA waits or CUB")
    for marker in ("constexpr uint32_t TILE = 256","constexpr uint32_t ROUTE_BLOCK = 16","sorted_route_ids[i]=INVALID",
        "block_pair_ids[i]=INVALID","*num_active_routes=0;*num_padded_routes=0",
        "slot<slots&&expert<experts?slot*experts+expert:INVALID","atomicAdd(pair_counts+pair,1u)",
        "for(unsigned s=1;s<TILE;s*=2)","scratch[TILE-1]=0","for(unsigned s=TILE/2;s;s/=2)",
        "tile_sums[blockIdx.x]=prefix+value","for(uint64_t base=0;base<tiles;base+=TILE)",
        "if(i<tiles)tile_sums[i]=prior+prefix","carry=prior+prefix+value",
        "pair_offsets[i]+tile_sums[i/TILE]","pair_cursors[i]=0","pair_offsets[pairs]=total",
        "atomicAdd(pair_cursors+pair,1u)","if(pos<padded)sorted_route_ids[pos]=uint32_t(i)"):
        require(marker in source,"native algorithm "+marker)
def geometry(tokens,topk,experts,slots):
    require(all(0<x<=2**31-1 for x in (tokens,topk,experts,slots)),"dimensions")
    routes=tokens*topk;pairs=experts*slots
    possible=min(routes,pairs)
    blocks=possible+(routes-possible)//BLOCK
    padded=blocks*BLOCK;tiles=(pairs+TILE-1)//TILE
    require(max(routes,pairs,blocks,padded)<=2**31-1,"signed ABI bounds")
    words=tokens+2*routes+3*pairs+1+padded+blocks+2+tiles
    require(words*4<=LIMIT,"aggregate byte budget")
    return routes,pairs,blocks,padded,tiles
def blelloch(values):
    require(len(values)==TILE,"scan tile width")
    v=values.copy();s=1
    while s<TILE:
        for j in range(2*s-1,TILE,2*s):v[j]+=v[j-s]
        s*=2
    v[-1]=0;s=TILE//2
    while s:
        for j in range(2*s-1,TILE,2*s):
            old=v[j-s];v[j-s]=v[j];v[j]+=old
        s//=2
    return v
def scan(counts):
    blocks=[(c+BLOCK-1)//BLOCK for c in counts]
    local=[];sums=[]
    for i in range(0,len(blocks),TILE):
        v=blocks[i:i+TILE];padded=v+[0]*(TILE-len(v))
        prefix=blelloch(padded);local.extend(prefix[:len(v)]);sums.append(prefix[-1]+padded[-1])
    offsets=[];carry=0
    for i in range(0,len(sums),TILE):
        v=sums[i:i+TILE];padded=v+[0]*(TILE-len(v));prefix=blelloch(padded)
        offsets.extend(carry+x for x in prefix[:len(v)]);carry+=prefix[-1]+padded[-1]
    return [(v+offsets[i//TILE])*BLOCK for i,v in enumerate(local)]+[carry*BLOCK]
def reference(counts):
    return [0]+list(itertools.accumulate(((c+BLOCK-1)//BLOCK)*BLOCK for c in counts))
def metadata(tokens,topk,experts,slots,token_slots,ids,order):
    routes,pairs,blocks,padded,tiles=geometry(tokens,topk,experts,slots)
    require(len(token_slots)==tokens and len(ids)==routes,"route input shape")
    groups=[[] for _ in range(pairs)];counts=[0]*pairs;pair_ids=[]
    for r,e in enumerate(ids):
        a=token_slots[r//topk]
        p=a*experts+e if 0<=a<slots and 0<=e<experts else INVALID
        pair_ids.append(p)
        if p!=INVALID:groups[p].append(r);counts[p]+=1
    offsets=scan(counts)
    require(offsets==reference(counts) and offsets[-1]<=padded,"exact padded offsets")
    sorted_ids=[INVALID]*padded;block_ids=[INVALID]*blocks;cursors=[0]*pairs
    for p in range(pairs):
        for j in range(offsets[p]//BLOCK,offsets[p+1]//BLOCK):block_ids[j]=p
    for r in order:
        p=pair_ids[r]
        if p==INVALID:continue
        pos=offsets[p]+cursors[p];cursors[p]+=1
        require(pos<offsets[p+1] and sorted_ids[pos]==INVALID,"scatter ownership")
        sorted_ids[pos]=r
    for p,g in enumerate(groups):
        start,end=offsets[p:p+2]
        require(sorted(sorted_ids[start:start+len(g)])==g,"unordered routes match")
        require(all(x==INVALID for x in sorted_ids[start+len(g):end]),"padding sentinel")
        require(all(x==p for x in block_ids[start//BLOCK:end//BLOCK]),"block pair ownership")
    require(cursors==counts and sum(counts)==sum(p!=INVALID for p in pair_ids),"active count")
    require(all(x==INVALID for x in sorted_ids[offsets[-1]:]) and all(x==INVALID for x in block_ids[offsets[-1]//BLOCK:]),"unused tails reset")
def oracle():
    rng=random.Random(1263621);cases=0
    for n in (1,2,15,16,17,255,256,257,511,512,513,65535,65536,65537):
        for mode in range(5):
            c=[0]*n if mode==0 else [1]*n if mode==1 else [16]*n if mode==2 else [17 if i%7==0 else 0 for i in range(n)] if mode==3 else [rng.randrange(65) for _ in range(n)]
            require(scan(c)==reference(c),"two-level exclusive scan across tile and carry boundaries")
            cases+=1
    for tokens,topk,experts,slots in itertools.product((1,7,37),(1,3,8),(1,5,129,257),(1,2,3)):
        routes=tokens*topk
        for mode in range(3):
            a=[INVALID]*tokens if mode==0 else [0]*tokens if mode==1 else [rng.randrange(slots+1) for _ in range(tokens)]
            e=[0]*routes if mode==1 else [rng.randrange(experts+1) for _ in range(routes)]
            order=list(range(routes));rng.shuffle(order)
            metadata(tokens,topk,experts,slots,a,e,order)
            cases+=1
    # Exhaustively check padding bound for small counts and worst fragmentation.
    for pairs in range(1,6):
        for counts in itertools.product(range(5),repeat=pairs):
            routes=sum(counts)
            if routes==0:continue
            _,_,_,padded,_=geometry(routes,1,pairs,1)
            require(reference(counts)[-1]<=padded,"padding upper bound")
            cases+=1
    for pairs in (1,255,256,257,65536,65537,1_000_000):
        _,_,_,_,tiles=geometry(1,1,pairs,1)
        require(tiles*256>=pairs and (tiles-1)*256<pairs and tiles*4==4*((pairs+255)//256),"exact typed workspace")
        cases+=1
    return cases
def self_test():
    negative=0
    for cc in (61,80):
        rows=expected(cc);check_plan(rows,cc)
        bads=[rows[:-1],rows+[rows[0]],expected(80 if cc==61 else 61)]
        for idx,key,val in ((0,"dtype","i32"),(0,"representation","bad.v1"),(0,"rank",2),(0,"access","read")):
            bad=copy.deepcopy(rows);bad[0]["arguments"][idx][key]=val;bads.append(bad)
        bad=copy.deepcopy(rows);bad[3]["arguments"][0]["access"]="write";bads.append(bad)
        bad=copy.deepcopy(rows);bad[4]["arguments"][-1]["name"]="bad_blocks";bads.append(bad)
        for bad in bads:
            try:check_plan(bad,cc)
            except ValueError:negative+=1
            else:raise AssertionError("invalid metadata profile admitted")
    for shape in ((0,1,1,1),(1,0,1,1),(1,1,0,1),(1,1,1,0),(2**31,1,1,1),
                  (65536,65536,1,1),(1,1,65536,65536),(100_000_000,1,1,1),(1,1,100_000_000,1)):
        try:geometry(*shape)
        except ValueError:negative+=1
        else:raise AssertionError("invalid workspace geometry admitted")
    print(f"DKR_R126_S9C3A1C6_2A_AUDIT_SELF_TEST=PASS negative_cases={negative} oracle_cases={oracle()}")
def audit(root,routed_simt_closed=False, routed_wmma_closed=False):
    prior=previous(root,routed_metadata_closed=True,routed_simt_closed=routed_simt_closed,routed_wmma_closed=routed_wmma_closed)
    expected_review=2 if routed_wmma_closed else 4 if routed_simt_closed else 13
    require(prior["review_remaining"]==expected_review and prior["custom_remaining"]==expected_review-2,"prior residual closure")
    r=inventory(root);require(r["source_head"]==prior["source_head"] and r["review_candidates"]==expected_review,"inventory drift")
    records=[x for x in r["extern_inventory"] if x["path"]==LORA+"moe_cuda_ffi.rs"]
    expected_closed=CLOSED|{f"launch_routed_lora_{op}_{dt}" for op in ("direct","grouped_shrink","grouped_expand") for dt in ("f32","f16","bf16")} if routed_simt_closed else CLOSED
    if routed_wmma_closed:expected_closed|={"launch_routed_lora_grouped_wmma_f16","launch_routed_lora_grouped_wmma_bf16"}
    require(len(records)==13 and {x["name"] for x in records if x["classification"]=="local_cfg_excluded"}==expected_closed and
            len([x for x in records if x["classification"].startswith("review_")])==(0 if routed_wmma_closed else 2 if routed_simt_closed else 11),"metadata/compute FFI partition")
    source=(root/PKG/"routed_metadata.cu").read_text();build=module(root/PKG/"build.py")
    plans={}
    for cc in (61,80):
        rows=build.plan(cc);check_plan(rows,cc);check_cuda(source,cc)
        plans[str(cc)]=dict(profiles=len(rows),images=1,max_args=max(len(p["arguments"]) for p in rows),
            requirements=[dict(operation=p["operation"],implementation_id=p["implementation_id"],target_cc=cc) for p in rows])
    rt=(root/LORA/"moe_cuda.rs").read_text()
    strict=rt[rt.index("    fn typed_metadata_workspace("):rt.index("    #[derive(Clone, Copy, Debug)]\n    pub struct RoutedLoraDirectLaunch")]
    for marker in ("l.num_pairs().div_ceil(256)","l.num_pairs().checked_add(1)","MAX_TENSOR_BYTES","l.block_size()!=16",
        "p.manifest.arguments!=params","p.manifest.block!=[256,1,1]","p.prevalidate_launch_with_default_shared(&request,&dev,0)",
        "LaunchPlanCache<Key,PrevalidatedLaunchPlan>","context:stream.context().cu_ctx() as usize,stream:stream.cu_stream() as usize",
        "self.$field.device_ptr_mut(&stream)","self.$field.len()!=$n","self.$field.stream().cu_stream()!=stream.cu_stream()",
        "typed_metadata::span(token_adapter_slots,l.num_tokens())?","typed_metadata::span(topk_expert_ids,l.num_routes())?",
        '("pair_offsets",Write,p,po)','("pair_offsets",ReadWrite,p+1,po)',"typed_metadata_rebuild_and_scan_boundary"):
        require(marker in strict,"strict metadata "+marker)
    require(re.findall(r'run!\("([^"]+)"',strict)==[op for op,_,_ in STAGES],"ordered metadata stages")
    production=strict[:strict.index("    #[cfg(all(test,feature")]
    require(all(x not in production for x in ("moe_cuda_ffi::","clone_dtoh","memcpy_dtoh","to_vec","synchronize()")),"no strict FFI, readback or host synchronization")
    require('#[cfg(not(feature = "dkr-static-closure-probe"))]\n            let scan_workspace_bytes = unsafe' in rt and
            '#[cfg(not(feature = "dkr-static-closure-probe"))]\n        pub unsafe fn build(' in rt and
            '#[cfg(feature = "dkr-static-closure-probe")]\n                tile_sums: unsafe { device.alloc::<u32>(tiles)? }' in rt,"legacy path fenced and typed allocation")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('Package { name: "routed-metadata", source: "routed_metadata.cu", fast_math: false }' in builder and
            'pkg.name == "routed-metadata"' in builder,"Cudaforge registration")
    return dict(schema="dkr.r126.s9c3a1c6.2a.source.v1",source_head=r["source_head"],status="SOURCE_TRANCHE_COMPLETE",
        guarded_symbols=2,review_remaining=expected_review,custom_remaining=expected_review-2,vendor_pending_link=2,
        profiles_added_sm61=6,profiles_added_sm80=6,images_added=1,plans=plans,
        projected_master_logical=prior["projected_master_logical"]+6,projected_master_physical_upper=prior["projected_master_physical_upper"]+1,
        active_limits=prior["active_limits"],explicit_unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[]),
        routed_metadata_migrated=True,routed_compute_migrated=False,workspace_rust_checked=True,scan_cub_free=True,
        two_level_scan=True,legacy_metadata_layout=True,scatter_order_unspecified=True,stream_keyed_plans=True,
        owned_guards=True,external_inputs_unsafe=True,no_inference_readback=True,gpu_tests_staged=True,oracle_cases=oracle(),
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
    print(f"DKR_R126_S9C3A1C6_2A_SOURCE=TRANCHE_COMPLETE guarded_symbols=2 review_remaining=13 custom_remaining=11 vendor_pending_link=2 profiles_added_sm61=6 profiles_added_sm80=6 images_added=1 oracle_cases={r['oracle_cases']} routed_metadata_migrated=true routed_compute_migrated=false workspace_rust_checked=true scan_cub_free=true two_level_scan=true legacy_metadata_layout=true scatter_order_unspecified=true stream_keyed_plans=true owned_guards=true external_inputs_unsafe=true no_inference_readback=true gpu_tests_staged=true projected_master_logical={r['projected_master_logical']} projected_master_physical={r['projected_master_physical_upper']} compilation=false link_qualified=false full_closure=false")
if __name__=="__main__":main()
