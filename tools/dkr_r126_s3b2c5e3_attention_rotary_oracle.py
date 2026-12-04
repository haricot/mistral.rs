#!/usr/bin/env python3
"""C.5E.3: SM61 F16 attention preparation and FlashInfer D128.

Admitted CUBIN versus pinned typed source Fast/Standard. Fixed rounded
inputs isolate Q/K preparation, standalone RoPE, direct HND decode,
split-KV partials/log2 LSE and merge. Diagnostic intervals are NOT formal
bounds. No production dispatch, model attribution or catalogue mutation.
"""
import argparse
import ctypes as C
import io
import itertools
import json
import math
import os
import random
import re
import struct
import tarfile
from pathlib import Path

import dkr_r126_s3b2c5e2_lfm3_causal_oracle as conv

add, rms, glu, enc, mat = conv.add, conv.rms, conv.glu, conv.enc, conv.mat
policy, scope_tools = conv.policy, conv.scope_tools
require, sha = conv.require, conv.sha
CURRENT = conv.CURRENT
PREVIOUS_SHA = "d31ed78fd932bfdc664245e5723fdba441915b7b8499c0e1e20602518cc49d09"
PREFIX = "DKR_R126_S3B2C5E3_"
EXTENDED_SCOPE_ID = "3590a3919e92aedf1bf251c3932c77a6c9b6607d4516ede50e0f057bf2d139b8"
EXTENDED_RECEIPT_SHA = "b8213f9000b2393c72a3fde6dd96a7d61dd3de3664fbb8be205fb74a4338c9c6"
PREP_REPORT_SHA = "1775744abc597cc91c8a394395acaeab844c062d0760eb9e4a90315472391704"
GROUPS = (1,2,3,4,5,6,7,8,16)


def decode_identities():
    keys=set()
    for g,w,s,mode in itertools.product(GROUPS,(0,1),(0,1),("direct","partition")):
        suffix=f"d128.g{g}.w{w}.s{s}.{mode}.v1"
        keys.add(("attention.flashinfer.decode."+suffix,
                  "cuda.flashinfer_decode.f16.plain.safe2."+suffix,61))
    return keys


def decode_entries():
    return {f"dkr_flashinfer_decode_g{g}_w{w}_s{s}_{mode}"
            for g,w,s,mode in itertools.product(GROUPS,(0,1),(0,1),("direct","partition"))}


def verify_extension_rows(old,new,old_policies,new_policies):
    require(set(new)==set(old)|decode_identities() and not set(old)&decode_identities(),
            "extension must add exactly the 72 D128 F16 plain safe2 identities")
    require(all(new[k][1]==v[1] for k,v in old.items()),"original profile drift")
    require(all(new_policies.get(k)==v for k,v in old_policies.items()),"original MathPolicy drift")


def extended_admitted(root,baseline,prep_report):
    require(root.resolve()!=baseline.resolve(),"extension and baseline must be separate")
    _,_,old_info=enc.admitted(baseline)
    old_root,old,_=scope_tools.inventory(baseline)
    root,new,manifests=scope_tools.inventory(root)
    require(len(old)==2819 and len(new)==2891 and len(manifests)==145,"extension count mismatch")
    grouped={}
    for key,(path,_) in new.items():
        grouped.setdefault(path,set()).add(key)
    receipt=scope_tools.decode(scope_tools.read(root/scope_tools.SCOPE_FILENAME,4096))
    require(receipt==scope_tools.scope_receipt(grouped,manifests,61)
            and receipt["scope_id"]==EXTENDED_SCOPE_ID and receipt["profile_count"]==2891,
            "extended scope identity mismatch")
    require(sha(scope_tools.read(root/policy.FILENAME,policy.MAX_BYTES))==EXTENDED_RECEIPT_SHA,
            "extended math receipt identity mismatch")
    def policies_at(root,records):
        rows=[r for _,r in records.values()]
        doc=policy.load(root,rows,61)
        require(doc is not None,"missing MathPolicy")
        return policy.validate(doc,policy.image_pairs(rows),61)
    old_policies=policies_at(old_root,old)
    new_policies=policies_at(root,new)
    verify_extension_rows(old,new,old_policies,new_policies)
    require(len(new_policies)==143,"extended image pair count mismatch")
    policy.verify_files(root,new)
    raw=prep_report.read_bytes()
    require(sha(raw)==PREP_REPORT_SHA,"5E.3A report identity mismatch")
    prep=json.loads(raw)
    require(prep["schema"]=="DKR-R126-S3B2C5E3-ATTENTION-ROTARY-V1"
            and prep["status"]=="PREP_COMPLETE" and prep["phase"]=="prep"
            and prep["previous_report_sha256"]==PREVIOUS_SHA
            and all(prep[k]==old_info[k] for k in ("scope_id","receipt_sha256"))
            and len(prep["cases"])==1022 and len(prep["profiles"])==14
            and all(prep[k] for k in ("phase_passed","baseline_exact","diagnostic_interval_pass",
                                     "source_policy_provenance","repeat_exact")),
            "5E.3A gate incomplete")
    for entry,row in prep["profiles"].items():
        key=scope_tools.identity(row)
        require(key in old and row["entry"]==entry and
                {k:v for k,v in row.items() if k not in ("pair","family")}==old[key][1],
                "prep evidence profile drift")
    return dict(scope_id=EXTENDED_SCOPE_ID,receipt_sha256=EXTENDED_RECEIPT_SHA,
                baseline_scope_id=old_info["scope_id"],
                baseline_receipt_sha256=old_info["receipt_sha256"],
                prep_report_sha256=PREP_REPORT_SHA,extension_profiles=72,
                original_profile_drift=0,original_math_policy_drift=0,
                prep_cases_reused=1022)
PREP = "kernel-packages/cuda/attention-prep/attention_prep.cu"
DECODE = "kernel-packages/cuda/flashinfer-decode/flashinfer_decode.cu"
MERGE = "kernel-packages/cuda/flashinfer-merge/flashinfer_merge.cu"
SOURCE_PATHS = (PREP, DECODE, MERGE,
    "kernel-packages/cuda/flashinfer-decode/safe_decode.cuh",
    "mistralrs-core/src/cuda/attention_prep.cu",
    "mistralrs-core/src/cuda/gdn_norm_device.cuh",
    "mistralrs-quant/kernels/rotary/rotary.cu",
    "mistralrs-quant/kernels/rotary/cuda_compat.h",
    "mistralrs-paged-attn/src/cuda/flashinfer")
A,B,S = "A_admitted","B_typed_fast","C_typed_standard"
VARIANTS = A,B,S
PAIRS = tuple(itertools.combinations(VARIANTS,2))
I,U,L,UL,F = C.c_int32,C.c_uint32,C.c_int64,C.c_uint64,C.c_float
half, f32 = rms.half, add.f32


def pack32(values,kind="i"):
    values=list(values)
    return struct.pack("<"+kind*len(values),*values)


def scalar(n,dt="i32"):
    return dict(kind="scalar",name=n,dtype=dt)


def tensor(n,dt="f16",access="read",rank=1,rep=None):
    a=dict(kind="tensor",name=n,dtype=dt,rank=rank,access=access)
    if rep is not None:
        a["representation"]=rep
    return a


def prep_args(indexed=True,rotary=False):
    if rotary:
        a=[tensor("query",access="read_write"),tensor("cos"),tensor("sin")]
        if indexed:
            a.append(tensor("positions","u32"))
        a += [scalar(n) for n in ("head","rot","heads")]+[
            scalar("stride","i64"),scalar("neox")]
        return a+([scalar("cache_rows")] if indexed else [])
    a=[tensor(n) for n in ("q","k","q_weight","k_weight","cos","sin")]
    if indexed:
        a.append(tensor("positions","u32"))
    a += [tensor(n,access="write") for n in ("q_out","k_out")]
    a += [scalar(n,"u64") for n in ("q_bh","q_sd","k_bh","k_sd")]
    a += [scalar(n) for n in ("batch","q_heads","k_heads","seq_len","head_dim","rot_dim")]
    if not indexed:
        a.append(scalar("cos_stride"))
    a += [scalar(n,"f32") for n in ("q_eps","k_eps")]+[scalar("neox"),scalar("token_major")]
    return a+([scalar("cache_rows")] if indexed else [])


def decode_args(partition):
    a=[tensor("q_span",rep="flashinfer.q.strided_span.v1")]
    a += [tensor(n,rank=4,rep="flashinfer.hnd.v1") for n in ("key_cache","value_cache")]
    a += [tensor(n,"i32") for n in ("indptr","indices","last_page_len","request_indices",
                                    "tile_indices","o_indptr","chunk_size")]
    a += [tensor("block_valid_mask","u8")]
    a += ([tensor("partial",access="write",rank=3,rep="flashinfer.splitkv.partial.v1"),
           tensor("lse","f32","write",2,"flashinfer.splitkv.log2_lse.v1")]
          if partition else [tensor("output",access="write",rank=3)])
    a += [scalar(n,"u32") for n in ("batch","padded_batch","heads","kv_heads","page","magic","shift","add")]
    a += [scalar("q_stride_n"),scalar("q_stride_h"),scalar("use_mask","u32"),scalar("window_left")]
    a += [scalar(n,"f32") for n in ("softcap","scale","k_scale","v_scale")]
    return a


def merge_args():
    return [tensor("partial",rank=3,rep="flashinfer.splitkv.partial.v1"),
            tensor("lse","f32",rank=2,rep="flashinfer.splitkv.log2_lse.v1"),
            tensor("o_indptr","i32"),tensor("output",access="write",rank=3),
            scalar("batch","u32"),scalar("heads","u32")]


def widths(args):
    return [64 if a["kind"]=="tensor" or a["dtype"] in ("u64","i64") else 32 for a in args]


def scope_attention_rows(records,root):
    inventory=[]
    for (op,impl,cc),(path,row) in sorted(records.items()):
        if not (op.startswith("attention.") or "flashinfer" in impl.lower()
                or "flashinfer" in row["entry"].lower()):
            continue
        inventory.append(dict(operation=op,implementation_id=impl,target_cc=cc,
            entry=row["entry"],arguments=row["arguments"],block=row["block"],
            shared_mem_bytes=row["shared_mem_bytes"],
            manifest=str(path.relative_to(root)),artifact=row["artifact"],
            ptx_sha256=row["sha256"],cubin_sha256=row.get("cubin_sha256")))
    return inventory


def missing_profiles(selected,phase):
    if phase=="flashinfer":
        return sorted((decode_entries()|{"dkr_flashinfer_merge_f16_d128"})-set(selected))
    missing=[]
    if not any(n.startswith("dkr_ap_qk_pos_f16") for n in selected):
        missing.append("indexed_f16_qk")
    for n in ("dkr_rotary_f16","dkr_rotary_pos_f16"):
        if n not in selected:
            missing.append(n)
    if phase=="full":
        for mode in ("direct","partition"):
            if not any(n.startswith("dkr_flashinfer_decode_") and n.endswith("_"+mode) for n in selected):
                missing.append("flashinfer_d128_f16_plain_"+mode)
        if "dkr_flashinfer_merge_f16_d128" not in selected:
            missing.append("flashinfer_d128_f16_merge")
    return missing


def select(root,phase="full",extension=None):
    if extension is None:
        require(phase!="flashinfer","extended admission required")
        _,_,info=enc.admitted(root)
    else:
        require(phase=="flashinfer","extension only supports FlashInfer selection")
        info=extension
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    policies=policy.validate(policy.load(root,rows,61),policy.image_pairs(rows),61)
    images={}
    selected={}
    inventory=scope_attention_rows(records,root)
    for key,(path,row) in sorted(records.items()):
        op,impl,cc=key
        entry=row["entry"]
        m=re.fullmatch(r"dkr_ap_(qk|qk_pos)_f16_b(32|64|128|256|512|1024)",entry)
        rot=re.fullmatch(r"dkr_(rotary|rotary_pos)_f16",entry)
        dec=re.fullmatch(r"attention.flashinfer.decode.d128.g(\d+).w([01]).s([01]).(direct|partition).v1",op)
        if m and phase!="flashinfer":
            kind,block=m[1],int(m[2])
            require(op==f"attention.prep.{kind}.b{block}.v1" and impl==f"cuda.{entry}.v1","QK identity")
            expected=prep_args(kind=="qk_pos")
            family="prep"
            require(row["block"]==[block,1,1] and row["shared_mem_bytes"]==0,"QK geometry")
        elif rot and phase!="flashinfer":
            kind=rot[1]
            require(op==f"attention.prep.{kind}.v1" and impl==f"cuda.{entry}.v1","RoPE identity")
            expected=prep_args(kind=="rotary_pos",True)
            family="prep"
            require(row["block"]==[256,1,1] and row["shared_mem_bytes"]==0,"RoPE geometry")
        elif phase in ("full","flashinfer") and dec and impl==f"cuda.flashinfer_decode.f16.plain.safe2.{op.removeprefix('attention.flashinfer.decode.')}":
            g,w,s,mode=dec.groups()
            require(entry==f"dkr_flashinfer_decode_g{g}_w{w}_s{s}_{mode}","decode identity")
            require(int(g) in (1,2,3,4,5,6,7,8,16),"decode group")
            expected=decode_args(mode=="partition")
            family="decode"
            block=row["block"]
            require(block[0]==16 and block[1]==int(g) and math.prod(block)%32==0
                    and 0<row["shared_mem_bytes"]<=49152,"decode geometry")
        elif phase in ("full","flashinfer") and op=="attention.flashinfer.merge.d128.v1" and impl=="cuda.flashinfer_merge.f16.d128.v1":
            require(entry=="dkr_flashinfer_merge_f16_d128","merge identity")
            expected=merge_args()
            family="merge"
            require(row["block"]==[16,8,1] and row["shared_mem_bytes"]==8704,"merge geometry")
        else:
            continue
        require(cc==61 and row["arguments"]==expected,"admitted typed ABI: "+entry)
        require(entry not in selected,"duplicate selected entry: "+entry)
        ptx=path.parent/row["artifact"]
        cubin=path.parent/row["cubin_artifact"]
        pair=(row["sha256"],row["cubin_sha256"])
        if pair not in images:
            require(sha(ptx.read_bytes())==pair[0] and sha(cubin.read_bytes())==pair[1],"image drift")
            ptext=ptx.read_text()
            rms.target(ptext)
            entries=glu.entries(ptext)
            if family=="prep":
                define="-DDKR_AP_DTYPE=1"
                require(len(entries)==31,"F16 preparation image entry count")
            elif family=="decode":
                groups={int(m[1]) for name in entries
                        if (m:=re.fullmatch(r"dkr_flashinfer_decode_g(\d+)_w[01]_s[01]_(?:direct|partition)",name))}
                allowed=(1,2,3,4,5,6,7,8,16)
                require(groups and groups<=set(allowed),"image group set")
                require(set(entries)=={f"dkr_flashinfer_decode_g{g}_w{w}_s{s}_{mode}"
                    for g,w,s,mode in itertools.product(groups,(0,1),(0,1),("direct","partition"))},"decode image entry set")
                image_id=8+sum(1<<(5+allowed.index(g)) for g in groups)
                define=f"-DDKR_FLASHINFER_IMAGE={image_id}"
            else:
                require(len(entries)==12,"merge image entry count")
                define=None
            images[pair]=dict(family=family,define=define,entries=entries,ptx=str(ptx),cubin=str(cubin),
                              math_policy=policies[pair]["math_policy"],names={})
        image=images[pair]
        require(image["family"]==family and image["entries"].get(entry)==widths(expected),"PTX ABI mismatch")
        image["names"][entry]=entry
        selected[entry]=dict(row, pair=list(pair),family=family)
    return info,selected,images,inventory


def export(repo,out):
    archive=glu.run(["git","archive",CURRENT,"--",*SOURCE_PATHS],repo)
    hashes={}
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:") as tf:
        for member in tf:
            if member.isdir():
                continue
            dst=out/member.name
            require(member.isfile() and dst.resolve().is_relative_to(out.resolve()),
                    "unsafe source archive member")
            raw=tf.extractfile(member).read()
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(raw)
            hashes[member.name]=sha(raw)
    require(all((out/p).exists() for p in SOURCE_PATHS),"source closure missing")
    return dict(revision=CURRENT,sha256=hashes)


class Driver(glu.Driver):
    def execute(self,func,row,grid,inputs,outputs,scalars,inplace=False):
        # Tensor order is the typed ABI. In-place RoPE has query as its
        # first tensor; other kernels place output tensors after inputs.
        require(not inplace or len(outputs)==0,"in-place contract")
        specs=list(inputs)+[bytes(n) for n in outputs]
        count=len(inputs)
        g=glu.GUARD
        allocations=[]
        try:
            for d in specs:
                allocations.append(self.alloc(len(d)+2*g))
            args=[UL(p+g) for p in allocations]+scalars
            require(len(args)==len(row["arguments"]),"launch argument count")
            require([C.sizeof(a)*8 for a in args]==widths(row["arguments"]),"launch argument widths")
            ptrs=(glu.P*len(args))(*(C.addressof(a) for a in args))
            runs=[]
            for fill in (0xA5,0x5A):
                guard=bytes([fill])*g
                for i,(p,d) in enumerate(zip(allocations,specs)):
                    if i<count:
                        self.copy_in(p,guard+d+guard)
                    else:
                        self.call("cuMemsetD8_v2",p,fill,len(d)+2*g)
                self.call("cuLaunchKernel",func,*grid,*row["block"],row["shared_mem_bytes"],None,ptrs,None)
                self.call("cuCtxSynchronize")
                result=[]
                for i,(p,d) in enumerate(zip(allocations,specs)):
                    raw=self.copy_out(p,len(d)+2*g)
                    require(raw[:g]==raw[-g:]==guard,"guard corruption")
                    data=raw[g:-g]
                    if i>=count or (inplace and i==0):
                        result.append(data)
                    else:
                        require(data==d,"read-only tensor modified")
                runs.append(tuple(result))
            require(runs[0]==runs[1],"repeat mismatch or unwritten output")
            return runs[0]
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def pack_strides(b,h,n,d,padded):
    sd=2 if padded else 1
    ss=d*sd+(3 if padded else 0)
    sh=n*ss+(5 if padded else 0)
    sb=h*sh+(7 if padded else 0)
    require(max(sb,sh,ss,sd)<2**32,"stride overflow")
    return sb,sh,ss,sd


def packed_stride(strides):
    b,h,s,d=strides
    return [UL(b|(h<<32)),UL(s|(d<<32))]


def qk_storage(b,h,n,d,padded,rng,pattern):
    strides=pack_strides(b,h,n,d,padded)
    span=1+sum((x-1)*s for x,s in zip((b,h,n,d),strides))
    data=[-13.25]*span
    for i,idx in enumerate(itertools.product(range(b),range(h),range(n),range(d))):
        if pattern=="tiny":
            v=rng.randint(-1024,1024)*2**-24
        elif pattern=="midpoint":
            v=(1.,1+2**-10,-1.,2**-14,0.,-2**-24)[i%6]
        else:
            v=rng.uniform(-3,3)
        data[sum(x*s for x,s in zip(idx,strides))]=half(v)
    return data,strides


def trig(rows,rot,zero_tail=False):
    # Fixed rounded host fixture, NOT Candle sincos qualification.
    c=[];s=[]
    for row in range(rows):
        for j in range(rot):
            angle=0. if zero_tail and j>=rot//2 else row*(10000.**(-j/max(1,rot)))
            c.append(half(math.cos(angle)))
            s.append(half(math.sin(angle)))
    return c,s


def qk_reference(data,strides,weight,cos,sin,positions,b,h,n,d,rot,eps,neox,token_major):
    ideal=[];intervals=[]
    order=(itertools.product(range(b),range(n),range(h)) if token_major
           else ((i,t,j) for i,j,t in itertools.product(range(b),range(h),range(n))))
    for i,t,j in order:
        base=i*strides[0]+j*strides[1]+t*strides[2]
        x=[data[base+k*strides[3]] for k in range(d)]
        inv=1/math.sqrt(math.fsum(v*v for v in x)/d+eps)
        norm=[v*inv*w for v,w in zip(x,weight)]
        result=list(norm)
        budgets=[4e-6*abs(v) for v in norm]
        pos=positions[i*n+t]
        for k in range(rot):
            a,z=(k,rot+k) if neox else (2*k,2*k+1)
            c,s=cos[pos*rot+k],sin[pos*rot+k]
            u,v=norm[a],norm[z]
            result[a],result[z]=u*c-v*s,v*c+u*s
            budgets[a]=6e-6*(abs(u*c)+abs(v*s))
            budgets[z]=6e-6*(abs(v*c)+abs(u*s))
        ideal.extend(result)
        intervals.extend((half(v-e),half(v+e)) for v,e in zip(result,budgets))
    return rms.pack(ideal),intervals


def qk_case(b,h,n,d,rot,padded,pattern,neox,token_major,indexed,invalid=False):
    rng=random.Random(0x1265E3+b*31+h*17+n*7+d+rot)
    kheads=2
    q,qs=qk_storage(b,h,n,d,padded,rng,pattern)
    k,ks=qk_storage(b,kheads,n,d,padded,rng,pattern)
    qw=[half(rng.uniform(.25,1.75)) for _ in range(d)]
    kw=[half(rng.uniform(.25,1.75)) for _ in range(d)]
    rows=19 if indexed else b*n
    pos=[(i*7+3)%rows for i in range(b*n)] if indexed else list(range(b*n))
    c,s=trig(rows,rot,pattern=="midpoint")
    if invalid:
        require(indexed,"invalid positions only indexed")
        pos[0]=rows
        pos[-1]=0xffffffff
    epsq,epsk=f32(1e-5),f32(1e-6)
    inputs=[rms.pack(v) for v in (q,k,qw,kw,c,s)]
    if indexed:
        inputs.append(pack32(pos,"I"))
    scalars=packed_stride(qs)+packed_stride(ks)+[I(v) for v in (b,h,kheads,n,d,rot)]
    if not indexed:
        scalars.append(I(n))
    scalars += [F(epsq),F(epsk),I(neox),I(token_major)]
    if indexed:
        scalars.append(I(rows))
    references=[]
    if not invalid:
        references=[qk_reference(x,st,w,c,s,pos,b,heads,n,d,rot,e,neox,token_major)
                    for x,st,w,heads,e in ((q,qs,qw,h,epsq),(k,ks,kw,kheads,epsk))]
    return dict(inputs=inputs,outputs=[2*b*h*n*d,2*b*kheads*n*d],
                scalars=scalars,grid=(b*n*(h+kheads),1,1),
                references=references,pos=pos,cache_rows=rows,heads=[h,kheads])


def check_qk_invalid(raws,case,b,n,d,token_major):
    for raw,heads in zip(raws,case["heads"]):
        vals=rms.unpack(raw)
        for bi,j,t in itertools.product(range(b),range(heads),range(n)):
            i=((bi*n+t)*heads+j if token_major else (bi*heads+j)*n+t)*d
            bad=case["pos"][bi*n+t]>=case["cache_rows"]
            require(all(math.isnan(v) if bad else math.isfinite(v) for v in vals[i:i+d]),
                    "invalid QK position poisoning mismatch")


def rotary_case(n,h,d,rot,padded,pattern,neox,indexed,invalid=False):
    rng=random.Random(0x1265E30+n*h+d+rot)
    stride=h*d+(7 if padded else 0)
    x=[-13.25]*(n*stride)
    for t,j,k in itertools.product(range(n),range(h),range(d)):
        v=(rng.randint(-1024,1024)*2**-24 if pattern=="tiny" else
           (1.,1+2**-10,-1.,2**-24,0.)[(t+j+k)%5] if pattern=="midpoint" else
           rng.uniform(-3,3))
        x[t*stride+j*d+k]=half(v)
    rows=19 if indexed else n
    pos=[(t*7+3)%rows for t in range(n)] if indexed else list(range(n))
    c,s=trig(rows,rot,pattern=="midpoint")
    if invalid:
        pos[-1]=rows
    out=list(x)
    intervals=[(v,v) for v in x]
    changed=set()
    for t,j,k in itertools.product(range(n),range(h),range(rot)):
        base=t*stride+j*d
        a,z=(base+k,base+rot+k) if neox else (base+2*k,base+2*k+1)
        changed.update((a,z))
        if pos[t]>=rows:
            out[a]=out[z]=float("nan")
            continue
        u,v=x[a],x[z]
        co,si=c[pos[t]*rot+k],s[pos[t]*rot+k]
        # Standalone half operators can round products before add/sub.
        products=(u*co,v*si,v*co,u*si)
        p=[half(z) for z in products]
        out[a],out[z]=half(p[0]-p[1]),half(p[2]+p[3])
        # Include the observed rounded-product reference and a possible
        # contracted expression; this is a diagnostic envelope.
        for idx,i,jj,sign in ((a,0,1,-1),(z,2,3,1)):
            real=products[i]+sign*products[jj]
            e=abs(p[i]-products[i])+abs(p[jj]-products[jj])+1e-7
            intervals[idx]=(half(real-e),half(real+e))
    inputs=[rms.pack(v) for v in (x,c,s)]
    if indexed:
        inputs.append(pack32(pos,"I"))
    scalars=[I(d),I(rot),I(h),L(stride),I(neox)]
    if indexed:
        scalars.append(I(rows))
    return dict(inputs=inputs,outputs=[],scalars=scalars,grid=(n,1,1),
                references=[(rms.pack(out),intervals)] if not invalid else [],
                changed=changed,invalid_indices={i for i in changed if pos[i//stride]>=rows})


def check_rotary(raw,case,invalid):
    original=case["inputs"][0]
    values=rms.unpack(raw)
    require(len(raw)==len(original),"rotary length")
    for i,v in enumerate(values):
        if i not in case["changed"]:
            require(raw[2*i:2*i+2]==original[2*i:2*i+2],"rotary tail or padding changed")
        elif invalid:
            require(math.isnan(v) if i in case["invalid_indices"] else math.isfinite(v),
                    "rotary invalid position poisoning mismatch")


def softmax_reference(q,keys,values,scale,softcap,begin,end,window_start):
    active=list(range(max(begin,window_start),end))
    require(active,"empty reference tile excluded from this qualification")
    logits=[math.fsum(a*b for a,b in zip(q,keys[t]))*scale for t in active]
    if softcap:
        logits=[softcap*math.tanh(v/softcap) for v in logits]
    maximum=max(logits)
    p=[math.exp(v-maximum) for v in logits]
    den=math.fsum(p)
    out=[math.fsum(w*values[t][d] for w,t in zip(p,active))/den for d in range(len(q))]
    lse=(maximum+math.log(den))/math.log(2)
    return out,lse


def attention_fixture(g,w,s,n,pattern,padded,partition):
    # Page size 16: uint_fastdiv uses mulhi(n, 2**28), no add/shift.
    page,d,kv=16,128,2
    b=2
    heads=g*kv
    lens=[n,max(1,n-3)]
    counts=[(v+page-1)//page for v in lens]
    ptr=[0,counts[0],sum(counts)]
    indices=list(reversed(range(sum(counts))))
    rng=random.Random(0x1265E31+g*97+n*13)
    scale=f32(1/math.sqrt(d))
    cap=f32(2.5) if s else 0.
    # No completely masked split-KV tile in the partition test.
    # Same fixture/window for direct and partition.
    window=max(0,n-2) if w else -1
    def val(kind):
        a=(6. if pattern=="sharp" and kind!="v" else 1.5)
        return half(rng.uniform(-a,a))
    q_stride_h=d+(16 if padded else 0)
    q_stride_n=heads*q_stride_h+(16 if padded else 0)
    q=[-13.25]*(b*q_stride_n)
    keys=[val("k") for _ in range(sum(counts)*kv*page*d)]
    values=[val("v") for _ in keys]
    for j,h,i in itertools.product(range(b),range(heads),range(d)):
        q[j*q_stride_n+h*q_stride_h+i]=val("q")
    logical=[]
    for j in range(b):
        entry=[]
        for h in range(heads):
            kh=h//g
            qrow=q[j*q_stride_n+h*q_stride_h:j*q_stride_n+h*q_stride_h+d]
            krows=[];vrows=[]
            for t in range(lens[j]):
                physical=indices[ptr[j]+t//page]
                off=((physical*kv+kh)*page+t%page)*d
                krows.append(keys[off:off+d])
                vrows.append(values[off:off+d])
            entry.append((qrow,krows,vrows))
        logical.append(entry)
    chunk=16
    requests=[];tiles=[];offsets=[0]
    for j,length in enumerate(lens):
        tile_count=(length+chunk-1)//chunk if partition else 1
        requests.extend([j]*tile_count)
        tiles.extend(range(tile_count))
        offsets.append(len(requests))
    out=[];lse=[];full=[];full_lse=[]
    for j in range(b):
        start=max(0,lens[j]-1-window) if w else 0
        for qr,kr,vr in logical[j]:
            y,l=softmax_reference(qr,kr,vr,scale,cap,0,lens[j],start)
            full.extend(y);full_lse.append(l)
    for j,tile in zip(requests,tiles):
        lo,hi=(tile*chunk,min(lens[j],(tile+1)*chunk)) if partition else (0,lens[j])
        start=max(0,lens[j]-1-window) if w else 0
        for qr,kr,vr in logical[j]:
            y,l=softmax_reference(qr,kr,vr,scale,cap,lo,hi,start)
            out.extend(y);lse.append(l)
    inputs=[rms.pack(v) for v in (q,keys,values)]
    inputs += [pack32(v) for v in (ptr,indices,[(v-1)%page+1 for v in lens],
                                   requests,tiles,offsets,[chunk])]
    inputs.append(bytes([1])*len(requests))
    scalars=[U(v) for v in (b,len(requests),heads,kv,page,1<<28,0,0)]
    scalars += [I(q_stride_n),I(q_stride_h),U(0),I(window),F(cap),F(scale),F(1),F(1)]
    outputs=[len(out)*2]+([len(lse)*4] if partition else [])
    return dict(inputs=inputs,outputs=outputs,scalars=scalars,grid=(len(requests),kv,1),
                out=out,lse=lse,full=full,full_lse=full_lse,offsets=offsets,batch=b,heads=heads,
                lens=lens,window=window,scale=scale,softcap=cap)


def float_metrics(actual,reference):
    v=struct.unpack("<"+"f"*len(reference),actual)
    require(all(math.isfinite(x) for x in v),"nonfinite log2 LSE")
    errors=[abs(a-b) for a,b in zip(v,reference)]
    return dict(elements=len(v),max_abs=max(errors),rmse=math.sqrt(math.fsum(e*e for e in errors)/len(v)),
                exceeded=sum(e>5e-4 for e in errors))


def attention_metrics(raw,ideal,merge=False):
    # Empirical diagnostic budget, not a proven error bound. Merge has
    # F16 partial storage before the final F16 conversion.
    budget=8e-5 if not merge else 8e-4
    return add.interval_metrics(raw,rms.pack(ideal),
        [(half(v-budget),half(v+budget)) for v in ideal],128)


def metrics_pairs(results):
    return {a+"__"+b:mat.compare(results[a],results[b]) for a,b in PAIRS}


def baseline_for(row,images):
    return B if images[tuple(row["pair"])]["math_policy"]["fast_math"] else S


def run_prep(driver,funcs,rows,images,save_case):
    for name,row in rows.items():
        if row["family"]!="prep":
            continue
        is_rot=name.startswith("dkr_rotary")
        indexed="pos" in name
        for d,partial,padded,neox,pattern in itertools.product(
                (64,128,256),(False,True),(False,True),(False,True),
                ("ordinary","tiny","midpoint")):
            rot=d//4 if partial else d//2
            token_major=padded
            b,h,n=2,4,3
            case=(rotary_case(n,h,d,rot,padded,pattern,neox,indexed) if is_rot else
                  qk_case(b,h,n,d,rot,padded,pattern,neox,token_major,indexed))
            result={v:driver.execute(funcs[v][name],row,case["grid"],case["inputs"],
                    case["outputs"],case["scalars"],is_rot) for v in VARIANTS}
            if is_rot:
                for r in result.values():
                    check_rotary(r[0],case,False)
            refs={v:[add.interval_metrics(y,*reference,d) for y,reference in zip(ys,case["references"])]
                  for v,ys in result.items()}
            pairs={a+"__"+c:[mat.compare(y,z) for y,z in zip(result[a],result[c])] for a,c in PAIRS}
            baseline=result[A]==result[baseline_for(row,images)]
            save_case(dict(family="prep",entry=name,head=d,rot_pairs=rot,padded=padded,
                neox=neox,token_major=token_major,pattern=pattern,
                input_sha256=[sha(x) for x in case["inputs"]],
                output_sha256={v:[sha(y) for y in ys] for v,ys in result.items()},
                references=refs,comparisons=pairs,baseline_exact=baseline,
                interval_pass=all(m["interval_exceeded"]==0 for ms in refs.values() for m in ms),
                source_math_effect=result[B]!=result[S]))
        if indexed:
            for neox in (False,True):
                d,rot,b,h,n=128,32,2,4,3
                case=(rotary_case(n,h,d,rot,True,"ordinary",neox,True,True) if is_rot else
                      qk_case(b,h,n,d,rot,True,"ordinary",neox,True,True,True))
                result={v:driver.execute(funcs[v][name],row,case["grid"],case["inputs"],
                    case["outputs"],case["scalars"],is_rot) for v in VARIANTS}
                for ys in result.values():
                    if is_rot:
                        check_rotary(ys[0],case,True)
                    else:
                        check_qk_invalid(ys,case,b,n,d,True)
                save_case(dict(family="prep_invalid",entry=name,neox=neox,
                    baseline_exact=result[A]==result[baseline_for(row,images)],
                    interval_pass=True,source_math_effect=None,invalid_position_poisoning=True,
                    input_sha256=[sha(x) for x in case["inputs"]],
                    output_sha256={v:[sha(y) for y in ys] for v,ys in result.items()}))


def run_attention(driver,funcs,rows,images,save_case):
    merge_name="dkr_flashinfer_merge_f16_d128"
    merge=rows[merge_name]
    direct_outputs={}
    # Direct cases first, then split-KV. Keep raw F16 direct results for
    # the explicit paired comparison (not an exactness gate: partial rounding).
    for name,row in sorted(rows.items(),key=lambda item:(item[0].endswith("_partition"),item[0])):
        if row["family"]!="decode":
            continue
        m=re.fullmatch(r"dkr_flashinfer_decode_g(\d+)_w([01])_s([01])_(direct|partition)",name)
        g,w,s=map(int,m.groups()[:3])
        partition=m[4]=="partition"
        for n,pattern,padded in itertools.product((1,15,16,17,33,65),("ordinary","sharp"),(False,True)):
            case=attention_fixture(g,w,s,n,pattern,padded,partition)
            result={v:driver.execute(funcs[v][name],row,case["grid"],case["inputs"],
                case["outputs"],case["scalars"]) for v in VARIANTS}
            out={v:ys[0] for v,ys in result.items()}
            refs={v:attention_metrics(y,case["out"]) for v,y in out.items()}
            baseline=result[A]==result[baseline_for(row,images)]
            record=dict(family="partition" if partition else "direct",entry=name,context=case["lens"],
                window_left=case["window"],softcap=case["softcap"],group=g,padded=padded,pattern=pattern,
                input_sha256=[sha(x) for x in case["inputs"]],
                output_sha256={v:[sha(y) for y in ys] for v,ys in result.items()},
                references=refs,comparisons=metrics_pairs(out),baseline_exact=baseline,
                interval_pass=all(r["interval_exceeded"]==0 for r in refs.values()),
                source_math_effect=result[B]!=result[S])
            case_key=(g,w,s,n,pattern,padded)
            if not partition:
                direct_outputs[case_key]=(out,record["input_sha256"][:6])
            if partition:
                lse={v:float_metrics(ys[1],case["lse"]) for v,ys in result.items()}
                record["lse_reference"]=lse
                record["lse_comparisons"]={}
                for a,c in PAIRS:
                    va=struct.unpack("<"+"f"*(len(result[a][1])//4),result[a][1])
                    vb=struct.unpack("<"+"f"*(len(result[c][1])//4),result[c][1])
                    record["lse_comparisons"][a+"__"+c]=dict(exact=result[a][1]==result[c][1],
                        elements=len(va),different_words=sum(result[a][1][i:i+4]!=result[c][1][i:i+4]
                            for i in range(0,len(result[a][1]),4)),
                        max_abs=max(abs(x-y) for x,y in zip(va,vb)))
                record["interval_pass"] &= all(r["exceeded"]==0 for r in lse.values())
                # Isolate merge math by feeding ALL variants the SAME
                # admitted partials and LSE. Also replay each own pipeline.
                def merge_run(v,partial):
                    return driver.execute(funcs[v][merge_name],merge,(case["batch"]*case["heads"],1,1),
                        [*partial,pack32(case["offsets"])],[2*len(case["full"])],
                        [U(case["batch"]),U(case["heads"])])[0]
                fixed={v:merge_run(v,result[A]) for v in VARIANTS}
                pipeline={v:merge_run(v,result[v]) for v in VARIANTS}
                mr={v:attention_metrics(y,case["full"],True) for v,y in fixed.items()}
                pr={v:attention_metrics(y,case["full"],True) for v,y in pipeline.items()}
                # Additional comparison against scalar merge from actual
                # rounded partial values and actual log2 LSE.
                actual_ref=[]
                p=rms.unpack(result[A][0])
                ls=struct.unpack("<"+"f"*(len(result[A][1])//4),result[A][1])
                for j in range(case["batch"]):
                    for h in range(case["heads"]):
                        inds=[t*case["heads"]+h for t in range(case["offsets"][j],case["offsets"][j+1])]
                        top=max(ls[i] for i in inds)
                        weights=[2.**(ls[i]-top) for i in inds]
                        den=math.fsum(weights)
                        actual_ref.extend(math.fsum(w*p[i*128+d] for i,w in zip(inds,weights))/den
                                          for d in range(128))
                mactual={v:attention_metrics(y,actual_ref) for v,y in fixed.items()}
                merge_baseline=fixed[A]==fixed[baseline_for(merge,images)]
                record.update(merge=dict(baseline_exact=merge_baseline,
                    fixed_comparisons=metrics_pairs(fixed),pipeline_comparisons=metrics_pairs(pipeline),
                    fixed_reference=mr,pipeline_reference=pr,rounded_partial_reference=mactual,
                    source_math_effect=fixed[B]!=fixed[S],
                    fixed_output_sha256={v:sha(y) for v,y in fixed.items()},
                    pipeline_output_sha256={v:sha(y) for v,y in pipeline.items()}))
                if case_key in direct_outputs:
                    direct,digests=direct_outputs[case_key]
                    require(digests==record["input_sha256"][:6],"direct/split fixture identity drift")
                    record["direct_vs_split"]={v:mat.compare(direct[v],pipeline[v]) for v in VARIANTS}
                else:
                    record["direct_vs_split"]=None
                record["baseline_exact"] &= merge_baseline
                record["interval_pass"] &= all(r["interval_exceeded"]==0
                    for ref in (mr,pr,mactual) for r in ref.values())
            save_case(record)


def self_test():
    require(len(prep_args(True))==24 and len(prep_args(False))==23,"QK ABI")
    require(len(prep_args(True,True))==10 and len(prep_args(False,True))==8,"rotary ABI")
    require(len(decode_args(False))==28 and len(decode_args(True))==29 and len(merge_args())==6,"attention ABI")
    # Independent reference: uniform logits -> exact arithmetic average.
    out,lse=softmax_reference([0,0],[[1,2],[3,4]],[[1,3],[3,5]],1.,0.,0,2,0)
    require(out==[2.,4.] and lse==1.,"softmax reference")
    out,lse=softmax_reference([0,0],[[1,2],[3,4]],[[1,3],[3,5]],1.,0.,0,2,1)
    require(out==[3.,5.] and lse==0.,"window reference")
    for n in range(1024):
        require((n*(1<<28))>>32==n//16,"fastdiv page16")
    for indexed,neox in itertools.product((False,True),repeat=2):
        c=qk_case(2,4,3,128,32,True,"ordinary",neox,True,indexed)
        require(len(c["inputs"])+len(c["outputs"])+len(c["scalars"])==len(prep_args(indexed)),"QK launch")
        r=rotary_case(3,4,128,32,True,"ordinary",neox,indexed)
        require(len(r["inputs"])+len(r["scalars"])==len(prep_args(indexed,True)),"RoPE launch")
        require(len(r["changed"])==3*4*64,"RoPE coverage")
    for partition in (False,True):
        c=attention_fixture(2,1,1,33,"ordinary",True,partition)
        require(len(c["inputs"])+len(c["outputs"])+len(c["scalars"])==len(decode_args(partition)),"decode launch")
        require(c["offsets"]==([0,3,5] if partition else [0,1,2]),"split offsets")
        require(len(c["full"])==2*4*128,"decode shape")
    prep={"dkr_ap_qk_pos_f16_b128","dkr_rotary_f16","dkr_rotary_pos_f16"}
    require(not missing_profiles(prep,"prep"),"prep-only gate")
    require(len(missing_profiles(prep,"full"))==3,"missing decode gate")
    full=prep|{"dkr_flashinfer_decode_g2_w0_s0_direct",
               "dkr_flashinfer_decode_g2_w0_s0_partition","dkr_flashinfer_merge_f16_d128"}
    require(not missing_profiles(full,"full"),"full gate")
    require(missing_profiles(full-{"dkr_flashinfer_decode_g2_w0_s0_partition"},"full")
            ==["flashinfer_d128_f16_plain_partition"],"partition missing gate")
    keys=decode_identities()
    require(len(keys)==72 and len(decode_entries())==72,"exact extension identities")
    flash=decode_entries()|{"dkr_flashinfer_merge_f16_d128"}
    require(not missing_profiles(flash,"flashinfer"),"flashinfer exact coverage")
    require(len(missing_profiles(flash-{next(iter(decode_entries()))},"flashinfer"))==1,
            "flashinfer missing profile gate")
    key=("synthetic.op","synthetic.impl",61)
    base={key:(None,{"value":1})}
    ext=dict(base)
    ext.update({k:(None,{}) for k in keys})
    verify_extension_rows(base,ext,{"p":1},{"p":1,"q":2})
    for bad,pol in ((dict(ext),{"p":2}),({k:v for k,v in ext.items() if k!=next(iter(keys))},{"p":1}),
                    ({**ext,key:(None,{"value":2})},{"p":1})):
        try:
            verify_extension_rows(base,bad,{"p":1},pol)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("extension negative case accepted")
    print(PREFIX+"SELF_TEST=PASS gpu=false families=prep,rotary,direct,partition,merge scope_gates=true extension_gates=true")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--phase",choices=("inventory","prep","full","flashinfer"),default="full",
        help="inventory: no GPU; prep: original preparation; full: original full gate; flashinfer: verified extension and 5E.3A evidence")
    parser.add_argument("--baseline-scope",type=Path)
    parser.add_argument("--prep-report",type=Path)
    parser.add_argument("--verify-only",action="store_true")
    for n in ("scope","previous-report","output"):
        parser.add_argument("--"+n,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope and args.previous_report and args.output,"missing arguments")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),"external compiler flags")
    root=args.scope.resolve(strict=True)
    prev=args.previous_report.resolve(strict=True)
    out=args.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (root,prev.parent)),"overlapping evidence/output roots")
    raw=prev.read_bytes()
    require(sha(raw)==PREVIOUS_SHA,"5E.2 report identity mismatch")
    old=json.loads(raw)
    require(old["schema"]=="DKR-R126-S3B2C5E2-LFM3-CAUSAL-V1" and old["status"]=="COMPLETE"
            and len(old["cases"])==132 and all(old[k] for k in ("passed","baseline_exact",
            "partition_exact","state_reference_exact","scalar_numeric_exact",
            "source_policy_provenance")),"5E.2 gate incomplete")
    # Persist the verified inventory even when the typed selector fails.
    # Inventory phase has no CUDA compiler or device dependency.
    extension=None
    if args.phase=="flashinfer":
        require(args.baseline_scope and args.prep_report,"baseline scope and prep report required")
        baseline=args.baseline_scope.resolve(strict=True)
        prep_path=args.prep_report.resolve(strict=True)
        require(all(not out.is_relative_to(p) and not p.is_relative_to(out)
                    for p in (baseline,prep_path.parent)),"overlapping extension evidence/output")
        extension=extended_admitted(root,baseline,prep_path)
        require(all(extension["baseline_"+k]==old["admitted"][k]
                    for k in ("scope_id","receipt_sha256")),"baseline scope drift")
        info=extension
        print(PREFIX+"EXTENSION=VERIFIED added=72 original_profile_drift=0 original_math_policy_drift=0 prep_cases_reused=1022",flush=True)
    else:
        require(not args.baseline_scope and not args.prep_report,"extension arguments require flashinfer phase")
        _,_,info=enc.admitted(root)
        require(all(info[k]==old["admitted"][k] for k in ("scope_id","receipt_sha256")),"scope drift")
    root,records,_=scope_tools.inventory(root)
    inventory=scope_attention_rows(records,root)
    out.mkdir(parents=True,exist_ok=False)
    ipath=out/"scope-inventory.json"
    inv=dict(schema="DKR-R126-S3B2C5E3-SCOPE-INVENTORY-V1",
        previous_report_sha256=PREVIOUS_SHA,scope_id=info["scope_id"],
        receipt_sha256=info["receipt_sha256"],scope_profile_count=len(records),
        phase=args.phase,gpu=False,attention_profiles=inventory)
    def save_inventory():
        ipath.write_text(json.dumps(inv,indent=2,allow_nan=False)+"\n")
    save_inventory()
    print(PREFIX+"SCOPE_INVENTORY=VERIFIED profiles="+str(len(records))+
          " attention_rows="+str(len(inventory)),flush=True)
    print("INVENTORY="+str(ipath),flush=True)
    d128=[r for r in inventory if "d128" in r["operation"] and
          "flashinfer" in r["implementation_id"].lower()]
    for row in d128:
        print("D128_CANDIDATE",row["operation"],row["implementation_id"],
              row["entry"],flush=True)
    print(PREFIX+"D128_CANDIDATES="+str(len(d128)),flush=True)
    try:
        _,rows,images,_=select(root,"full" if args.phase=="inventory" else args.phase,extension)
    except Exception as exc:
        inv.update(selector_status="ERROR",selector_error=str(exc))
        save_inventory()
        raise
    missing=missing_profiles(rows,"full" if args.phase=="inventory" else args.phase)
    inv.update(selector_status="BLOCKED" if missing else "COMPLETE",
               selected_entries=sorted(rows),missing=missing)
    save_inventory()
    if args.phase=="flashinfer":
        require(set(rows)==decode_entries()|{"dkr_flashinfer_merge_f16_d128"} and len(images)==3,
                "FlashInfer exact profile/image coverage")
        inv["extension"]=extension
        save_inventory()
    if args.phase=="inventory" or args.verify_only:
        print(PREFIX+"FULL_COVERAGE="+("BLOCKED" if missing else "PRESENT")+
              " missing="+json.dumps(missing),flush=True)
        if args.verify_only:
            print(PREFIX+"VERIFY_ONLY="+("BLOCKED" if missing else "PASS")+" gpu=false",flush=True)
            return 2 if missing else 0
        return 0
    if missing:
        print(PREFIX+"ADMISSION=BLOCKED missing="+json.dumps(missing),flush=True)
        print(PREFIX+"ORACLE=BLOCKED gpu=false",flush=True)
        return 2
    nvcc=glu.run(["nvcc","--version"]).decode()
    ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==old["nvcc"] and ptxas==old["ptxas"],"compiler drift")
    report=dict(schema="DKR-R126-S3B2C5E3-ATTENTION-ROTARY-V1",status="INCOMPLETE",
        previous_report_sha256=PREVIOUS_SHA,scope_id=info["scope_id"],receipt_sha256=info["receipt_sha256"],
        nvcc=nvcc,ptxas=ptxas,phase=args.phase,profiles=rows,attention_scope_inventory=inventory,
        builds={},cases=[],formal_error_bound=False,model_attribution=False,
        historical_binary_recovered=False,production_dispatch_exercised=False,
        excluded=["Candle native sincos","attention prefill/SDPA","FP8 KV","BF16/F32",
                  "non-D128 attention","QKV fusion","mask padding and fully masked partition tiles"])
    if extension is not None:
        report["extension"]=extension
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    report["source"]=export(repo,out/"source")
    functions={v:{} for v in VARIANTS}
    driver=Driver()
    try:
        for i,(pair,image) in enumerate(images.items()):
            names=image["names"]
            functions[A].update(driver.load(Path(image["cubin"]),names))
            record=dict(image,admitted_ptx_sha256=pair[0],admitted_cubin_sha256=pair[1],controls={})
            report["builds"][str(i)]=record
            family=image["family"]
            source={"prep":PREP,"decode":DECODE,"merge":MERGE}[family]
            for v,fast in ((B,True),(S,False)):
                flags=glu.FLAGS+["-DALLOW_LEGACY_BF16"]
                if family!="prep":
                    flags+=["--expt-extended-lambda"]
                if image["define"]:
                    flags.append(image["define"])
                flags+=enc.math_flags(fast)
                print("BUILD",i,family,v,flush=True)
                ptx,cubin,build=glu.compile_image(out,out/"source"/source,f"image-{i:02}-{v}",flags,out/"compile.log")
                require(glu.entries(ptx.read_text())==image["entries"],"rebuilt full entry set/ABI mismatch")
                rms.target(ptx.read_text())
                build["admitted_image_exact"]=(build["ptx_sha256"],build["cubin_sha256"])==pair
                record["controls"][v]=build
                functions[v].update(driver.load(cubin,names))
                save()
            chosen=B if image["math_policy"]["fast_math"] else S
            require(record["controls"][chosen]["admitted_image_exact"],
                    "same-policy source provenance mismatch: "+family+" image "+str(i))
        print(PREFIX+"ADMISSION=VERIFIED profiles="+str(len(rows))+" images="+str(len(images)),flush=True)
        def save_case(c):
            report["cases"].append(c)
            print("CASE",len(report["cases"]),c["family"],c["entry"],
                  "baseline="+str(c["baseline_exact"]).lower(),
                  "interval="+str(c["interval_pass"]).lower(),
                  "math_effect="+str(c["source_math_effect"]).lower(),flush=True)
            save()
        if args.phase!="flashinfer":
            run_prep(driver,functions,rows,images,save_case)
        if args.phase in ("full","flashinfer"):
            run_attention(driver,functions,rows,images,save_case)
    finally:
        driver.close()
    cases=report["cases"]
    families={c["family"] for c in cases}
    expected={"direct","partition"} if args.phase=="flashinfer" else ({"prep","prep_invalid","direct","partition"} if args.phase=="full" else {"prep","prep_invalid"})
    require(families==expected,"missing family coverage")
    extra={"dkr_flashinfer_merge_f16_d128"} if args.phase in ("full","flashinfer") else set()
    require({c["entry"] for c in cases}|extra==set(rows),"profile coverage mismatch")
    baseline=all(c["baseline_exact"] for c in cases)
    interval=all(c["interval_pass"] for c in cases)
    counts={f:sum(c["family"]==f for c in cases) for f in sorted(families)}
    effects={f:sum(c["source_math_effect"] is True for c in cases if c["family"]==f) for f in sorted(families)}
    merge_effect=sum(c.get("merge",{}).get("source_math_effect",False) for c in cases)
    paired=sum(c.get("direct_vs_split") is not None for c in cases)
    report.update(direct_vs_split_paired_cases=paired,
        direct_vs_split_unpaired_cases=counts.get("partition",0)-paired)
    if args.phase=="flashinfer":
        require(counts=={"direct":864,"partition":864} and paired==864,
                "FlashInfer exact case and direct/split pairing coverage")
    passed=baseline and interval
    report.update(status={"full":"COMPLETE","prep":"PREP_COMPLETE","flashinfer":"FLASHINFER_COMPLETE"}[args.phase],
                  passed=passed and args.phase!="prep",phase_passed=passed,
                  full_scope_qualified=passed and args.phase=="full",
                  attention_rotary_qualified=passed and args.phase in ("full","flashinfer"),
                  flashinfer_qualified=passed and args.phase in ("full","flashinfer"),
                  baseline_exact=baseline,diagnostic_interval_pass=interval,
                  source_policy_provenance=True,repeat_exact=True,case_counts=counts,
                  source_math_effect_cases=effects,merge_math_effect_cases=merge_effect)
    save()
    print(PREFIX+"BASELINE="+("EXACT" if baseline else "DIVERGENCE"))
    print(PREFIX+"DIAGNOSTIC_INTERVAL="+("PASS" if interval else "FAIL"))
    print(PREFIX+"SOURCE_MATH_EFFECT="+json.dumps(effects))
    print(PREFIX+"MERGE_MATH_EFFECT_CASES="+str(merge_effect))
    print(PREFIX+"DIRECT_SPLIT_PAIRED_CASES="+str(paired))
    print(PREFIX+"SOURCE_POLICY_PROVENANCE=true")
    print(PREFIX+{"full":"ORACLE=","prep":"PREP_ORACLE=","flashinfer":"FLASHINFER_ORACLE="}[args.phase]+("PASS" if passed else "FAIL")+
          f" cases={len(cases)} profiles={len(rows)} repeat_exact=true model_attribution=false")
    if args.phase=="prep":
        print(PREFIX+"FULL_ORACLE=NOT_RUN flashinfer_qualified=false")
    print("REPORT=",path)
    return 0 if passed else 1


if __name__=="__main__":
    raise SystemExit(main())
