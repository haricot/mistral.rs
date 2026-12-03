#!/usr/bin/env python3
"""C.5E.2: F16 LFM3 temporal convolution, isolated SM61 GPU oracle.

Compare admitted CUBIN, pinned typed Fast/Standard, and original static
device kernels Fast/Standard. Feed each variant its OWN next_state during
chunked/decode replay. No production dispatch or catalogue modification.
"""
import argparse
import ctypes as C
import itertools
import json
import math
import os
import random
import re
from pathlib import Path

import dkr_r126_s3b2c5e1b_add_rms_oracle as add

rms, glu, enc, mat = add.rms, add.glu, add.enc, add.mat
policy, scope_tools = add.policy, add.scope_tools
require, sha = add.require, add.sha
CURRENT = rms.CURRENT
HISTORICAL = rms.HISTORICAL
PREVIOUS_SHA = "32189e3533f54ab288cc7cbee0ebe117320c9d804db587c77c43aa6d158a843c"
PREFIX = "DKR_R126_S3B2C5E2_"
SOURCE = "kernel-packages/cuda/lfm3-conv/lfm3_conv.cu"
LEGACY = "mistralrs-quant/kernels/ops/lfm3_conv.cu"
HEADERS = ("mistralrs-quant/kernels/ops/lfm3_conv_device.cuh",
           "mistralrs-quant/kernels/ops/lfm3_spatial_conv_device.cuh")
A,B,S,D,E = ("A_admitted","B_typed_fast","C_typed_standard",
             "D_static_fast","E_static_standard")
VARIANTS = A,B,S,D,E
PAIRS = tuple(itertools.combinations(VARIANTS,2))
MODES = ("generic","width7")
BIASES = ("nobias","bias")
FLAGS = glu.FLAGS+["-DALLOW_LEGACY_BF16","--expt-extended-lambda"]


def profile(width,bias):
    return ("width7" if width==7 else "generic", "bias" if bias else "nobias")


def symbol(mode,bias,dt="f16"):
    return f"dkr_lfm3_causal_{dt}_{mode}_{bias}"


def arguments(bias,dt="f16"):
    def t(n,a="read"):
        return dict(kind="tensor",name=n,dtype=dt,rank=1,access=a)
    names="batch seq hidden width xs0 xs1 xs2 ss0 ss1 ss2 ws0 ws2".split()
    if bias=="bias":
        names.append("bs")
    names.append("use_state")
    return [t("x"),t("weight"),t("state")]+([t("bias")] if bias=="bias" else [])+[
        t("output","write"),t("next_state","write")]+[
        dict(kind="scalar",name=n,dtype="u64") for n in names]


def typed_entries(ptx):
    rms.target(ptx)
    expected={symbol(m,b,dt):[64]*len(arguments(b,dt))
              for dt,m,b in itertools.product(("f16","bf16","f32"),MODES,BIASES)}
    expected.update({f"dkr_lfm3_spatial_{dt}":[64]*4+[32]*5
                     for dt in ("f16","bf16","f32")})
    require(glu.entries(ptx)==expected,"typed LFM3 entry set / ABI mismatch")
    return {f"{m}.{b}":symbol(m,b) for m,b in itertools.product(MODES,BIASES)}


def legacy_entries(ptx):
    rms.target(ptx)
    result={}
    for name,args in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S):
        if "gated_conv" not in name:
            continue
        demangled=glu.run(["c++filt",name]).decode().strip()
        match=re.search(r"gated_conv<\s*(?:__half|half)\s*,\s*(0|7)\s*>",demangled)
        if not match:
            continue
        mode="width7" if match[1]=="7" else "generic"
        params=args.split(",")
        require(len(params)==7 and mat.param_sizes(",".join(params[:6]))==[8]*6
                and re.search(r"\.param\s+\.align\s+8\s+\.b8\s+\w+\[120\]",params[6]),
                "historical ConvParams ABI mismatch")
        require(mode not in result,"duplicate historical entry")
        result[mode]=name
    require(set(result)==set(MODES),"missing historical F16 entries")
    return result


def admitted(root):
    _,_,info=enc.admitted(root)
    root,records,_=scope_tools.inventory(root)
    rows=[r for _,r in records.values()]
    policies=policy.validate(policy.load(root,rows,61),policy.image_pairs(rows),61)
    images=set()
    for mode,bias in itertools.product(MODES,BIASES):
        entry=symbol(mode,bias)
        key=(f"lfm3.causal.{mode}.{bias}.v1",f"cuda.{entry}.v1",61)
        require(key in records,"missing admitted LFM3 profile: "+repr(key))
        path,r=records[key]
        require(r["entry"]==entry and r["arguments"]==arguments(bias)
                and r["block"]==[256,1,1] and r["shared_mem_bytes"]==0,
                "admitted LFM3 profile mismatch")
        images.add((path.parent/r["artifact"],path.parent/r["cubin_artifact"],
                    r["sha256"],r["cubin_sha256"]))
    require(len(images)==1,"expected one admitted LFM3 image")
    ptx,cubin,ps,cs=images.pop()
    require(sha(ptx.read_bytes())==ps and sha(cubin.read_bytes())==cs,"image drift")
    return cubin,typed_entries(ptx.read_text()),dict(
        scope_id=info["scope_id"],receipt_sha256=info["receipt_sha256"],
        ptx_sha256=ps,cubin_sha256=cs,path=str(cubin),
        math_policy=policies[(ps,cs)]["math_policy"])


def export(repo,out):
    info={}
    for revision,tree,paths in ((CURRENT,"typed",(SOURCE,*HEADERS)),
                                (HISTORICAL,"historical",(LEGACY,))):
        full=glu.run(["git","rev-parse",revision+"^{commit}"],repo).decode().strip()
        hashes={}
        for path in paths:
            raw=glu.run(["git","show",full+":"+path],repo)
            target=out/tree/path
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(raw)
            hashes[path]=sha(raw)
        info[tree]=dict(revision=full,sources_sha256=hashes)
    # Verify the shared computational body did not silently drift.
    legacy=(out/"historical"/LEGACY).read_text()
    typed=(out/"typed"/HEADERS[0]).read_text()
    def body(src):
        start=src.index("void gated_conv(")
        end=src.index("\n}\n",start)+2
        return src[start:end]
    require(body(legacy)==body(typed),"historical/typed gated_conv body drift")
    return info


def scenarios():
    base=[]
    for width,bias,use,layout,pattern in itertools.product(
            (1,3,7,9),(False,True),(False,True),("dense","strided"),
            ("ordinary","tiny","cancellation","midpoint")):
        b,h,n=(1,33,9) if layout=="dense" else (2,129,17)
        base.append((b,h,n,width,bias,use,layout,pattern))
    base.extend((1,2048,33,7,bias,use,"dense","ordinary")
                for bias,use in itertools.product((False,True),repeat=2))
    return base


def schedules(seq,width):
    # All one-token calls plus a nonuniform prefill/decode partition.
    first=min(seq,max(1,width-1))
    remaining=seq-first
    mid=min(remaining,2)
    mixed=[first]+([mid] if mid else [])+([remaining-mid] if remaining>mid else [])
    return {"prefill":[seq],"mixed":mixed,"decode":[1]*seq}


def fixture(b,h,n,width,bias,use,layout,pattern):
    rng=random.Random(0x1265E200+b*17+h*31+n*7+width)
    half=rms.half
    x=[]
    for batch in range(b):
        for token in range(n):
            for part in range(3):
                for ch in range(h):
                    if pattern=="tiny":
                        v=rng.randrange(-1024,1025)*2**-24
                    elif pattern=="cancellation":
                        v=(1+((token+ch+batch)%3)*2**-10) if part!=1 else -1.
                    elif pattern=="midpoint":
                        v=(1.,1+2**-10,-1.,2**-14,2**-24,0.)[(ch+token+part+batch)%6]
                    else:
                        v=rng.uniform(-2,2)
                    x.append(half(v))
    w=[half(((-1)**tap)*(1+2**-10*(ch%3)) if pattern=="cancellation"
            else rng.uniform(-1,1)) for ch in range(h) for tap in range(width)]
    state=[half(rng.uniform(-1,1)) for _ in range(b*h*width)]
    z=[half(rng.uniform(-.25,.25)) for _ in range(h)] if bias else None
    return x,w,state,z


def chunk_x(x,b,h,n,start,count):
    return [v for j in range(b) for v in x[(j*n+start)*3*h:(j*n+start+count)*3*h]]


def reference(x,w,state,bias,b,h,n,width,use):
    # Independent chronological queue: shift first, append rounded gated input,
    # dot oldest-to-newest. Half products are exact in FP32 for these finite
    # fixtures; rounding after each addition models the FP32 accumulator.
    half,f32=rms.half,add.f32
    out=[0.0]*(b*n*h)
    next_state=[]
    for j in range(b):
        for ch in range(h):
            base=(j*h+ch)*width
            q=list(state[base:base+width]) if use else [0.0]*width
            for t in range(n):
                i=(j*n+t)*3*h+ch
                q=q[1:]+[half(f32(x[i]*x[i+2*h]))]
                acc=0.0
                for a,c in zip(q,w[ch*width:(ch+1)*width]):
                    acc=f32(acc+a*c)
                if bias is not None:
                    acc=f32(acc+bias[ch])
                out[(j*n+t)*h+ch]=half(f32(half(acc)*x[i+h]))
            next_state.extend(q)
    return rms.pack(out),rms.pack(next_state)


def storage(values,shape,padded):
    require(len(values)==math.prod(shape),"storage shape")
    strides=[1]*len(shape)
    if padded:
        strides[-1]=2
        for i in range(len(shape)-2,-1,-1):
            strides[i]=shape[i+1]*strides[i+1]+3
    else:
        for i in range(len(shape)-2,-1,-1):
            strides[i]=shape[i+1]*strides[i+1]
    span=1+sum((d-1)*s for d,s in zip(shape,strides))
    data=[-13.25]*span
    for value,index in zip(values,itertools.product(*(range(d) for d in shape))):
        data[sum(i*s for i,s in zip(index,strides))]=value
    return rms.pack(data),strides


class Driver(glu.Driver):
    def launch(self,fs,variant,x,w,state,bias,b,h,n,width,use,padded):
        xb,xs=storage(x,(b,n,3*h),padded)
        wb,ws=storage(w,(h,width),padded)
        sb,ss=storage(state,(b,h,width),padded)
        bb,bs=storage(bias,(h,),padded) if bias is not None else (b"",[0])
        inputs=[xb,wb,sb]+([bb] if bias is not None else [])
        g=glu.GUARD+(2 if padded else 0)
        og=glu.GUARD
        sizes=(2*b*n*h,2*b*h*width)
        allocations=[]
        try:
            for d in inputs:
                allocations.append(self.alloc(len(d)+2*g))
            for size in sizes:
                allocations.append(self.alloc(size+2*og))
            ins=allocations[:len(inputs)]
            bases=allocations[len(inputs):]
            originals=[bytes([0xC7])*g+d+bytes([0xC7])*g for d in inputs]
            for p,d in zip(ins,originals):
                self.copy_in(p,d)
            xp,wp,sp=[p+g for p in ins[:3]]
            bp=ins[3]+g if bias is not None else wp
            yp,np=[p+og for p in bases]
            p=[b,n,h,width,*xs,*ss,*ws,bs[0],int(use),int(bias is not None)]
            require(len(p)==15,"ConvParams shape")
            mode,kind=profile(width,bias is not None)
            if variant in (D,E):
                args=[C.c_uint64(v) for v in (xp,wp,bp,sp,yp,np)]
                args.append((C.c_uint64*15)(*p))
                func=fs[mode]
            else:
                pointers=[xp,wp,sp]+([bp] if bias is not None else [])+[yp,np]
                scalars=p[:12]+([p[12]] if bias is not None else [])+[p[13]]
                args=[C.c_uint64(v) for v in pointers+scalars]
                func=fs[mode+"."+kind]
            ptrs=(glu.P*len(args))(*(C.addressof(a) for a in args))
            samples=[]
            for fill in (0xA5,0x5A):
                for base,size in zip(bases,sizes):
                    self.call("cuMemsetD8_v2",base,fill,size+2*og)
                self.call("cuLaunchKernel",func,(b*n*h+255)//256,1,1,256,1,1,
                          0,None,ptrs,None)
                self.call("cuCtxSynchronize")
                result=[]
                for base,size in zip(bases,sizes):
                    raw=self.copy_out(base,size+2*og)
                    require(raw[:og]==raw[-og:]==bytes([fill])*og,"output guard corruption")
                    result.append(raw[og:-og])
                require(all(self.copy_out(p,len(d))==d for p,d in zip(ins,originals)),
                        "input or guard changed")
                samples.append(tuple(result))
            require(samples[0]==samples[1],"nonrepeatable or unwritten output")
            return samples[0]
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2",p)


def replay(driver,functions,variant,case,data,parts):
    b,h,n,width,bias,use,layout,pattern=case
    x,w,initial,z=data
    state=rms.pack(initial)
    # Reference state has its own recurrence, independent of GPU output.
    ref_state=state
    rows=[bytearray() for _ in range(b)]
    ref_words=ref_numeric=state_words=0
    max_abs=0.
    boundaries=[]
    start=0
    for count in parts:
        seg=chunk_x(x,b,h,n,start,count)
        existing=use or start>0
        y,state=driver.launch(functions,variant,seg,w,rms.unpack(state),z,
                               b,h,count,width,existing,layout=="strided")
        ry,ref_state=reference(seg,w,rms.unpack(ref_state),z,b,h,count,width,existing)
        yd=mat.compare(y,ry)
        sd=mat.compare(state,ref_state)
        ref_words+=yd["different_words"]
        ref_numeric+=yd["numeric_differences"]
        state_words+=sd["different_words"]
        max_abs=max(max_abs,yd["max_abs"])
        for j in range(b):
            rows[j].extend(y[2*j*count*h:2*(j+1)*count*h])
        start+=count
        boundaries.append(dict(token=start,state_sha256=sha(state),
                               reference_state_sha256=sha(ref_state),
                               state_differences=sd["different_words"],
                               output_numeric_differences=yd["numeric_differences"]))
    require(start==n,"partition length")
    return (b"".join(rows),state),dict(reference_output_words=ref_words,
        reference_output_numeric=ref_numeric,reference_state_words=state_words,
        reference_max_abs=max_abs,boundaries=boundaries)


def self_test():
    cases=scenarios()
    require(len(cases)==len(set(cases))==132,"case coverage")
    require({profile(c[3],c[4]) for c in cases}==set(itertools.product(MODES,BIASES)),
            "profile coverage")
    # Two tokens, one channel. G = [2,6]; use nonzero initial state.
    x=[1,2,2,2,3,3]
    w=[1,2,3]
    st=[4,5,7]
    y,s=reference(x,w,st,[1],1,1,2,3,True)
    require(rms.unpack(y)==[52.,90.] and rms.unpack(s)==[7.,2.,6.],"state oracle")
    y0,s0=reference(x,w,st,None,1,1,2,3,False)
    require(rms.unpack(y0)==[12.,66.] and rms.unpack(s0)==[0.,2.,6.],"reset oracle")
    y1,s1=reference(x[:3],w,st,[1],1,1,1,3,True)
    y2,s2=reference(x[3:],w,rms.unpack(s1),[1],1,1,1,3,True)
    require(y1+y2==y and s2==s,"decode reference parity")
    raw,strides=storage([1.,2.,3.,4.],(2,2),True)
    require(strides==[7,2] and rms.unpack(raw)[9]==4.,"strided storage")
    for c in cases:
        for parts in schedules(c[2],c[3]).values():
            require(sum(parts)==c[2] and min(parts)>0,"schedule")
    ptx=".version 8.0\n.target sm_61\n.address_size 64\n"
    for dt,m,bias in itertools.product(("f16","bf16","f32"),MODES,BIASES):
        args=",".join(".param .u64 p%d"%i for i in range(len(arguments(bias,dt))))
        ptx+=f".visible .entry {symbol(m,bias,dt)}({args}) {{}}\n"
    for dt in ("f16","bf16","f32"):
        args=",".join(".param .u%d p%d"%(v,i) for i,v in enumerate([64]*4+[32]*5))
        ptx+=f".visible .entry dkr_lfm3_spatial_{dt}({args}) {{}}\n"
    require(len(typed_entries(ptx))==4,"typed ABI")
    try:
        typed_entries(ptx.replace(".u64",".u32",1))
    except RuntimeError:
        pass
    else:
        raise RuntimeError("negative ABI test accepted")
    print(PREFIX+"SELF_TEST=PASS profiles=4 cases=132 schedules=3 gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for name in ("scope","previous-report","output"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(args.scope and args.previous_report and args.output,"missing arguments")
    require(not any(os.environ.get(v) for v in ("NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS")),
            "external compiler flags")
    root=args.scope.resolve(strict=True)
    prev=args.previous_report.resolve(strict=True)
    out=args.output.resolve()
    require(not out.exists() and all(not out.is_relative_to(p) and not p.is_relative_to(out)
            for p in (root,prev.parent)),"overlapping evidence/output roots")
    raw=prev.read_bytes()
    require(sha(raw)==PREVIOUS_SHA,"1C report digest mismatch")
    old=json.loads(raw)
    require(old["schema"]=="DKR-R126-S3B2C5E1C-NATIVE-RMS-V1" and old["status"]=="COMPLETE"
            and len(old["cases"])==360 and all(old[k] for k in (
            "native_cubin_ptx_exact","native_matches_source_standard","source_policy_provenance",
            "scalar_interval_pass","repeat_exact")),"1C gate incomplete")
    nvcc=glu.run(["nvcc","--version"]).decode()
    ptxas=glu.run(["ptxas","--version"]).decode()
    require(nvcc==old["nvcc"] and ptxas==old["ptxas"],"compiler drift")
    image=admitted(root)
    require(all(image[2][k]==old["rust_build"][k] for k in ("scope_id","receipt_sha256")),
            "admitted scope drift")
    fast=image[2]["math_policy"]["fast_math"]
    matched=B if fast else S
    repo=Path(glu.run(["git","rev-parse","--show-toplevel"]).decode().strip())
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-S3B2C5E2-LFM3-CAUSAL-V1",status="INCOMPLETE",
                previous_report_sha256=PREVIOUS_SHA,admitted=image[2],
                nvcc=nvcc,ptxas=ptxas,builds={},cases=[],
                historical_binary_recovered=False,model_attribution=False,
                production_dispatch_exercised=False)
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    report["sources"]=export(repo,out)
    images={A:image[:2]}
    print(PREFIX+"ADMISSION=VERIFIED profiles=4 fast_math="+str(fast).lower(),flush=True)
    for v,tree,source,is_fast,parse in (
        (B,"typed",SOURCE,True,typed_entries),(S,"typed",SOURCE,False,typed_entries),
        (D,"historical",LEGACY,True,legacy_entries),(E,"historical",LEGACY,False,legacy_entries)):
        print("BUILD",v,flush=True)
        ptx,cubin,info=glu.compile_image(out,out/tree/source,v,FLAGS+enc.math_flags(is_fast),out/"compile.log")
        names=parse(ptx.read_text())
        images[v]=(cubin,names)
        report["builds"][v]=dict(info,entries=names,admitted_image_exact=all(
            info[k]==image[2][k] for k in ("ptx_sha256","cubin_sha256")))
        save()
    driver=Driver()
    try:
        functions={v:driver.load(*images[v]) for v in VARIANTS}
        for i,case in enumerate(scenarios()):
            b,h,n,width,bias,use,layout,pattern=case
            data=fixture(*case)
            runs={}
            outputs={}
            parts=schedules(n,width)
            for v in VARIANTS:
                runs[v]={}
                outputs[v]={}
                for schedule,partition in parts.items():
                    result,metrics=replay(driver,functions[v],v,case,data,partition)
                    outputs[v][schedule]=result
                    runs[v][schedule]=dict(metrics,output_sha256=sha(result[0]),
                                           state_sha256=sha(result[1]))
                for schedule in ("mixed","decode"):
                    runs[v][schedule]["prefill_exact"]=outputs[v][schedule]==outputs[v]["prefill"]
            pairs={a+"__"+c:{label:mat.compare(u,v)
                    for label,u,v in zip(("output","state"),outputs[a]["prefill"],outputs[c]["prefill"])}
                   for a,c in PAIRS}
            report["cases"].append(dict(batch=b,hidden=h,seq=n,width=width,bias=bias,
                use_state=use,layout=layout,pattern=pattern,schedules=parts,
                fixture_sha256=[sha(rms.pack(v)) if v is not None else None for v in data],
                runs=runs,comparisons=pairs))
            print("CASE",i,b,h,n,width,bias,use,layout,pattern,
                  json.dumps({k:sum(z["different_words"] for z in v.values()) for k,v in pairs.items()}),
                  "reference_numeric="+str(sum(m["reference_output_numeric"] for r in runs.values() for m in r.values())),
                  "state_words="+str(sum(m["reference_state_words"] for r in runs.values() for m in r.values())),flush=True)
            save()
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==132 and {profile(c["width"],c["bias"]) for c in cases}==
            set(itertools.product(MODES,BIASES)),"coverage")
    def exact(a,b,label):
        return all(c["comparisons"][a+"__"+b][label]["exact"] for c in cases)
    baseline=all(exact(A,matched,k) for k in ("output","state"))
    same_fast=all(exact(B,D,k) for k in ("output","state"))
    same_standard=all(exact(S,E,k) for k in ("output","state"))
    chunk_exact=all(m["prefill_exact"] for c in cases for runs in c["runs"].values()
                    for name,m in runs.items() if name!="prefill")
    states_exact=all(m["reference_state_words"]==0 for c in cases for runs in c["runs"].values() for m in runs.values())
    scalar_numeric=all(m["reference_output_numeric"]==0 for c in cases for runs in c["runs"].values() for m in runs.values())
    effect=not exact(B,S,"output")
    state_policy_exact=exact(B,S,"state") and exact(D,E,"state")
    passed=baseline and same_fast and same_standard and chunk_exact and states_exact and scalar_numeric and state_policy_exact
    report.update(status="COMPLETE",passed=passed,profiles=4,repeat_exact=True,
        baseline_exact=baseline,same_fast_exact=same_fast,same_standard_exact=same_standard,
        partition_exact=chunk_exact,state_reference_exact=states_exact,
        scalar_numeric_exact=scalar_numeric,source_math_effect=effect,
        state_policy_exact=state_policy_exact,
        source_policy_provenance=report["builds"][matched]["admitted_image_exact"],
        summary={k:{label:add.aggregate([c["comparisons"][k][label] for c in cases])
                    for label in ("output","state")} for k in cases[0]["comparisons"]})
    save()
    for name,value in (("BASELINE",baseline),("SAME_FAST",same_fast),("SAME_STANDARD",same_standard),
        ("PARTITION",chunk_exact),("STATE_REFERENCE",states_exact),("SCALAR_NUMERIC",scalar_numeric),
        ("STATE_POLICY",state_policy_exact)):
        print(PREFIX+name+"="+("EXACT" if value else "DIVERGENCE"))
    print(PREFIX+"SOURCE_MATH_EFFECT="+("OBSERVED" if effect else "NOT_OBSERVED"))
    print(PREFIX+"SOURCE_POLICY_PROVENANCE="+str(report["source_policy_provenance"]).lower())
    print(PREFIX+"ORACLE="+("PASS" if passed else "FAIL")+
          " cases=132 profiles=4 schedules=3 repeat_exact=true model_attribution=false")
    print("REPORT=",path)
    return 0 if passed else 1


if __name__=="__main__":
    raise SystemExit(main())
