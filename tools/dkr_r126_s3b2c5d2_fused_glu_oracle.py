#!/usr/bin/env python3
"""SM61 F16 fused GLU parity with fixed Q8_1 Row activations.

Reuse the C.5D.1 fused images and C.5C.1 historical images, without any
compilation. All five activation codes are tested. The staged CPU
reference uses separate GPU projections; the independent reference
dequantizes both packed operands and computes scalar dot products.
Neither CPU reference emulates CUDA transcendental instructions.
"""
import argparse
import itertools
import json
import math
import re
import struct
from pathlib import Path

import dkr_r126_s3b2c4_math_oracle as glu
import dkr_r126_s3b2c5b_mmq_operator_oracle as mat
import dkr_r126_s3b2c5c1_row_encoder_oracle as row
import dkr_r126_s3b2c5c2_mmvq_operator_oracle as op
import dkr_r126_s3b2c5c3_mmvq_propagation_oracle as prop
import dkr_r126_s3b2c5d1_fused_qkv_oracle as qkv
import dkr_r126_model_catalog_scope as scope_tools

A,B,F,D,E=glu.VARIANTS
VARIANTS,PAIRS=glu.VARIANTS,glu.PAIRS
U64,I32=glu.U64,glu.I32
require,sha=glu.require,glu.sha
QKV_REPORT_SHA="544b30fc946c42cca5d0cb41413c1f2c6894cc0586f51f2165b53323ba8384cc"
BATCHES=(1,2,8)
WIDTHS=(64,65,512)
ACTIVATIONS={"silu":0,"gelu":1,"relu":2,"gelu_erf":3,"sigmoid":4}
SWEEP=(-20,-16,-12,-10,-8,-6,-5,-4,-3,-2,-1.5,-1,-.75,-.5,-.25,
       -.125,-.01,-2**-10,0,2**-10,.01,.125,.25,.5,.75,1,1.5,2,3,4,6,8,12,16,20)


def symbol(fmt,batch):
    return f"mmvq_gguf_{fmt}_f16_fused_glu_cuda{batch}"


def block(batch):
    require(batch in BATCHES,"unsupported batch")
    return (32,4 if batch==1 else 2,1)


def rows_per_block(batch):
    return 2 if batch==1 or batch>4 else 1


def geometry(batch,n):
    r=rows_per_block(batch)
    return ((n+r-1)//r,1,1)


def entries(ptx,fmt,typed):
    if typed:
        qkv.typed_entries(ptx,fmt)
    else:
        require(re.search(r"\.target\s+sm_61(?:[\s,]|$)",ptx) and
                re.search(r"\.address_size\s+64\b",ptx),"historical PTX target")
    found={}
    for name,args in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)",ptx,re.S):
        if name in {symbol(fmt,b) for b in BATCHES}:
            require(name not in found,"duplicate GLU entry")
            found[name]=mat.param_sizes(args)
    require(found=={symbol(fmt,b):[8]*4+[4]*5 for b in BATCHES},"GLU ABI mismatch")
    return {str(b):symbol(fmt,b) for b in BATCHES}


def admitted(root,enc):
    qkv_images=qkv.admitted(root,enc)
    root,records,_=scope_tools.inventory(root)
    images={}
    for fmt in op.FORMATS:
        base=qkv_images[fmt][2]
        args=[dict(kind="tensor",name=n,dtype="u8",rank=2,access="read",
                   representation=f"gguf.{fmt}.packed.v1") for n in ("gate","up")]
        args += [dict(kind="tensor",name="q8_1",dtype="u8",rank=2,access="read",
                      representation="gguf.q8_1.row.v1"),
                 dict(kind="tensor",name="output",dtype="f16",rank=2,access="write")]
        args += [dict(kind="scalar",name=n,dtype="i32") for n in
                 ("columns","rows","stride_q8_blocks","stride_output","activation")]
        matched=set()
        for b in BATCHES:
            key=(f"quant.gguf.mmvq.fused.glu.{fmt}.b{b}.v1",
                 f"cuda.gguf_mmvq_fused.glu.{fmt}.f16.b{b}.v1",61)
            path,r=records[key]
            require(r["entry"]==symbol(fmt,b) and r["arguments"]==args and
                    r["block"]==list(block(b)) and r["shared_mem_bytes"]==0,"admitted GLU ABI")
            require((r["sha256"],r["cubin_sha256"])==(base["ptx_sha256"],base["cubin_sha256"]),
                    "GLU/QKV image pair mismatch")
            matched.add((path.parent/r["artifact"],path.parent/r["cubin_artifact"]))
        require(len(matched)==1,"one GLU image per format")
        ptx,cubin=matched.pop()
        require(str(cubin)==base["path"] and sha(ptx.read_bytes())==base["ptx_sha256"]
                and sha(cubin.read_bytes())==base["cubin_sha256"],"admitted image drift")
        images[fmt]=(cubin,entries(ptx.read_text(),fmt,True),base)
    return images


def half(x):
    require(math.isfinite(x) and abs(x)<=65504,"F16 reference outside finite fixture range")
    return struct.unpack("<e",struct.pack("<e",x))[0]


def sigmoid(x):
    if x>=0:
        return 1/(1+math.exp(-x))
    t=math.exp(x)
    return t/(1+t)


def activate(x,name):
    if name=="silu":
        return x*sigmoid(x)
    if name=="gelu":
        return .5*x*(1+math.tanh(.7978845608*(x+.044715*x*x*x)))
    if name=="relu":
        return x if x>0 else 0.0
    if name=="gelu_erf":
        return x*.5*math.erfc(-x/math.sqrt(2))
    if name=="sigmoid":
        return sigmoid(x)
    raise RuntimeError("invalid activation")


def staged(g,u,name):
    # The source casts BOTH projections and the activation to dst_t
    # before the final product. No direct FP32 gate*up reference here.
    g,u=half(g),half(u)
    return half(half(activate(g,name))*u)


def reference(gates,ups,name):
    require(len(gates)==len(ups)>0,"reference geometry")
    ideal=[]; staged_bytes=bytearray()
    for (g,tg),(u,tu) in zip(gates,ups):
        a=activate(g,name)
        exact=a*u
        # Diagnostic propagation allowance: use conservative slope 2 for
        # these real activations, prior projection tolerances, a small
        # transcendental allowance and two F16 roundings. Not a formal
        # bound on CUDA transcendental functions or arbitrary data.
        ae=2*tg
        ma=abs(a)+ae
        ae+=1e-5*(1+ma)+.0005*ma+2**-25
        upper=(abs(a)+ae)*(abs(u)+tu)
        tol=ae*(abs(u)+tu)+abs(a)*tu+.0005*upper+2**-25
        ideal.append((exact,tol))
        staged_bytes.extend(struct.pack("<e",staged(g,u,name)))
    return ideal,bytes(staged_bytes)


def scaled_random(fmt,n,k,which):
    # Distinct weight seeds; scale both GGUF FP16 superblock fields by
    # 1/16 to avoid overflow of the F16 final GLU product.
    size=mat.FORMATS[fmt][2]
    w=bytearray(mat.packed_weights(fmt,n+which,k)[:n*(k//256)*size])
    for off in range(0,len(w),size):
        for p in ((0,2) if fmt=="q4_k" else (208,)):
            value=struct.unpack_from("<e",w,off+p)[0]
            struct.pack_into("<e",w,off+p,value/16)
    return bytes(w)


def targets(n):
    gate=[SWEEP[i] if i<len(SWEEP) else ((i*73)%4093-2046)/128 for i in range(n)]
    up=[(-1 if i%2 else 1)*(.25+(i%17)/4) for i in range(n)]
    return gate,up


def sweep_weights(fmt,values,k):
    # The validated known block contains unit quantized values and unit
    # group scales; replacing its superblock scale creates constant rows.
    require(k%256==0,"invalid K")
    template=mat.packed_weights(fmt,1,256,True)
    result=bytearray()
    for value in values:
        b=bytearray(template)
        struct.pack_into("<e",b,0 if fmt=="q4_k" else 208,value/k)
        require(op.decode_block(fmt,b)==[half(value/k)]*256,"sweep block encoding")
        result.extend(b*(k//256))
    return bytes(result)


def separate_reference(g,u,name):
    return b"".join(struct.pack("<e",staged(x[0],y[0],name))
                   for x,y in zip(struct.iter_unpack("<e",g),struct.iter_unpack("<e",u)))


def differential(a,b,g,u,n):
    result=mat.compare(a,b)
    first=[]
    for i,(x,y) in enumerate(zip(struct.iter_unpack("<H",a),struct.iter_unpack("<H",b))):
        if x!=y and len(first)<4:
            first.append(dict(row=i//n,column=i%n,
                a=struct.unpack_from("<e",a,2*i)[0],b=struct.unpack_from("<e",b,2*i)[0],
                a_bits=x[0],b_bits=y[0],
                separate_gate=struct.unpack_from("<e",g,2*i)[0],
                separate_up=struct.unpack_from("<e",u,2*i)[0]))
    result["first"]=first
    return result


class Driver(op.Driver):
    def fused_glu(self,functions,fmt,weights,y,n,batch,k,padded,activation):
        stride=(k//256)*mat.FORMATS[fmt][2]
        require(len(weights)==2 and all(len(w)==n*stride for w in weights)
                and len(y)==batch*(padded//32)*36 and activation in ACTIVATIONS.values(),
                "invalid GLU input")
        pad=bytes(stride) if n%rows_per_block(batch) else b""
        legacy=[w+pad for w in weights]
        size=n*batch*2
        allocations=[]
        try:
            for length in [*map(len,weights),*map(len,legacy),len(y),size+2*glu.GUARD]:
                allocations.append(self.alloc(length))
            typed=allocations[:2]; hist=allocations[2:4]; yp,base=allocations[4:]
            for ptr,w in zip(typed+hist,weights+legacy):
                self.copy_in(ptr,w)
            self.copy_in(yp,y)
            result={}
            for v,fs in functions.items():
                g,u=hist if v in (D,E) else typed
                args=[U64(g),U64(u),U64(yp),U64(base+glu.GUARD),
                      I32(k),I32(n),I32(padded//32),I32(n),I32(activation)]
                result[v]=self.repeated(fs[str(batch)],geometry(batch,n),block(batch),0,args,base,size)
                mat.compare(result[v],result[v])
                require(all(self.copy_out(ptr,len(w))==w for ptr,w in zip(typed+hist,weights+legacy))
                        and self.copy_out(yp,len(y))==y,"GLU input changed")
            return result
        finally:
            for ptr in reversed(allocations):
                self.call("cuMemFree_v2",ptr)


def self_test():
    require(block(1)==(32,4,1) and block(2)==block(8)==(32,2,1),"launch block")
    require(geometry(1,65)==(33,1,1) and geometry(2,65)==(65,1,1)
            and geometry(8,65)==(33,1,1),"launch grid")
    for fmt in op.FORMATS:
        w=sweep_weights(fmt,[-2,0,2],512)
        size=mat.FORMATS[fmt][2]
        for j,x in enumerate((-2,0,2)):
            require(op.decode_block(fmt,w[j*2*size:j*2*size+size])==[x/512]*256,"sweep fixture")
        require(scaled_random(fmt,64,512,0)!=scaled_random(fmt,64,512,1),"distinct weights")
        ptx=".version 8.0\n.target sm_61\n.address_size 64\n"
        for b in BATCHES:
            params=",".join(".param .u%d p%d"%(bits,i) for i,bits in enumerate([64]*4+[32]*5))
            ptx+=".visible .entry "+symbol(fmt,b)+"("+params+") {}\n"
        require(len(entries(ptx,fmt,False))==3,"historical PTX")
        try:
            entries(ptx.replace(".u64",".u32",1),fmt,False)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid GLU ABI accepted")
    for name in ACTIVATIONS:
        require(activate(0,name)==(.5 if name=="sigmoid" else 0),"activation zero")
        require(math.isfinite(activate(-20,name)) and math.isfinite(activate(20,name)),"activation range")
    require(staged(-2,3,"relu")==0 and staged(2,-3,"relu")==-6 and staged(0,2,"sigmoid")==1,
            "known staged product")
    # Explicitly test the intermediate rounding contract.
    g=1.0003;u=3.0001
    require(staged(g,u,"relu")==3 and half(g*u)!=3,"staged versus direct rounding")
    ideal,packed=reference([(2,0)],[(3,0)],"relu")
    require(packed==struct.pack("<e",6) and op.reference_metrics(packed,ideal)["tolerance_exceeded"]==0,
            "known independent reference")
    require(op.reference_metrics(struct.pack("<e",9),ideal)["tolerance_exceeded"]==1,"bad result refused")
    print("DKR_R126_S3B2C5D2_SELF_TEST=PASS gpu=false")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    for name in ("scope","encoder-report","operator-report","qkv-report","output"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    require(all(v is not None for v in (args.scope,args.encoder_report,args.operator_report,
                                        args.qkv_report,args.output)),"missing arguments")
    root=args.scope.resolve(strict=True); out=args.output.resolve()
    ep,er=prop.read_report(args.encoder_report,op.PREVIOUS_SHA,"DKR-R126-S3B2C5C1-ROW-ENCODER-V1")
    mp,mr=prop.read_report(args.operator_report,prop.OPERATOR_REPORT_SHA,"DKR-R126-S3B2C5C2-MMVQ-OPERATOR-V1")
    qp,qr=prop.read_report(args.qkv_report,QKV_REPORT_SHA,"DKR-R126-S3B2C5D1-FUSED-QKV-V1")
    require(all(not out.is_relative_to(p) and not p.is_relative_to(out)
                for p in (root,ep.parent,mp.parent,qp.parent)),"overlapping evidence/output roots")
    enc,plain=op.admitted(root)
    fused=admitted(root,enc)
    require(er["admitted"]==mr["encoder_admitted"]==qr["encoder_admitted"]==enc[2]
            and mr["admitted"]=={f:v[2] for f,v in plain.items()}
            and qr["admitted"]=={f:v[2] for f,v in fused.items()},"prior admission drift")
    require(qr["encoder_report_sha256"]==op.PREVIOUS_SHA and
            qr["operator_report_sha256"]==prop.OPERATOR_REPORT_SHA and
            qr["scalar_reference_pass"] and qr["separate_exact"] and qr["packed_rectangular_exact"]
            and not qr["kernel_math_effect"] and mr["scalar_reference_pass"] and not mr["kernel_math_effect"],
            "prior numerical qualification incomplete")
    images={}
    for fmt in op.FORMATS:
        images[fmt]={A:fused[fmt]}
        for v in (B,F):
            images[fmt][v]=prop.reused_image(qp,qr,fmt+"_"+v,lambda p:entries(p,fmt,True))
        for v in (D,E):
            images[fmt][v]=prop.reused_image(ep,er,v,lambda p:entries(p,fmt,False))
            old=qr["reused_historical"][fmt][v][0]
            require(all(old[k]==images[fmt][v][2][k] for k in ("path","ptx_sha256","cubin_sha256")),
                    "historical image differs from QKV evidence")
    old_enc={c["case"]:c for c in er["cases"]}
    require(len(old_enc)==30 and len(qr["cases"])==168,"prior evidence coverage")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="DKR-R126-S3B2C5D2-FUSED-GLU-V1",status="INCOMPLETE",
                scope_id=enc[2]["scope_id"],receipt_sha256=enc[2]["receipt_sha256"],
                encoder_report_sha256=op.PREVIOUS_SHA,operator_report_sha256=prop.OPERATOR_REPORT_SHA,
                qkv_report_sha256=QKV_REPORT_SHA,encoder_admitted=enc[2],
                admitted={f:v[2] for f,v in fused.items()},
                separate_admitted={f:v[2] for f,v in plain.items()},
                reused={f:{v:p[2] for v,p in fs.items()} for f,fs in images.items()},
                activation_codes=ACTIVATIONS,compilation=False,encoder_policy_fixed=True,
                historical_binary_recovered=False,model_attribution=False,cases=[])
    path=out/"report.json"
    def save():
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    save()
    print("DKR_R126_S3B2C5D2_ADMISSION=VERIFIED compilation=false",flush=True)
    driver=Driver()
    try:
        encoder=driver.load(*enc[:2])["row"]
        for fmt in op.FORMATS:
            functions={v:driver.load(*pair[:2]) for v,pair in images[fmt].items()}
            separate={A:driver.load(*plain[fmt][:2])}
            for batch,k,fixture in itertools.product(BATCHES,(512,768),("ordinary","sweep")):
                padded=(k+511)//512*512
                pattern="ordinary" if fixture=="ordinary" else "constant"
                source=row.inputs(batch,k,pattern)
                y=driver.encode(encoder,source,batch,k,padded)
                prior=old_enc[f"b{batch}-k{k}-{pattern}"]
                require(sha(source)==prior["input_sha256"] and sha(y)==prior["output_sha256"][A],
                        "C.5C.1 encoder replay drift")
                for n in WIDTHS:
                    weights=([scaled_random(fmt,n,k,i) for i in (0,1)] if fixture=="ordinary"
                             else [sweep_weights(fmt,x,k) for x in targets(n)])
                    refs=[op.scalar_reference(fmt,w,y,n,batch,k,padded) for w in weights]
                    g,u=[driver.evaluate(separate,fmt,str(batch),w,y,n,batch,k,padded)[A] for w in weights]
                    proj_refs=[op.reference_metrics(data,ref) for data,ref in zip((g,u),refs)]
                    require(all(r["tolerance_exceeded"]==0 for r in proj_refs),"separate projection reference")
                    for name,activation in ACTIVATIONS.items():
                        result=driver.fused_glu(functions,fmt,weights,y,n,batch,k,padded,activation)
                        ideal,ideal_staged=reference(*refs,name)
                        sep=separate_reference(g,u,name)
                        comp={VARIANTS[i]+"__"+VARIANTS[j]:differential(
                            result[VARIANTS[i]],result[VARIANTS[j]],g,u,n) for i,j in PAIRS}
                        separate_comp={v:differential(data,sep,g,u,n) for v,data in result.items()}
                        staged_comp={v:mat.compare(data,ideal_staged) for v,data in result.items()}
                        cpu={v:op.reference_metrics(data,ideal) for v,data in result.items()}
                        record=dict(case=f"{fmt}-b{batch}-k{k}-n{n}-{fixture}-{name}",
                            format=fmt,batch=batch,k=k,n=n,fixture=fixture,activation=name,
                            encoder_sha256=sha(y),weights_sha256=[sha(w) for w in weights],
                            separate_gate_sha256=sha(g),separate_up_sha256=sha(u),
                            separate_reference_sha256=sha(sep),ideal_staged_sha256=sha(ideal_staged),
                            separate_projection_reference=proj_refs,
                            output_sha256={v:sha(d) for v,d in result.items()},
                            comparisons=comp,separate=separate_comp,ideal_staged=staged_comp,
                            reference=cpu)
                        report["cases"].append(record)
                        save()
                        print("CASE",record["case"],json.dumps(dict(
                            different_words={v:d["different_words"] for v,d in comp.items()},
                            separate_differences={v:d["different_words"] for v,d in separate_comp.items()},
                            reference_exceeded=sum(d["tolerance_exceeded"] for d in cpu.values()))),flush=True)
    finally:
        driver.close()
    cases=report["cases"]
    require(len(cases)==360,"case count")
    report["summary"]={}
    def aggregate(values):
        total=sum(v["elements"] for v in values)
        return dict(cases=len(values),elements=total,exact_cases=sum(v["exact"] for v in values),
                    different_words=sum(v["different_words"] for v in values),
                    numeric_differences=sum(v["numeric_differences"] for v in values),
                    max_abs=max(v["max_abs"] for v in values),
                    rmse=math.sqrt(math.fsum(v["rmse"]**2*v["elements"] for v in values)/total))
    for fmt,name in itertools.product(op.FORMATS,ACTIVATIONS):
        subset=[c for c in cases if c["format"]==fmt and c["activation"]==name]
        summary={label:aggregate([c["comparisons"][label] for c in subset])
                 for label in subset[0]["comparisons"]}
        summary["separate"]={v:aggregate([c["separate"][v] for c in subset]) for v in VARIANTS}
        summary["ideal_staged"]={v:aggregate([c["ideal_staged"][v] for c in subset]) for v in VARIANTS}
        summary["reference"]={}
        for v in VARIANTS:
            values=[c["reference"][v] for c in subset]
            total=sum(x["elements"] for x in values)
            summary["reference"][v]=dict(elements=total,max_abs=max(x["max_abs"] for x in values),
                rmse=math.sqrt(math.fsum(x["rmse"]**2*x["elements"] for x in values)/total),
                tolerance_exceeded=sum(x["tolerance_exceeded"] for x in values))
        report["summary"][fmt+"_"+name]=summary
        print("SUMMARY",fmt,name,json.dumps(summary),flush=True)
    def exact(i,j):
        return all(c["comparisons"][VARIANTS[i]+"__"+VARIANTS[j]]["exact"] for c in cases)
    baseline=exact(0,1)
    reference_pass=all(d["tolerance_exceeded"]==0 for c in cases for d in c["reference"].values())
    report.update(status="COMPLETE",baseline_exact=baseline,same_fast_exact=exact(2,3),
                  same_standard_exact=exact(1,4),kernel_math_effect=not exact(1,2),
                  scalar_reference_pass=reference_pass,
                  separate_reference_exact=all(c["separate"][A]["exact"] for c in cases))
    save()
    for label,key in (("BASELINE_REPRODUCTION","baseline_exact"),("SAME_FAST","same_fast_exact"),
                      ("SAME_STANDARD","same_standard_exact"),("SEPARATE_CPU_STAGED","separate_reference_exact")):
        print("DKR_R126_S3B2C5D2_"+label+"="+("EXACT" if report[key] else "DIVERGENCE"))
    print("DKR_R126_S3B2C5D2_KERNEL_MATH_EFFECT="+("OBSERVED" if report["kernel_math_effect"] else "NOT_OBSERVED"))
    print("DKR_R126_S3B2C5D2_SCALAR_REFERENCE="+("PASS" if reference_pass else "FAIL"))
    print("DKR_R126_S3B2C5D2_ORACLE=COMPLETE cases=360 repeat_exact=true encoder_policy_fixed=true compilation=false model_attribution=false")
    print("REPORT=",path)
    return 0 if baseline and report["same_fast_exact"] and report["same_standard_exact"] and reference_pass else 1


if __name__=="__main__":
    raise SystemExit(main())
