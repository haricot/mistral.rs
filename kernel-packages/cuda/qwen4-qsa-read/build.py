#!/usr/bin/env python3
"""Stage typed QSA read profiles; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid qwen4-qsa-read target/image")
    def t(n,d,a="read"):return tensor(n,d,1,a)
    def u(n):return scalar(n,"u32")
    rows=[]
    def add(tag,args,block):
        entry="dkr_qsa_read_"+tag.replace(".","_")
        rows.append(profile(cc,"qwen4.qsa.read."+tag+".v1","cuda."+entry+".v1",entry,[block,1,1],args,"qsa_read.ptx"))
    for mode in ("rect","ragged"):
        args=[t("tables","u32"),t("kv","u32")]
        if mode=="ragged":args += [t(n,"i32") for n in ("seq","local","starts","lengths")]
        add("resolve."+mode,args+[t("routes","i64","write")]+
            [u(n) for n in ("tokens","seqs","qlen","table_width","page_size")],128)
    for dt in ("f16","bf16"):
        for mode in ("direct","staged"):
            add("score."+mode+"."+dt,[t("q",dt),t("keys",dt),t("routes","i64"),t("tables","u32"),t("scores","f32","write")]+
                [u(n) for n in ("score_stride","n_heads","ratio","topk","table_width","page_size","key_rows")],128)
        for mode in ("dense","sparse"):
            for kind in ("direct","split"):
                args=[t("q",dt),t("k",dt),t("v",dt),t("routes","i64"),t("tables","u32")]
                if mode=="sparse":args += [t("selected","i32"),t("n_selected","i32")]
                args += [t("partial","f32","write") if kind=="split" else t("out",dt,"write")]
                args += [u(n) for n in ("tokens","topk","ratio","n_q_heads","n_kv_heads","items_per_split")]
                args += [scalar("scale","f32")]+[u(n) for n in ("flashinfer_layout","table_width","page_size","pages")]
                add("attention."+mode+"."+kind+"."+dt,args,128)
        add("reduce."+dt,[t("partial","f32"),t("out",dt,"write"),u("rows"),u("splits")],256)
    add("topk",[t("scores","f32"),t("routes","i64"),t("tables","u32"),t("packed","i32","write")]+
        [u(n) for n in ("tokens","score_stride","ratio","topk","table_width","page_size","key_rows")],1024)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc",type=int,required=True)
    p.add_argument("--image",type=int,choices=(1,))
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--json-out",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--ptx-file",type=Path)
    a=p.parse_args()
    rows=plan(a.cc,a.image or 1)
    if a.self_test:
        self_test(a.cc,rows)
        print(f"DKR_R126_S9C3A1B3D_PRODUCER_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False,runtime_source_staged=True,runtime_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1B3D_PRODUCER_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false runtime_source_staged=true runtime_qualified=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"qwen4-qsa-read"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
