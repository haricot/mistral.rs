#!/usr/bin/env python3
"""Stage exact typed QSA auxiliary cache profiles."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid qwen4-qsa-cache target/image")
    def t(n,d,a="read"):return tensor(n,d,1,a)
    def s(n,d="u32"):return scalar(n,d)
    rows=[]
    def add(tag,op,args,block):
        entry="dkr_qsa_"+tag
        rows.append(profile(cc,"qwen4.qsa.cache."+op+".v1","cuda."+entry+".v1",entry,[block,1,1],args,"qsa_cache.ptx"))
    add("claim","claim",[t("routes","i64"),t("claims","i64","read_write")]+[s(n) for n in ("tokens","limit","capacity")],128)
    for mode in ("rect","ragged"):
        args=[t("tables","u32"),t("kv","u32")]
        if mode=="ragged":args += [t(n,"i32") for n in ("seq","local","starts","lengths")]
        add("resolve_"+mode,"resolve."+mode,args+[t("routes","i64","write")]+
            [s(n) for n in ("tokens","seqs","qlen","table_width","page_size","ratio","aux_rows","key_rows")],128)
    for dt in ("f16","bf16"):
        add("aux_write_"+dt,"aux.write."+dt,[t("packed",dt),t("slots","i64"),t("claims","i64"),t("aux",dt,"read_write")]+
            [s(n) for n in ("tokens","aux_rows","width","capacity")],128)
        add("finalize_"+dt,"finalize."+dt,[t("aux",dt),t("routes","i64"),t("weight","f32"),t("claims","i64"),t("keys",dt,"read_write")]+
            [s(n) for n in ("tokens","aux_rows","key_rows","ratio","half_rot","width","capacity")]+[s("eps","f32")],256)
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
        print(f"DKR_R126_S9C3A1B3C_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1B3C_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"qwen4-qsa-cache"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
