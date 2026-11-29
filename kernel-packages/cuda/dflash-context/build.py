#!/usr/bin/env python3
"""Stage exact typed DFlash context; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

DTYPES=("f16","bf16","f32")
def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid dflash-context target/image")
    def t(n,d,rank,a="read"):return tensor(n,d,rank,a)
    def s(n,d="u32"):return scalar(n,d)
    rows=[]
    def add(tag,op,dt,args):
        entry="dkr_dflash_"+tag+"_"+dt
        rows.append(profile(cc,f"dflash.context.{op}.{dt}.v1","cuda."+entry+".v1",entry,[256,1,1],args,"dflash_context.ptx"))
    for dt in DTYPES:
        common=[s(n) for n in ("source_rows","rows","width","out_width","offset")]
        add("pack_range","pack.range",dt,[t("input",dt,2),t("out",dt,2,"write")]+common+[s("start")])
        add("pack_gather","pack.gather",dt,[t("input",dt,2),t("indices","u32",1),t("out",dt,2,"write")]+common)
        add("context_keys","keys",dt,[t("input",dt,4),t("weights",dt,2),t("cos",dt,2),t("sin",dt,2),
            t("positions","u32",1),t("out",dt,4,"write")]+[s(n) for n in ("heads","rows","head_dim","rot_dim","rope_rows")]+[s("eps","f32")])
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
        print(f"DKR_R126_S9C3A1B1_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=12 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1B1_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"dflash-context"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
