#!/usr/bin/env python3
"""Stage exact Hyper Connection profiles; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

DTYPES=("f16","bf16","f32")
def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid hyper-connection target/image")
    def t(n,d,a="read"):return tensor(n,d,1,a)
    def s(n,d="u32"):return scalar(n,d)
    rows=[]
    def add(tag,op,dt,args,block=256):
        entry="dkr_hc_"+tag+"_"+dt
        rows.append(profile(cc,f"hyper.connection.{op}.{dt.replace('_','.')}.v1",
            "cuda."+entry+".v1",entry,[block,1,1],args,"hyper_connection.ptx"))
    for dt in DTYPES:
        add("silu","silu",dt,[t("input",dt),t("out",dt,"write")]+[s(n) for n in ("elements","columns","pitch","hc")])
        add("norm","norm",dt,[t("input",dt),t("weight","f32"),t("out",dt,"write"),s("hc"),s("hidden"),s("eps","f32")])
        add("mix","mix",dt,[t("input",dt),t("gate",dt),t("out",dt,"write"),s("elements"),s("hc"),s("hidden")])
        base=[t("res",dt),t("block",dt),t("inject",dt),t("out",dt,"write")]
        tail=[s(n) for n in ("pitch","hc","hidden")]
        add("combine","combine",dt,base+tail)
        add("combine_norm","combine.norm",dt,base+[t("weight","f32"),t("normed",dt,"write")]+tail+[s("eps","f32")])
    for dt in DTYPES[:2]:
        for wt in DTYPES[:2]:
            for mode,block in (("scalar",128),("vector",256)):
                add("up_"+mode,"up."+mode,dt+"_"+wt,[t("lo",dt),t("weight",wt),t("input",dt),t("out",dt,"write"),
                    s("hidden"),s("rank"),s("hc")],block)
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
        print(f"DKR_R126_S9C3A1B2_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=10 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1B2_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"hyper-connection"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
