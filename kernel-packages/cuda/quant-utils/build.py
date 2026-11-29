#!/usr/bin/env python3
"""Stage one exact typed quant utility shard; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

INTS=("u8","u32","i32","i64")
FLOATS=("f32","f16","bf16")
IMAGES=(1,)

def plan(cc,image=1):
    if not 50<=cc<=255 or image not in IMAGES:
        raise ValueError("invalid quant-utils target/image")
    rows=[]
    def t(name,dt,access="read"): return tensor(name,dt,1,access)
    def s(name,dt="u32"): return scalar(name,dt)
    def add(op,dt,args):
        entry=f"dkr_quant_utils_{op}_{dt}"
        rows.append(profile(cc,f"quant.utils.{op}.{dt}.v1",f"cuda.{entry}.v1",
                            entry,[256,1,1],args,"quant_utils.ptx"))
    for dt in INTS:
        for op in ("and","or","xor"):
            add(op,dt,[t("lhs",dt),t("rhs",dt),t("output",dt,"write"),s("elements")])
        add("leftshift",dt,[t("input",dt),t("output",dt,"write"),s("elements"),s("shift")])
    for dt in FLOATS:
        add("softcap",dt,[t("input",dt),t("output","f32","write"),s("elements"),s("cap","f32")])
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cc",type=int,required=True)
    p.add_argument("--image",type=int,choices=IMAGES)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--json-out",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--ptx-file",type=Path)
    a=p.parse_args()
    rows=plan(a.cc,a.image or 1)
    if a.self_test:
        self_test(a.cc,rows)
        print(f"DKR_R126_S9C3A1A2_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=4 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1A2_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"quant-utils"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:
        p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":
    main()
