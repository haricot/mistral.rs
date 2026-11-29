#!/usr/bin/env python3
"""Stage exact fused GLU profiles; compilation belongs to Cudaforge."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

DTYPES=("f16","bf16","f32")
def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid fused-glu target/image")
    def t(n,d,a="read",rank=1):return tensor(n,d,rank,a)
    def s(n,d="u32"):return scalar(n,d)
    rows=[]
    def add(op,dt,args):
        entry=f"dkr_fused_glu_{op}_{dt}"
        rows.append(profile(cc,f"quant.glu.{op}.{dt}.v1",f"cuda.{entry}.v1",entry,[256,1,1],args,"fused_glu.ptx"))
    for dt in DTYPES:
        common=[t("gate",dt),t("up",dt),t("out",dt,"write")]+[s(n) for n in ("rows","cols","gate_pitch","up_pitch","gate_step","up_step")]
        add("pair",dt,common+[s("act","i32")])
        add("gptoss",dt,common+[s("alpha","f32"),s("limit","f32")])
    add("quant","bf16",[t("gate","bf16"),t("up","bf16"),t("out","fp8_e4m3","write",2),t("scales","f32","write",2)]
        +[s(n) for n in ("rows","cols","gate_pitch","up_pitch","scale_stride")]+[s("act","i32")])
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
        print(f"DKR_R126_S9C3A1A4_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=11 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1A4_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"fused-glu"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
