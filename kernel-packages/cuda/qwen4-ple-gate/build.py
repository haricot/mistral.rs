#!/usr/bin/env python3
"""Stage exact Qwen4 PLE gate profiles; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid qwen4-ple-gate target/image")
    rows=[]
    for dt in ("f16","bf16","f32"):
        entry="dkr_qwen4_ple_gate_"+dt
        args=[tensor(n,dt,2,"read") for n in ("key","query","value")]
        args += [tensor(n,"f32",1,"read") for n in ("w_key","w_query","w_conv")]
        args += [tensor(n,dt,2,"write") for n in ("gated","normed")]
        args += [scalar("hc","u32"),scalar("hidden","u32"),scalar("eps","f32")]
        rows.append(profile(cc,f"qwen4.ple.gate.{dt}.v1","cuda."+entry+".v1",entry,[512,1,1],args,"ple_gate.ptx"))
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
        print(f"DKR_R126_S9C3A1B3A_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=11 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1B3A_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"qwen4-ple-gate"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
