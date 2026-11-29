#!/usr/bin/env python3
"""Stage one exact typed NonZero image; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

DTYPES=("u8","u32","i16","i32","i64","f16","bf16","f32","f64")

def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1:
        raise ValueError("invalid nonzero target/image")
    def t(n,d="u32",a="read",rank=1): return tensor(n,d,rank,a)
    def s(n): return scalar(n,"u32")
    rows=[]
    def add(tag,args):
        entry="dkr_nonzero_"+tag
        rows.append(profile(cc,"tensor.nonzero."+tag.replace("_",".")+".v1",
                            "cuda."+entry+".v1",entry,[256,1,1],args,"nonzero.ptx"))
    for dt in DTYPES:
        add("count_"+dt,[t("input",dt),t("counts",a="write"),s("elements")])
        add("emit_"+dt,[t("input",dt),t("offsets"),t("dims"),t("output",a="write",rank=2),
                         s("elements"),s("rank"),s("count")])
    add("prefix",[t("offsets",a="read_write"),t("total",a="write"),s("tiles")])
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
        print(f"DKR_R126_S9C3A1A3_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=7 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1A3_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"nonzero"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:
        p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":
    main()
