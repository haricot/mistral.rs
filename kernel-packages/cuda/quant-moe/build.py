#!/usr/bin/env python3
"""Stage exact typed Quant MoE shard; Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid quant-moe target/image")
    def t(n,d,a="read"):return tensor(n,d,1,a)
    def s(n):return scalar(n,"u32")
    rows=[]
    def add(tag,args):
        entry="dkr_quant_moe_"+tag
        rows.append(profile(cc,"quant.moe."+tag.replace("_",".")+".v1","cuda."+entry+".v1",
                            entry,[256,1,1],args,"quant_moe.ptx"))
    add("align_init",[t("cursors","i32","write"),t("sorted","i32","write"),s("experts"),s("routes"),s("em")])
    add("align_count",[t("ids","u32"),t("cursors","i32","read_write"),s("experts"),s("routes")])
    add("align_prefix",[t("cursors","i32","read_write"),t("expert_ids","i32","write"),t("total","i32","write"),
                        s("experts"),s("block"),s("em"),s("blocks")])
    add("align_scatter",[t("ids","u32"),t("cursors","i32","read_write"),t("sorted","i32","read_write"),
                         s("experts"),s("routes"),s("em")])
    add("act_bf16",[t("input","bf16"),t("out","bf16","write"),s("tokens"),s("hidden"),s("act")])
    add("sum_bf16",[t("input","bf16"),t("out","bf16","write"),s("tokens"),s("hidden"),s("topk")])
    add("capacity",[t("ids","u32"),t("weights","f32"),t("out","f32","read_write"),s("tokens"),
                    s("experts"),s("topk"),s("capacity")])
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
        print(f"DKR_R126_S9C3A1A5_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args=7 synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1A5_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"quant-moe"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
