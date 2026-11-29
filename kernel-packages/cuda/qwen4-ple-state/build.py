#!/usr/bin/env python3
"""Stage exact typed Qwen4 PLE persistent-state profiles."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, tensor, scalar, stage, self_test

def plan(cc,image=1):
    if not 50<=cc<=255 or image!=1: raise ValueError("invalid qwen4-ple-state target/image")
    def t(n,d,a="read"):return tensor(n,d,1,a)
    def s(n):return scalar(n,"u32")
    rows=[]
    def add(tag,op,args,block):
        entry="dkr_qwen4_ple_"+tag
        rows.append(profile(cc,"qwen4.ple."+op+".v1","cuda."+entry+".v1",entry,[block,1,1],args,"ple_state.ptx"))
    for mode in ("rect","ragged"):
        meta=[t("meta","u32")]
        full=meta+([t("seq","i32"),t("local","i32")] if mode=="ragged" else [])
        common=[s(n) for n in ("tokens_n","seqs","qlen","pool")]
        add("hash_"+mode,"hash."+mode,[t("tokens","u32"),t("history","f32"),t("params","i64")]+full+
            [t("out","i64","write")]+common+[s(n) for n in ("hist_len","ngram","hpn","heads","eos")],128)
        add("history_"+mode,"history."+mode,[t("tokens","u32")]+meta+[t("history","f32","read_write")]+common+[s("hist_len")],64)
        for dt in ("f16","bf16","f32"):
            add("conv_"+mode+"_"+dt,"conv."+mode+"."+dt,
                [t(n,dt) for n in ("normed","gated","residual","weight","state")]+full+[t("out",dt,"write")]+
                common+[s(n) for n in ("channels","kernel","dilation","state_len")],256)
            add("conv_stateless_"+mode+"_"+dt,"conv.stateless."+mode+"."+dt,
                [t(n,dt) for n in ("normed","gated","residual","weight")]+full+[t("out",dt,"write")]+
                common+[s(n) for n in ("channels","kernel","dilation","state_len")],256)
            add("conv_update_"+mode+"_"+dt,"conv.update."+mode+"."+dt,
                [t("normed",dt)]+meta+[t("state",dt,"read_write")]+common+[s("channels"),s("state_len")],256)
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
        print(f"DKR_R126_S9C3A1B3B_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,link_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1B3B_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"qwen4-ple-state"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
