#!/usr/bin/env python3
"""Stage Dense LoRA typed profiles. Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, stage, self_test

# Exact typed ABI, no host compilation.
ROWS=json.loads(r'''[{"tag":"shrink.f16","args":[{"kind":"tensor","name":"input","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"a","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"row_indices","dtype":"u32","rank":1,"access":"read","representation":"dense_lora_selected_rows_u32.v1"},{"kind":"tensor","name":"hidden","dtype":"f16","rank":1,"access":"write","representation":"dense_lora_hidden.v1"},{"kind":"scalar","name":"input_features","dtype":"u32"},{"kind":"scalar","name":"rank","dtype":"u32"},{"kind":"scalar","name":"rows","dtype":"u32"}],"block":[256,1,1]},{"tag":"expand_add.f16","args":[{"kind":"tensor","name":"b","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"row_indices","dtype":"u32","rank":1,"access":"read","representation":"dense_lora_selected_rows_u32.v1"},{"kind":"tensor","name":"hidden","dtype":"f16","rank":1,"access":"read","representation":"dense_lora_hidden.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"read_write"},{"kind":"scalar","name":"output_features","dtype":"u32"},{"kind":"scalar","name":"rank","dtype":"u32"},{"kind":"scalar","name":"scale_bits","dtype":"u32"},{"kind":"scalar","name":"output_blocks","dtype":"u32"},{"kind":"scalar","name":"rows","dtype":"u32"}],"block":[256,1,1]},{"tag":"shrink.bf16","args":[{"kind":"tensor","name":"input","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"a","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"row_indices","dtype":"u32","rank":1,"access":"read","representation":"dense_lora_selected_rows_u32.v1"},{"kind":"tensor","name":"hidden","dtype":"bf16","rank":1,"access":"write","representation":"dense_lora_hidden.v1"},{"kind":"scalar","name":"input_features","dtype":"u32"},{"kind":"scalar","name":"rank","dtype":"u32"},{"kind":"scalar","name":"rows","dtype":"u32"}],"block":[256,1,1]},{"tag":"expand_add.bf16","args":[{"kind":"tensor","name":"b","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"row_indices","dtype":"u32","rank":1,"access":"read","representation":"dense_lora_selected_rows_u32.v1"},{"kind":"tensor","name":"hidden","dtype":"bf16","rank":1,"access":"read","representation":"dense_lora_hidden.v1"},{"kind":"tensor","name":"output","dtype":"bf16","rank":1,"access":"read_write"},{"kind":"scalar","name":"output_features","dtype":"u32"},{"kind":"scalar","name":"rank","dtype":"u32"},{"kind":"scalar","name":"scale_bits","dtype":"u32"},{"kind":"scalar","name":"output_blocks","dtype":"u32"},{"kind":"scalar","name":"rows","dtype":"u32"}],"block":[256,1,1]}]''')
def plan(cc,image=1):
    if not 50<=cc<=120 or image!=1: raise ValueError("invalid target/image")
    out=[]
    for r in ROWS:
        if cc<r.get("min",50):continue
        tag=r["tag"]
        entry="dkr_dense_lora_"+tag.replace(".","_")
        out.append(profile(cc,"quant.dense_lora."+tag+".v1","cuda."+entry+".v1",entry,r["block"],r["args"],"dense_lora.ptx"))
    return out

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
        print(f"DKR_R126_S9C3A1C6_1_DENSE_LORA_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,runtime_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1C6_1_DENSE_LORA_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"dense-lora"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
