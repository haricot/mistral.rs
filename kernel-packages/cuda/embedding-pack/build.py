#!/usr/bin/env python3
"""Stage embedding pack typed profiles. Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, stage, self_test

# Exact typed ABI, no host compilation.
ROWS=json.loads(r'''[{"tag":"scale.f32","args":[{"kind":"tensor","name":"source","dtype":"f32","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"write","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"scalar","name":"groups","dtype":"u32"},{"kind":"scalar","name":"bits","dtype":"u32"}],"block":[256,1,1]},{"tag":"int4.f32","args":[{"kind":"tensor","name":"source","dtype":"f32","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"tensor","name":"data","dtype":"u8","rank":1,"access":"write","representation":"embedding_sym_int4_group32.v1"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[256,1,1]},{"tag":"int8.f32","args":[{"kind":"tensor","name":"source","dtype":"f32","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"tensor","name":"data","dtype":"u8","rank":1,"access":"write","representation":"embedding_sym_int8_group32.v1"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[256,1,1]},{"tag":"scale.f16","args":[{"kind":"tensor","name":"source","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"write","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"scalar","name":"groups","dtype":"u32"},{"kind":"scalar","name":"bits","dtype":"u32"}],"block":[256,1,1]},{"tag":"int4.f16","args":[{"kind":"tensor","name":"source","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"tensor","name":"data","dtype":"u8","rank":1,"access":"write","representation":"embedding_sym_int4_group32.v1"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[256,1,1]},{"tag":"int8.f16","args":[{"kind":"tensor","name":"source","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"tensor","name":"data","dtype":"u8","rank":1,"access":"write","representation":"embedding_sym_int8_group32.v1"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[256,1,1]},{"tag":"scale.bf16","args":[{"kind":"tensor","name":"source","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"write","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"scalar","name":"groups","dtype":"u32"},{"kind":"scalar","name":"bits","dtype":"u32"}],"block":[256,1,1]},{"tag":"int4.bf16","args":[{"kind":"tensor","name":"source","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"tensor","name":"data","dtype":"u8","rank":1,"access":"write","representation":"embedding_sym_int4_group32.v1"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[256,1,1]},{"tag":"int8.bf16","args":[{"kind":"tensor","name":"source","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read","representation":"embedding_sym_group32_f16_scale.v1"},{"kind":"tensor","name":"data","dtype":"u8","rank":1,"access":"write","representation":"embedding_sym_int8_group32.v1"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[256,1,1]}]''')
def plan(cc,image=1):
    if not 50<=cc<=120 or image!=1: raise ValueError("invalid target/image")
    out=[]
    for r in ROWS:
        if cc<r.get("min",50):continue
        tag=r["tag"]
        entry="dkr_embedding_pack_"+tag.replace(".","_")
        out.append(profile(cc,"quant.embedding_pack."+tag+".v1","cuda."+entry+".v1",entry,r["block"],r["args"],"embedding_pack.ptx"))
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
        print(f"DKR_R126_S9C3A1C4_2_EMBEDDING_PACK_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,runtime_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1C4_2_EMBEDDING_PACK_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"embedding-pack"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
