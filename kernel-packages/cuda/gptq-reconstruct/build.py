#!/usr/bin/env python3
"""Stage GPTQ reconstruction typed profiles. Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, stage, self_test

# Exact typed ABI, no host compilation.
ROWS=json.loads(r'''[{"tag":"gptq2.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"gptq_weight_2bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_2bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"gptq_group_index_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"gptq3.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"gptq_weight_3bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_3bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"gptq_group_index_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"gptq4.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"gptq_weight_4bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_4bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"gptq_group_index_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"gptq8.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"gptq_weight_8bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_8bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"gptq_group_index_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"exllama2.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"exllama_weight_2bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_2bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"exllama_row_permutation_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"exllama3.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"exllama_weight_3bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_3bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"exllama_row_permutation_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"exllama4.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"exllama_weight_4bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_4bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"exllama_row_permutation_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]},{"tag":"exllama8.f16","args":[{"kind":"tensor","name":"weight","dtype":"i32","rank":1,"access":"read","representation":"exllama_weight_8bit_i32.v1"},{"kind":"tensor","name":"zeros","dtype":"i32","rank":1,"access":"read","representation":"gptq_zero_8bit_minus_one_i32.v1"},{"kind":"tensor","name":"scales","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"index","dtype":"i32","rank":1,"access":"read","representation":"exllama_row_permutation_i32.v1"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"write"},{"kind":"scalar","name":"k","dtype":"u32"},{"kind":"scalar","name":"n","dtype":"u32"},{"kind":"scalar","name":"groups","dtype":"u32"}],"block":[128,1,1]}]''')
def plan(cc,image=1):
    if not 50<=cc<=120 or image!=1: raise ValueError("invalid target/image")
    out=[]
    for r in ROWS:
        if cc<r.get("min",50):continue
        tag=r["tag"]
        entry="dkr_gptq_reconstruct_"+tag.replace(".","_")
        out.append(profile(cc,"quant.gptq_reconstruct."+tag+".v1","cuda."+entry+".v1",entry,r["block"],r["args"],"gptq_reconstruct.ptx"))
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
        print(f"DKR_R126_S9C3A1C5_1_GPTQ_RECONSTRUCT_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,runtime_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1C5_1_GPTQ_RECONSTRUCT_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"gptq-reconstruct"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
