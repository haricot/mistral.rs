#!/usr/bin/env python3
"""Stage Routed WMMA LoRA typed profiles. Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, stage, self_test

# Exact typed ABI, no host compilation.
ROWS=json.loads(r'''[{"tag":"grouped.f16","args":[{"kind":"tensor","name":"input","dtype":"f16","rank":1,"access":"read"},{"kind":"tensor","name":"output","dtype":"f16","rank":1,"access":"read_write"},{"kind":"tensor","name":"weights","dtype":"u8","rank":1,"access":"read","representation":"routed_lora_adapter_descriptor_40b.v1"},{"kind":"tensor","name":"sorted_route_ids","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_sorted_route_ids.v1"},{"kind":"tensor","name":"block_pair_ids","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_block_pair_ids.v1"},{"kind":"tensor","name":"route_input_rows","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_route_input_rows.v1"},{"kind":"tensor","name":"route_output_rows","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_route_output_rows.v1"},{"kind":"tensor","name":"route_output_scales","dtype":"f32","rank":1,"access":"read","representation":"routed_lora_route_output_scales.v1"},{"kind":"scalar","name":"num_routes","dtype":"u32"},{"kind":"scalar","name":"max_blocks","dtype":"u32"},{"kind":"scalar","name":"top_k","dtype":"u32"},{"kind":"scalar","name":"num_experts","dtype":"u32"},{"kind":"scalar","name":"num_adapter_slots","dtype":"u32"},{"kind":"scalar","name":"num_slices","dtype":"u32"},{"kind":"scalar","name":"input_features","dtype":"u32"},{"kind":"scalar","name":"output_features","dtype":"u32"},{"kind":"scalar","name":"output_row_stride","dtype":"u32"},{"kind":"scalar","name":"output_slice_stride","dtype":"u32"},{"kind":"scalar","name":"input_mode","dtype":"u32"},{"kind":"scalar","name":"output_splits","dtype":"u32"},{"kind":"scalar","name":"input_rows","dtype":"u32"},{"kind":"scalar","name":"presence","dtype":"u32"}],"block":[256,1,1],"shared":16384,"min":80},{"tag":"grouped.bf16","args":[{"kind":"tensor","name":"input","dtype":"bf16","rank":1,"access":"read"},{"kind":"tensor","name":"output","dtype":"bf16","rank":1,"access":"read_write"},{"kind":"tensor","name":"weights","dtype":"u8","rank":1,"access":"read","representation":"routed_lora_adapter_descriptor_40b.v1"},{"kind":"tensor","name":"sorted_route_ids","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_sorted_route_ids.v1"},{"kind":"tensor","name":"block_pair_ids","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_block_pair_ids.v1"},{"kind":"tensor","name":"route_input_rows","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_route_input_rows.v1"},{"kind":"tensor","name":"route_output_rows","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_route_output_rows.v1"},{"kind":"tensor","name":"route_output_scales","dtype":"f32","rank":1,"access":"read","representation":"routed_lora_route_output_scales.v1"},{"kind":"scalar","name":"num_routes","dtype":"u32"},{"kind":"scalar","name":"max_blocks","dtype":"u32"},{"kind":"scalar","name":"top_k","dtype":"u32"},{"kind":"scalar","name":"num_experts","dtype":"u32"},{"kind":"scalar","name":"num_adapter_slots","dtype":"u32"},{"kind":"scalar","name":"num_slices","dtype":"u32"},{"kind":"scalar","name":"input_features","dtype":"u32"},{"kind":"scalar","name":"output_features","dtype":"u32"},{"kind":"scalar","name":"output_row_stride","dtype":"u32"},{"kind":"scalar","name":"output_slice_stride","dtype":"u32"},{"kind":"scalar","name":"input_mode","dtype":"u32"},{"kind":"scalar","name":"output_splits","dtype":"u32"},{"kind":"scalar","name":"input_rows","dtype":"u32"},{"kind":"scalar","name":"presence","dtype":"u32"}],"block":[256,1,1],"shared":16384,"min":80}]''')
def images(cc):
    if not 50<=cc<=120:raise ValueError("invalid target")
    return [1] if cc>=80 else []

def plan(cc,image=None):
    ids=images(cc)
    if image is not None and image not in ids:raise ValueError("unsupported routed WMMA image")
    out=[]
    for r in ROWS:
        if cc<r.get("min",50):continue
        tag=r["tag"]
        entry="dkr_routed_wmma_"+tag.replace(".","_")
        p=profile(cc,"quant.routed_wmma."+tag+".v1","cuda."+entry+".v1",entry,r["block"],r["args"],"routed_wmma.ptx")
        p["shared_mem_bytes"]=r["shared"]
        out.append(p)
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
    ids=images(a.cc)
    rows=plan(a.cc,a.image)
    if a.self_test:
        if ids:self_test(a.cc,rows)
        else:
            try:plan(a.cc,1)
            except ValueError:pass
            else:raise AssertionError("unsupported WMMA image admitted")
        print(f"DKR_R126_S9C3A1C6_2C_ROUTED_WMMA_SELF_TEST=PASS cc={a.cc} images={len(ids)} profiles={len(rows)} max_args={max((len(r['arguments']) for r in rows),default=0)} synthetic_ptx={str(bool(ids)).lower()} supported={str(bool(ids)).lower()}")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=len(ids),compilation=False,runtime_qualified=False,supported=bool(ids)),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1C6_2C_ROUTED_WMMA_PLAN=COMPLETE cc={a.cc} images={len(ids)} profiles={len(rows)} compilation=false supported={str(bool(ids)).lower()}")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"routed-wmma"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
