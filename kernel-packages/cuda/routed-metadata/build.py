#!/usr/bin/env python3
"""Stage Routed metadata typed profiles. Cudaforge owns compilation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dkr_s9c2d_shard import profile, stage, self_test

# Exact typed ABI, no host compilation.
ROWS=json.loads(r'''[{"tag":"reset.u32","args":[{"kind":"tensor","name":"pair_counts","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_pair_counts.v1"},{"kind":"tensor","name":"sorted_route_ids","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_sorted_route_ids.v1"},{"kind":"tensor","name":"block_pair_ids","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_block_pair_ids.v1"},{"kind":"tensor","name":"num_active_routes","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_num_active_routes.v1"},{"kind":"tensor","name":"num_padded_routes","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_num_padded_routes.v1"},{"kind":"scalar","name":"pairs","dtype":"u32"},{"kind":"scalar","name":"padded","dtype":"u32"},{"kind":"scalar","name":"blocks","dtype":"u32"}],"block":[256,1,1]},{"tag":"count.u32","args":[{"kind":"tensor","name":"token_adapter_slots","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_token_adapter_slots.v1"},{"kind":"tensor","name":"topk_expert_ids","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_topk_expert_ids.v1"},{"kind":"tensor","name":"route_pair_ids","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_route_pair_ids.v1"},{"kind":"tensor","name":"pair_counts","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_pair_counts.v1"},{"kind":"tensor","name":"num_active_routes","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_num_active_routes.v1"},{"kind":"scalar","name":"routes","dtype":"u32"},{"kind":"scalar","name":"top_k","dtype":"u32"},{"kind":"scalar","name":"experts","dtype":"u32"},{"kind":"scalar","name":"slots","dtype":"u32"}],"block":[256,1,1]},{"tag":"scan_tiles.u32","args":[{"kind":"tensor","name":"pair_counts","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_pair_counts.v1"},{"kind":"tensor","name":"pair_offsets","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_pair_offsets.v1"},{"kind":"tensor","name":"tile_sums","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_tile_sums.v1"},{"kind":"scalar","name":"pairs","dtype":"u32"}],"block":[256,1,1]},{"tag":"scan_sums.u32","args":[{"kind":"tensor","name":"tile_sums","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_tile_sums.v1"},{"kind":"scalar","name":"tiles","dtype":"u32"}],"block":[256,1,1]},{"tag":"finalize.u32","args":[{"kind":"tensor","name":"pair_counts","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_pair_counts.v1"},{"kind":"tensor","name":"tile_sums","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_tile_sums.v1"},{"kind":"tensor","name":"pair_offsets","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_pair_offsets.v1"},{"kind":"tensor","name":"pair_cursors","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_pair_cursors.v1"},{"kind":"tensor","name":"block_pair_ids","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_block_pair_ids.v1"},{"kind":"tensor","name":"num_padded_routes","dtype":"u32","rank":1,"access":"write","representation":"routed_lora_num_padded_routes.v1"},{"kind":"scalar","name":"pairs","dtype":"u32"},{"kind":"scalar","name":"blocks","dtype":"u32"}],"block":[256,1,1]},{"tag":"scatter.u32","args":[{"kind":"tensor","name":"route_pair_ids","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_route_pair_ids.v1"},{"kind":"tensor","name":"pair_offsets","dtype":"u32","rank":1,"access":"read","representation":"routed_lora_pair_offsets.v1"},{"kind":"tensor","name":"pair_cursors","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_pair_cursors.v1"},{"kind":"tensor","name":"sorted_route_ids","dtype":"u32","rank":1,"access":"read_write","representation":"routed_lora_sorted_route_ids.v1"},{"kind":"scalar","name":"routes","dtype":"u32"},{"kind":"scalar","name":"padded","dtype":"u32"}],"block":[256,1,1]}]''')
def plan(cc,image=1):
    if not 50<=cc<=120 or image!=1: raise ValueError("invalid target/image")
    out=[]
    for r in ROWS:
        if cc<r.get("min",50):continue
        tag=r["tag"]
        entry="dkr_routed_metadata_"+tag.replace(".","_")
        out.append(profile(cc,"quant.routed_metadata."+tag+".v1","cuda."+entry+".v1",entry,r["block"],r["args"],"routed_metadata.ptx"))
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
        print(f"DKR_R126_S9C3A1C6_2A_ROUTED_METADATA_SELF_TEST=PASS cc={a.cc} images=1 profiles={len(rows)} max_args={max(len(r['arguments']) for r in rows)} synthetic_ptx=true")
    elif a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(dict(profiles=rows,physical_manifests=1,compilation=False,runtime_qualified=False),f,indent=2)
            f.write("\n")
        print(f"DKR_R126_S9C3A1C6_2A_ROUTED_METADATA_PLAN=COMPLETE cc={a.cc} images=1 profiles={len(rows)} compilation=false")
    elif a.image==1 and a.output and a.ptx_file:
        stage(a.output/f"sm{a.cc}"/"routed-metadata"/"image-01",a.cc,rows,a.ptx_file.read_bytes())
    else:p.error("specify --self-test, --json-out or --image 1 --output --ptx-file")
if __name__=="__main__":main()
