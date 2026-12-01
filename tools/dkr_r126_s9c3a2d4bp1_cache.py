#!/usr/bin/env python3
"""D.4B.P1: verify persistent source-plan receipts and profile the cumulative audit."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import dkr_r126_s9c3a2a_audit as inventory
import dkr_r126_source_plan_cache as persistent
import dkr_r126_s9c3a2d4b3_gguf as gguf

ROOT=Path(__file__).resolve().parents[1]
require=inventory.require
SCHEMA="dkr.r126.s9c3a2d4bp1.performance.v1"

TYPED="""import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from dkr_p1_fixture_helper import TAG

def plan(cc):
    return [dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
        operation="fixture."+TAG,implementation_id="fixture.impl",entry="fixture_entry",
        artifact="fixture.ptx",target_cc=cc,min_cc=cc,max_cc=cc,
        block=[32,1,1],shared_mem_bytes=0,
        arguments=[dict(kind="scalar",name="n",dtype="u32")])]
"""
LEGACY="""import argparse
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cc",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--ptx-file",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True)
    data=a.ptx_file.read_bytes()
    (a.output/"fixture.ptx").write_bytes(data)
    row=dict(schema="DKR-KERNEL-MODULE-V1",abi="dkr.typed.v1",
        operation="fixture.legacy",implementation_id="fixture.legacy",entry="fixture_entry",
        artifact="fixture.ptx",target_cc=a.cc,min_cc=a.cc,max_cc=a.cc,
        sha256=hashlib.sha256(data).hexdigest(),block=[32,1,1],shared_mem_bytes=0,
        arguments=[dict(kind="scalar",name="n",dtype="u32")])
    (a.output/"manifest.json").write_text(json.dumps(row))

if __name__=="__main__":main()
"""

def self_test():
    start=time.perf_counter()
    lim=dict(logical=4096,physical=512,per_shard=64,manifest_bytes=262144,arguments=32)
    with tempfile.TemporaryDirectory(prefix="dkr-p1-cache-fixture-") as tmp:
        root=Path(tmp).resolve()
        inventory.git(root,"init","-q")
        (root/"Cargo.toml").write_text("[workspace]\n")
        (root/"Cargo.lock").write_text("fixture lock\n")
        (root/"docs").mkdir()
        note=root/"docs/note.txt"
        note.write_text("before\n")
        tools=root/"tools"
        tools.mkdir()
        worker=tools/Path(inventory.__file__).name
        worker.write_bytes(Path(inventory.__file__).read_bytes())
        (tools/Path(persistent.__file__).name).write_bytes(Path(persistent.__file__).read_bytes())
        cuda=root/"kernel-packages/cuda"
        cuda.mkdir(parents=True)
        helper=cuda/"dkr_p1_fixture_helper.py"
        helper.write_text('TAG="one"\n')
        for f in ("alpha","beta","legacy"):
            folder=cuda/f
            folder.mkdir()
            (folder/"build.py").write_text(LEGACY if f=="legacy" else TYPED)
            (folder/"fixture.cu").write_text("// fixture\n")
        def commit(message):
            inventory.git(root,"add","Cargo.toml","Cargo.lock","docs","tools","kernel-packages")
            inventory.git(root,"-c","user.name=DKR test","-c","user.email=dkr@example.invalid",
                "-c","commit.gpgsign=false","-c","core.hooksPath=/dev/null","commit","-qm",message)
        commit("fixture")
        location=root/"cache"
        def cache(enabled=True,path=location):
            return persistent.PlanCache(root,worker,lim,enabled=enabled,path=path)
        def run(c,f,cc=61):
            rows=c.run(f,cc,"fixture.cu",False,
                lambda:persistent.run_worker(root,worker,cuda/f/"build.py",f,cc))
            for rec in rows:inventory.check_rows(rec["rows"],cc,lim)
            require(not c.enabled or c.rows[-1]["cacheable"],"fixture must be cacheable: "+f)
            return rows,c.rows[-1]["status"]
        a=cache()
        cold={}
        for f in ("alpha","beta","legacy"):
            cold[f],status=run(a,f)
            require(status=="absent","unexpected cold hit")
        require(run(a,"alpha",80)[1]=="absent","cross-architecture receipt reuse")
        require(a.summary(verify=True)["warm_verified"]==4,"warm disk replay")
        b=cache()
        for f in ("alpha","beta","legacy"):
            rows,status=run(b,f)
            require(rows==cold[f] and status=="hit","fresh instance cache hit")
        require(run(b,"alpha",80)[1]=="hit","SM80 receipt missing")
        old_head=inventory.git(root,"rev-parse","HEAD")
        note.write_text("after\n")
        commit("unrelated documentation")
        require(inventory.git(root,"rev-parse","HEAD")!=old_head,"fixture HEAD did not change")
        c=cache()
        for f in ("alpha","beta","legacy"):
            require(run(c,f)[1]=="hit","unrelated commit invalidated plan: "+f)
        (cuda/"alpha/fixture.cu").write_text("// changed family only\n")
        commit("alpha source")
        d=cache()
        require(run(d,"alpha")[1]=="absent","changed CUDA source reused")
        require(run(d,"beta")[1]=="hit" and run(d,"legacy")[1]=="hit","family-local invalidation leaked")
        helper.write_text('TAG="two"\n')
        commit("imported helper")
        e=cache()
        for f in ("alpha","beta"):
            rows,status=run(e,f)
            require(status=="changed_or_invalid_input" and
                rows[0]["rows"][0]["operation"]=="fixture.two","observed helper change reused")
        # A legacy producer not importing this helper should not be required
        # to miss unless its recorded directory/input observations changed.
        key=e.key("alpha",61,"fixture.cu",False)
        (location/(key+".json")).write_text("corrupted\n")
        f=cache()
        require(run(f,"alpha")[1]=="invalid_receipt","corrupt receipt reused")
        (root/"Cargo.lock").write_text("new local lock\n")
        g=cache()
        require(run(g,"alpha")[1]=="absent" and run(g,"beta")[1]=="absent","local lock drift reused")
        bypass=root/"bypass-cache"
        off=cache(False,bypass)
        require(run(off,"alpha")[1]=="disabled" and not bypass.exists(),"no-cache performed disk caching")
        # A compiler/subprocess attempt is prohibited by both worker modes.
        bad=cuda/"alpha/build.py"
        bad.write_text("import subprocess\ndef plan(cc):\n    subprocess.run(['false'])\n")
        try:persistent.run_worker(root,worker,bad,"alpha",61)
        except ValueError as exc:
            require("native execution forbidden" in str(exc),"wrong native guard error: "+str(exc))
        else:raise AssertionError("native execution admitted")
    elapsed=time.perf_counter()-start
    print(f"DKR_R126_S9C3A2D4BP1_SELF_TEST=PASS typed=true legacy=true cross_commit=true target_isolation=true family_invalidation=true observed_dependency_invalidation=true corrupt_receipt_rebuilt=true lock_invalidation=true no_cache=true native_guard=true seconds={elapsed:.3f}",flush=True)

def run(root,explicit,no_cache=False,cache_dir=None):
    start=time.perf_counter()
    self_test()
    snap=inventory.source_snapshot(root)
    head=inventory.git(root,"rev-parse","HEAD")
    settings={"DKR_SOURCE_PLAN_CACHE":"off" if no_cache else "on",
              "DKR_SOURCE_PLAN_CACHE_VERIFY":"0" if no_cache else "1"}
    if cache_dir is not None:settings["DKR_SOURCE_PLAN_CACHE_DIR"]=str(cache_dir.resolve())
    saved={k:os.environ.get(k) for k in settings}
    try:
        os.environ.update(settings)
        report=gguf.run(root,explicit,False)
    finally:
        for k,v in saved.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
    require(report["source_head"]==head and all(report[k]==v for k,v in snap.items()),"cumulative provenance")
    require(report["source_dependency_rules"]==4023 and not report["full_closure"],"GGUF cumulative gate")
    session=report["inventory_session"]
    profile=session["source_plan_cache"]
    require(session["misses"]==1 and session["hits"]==6,"inventory process-session reuse gate")
    require(profile["families"]==154 and profile["hits"]+profile["misses"]==154,"producer profile count")
    require(profile["ffi_session"]["misses"]==1,"FFI inventory session reuse gate")
    if no_cache:
        require(not profile["enabled"] and profile["hits"]==profile["cacheable"]==profile["warm_verified"]==0,
                "no-cache verification")
    else:
        require(profile["enabled"] and profile["cacheable"]>0 and profile["warm_verified"]==profile["cacheable"],
                "persistent warm replay gate")
    require(head==inventory.git(root,"rev-parse","HEAD") and snap==inventory.source_snapshot(root),
            "source or Cargo.lock changed")
    for row in sorted(profile["profiles"],key=lambda r:r["seconds"],reverse=True)[:12]:
        print(f"DKR_R126_S9C3A2D4BP1_SLOW cc={row['cc']} family={row['family']} cache={row['status']} seconds={row['seconds']:.3f}",flush=True)
    elapsed=time.perf_counter()-start
    print(f"DKR_R126_S9C3A2D4BP1_TIMING total_seconds={elapsed:.3f} inventory_seconds={session['inventory_seconds']:.3f} prior_seconds={profile['prior_seconds']:.3f} ffi_hits={profile['ffi_session']['hits']} ffi_misses={profile['ffi_session']['misses']} plan_hits={profile['hits']} plan_misses={profile['misses']} plan_cacheable={profile['cacheable']} warm_verified={profile['warm_verified']} warm_seconds={profile['warm_seconds']:.3f} worker_seconds={profile['worker_seconds']:.3f} consolidation_seconds={profile['consolidation_seconds']:.3f}",flush=True)
    return dict(schema=SCHEMA,source_head=head,**snap,source_plan_cache=profile,
        total_seconds=elapsed,inventory_session=session,cumulative_gguf=report,
        persistent_cache_verified=not no_cache,compilation=False,native_verified=False,
        native_resolver_executed=False,real_model_coverage_proven=False,full_closure=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true",help="quick isolated Git/worker fixture; no real inventory")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--no-cache",action="store_true",help="disable persistent reads and writes in real audit")
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    r=run(a.source_root.resolve(),a.candle_root,a.no_cache,a.cache_dir)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D4BP1_SOURCE=PERFORMANCE_GATE_COMPLETE compilation=false native_resolver_executed=false real_model_coverage_proven=false full_closure=false")

if __name__=="__main__":main()
