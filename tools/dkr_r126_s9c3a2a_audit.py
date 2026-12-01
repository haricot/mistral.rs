#!/usr/bin/env python3
"""S9C.3A.2A: enumerate Cudaforge source plans, not compiled kernels.

Legacy single-image stampers run in an isolated temporary directory with
synthetic inputs. No compiler is allowed. All reported hashes are source-plan
evidence only; never use the temporary manifests as runtime artifacts.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import copy
import time
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

MODULE = "DKR-KERNEL-MODULE-V1"
SHARD = "DKR-KERNEL-SHARD-V1"
SCHEMA = "dkr.r126.s9c3a2a.inventory.v1"
BUILDER = "mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs"
RUNTIME = "mistralrs-kernel-runtime/src/universal.rs"
SCOPE = "mistralrs-kernel-runtime/src/model_scope.rs"
SM61_ONLY = set("gguf-mmq gguf-moe-compact gguf-glu-encode gguf-gated-mix gguf-moe-glu-encode gguf-moe-decode gguf-residual gguf-grouped-row".split())
SM80_MIN = {"marlin", "routed-wmma"}
# Explicit multiple-image calls in Cudaforge. All other admitted families
# have a single compile input, except moe (two separately compiled variants).
IMAGE_IDS = {
    "gguf-mmq": range(1,12), "gguf-moe-compact": range(1,12),
    "gguf-mmvq": range(1,12), "gguf-mmvq-fused": range(1,11),
    "gguf-moe-decode": range(1,3), "gguf-residual": range(1,4),
    "attention-prep": range(1,4), "gdn-recurrence": range(1,4),
    "marlin": range(1,6), "sampling": (1,2,3), "large-topk": (1,2),
    "router-topk": (0,1,2,4,8,16,32,64,128,256,512,576),
}
def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args]).decode().strip()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def source_snapshot(root):
    # Source-only gate: prior S9C.3A allows a locally changed root Cargo.lock.
    # No other tracked change is exempt, and the lock is fingerprinted.
    dirty=git(root,"status","--porcelain","--untracked-files=no","--",".",":(top,exclude,literal)Cargo.lock")
    require(not dirty,"tracked source dirty (excluding root Cargo.lock):\n"+dirty)
    require(not git(root,"ls-files","-u","--","Cargo.lock"),"unmerged Cargo.lock")
    require(git(root,"ls-files","--","Cargo.lock")=="Cargo.lock" and
            (root/"Cargo.lock").is_file(),"missing tracked Cargo.lock")
    status=git(root,"status","--porcelain","--untracked-files=no","--","Cargo.lock")
    return dict(cargo_lock_dirty=bool(status),cargo_lock_status=status,
                cargo_lock_sha256=sha((root/"Cargo.lock").read_bytes()))

def registry(source):
    section=source.split("const PACKAGES:",1)[1].split("];",1)[0]
    rows=re.findall(r'Package\s*\{\s*name:\s*"([^"]+)",\s*source:\s*"([^"]+)",\s*fast_math:\s*(true|false)\s*\}',section)
    require(rows and len(rows)==section.count("Package {"),"unparsed registry entry")
    require(len({x[0] for x in rows})==len(rows),"duplicate package")
    return rows

def rust_limit(source, name):
    match=re.search(r"\bconst\s+"+name+r"\s*:\s*\w+\s*=\s*([0-9 *]+);",source)
    require(match is not None,"missing limit "+name)
    n=1
    for term in match.group(1).split("*"):
        n*=int(term.strip())
    return n

def limits(root):
    src=(root/RUNTIME).read_text()
    out={k:rust_limit(src,n) for k,n in [
        ("logical","MAX_CATALOG_PROFILES"),("physical","MAX_DISCOVERED_PACKAGES"),
        ("per_shard","MAX_PROFILES_PER_SHARD"),("manifest_bytes","MAX_MANIFEST_BYTES"),
        ("image_bytes","MAX_KERNEL_BYTES"),("arguments","MAX_ARGUMENTS"),
        ("depth","MAX_DISCOVERY_DEPTH")]}
    out["master_metadata"]=rust_limit((root/SCOPE).read_text(),"MAX_MASTER_PROFILES")
    return out

def identity(row):
    return (row["operation"],row["implementation_id"],row["target_cc"])

def paired(row):
    # Simulate the size of the real paired JSON, not its authenticity.
    return dict(row,sha256="0"*64,cubin_artifact=str(Path(row["artifact"]).with_suffix(".cubin")),cubin_sha256="0"*64)

def size(rows):
    return len((json.dumps(dict(schema=SHARD,profiles=[paired(r) for r in rows]),indent=2)+"\n").encode())

def check_rows(rows,cc,lim):
    require(rows and len(rows)<=lim["per_shard"],"invalid shard count")
    for r in rows:
        require(r["schema"]==MODULE and r["abi"]=="dkr.typed.v1","untyped profile")
        require(r["target_cc"]==cc and r["min_cc"]<=cc<=r["max_cc"],"target mismatch")
        require(all(isinstance(x,str) and x for x in identity(r)[:2]),"empty identity")
        require(0<len(r["arguments"])<=lim["arguments"],"argument budget")
        require(len(r["block"])==3 and all(isinstance(x,int) and x>0 for x in r["block"]),"invalid block")
        require(r["shared_mem_bytes"]>=0,"invalid shared memory")
        p=Path(r["artifact"])
        require(not p.is_absolute() and ".." not in p.parts,"artifact path escape")
    require(len(set(map(identity,rows)))==len(rows),"duplicate identity in manifest")
    require(size(rows)<=lim["manifest_bytes"],"projected paired shard exceeds byte budget")

def image_ids(name,cc):
    if name=="gdn-speculative":
        return (1,2,3) if cc>=80 else (1,2)
    return tuple(IMAGE_IDS.get(name,(1,)))

def plan_images(mod,name,cc):
    if name=="flashinfer-decode":
        result=mod.plan(cc)
        return {str(x["image"]):x["profiles"] for x in result["images"]}
    ids=image_ids(name,cc)
    sig=inspect.signature(mod.plan)
    if "image" in sig.parameters:
        return {str(i):mod.plan(cc,i) for i in ids}
    result=mod.plan(cc)
    if isinstance(result,dict):
        require(set(map(str,result))==set(map(str,ids)),name+": unexpected image set")
        return {str(k):v for k,v in result.items()}
    require(len(ids)==1 and isinstance(result,list),name+": unknown plan shape")
    return {str(ids[0]):result}

def no_native(event,args):
    if event in ("subprocess.Popen","os.system","os.exec","os.posix_spawn","os.spawn","ctypes.dlopen"):
        raise RuntimeError("native execution forbidden during source inventory: "+event)

def worker(script, name, cc, out):
    sys.dont_write_bytecode=True
    sys.addaudithook(no_native)
    sys.path.insert(0,str(script.parent))
    spec=importlib.util.spec_from_file_location("dkr_inventory_package",script)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result=[]
    if callable(getattr(mod,"plan",None)):
        images=plan_images(mod,name,cc)
        for image,rows in images.items():
            require(isinstance(rows,list) and rows,name+": empty or malformed image")
            result.append(dict(image=image,manifest="planned/"+image,rows=rows,mode="typed_plan"))
    else:
        require(len(image_ids(name,cc))==1,name+": missing multi-image plan adapter")
        with tempfile.TemporaryDirectory(prefix="dkr-plan-only-") as tmp:
            tmp=Path(tmp)
            stage=tmp/"stage"
            fake=tmp/"input.ptx"
            marker=lambda variant: (f"// SYNTHETIC DKR INVENTORY ONLY {name} {cc} {variant}\n").encode()
            fake.write_bytes(marker("single"))
            argv=[str(script),"--cc",str(cc),"--output",str(stage)]
            if name=="moe":
                for variant in ("f16","bf16"):
                    p=tmp/variant/"moe.ptx"
                    p.parent.mkdir()
                    p.write_bytes(marker(variant))
                argv+=["--ptx-dir",str(tmp)]
            else:
                argv+=["--ptx-file",str(fake)]
            sys.argv=argv
            runpy.run_path(str(script),run_name="__main__")
            for manifest in sorted(stage.rglob("manifest.json")):
                m=json.loads(manifest.read_text())
                rows=m["profiles"] if m["schema"]==SHARD else [m]
                hashes=set()
                for r in rows:
                    artifact=manifest.parent/r["artifact"]
                    data=artifact.read_bytes()
                    require(r["sha256"]==sha(data),"synthetic stamp mismatch")
                    hashes.add(sha(data))
                require(len(hashes)==1,"legacy manifest has multiple source inputs")
                result.append(dict(image=next(iter(hashes)),manifest=manifest.relative_to(stage).as_posix(),rows=rows,mode="synthetic_legacy_stamper"))
    require(result,name+": admitted family produced no profiles")
    out.write_text(json.dumps(result))

def consolidation(records,cc,lim):
    # A proposed shard may combine only profiles stamped from the same
    # package/compile-input and artifact basename. Do not combine source
    # variants, target CCs, existing typed shards, or modify logical ABI.
    seen=set()
    groups=defaultdict(list)
    fixed=[]
    for item in records:
        rows=item["rows"]
        check_rows(rows,cc,lim)
        for r in rows:
            key=identity(r)
            require(key not in seen,"duplicate catalogue identity: "+str(key))
            seen.add(key)
        if item["mode"]=="synthetic_legacy_stamper":
            require(len({r["artifact"] for r in rows})==1,"mixed artifact paths")
            groups[(item["family"],item["image"],rows[0]["artifact"])].append(item)
        else:
            fixed.append(item)
    candidates=[]
    projected=len(fixed)
    for (family,image,artifact),items in sorted(groups.items()):
        chunks=[]
        current=[]
        for r in sorted((r for i in items for r in i["rows"]),key=identity):
            if current and (len(current)==lim["per_shard"] or size(current+[r])>lim["manifest_bytes"]):
                chunks.append(current)
                current=[]
            current.append(r)
            require(size(current)<=lim["manifest_bytes"],"single row too large")
        if current:
            chunks.append(current)
        # Keep existing layout if the proposed partition would be larger.
        projected+=min(len(chunks),len(items))
        if len(chunks)<len(items):
            candidates.append(dict(family=family,synthetic_input_id=image,artifact=artifact,
                old_manifests=[i["manifest"] for i in items],
                proposed_shards=[dict(identities=[identity(r) for r in chunk],
                    paired_json_bytes=size(chunk)) for chunk in chunks],
                savings=len(items)-len(chunks),native_image_identity_verified=False))
    logical=len(seen)
    return dict(logical_profiles=logical,physical_manifests=len(records),
        proposed_physical_manifests=projected,physical_savings=len(records)-projected,
        master_metadata_fits=logical<=lim["master_metadata"],
        whole_master_active_logical_fits=logical<=lim["logical"],
        whole_master_active_physical_fits=len(records)<=lim["physical"],
        proposed_physical_fits=projected<=lim["physical"],
        active_model_scope_fit_proven=False,candidates=candidates)

# Scope memoization explicitly to one cumulative audit invocation. Never reuse
# a disk report, compiled artifact, or synthetic PTX as qualification evidence.
_ACTIVE_SESSION = None

class InventorySession:
    def __init__(self):
        self.entries = {}
        self.stats = dict(misses=0, hits=0, inventory_seconds=0.0)

    def run(self, root, compute):
        root = Path(root).resolve()
        head = git(root,"rev-parse","HEAD")
        snapshot = source_snapshot(root)
        fingerprint = (head,snapshot)
        if root in self.entries:
            saved,report = self.entries[root]
            require(saved==fingerprint,"source or Cargo.lock changed within inventory session")
            self.stats["hits"]+=1
            print(f"DKR_R126_S9C3A2A_CACHE=HIT head={head[:12]} hits={self.stats['hits']} scope=process_session",flush=True)
            return copy.deepcopy(report)
        start=time.perf_counter()
        report=compute(root)
        require(report["source_head"]==head and all(report[k]==v for k,v in snapshot.items()),
                "cached inventory provenance mismatch")
        require(git(root,"rev-parse","HEAD")==head and source_snapshot(root)==snapshot,
                "source changed during inventory session")
        self.entries[root]=(fingerprint,copy.deepcopy(report))
        if "source_plan_cache" in report:
            self.stats["source_plan_cache"]=copy.deepcopy(report["source_plan_cache"])
        self.stats["misses"]+=1
        self.stats["inventory_seconds"]+=time.perf_counter()-start
        print(f"DKR_R126_S9C3A2A_CACHE=MISS head={head[:12]} misses={self.stats['misses']} inventory_seconds={self.stats['inventory_seconds']:.3f} scope=process_session",flush=True)
        return report

@contextmanager
def audit_session():
    global _ACTIVE_SESSION
    require(_ACTIVE_SESSION is None,"nested inventory session")
    session=InventorySession()
    _ACTIVE_SESSION=session
    try:
        yield session.stats
    finally:
        _ACTIVE_SESSION=None

def audit(root):
    if _ACTIVE_SESSION is None:
        return _audit_uncached(root)
    return _ACTIVE_SESSION.run(root,_audit_uncached)

def _audit_uncached(root):
    from dkr_r126_s9c3a1c6_2c_audit import audit as previous
    head=git(root,"rev-parse","HEAD")
    snapshot=source_snapshot(root)
    print(f"DKR_R126_S9C3A2A_WORKTREE=PASS cargo_lock_dirty={str(snapshot['cargo_lock_dirty']).lower()} cargo_lock_sha256={snapshot['cargo_lock_sha256']}",flush=True)
    from dkr_r126_s9c3a_audit import audit_session as ffi_session
    from dkr_r126_source_plan_cache import PlanCache, run_worker
    started=time.perf_counter()
    with ffi_session() as ffi_stats:
        prior=previous(root)
    prior_seconds=time.perf_counter()-started
    print(f"DKR_R126_SOURCE_FFI_PROFILE hits={ffi_stats['hits']} misses={ffi_stats['misses']} ffi_seconds={ffi_stats['seconds']:.3f} prior_seconds={prior_seconds:.3f}",flush=True)
    require(prior["source_head"]==head and prior["custom_remaining"]==0 and prior["vendor_pending_link"]==2,"previous source gate")
    lim=limits(root)
    packages=registry((root/BUILDER).read_text())
    registered={n for n,_,_ in packages}
    tracked=git(root,"ls-files","kernel-packages/cuda").splitlines()
    stampers={Path(p).parent.name for p in tracked if p.endswith("/build.py") and len(Path(p).parts)==4}
    require(registered<=stampers,"registered packager missing from tracked files")
    common=[p for p in tracked if len(Path(p).parts)==3]
    cache=PlanCache(root,Path(__file__).resolve(),lim,
        enabled=os.environ.get("DKR_SOURCE_PLAN_CACHE","on")!="off",
        path=os.environ.get("DKR_SOURCE_PLAN_CACHE_DIR") or None,
        shared=[BUILDER,RUNTIME,SCOPE,*common])
    def guarded_plan(script,name,cc):
        try:return run_worker(root,Path(__file__).resolve(),script,name,cc)
        except ValueError as exc:
            # Preserve the previous guarded execution semantics for any
            # producer that needs a non-isolated Python environment.
            print(f"DKR_R126_PLAN_CACHE_ISOLATION_FALLBACK cc={cc} family={name} reason={exc}",flush=True)
            with tempfile.TemporaryDirectory(prefix="dkr-plan-fallback-") as tmp:
                output=Path(tmp)/"rows.json"
                run=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),
                    "--worker",str(script),name,str(cc),str(output)],cwd=root,capture_output=True,text=True,timeout=180)
                require(run.returncode==0,name+f" sm{cc}: "+run.stderr[-4000:])
                return json.loads(output.read_text()),dict(files=[],dirs=[],unsafe=["isolated worker fallback"])
    consolidation_seconds=0.0
    reports={}
    for cc in (61,80):
        records=[]
        families=[]
        with tempfile.TemporaryDirectory(prefix="dkr-source-plans-") as temp:
            for name,source,fast_math in packages:
                folder=root/"kernel-packages/cuda"/name
                script=folder/"build.py"
                require((folder/source).is_file() and script.is_file(),name+": missing registered source")
                row=dict(family=name,source=source,fast_math=fast_math=="true",
                    source_sha256=sha((folder/source).read_bytes()),planner_sha256=sha(script.read_bytes()))
                if (name in SM61_ONLY and cc!=61) or (name in SM80_MIN and cc<80):
                    row.update(status="excluded_by_builder_architecture_gate",logical=0,physical=0)
                else:
                    rows=cache.run(name,cc,source,fast_math=="true",
                        lambda:guarded_plan(script,name,cc))
                    for item in rows:
                        item["family"]=name
                    records.extend(rows)
                    row.update(status="planned",logical=sum(len(i["rows"]) for i in rows),
                        physical=len(rows),compile_inputs=len({i["image"] for i in rows}),
                        mode=rows[0]["mode"])
                families.append(row)
        t=time.perf_counter()
        result=consolidation(records,cc,lim)
        consolidation_seconds+=time.perf_counter()-t
        result.update(families=families,inventory=records)
        reports[str(cc)]=result
        print(f"DKR_R126_S9C3A2A_TARGET cc={cc} logical={result['logical_profiles']} physical={result['physical_manifests']} proposed_physical={result['proposed_physical_manifests']} savings={result['physical_savings']}")
    profile=cache.summary(verify=os.environ.get("DKR_SOURCE_PLAN_CACHE_VERIFY","0")=="1")
    profile.update(prior_seconds=prior_seconds,ffi_session=dict(ffi_stats),consolidation_seconds=consolidation_seconds)
    print(f"DKR_R126_SOURCE_INVENTORY_PROFILE prior_seconds={prior_seconds:.3f} plan_seconds={profile['plan_seconds']:.3f} consolidation_seconds={consolidation_seconds:.3f}",flush=True)
    require(head==git(root,"rev-parse","HEAD") and snapshot==source_snapshot(root),"source or Cargo.lock changed during inventory")
    return dict(schema=SCHEMA,source_head=head,status="REGISTERED_SOURCE_INVENTORY_COMPLETE",
        **snapshot,limits=lim,source_plan_cache=profile,registered_families=len(packages),unregistered_tracked_stampers=sorted(stampers-registered),
        prior_projection=dict(logical=prior["projected_master_logical"],physical_upper=prior["projected_master_physical_upper"]),
        residual_source=dict(custom_remaining=prior["custom_remaining"],vendor_pending_link=prior["vendor_pending_link"],
            review_remaining=prior["review_remaining"],symbols=["cudaProfilerStart","cudaProfilerStop"],
            unsupported_previous=prior["explicit_unsupported_previous"],prior_new_gaps=prior.get("prior_new_gaps",[])),

        targets=reports,compilation=False,link_qualified=False,numeric_qualified=False,
        native_image_identity_verified=False,active_model_scope_fit_proven=False,full_closure=False)

def self_test():
    lim=dict(per_shard=64,manifest_bytes=262144,arguments=32,logical=4096,physical=512,master_metadata=262144)
    def row(i):
        return dict(schema=MODULE,abi="dkr.typed.v1",operation="op.v1",implementation_id=f"impl.{i}",target_cc=61,min_cc=61,max_cc=120,artifact="a.ptx",entry="k",block=[32,1,1],shared_mem_bytes=0,arguments=[dict(kind="scalar",name="n",dtype="u32")])
    def item(i,image="x"):
        return dict(family="a",image=image,manifest=str(i),mode="synthetic_legacy_stamper",rows=[row(i)])
    items=[item(i) for i in range(70)]+[item(70,"other")]
    r=consolidation(items,61,lim)
    require(r["logical_profiles"]==71 and r["proposed_physical_manifests"]==3 and r["physical_savings"]==68,"shard split / source isolation")
    bads=[[item(0),item(0)], [item(0)|{"rows":[row(0)|{"target_cc":80}]}],
          [item(0)|{"rows":[row(0)|{"arguments":[]}]}],
          [item(0)|{"rows":[row(0)|{"artifact":"../a.ptx"}]}]]
    for bad in bads:
        try:
            consolidation(bad,61,lim)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid inventory accepted")
    # Real Git fixture, independent of the user's worktree.
    with tempfile.TemporaryDirectory(prefix="dkr-worktree-test-") as tmp:
        root=Path(tmp)
        git(root,"init","-q")
        (root/"Cargo.lock").write_text("baseline\n")
        (root/"source.rs").write_text("baseline\n")
        git(root,"add","Cargo.lock","source.rs")
        git(root,"-c","user.name=DKR test","-c","user.email=dkr@example.invalid",
            "-c","commit.gpgsign=false","-c","core.hooksPath=/dev/null","commit","-qm","fixture")
        clean=source_snapshot(root)
        require(not clean["cargo_lock_dirty"],"clean fixture")
        (root/"Cargo.lock").write_text("local lock\n")
        changed=source_snapshot(root)
        require(changed["cargo_lock_dirty"] and changed["cargo_lock_sha256"]!=clean["cargo_lock_sha256"],"lock-only drift must be reported")
        (root/"source.rs").write_text("local source\n")
        try:
            source_snapshot(root)
        except ValueError as exc:
            require("source.rs" in str(exc),"dirty source diagnostic")
        else:
            raise AssertionError("dirty tracked source accepted")
    print("DKR_R126_S9C3A2A_SELF_TEST=PASS negative_cases=5 worktree_lock_only=true")

def main():
    if len(sys.argv)>1 and sys.argv[1]=="--worker-observed":
        _,_,script,name,cc,out,trace,root,scratch=sys.argv
        # -P/-S isolate the interpreter; restore only the explicitly known
        # repository tools path, as in the original direct worker invocation.
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from dkr_r126_source_plan_cache import trace_worker
        finish=trace_worker(root,scratch,Path(__file__).resolve())
        worker(Path(script),name,int(cc),Path(out))
        finish(trace)
        return
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        _,_,script,name,cc,out=sys.argv
        worker(Path(script),name,int(cc),Path(out))
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=Path.cwd())
    p.add_argument("--json-out",type=Path)
    p.add_argument("--no-cache",action="store_true",help="skip persistent cache reads and writes")
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--verify-warm",action="store_true")
    a=p.parse_args()
    if a.no_cache:os.environ["DKR_SOURCE_PLAN_CACHE"]="off"
    if a.cache_dir:os.environ["DKR_SOURCE_PLAN_CACHE_DIR"]=str(a.cache_dir.resolve())
    if a.verify_warm:os.environ["DKR_SOURCE_PLAN_CACHE_VERIFY"]="1"
    if a.self_test:
        self_test()
        return
    r=audit(a.source_root.resolve())
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(r,f,indent=2,sort_keys=True)
            f.write("\n")
    print(f"DKR_R126_S9C3A2A_SOURCE=INVENTORY_COMPLETE registered_families={r['registered_families']} unregistered_stampers={len(r['unregistered_tracked_stampers'])} compilation=false link_qualified=false active_model_scope_fit_proven=false full_closure=false")
if __name__=="__main__":
    main()
