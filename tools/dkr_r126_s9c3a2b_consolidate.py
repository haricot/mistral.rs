#!/usr/bin/env python3
"""Lossless physical consolidation of a DKR master staging tree.

No compiler, no runtime admission, no scope receipt reuse. The Cudaforge
builder verifies native packages with VerifiedKernel before and after this
layout transformation. The standalone source replay uses synthetic bytes.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from dkr_r126_s9c3a2a_audit import (MODULE, SHARD, identity, limits, require,
                                    sha, size, check_rows, source_snapshot, git)

BASELINE={61:(4542,574,191),80:(3835,549,166)}
ROOT=Path(__file__).resolve().parents[1]
CACHE="_cudaforge_cache"

def bounded(path, limit):
    require(path.is_file() and not path.is_symlink(),"missing or unsafe file: "+str(path))
    with path.open("rb") as f:
        data=f.read(limit+1)
    require(0<len(data)<=limit,"file size outside bound: "+str(path))
    return data

def relative(name, suffix):
    require(isinstance(name,str) and name and "\\" not in name,"invalid artifact name")
    p=Path(name)
    require(not p.is_absolute() and all(x not in ("",".","..") for x in name.split("/"))
            and p.suffix==suffix,"unsafe artifact path: "+name)
    return p

def scan(root,cc,lim):
    require(root.is_dir() and not root.is_symlink(),"invalid raw root")
    records=[]
    identities={}
    def walk(directory,depth):
        for p in sorted(directory.iterdir()):
            if depth==0 and p.name==CACHE:
                require(p.is_dir() and not p.is_symlink(),"unsafe compiler cache")
                continue
            require(not p.is_symlink(),"symlink in catalogue: "+str(p))
            require(p.name!="dkr-active-scope.json","active scope is not a master input")
            if p.is_dir():
                require(depth<lim["depth"],"discovery depth exceeded")
                walk(p,depth+1)
            elif p.name=="manifest.json":
                require(depth>=1,"manifest has no family")
                blob=bounded(p,lim["manifest_bytes"])
                m=json.loads(blob)
                if m.get("schema")==SHARD:
                    require(set(m)=={"schema","profiles"},"unknown shard fields")
                    rows=m["profiles"]
                else:
                    require(m.get("schema")==MODULE,"unknown manifest schema")
                    rows=[m]
                check_rows(rows,cc,lim)
                files={}
                for row in rows:
                    key=identity(row)
                    require(key not in identities,"duplicate catalogue identity: "+str(key))
                    identities[key]=row
                    require(bool(row.get("cubin_artifact"))==bool(row.get("cubin_sha256")),
                            "incomplete CUBIN pair")
                    for field,digest,suffix in (("artifact","sha256",".ptx"),
                                                ("cubin_artifact","cubin_sha256",".cubin")):
                        if field=="cubin_artifact" and not row.get(field):
                            continue
                        rel=relative(row[field],suffix)
                        f=p.parent/rel
                        require(f.resolve().is_relative_to(p.parent.resolve()),"artifact escape")
                        if rel not in files:
                            data=bounded(f,lim["image_bytes"])
                            files[rel]=(f,sha(data))
                        require(files[rel][1]==row[digest].lower(),"artifact hash mismatch: "+str(f))
                records.append(dict(path=p.relative_to(root),blob=blob,rows=rows,files=files,
                                    shard=m["schema"]==SHARD))
    walk(root,0)
    require(records and len(identities)<=lim["master_metadata"],"master metadata bound")
    return records,identities

def encoding(rows):
    return (json.dumps(dict(schema=SHARD,profiles=rows),indent=2)+"\n").encode()

def plan(records,lim):
    groups=defaultdict(list)
    fixed=[]
    for item in records:
        if item["shard"]:
            fixed.append(item)
            continue
        row=item["rows"][0]
        # Include names and verified native digests of both artifacts.
        # Separate MoE compiler variants even in the improbable equal-byte case.
        variant=item["path"].parts[1] if item["path"].parts[0]=="moe" else ""
        key=(item["path"].parts[0],variant,row["artifact"],row["sha256"].lower(),
             row.get("cubin_artifact") or "",(row.get("cubin_sha256") or "").lower())
        groups[key].append(item)
    merges=[]
    for key,items in sorted(groups.items()):
        chunks=[]
        current=[]
        for item in sorted(items,key=lambda i:identity(i["rows"][0])):
            row=item["rows"][0]
            if current and (len(current)==lim["per_shard"] or
                            size(current+[row])>lim["manifest_bytes"] or
                            len(encoding(current+[row]))>lim["manifest_bytes"]):
                chunks.append(current)
                current=[]
            current.append(row)
        if current:
            chunks.append(current)
        if len(chunks)>=len(items):
            fixed.extend(items)
            continue
        # Independently compare the real bytes, not just filenames or hashes.
        first=items[0]["files"]
        for item in items[1:]:
            require(set(first)==set(item["files"]),"artifact set drift")
            for rel,(p,digest) in first.items():
                q,other=item["files"][rel]
                require(digest==other and bounded(p,lim["image_bytes"])==bounded(q,lim["image_bytes"]),
                        "non-identical native image")
        merges.append((key,items,chunks))
    return fixed,merges

def write_files(folder,files,lim):
    for rel,(source,digest) in files.items():
        dest=folder/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        data=bounded(source,lim["image_bytes"])
        require(sha(data)==digest,"source artifact changed")
        with dest.open("xb") as f:
            f.write(data)

def write_record(stage,path,blob,files,lim):
    require(len(blob)<=lim["manifest_bytes"],"manifest too large")
    dest=stage/path
    dest.parent.mkdir(parents=True,exist_ok=True)
    write_files(dest.parent,files,lim)
    with dest.open("xb") as f:
        f.write(blob)

def consolidate(raw,destination,cc,lim):
    raw=Path(raw)
    destination=Path(destination)
    require(not raw.is_symlink() and not destination.exists() and not destination.is_symlink(),
            "require separate fresh output")
    raw=raw.resolve()
    destination=destination.resolve()
    require(not destination.is_relative_to(raw) and not raw.is_relative_to(destination),
            "input and output roots must be disjoint")
    records,before=scan(raw,cc,lim)
    fixed,merges=plan(records,lim)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dkr-consolidate-",dir=destination.parent) as tmp:
        stage=Path(tmp)/"catalogue"
        stage.mkdir()
        for item in fixed:
            write_record(stage,item["path"],item["blob"],item["files"],lim)
        for key,items,chunks in merges:
            family=key[0]
            token=hashlib.sha256(json.dumps(key).encode()).hexdigest()
            for index,rows in enumerate(chunks):
                path=Path(family)/"_dkr_consolidated"/token/f"shard-{index:03d}"/"manifest.json"
                write_record(stage,path,encoding(rows),items[0]["files"],lim)
        output,after=scan(stage,cc,lim)
        require(before==after,"logical profile or ABI drift")
        require(len(output)==len(fixed)+sum(len(x[2]) for x in merges),"physical plan drift")
        require(len(output)<=lim["physical"],"consolidated physical budget exceeded")
        require(not destination.exists() and not destination.is_symlink(),"output already exists")
        stage.rename(destination)
    return dict(cc=cc,logical=len(before),physical_before=len(records),physical_after=len(output),
                savings=len(records)-len(output),merged_groups=len(merges),
                exact_profile_rows=True,physical_budget_fit=True,
                active_logical_budget_fit=len(before)<=lim["logical"],
                active_model_scope_fit_proven=False,qualification_receipts_reused=False)

def synthetic_tree(target,raw,cc,lim,paired):
    for i,item in enumerate(target["inventory"]):
        folder=raw/item["family"]/f"fixture-{i:05d}"
        folder.mkdir(parents=True)
        rows=[]
        for original in item["rows"]:
            row=dict(original)
            p=relative(row["artifact"],".ptx")
            # Distinct inputs remain distinct; all copies of the same source
            # plan image have equal bytes. These are deliberately not PTX/CUBIN.
            data=f"SYNTHETIC ONLY {cc} {item['family']} {item['image']} {p}\n".encode()
            (folder/p).parent.mkdir(parents=True,exist_ok=True)
            (folder/p).write_bytes(data)
            row["sha256"]=sha(data)
            if paired:
                cubin=p.with_suffix(".cubin")
                binary=b"SYNTHETIC CUBIN ONLY\n"+data
                (folder/cubin).write_bytes(binary)
                row.update(cubin_artifact=cubin.as_posix(),cubin_sha256=sha(binary))
            rows.append(row)
        blob=encoding(rows) if item["mode"]=="typed_plan" or len(rows)>1 else (
            json.dumps(rows[0],indent=2)+"\n").encode()
        (folder/"manifest.json").write_bytes(blob)

def source_audit(root):
    from dkr_r126_s9c3a2a_audit import audit as previous
    snapshot=source_snapshot(root)
    head=git(root,"rev-parse","HEAD")
    prior=previous(root)
    lim=prior["limits"]
    require(prior["source_head"]==head and prior["registered_families"]==82
            and not prior["unregistered_tracked_stampers"],"prior inventory drift")
    builder=(root/"mistralrs-kernel-runtime/src/bin/dkr_package_builder.rs").read_text()
    require('"--consolidate-to"' in builder and "fn consolidate_master(" in builder
            and "VerifiedKernel::read_package" in builder,"Cudaforge integration missing")
    reports={}
    for cc,want in BASELINE.items():
        report=prior["targets"][str(cc)]
        require((report["logical_profiles"],report["physical_manifests"],
                 report["proposed_physical_manifests"])==want,"source baseline drift")
        modes={}
        for paired in (False,True):
            with tempfile.TemporaryDirectory(prefix="dkr-consolidation-source-") as tmp:
                raw=Path(tmp)/"raw"
                dest=Path(tmp)/"consolidated"
                synthetic_tree(report,raw,cc,lim,paired)
                result=consolidate(raw,dest,cc,lim)
                require((result["logical"],result["physical_before"],result["physical_after"])==want,
                        "physical materialization differs from source plan")
                # Re-consolidating an already consolidated tree preserves rows/counts.
                again=consolidate(dest,Path(tmp)/"again",cc,lim)
                require(again["physical_after"]==want[2] and again["savings"]==0,
                        "consolidation not idempotent")
                modes["paired" if paired else "ptx_only"]=result
        reports[str(cc)]=modes
        print(f"DKR_R126_S9C3A2B_TARGET cc={cc} logical={want[0]} before={want[1]} after={want[2]} savings={want[1]-want[2]} ptx_only=true paired=true idempotent=true",flush=True)
    require(head==git(root,"rev-parse","HEAD") and snapshot==source_snapshot(root),"source changed during audit")
    return dict(schema="dkr.r126.s9c3a2b.source.v1",source_head=head,**snapshot,
                targets=reports,compilation=False,synthetic_artifacts=True,
                native_verified=False,link_qualified=False,active_model_scope_fit_proven=False,
                full_closure=False)

def self_test():
    lim=limits(ROOT)
    def row(i):
        return dict(schema=MODULE,abi="dkr.typed.v1",operation="op.v1",implementation_id=f"impl.{i}",target_cc=61,min_cc=61,max_cc=120,artifact="a.ptx",entry="k",block=[32,1,1],shared_mem_bytes=0,arguments=[dict(kind="scalar",name="n",dtype="u32")])
    target=dict(inventory=[dict(family="demo",image="one" if i<70 else "other",rows=[row(i)],mode="synthetic_legacy_stamper") for i in range(71)])
    negative=0
    with tempfile.TemporaryDirectory(prefix="dkr-consolidation-test-") as tmp:
        tmp=Path(tmp)
        raw=tmp/"raw"
        synthetic_tree(target,raw,61,lim,True)
        result=consolidate(raw,tmp/"out",61,lim)
        require((result["logical"],result["physical_after"],result["savings"])==(71,3,68),"paired shard partition")
        require(consolidate(tmp/"out",tmp/"again",61,lim)["savings"]==0,"idempotence")
        for destination in (tmp/"out",raw/"inside"):
            try:
                consolidate(raw,destination,61,lim)
            except ValueError:
                negative+=1
            else:
                raise AssertionError("unsafe destination accepted")
        p=raw/"demo"/"fixture-00000"/"a.cubin"
        original=p.read_bytes()
        p.write_bytes(b"tamper")
        try:
            consolidate(raw,tmp/"bad",61,lim)
        except ValueError:
            require(not (tmp/"bad").exists(),"failed output published")
            negative+=1
        else:
            raise AssertionError("bad CUBIN digest accepted")
        p.write_bytes(original)
        # Same PTX but a distinct, internally consistent CUBIN is not merged.
        m0=p.parent/"manifest.json"
        old0=m0.read_bytes()
        modified=json.loads(old0)
        distinct=b"distinct synthetic CUBIN"
        p.write_bytes(distinct)
        modified["cubin_sha256"]=sha(distinct)
        m0.write_text(json.dumps(modified))
        require(consolidate(raw,tmp/"separate-cubin",61,lim)["physical_after"]==4,
                "different CUBIN images must remain isolated")
        p.write_bytes(original)
        m0.write_bytes(old0)
        (raw/"dkr-active-scope.json").write_text("{}")
        try:
            consolidate(raw,tmp/"scope",61,lim)
        except ValueError:
            negative+=1
        else:
            raise AssertionError("active receipt accepted")
        (raw/"dkr-active-scope.json").unlink()
        m=raw/"demo"/"fixture-00001"/"manifest.json"
        old=m.read_bytes()
        m.write_bytes((raw/"demo"/"fixture-00000"/"manifest.json").read_bytes())
        try:
            consolidate(raw,tmp/"duplicate",61,lim)
        except ValueError:
            negative+=1
        else:
            raise AssertionError("duplicate identity accepted")
        m.write_bytes(old)
        (raw/"escape").symlink_to(tmp/"out",target_is_directory=True)
        try:
            consolidate(raw,tmp/"symlink",61,lim)
        except ValueError:
            negative+=1
        else:
            raise AssertionError("symlink accepted")
    print(f"DKR_R126_S9C3A2B_SELF_TEST=PASS negative_cases={negative} paired=true idempotent=true")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--source-audit",action="store_true")
    modes.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--cc",type=int)
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.source_audit:
        result=source_audit(a.source_root.resolve())
        print("DKR_R126_S9C3A2B_SOURCE=CONSOLIDATION_COMPLETE synthetic_artifacts=true compilation=false native_verified=false active_model_scope_fit_proven=false full_closure=false")
    else:
        require(a.output is not None and a.cc is not None,"--output and --cc required")
        require(50<=a.cc<=120,"invalid target CC")
        result=consolidate(a.input,a.output,a.cc,limits(a.source_root.resolve()))
        print("DKR_R126_PHYSICAL_LAYOUT=STAGED native_verified=false "+json.dumps(result,sort_keys=True))
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(result,f,indent=2,sort_keys=True)
            f.write("\n")
if __name__=="__main__":
    main()
