#!/usr/bin/env python3
"""Conservative consumer/dependency source inventory (not Rust name resolution).

Scans tracked workspace Rust and the exact Candle git revision from Cargo.toml.
Records lexical evidence, including unresolved dynamic dispatch and test/cfg
candidates. Never turns text matches into deployment ProfileDependency rules.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tomllib

import dkr_r126_s9c3a2d1_audit as budget
from dkr_r126_s9c3a2a_audit import git, sha, source_snapshot, require
from dkr_r126_s9c3a_audit import Rust

ROOT=Path(__file__).resolve().parents[1]
SCHEMA="dkr.r126.s9c3a2d2.source.v1"
# Explicit sink families; additional dkr-named calls are inventoried as
# review candidates rather than silently discarded.
SINKS={
    "prepare_for_device","supports_operation_on_device","load_auto",
    "prevalidate_launch","prevalidate_launch_with_shared",
    "prevalidate_launch_with_default_shared","prevalidate_launch_with_optin",
    "prevalidate_cooperative_grouped","with_verified_launch","with_prevalidated_launch",
    "launch_cooperative","get_or_load_dkr_typed_image_func",
    "kernel_cache","catalog","dkr_mmq_func","dkr_mmvq_func",
    "resolve_model_scope","verified_scope_id","read_scope_receipt",
    "get_or_load_dkr_func","get_or_load_func","get_or_load_custom_func",
    "dkr_mmvq_plan","dkr_mmq_configs","dkr_moe_function","dkr_moe_admit",
}
TYPES={"LaunchRequest","KernelExecutionCache","KernelCatalog","PreparedKernel",
       "VerifiedKernel","ScopeLatch","ScopeReceipt","ModelCapabilityDescriptor",
       "OperationRequirement","ProfileDependency","ProfileMetadata"}
IDENT=re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
DOTTED=re.compile(r"[A-Za-z0-9_.-]+\Z")
PRE=re.compile(r"dkr|DKR|LaunchRequest|KernelExecutionCache|KernelCatalog|PreparedKernel|VerifiedKernel|ScopeReceipt|ScopeLatch|ProfileDependency|ModelCapabilityDescriptor|OperationRequirement|ProfileMetadata|prepare_for_device|supports_operation_on_device|prevalidate_launch|prevalidate_cooperative|with_verified_launch|with_prevalidated_launch|launch_cooperative|get_or_load_(?:custom_|dkr_)?func|kernel_cache")
EXTERNAL_CRATES=("candle-core","candle-nn","candle-kernels","candle-flash-attn-v3",
                 "candle-metal-kernels","dkr-kernel-registry")
MAX_ARCHIVE=256*1024*1024

def command(*args):
    return subprocess.check_output(args)

def candle_pin(root):
    ws=tomllib.loads((root/"Cargo.toml").read_text())["workspace"]["dependencies"]
    names=("candle-core","candle-nn","candle-flash-attn-v3","candle-metal-kernels","dkr-kernel-registry")
    pins={(ws[n]["git"],ws[n]["rev"]) for n in names}
    require(len(pins)==1,"Candle/registry revision disagreement")
    url,pin=next(iter(pins))
    require(re.fullmatch(r"[a-f0-9]{40}",pin) and url.rstrip("/").removesuffix(".git")=="https://github.com/haricot/candle",
            "unexpected Candle source pin")
    return url,pin

def candle_checkout(root,pin,explicit=None):
    if explicit:
        choices=[explicit]
    else:
        cargo=Path(os.environ.get("CARGO_HOME",Path.home()/".cargo"))
        choices=[root.parent/"candle",root.parent.parent/"candle"]
        choices+=sorted((cargo/"git/checkouts").glob("candle-*/*"))
        choices+=sorted((cargo/"git/db").glob("candle-*"))
    for p in choices:
        if not p.is_dir():
            continue
        r=subprocess.run(["git","-C",str(p),"cat-file","-e",pin+"^{commit}"],
                         stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if r.returncode==0:
            return p.resolve()
    raise ValueError("pinned Candle commit not available locally: "+pin+
                     "; supply --candle-root PATH containing the commit (no network used)")

def read_candle(checkout,pin):
    # Read the committed tree, not the working directory or a dirty Cargo cache.
    paths=command("git","-C",str(checkout),"ls-tree","-z","-r","--name-only",pin).decode().split("\0")
    selected=[p for p in paths if p.endswith(".rs") and p.split("/")[0] in EXTERNAL_CRATES]
    require(any(p.startswith("candle-core/src/") for p in selected) and
            any(p.startswith("candle-nn/src/") for p in selected) and
            any(p.startswith("dkr-kernel-registry/src/") for p in selected),"pinned Candle source incomplete")
    # git archive receives literal tracked paths, never workspace files.
    data=command("git","-C",str(checkout),"archive","--format=tar",pin,"--",*selected)
    require(len(data)<=MAX_ARCHIVE,"Candle archive exceeds audit bound")
    out={}
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:") as archive:
        for m in archive:
            if m.isfile():
                require(m.name in selected and m.name not in out,"unexpected Candle archive member")
                out["candle@"+pin+"/"+m.name]=archive.extractfile(m).read().decode()
    require(len(out)==len(selected),"Candle archive missing tracked Rust sources")
    return out

def read_workspace(root):
    members=set(tomllib.loads((root/"Cargo.toml").read_text())["workspace"]["members"])
    paths=command("git","-C",str(root),"ls-files","-z").decode().split("\0")
    selected=[p for p in paths if p.endswith(".rs") and p.split("/")[0] in members]
    return {p:(root/p).read_text() for p in selected}

def component(path):
    parts=path.split("/")
    return parts[1] if path.startswith("candle@") else parts[0]

def literal(t):
    m=re.fullmatch(r'(?:b|c)?r(#+)?"(.*)"\1',t,re.S) if t.startswith(("r","br","cr")) else None
    if m:
        return m.group(2)
    if t.startswith('r"') and t.endswith('"'):
        return t[2:-1]
    if t.startswith('"') and t.endswith('"') and "\\" not in t:
        return t[1:-1]
    return None

def operation_template(value):
    # Match only simple format templates with a literal namespace and .vN.
    # Placeholders may expand into multiple dot-separated components.
    if not re.match(r"[A-Za-z][A-Za-z0-9_-]*\.",value) or not re.search(r"\.v[0-9]+$",value):
        return None
    parts=re.split(r"(\{[^{}]*\})",value)
    if len(parts)==1 or any("{" in p or "}" in p for p in parts[::2]):
        return None
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]*",p) for p in parts[::2]):
        return None
    return re.compile("".join(re.escape(p) if i%2==0 else r"[A-Za-z0-9_.-]+" for i,p in enumerate(parts))+r"\Z")

def function_ranges(ts,match):
    out=[]
    for i,t in enumerate(ts[:-1]):
        if t!="fn" or not IDENT.fullmatch(ts[i+1]):
            continue
        # A declaration with no body is not a consumer function.
        j=i+2
        while j<len(ts):
            if ts[j]==";":
                break
            if ts[j]=="{" and j in match:
                out.append((j,match[j],ts[i+1],i))
                break
            if ts[j] in ("(","[") and j in match:
                j=match[j]+1
            else:
                j+=1
    return out

def scan_file(path,source,operations,template_cache):
    rust=Rust(path,source)
    tok,ts,match=rust.tok,rust.ts,rust.pairs
    funcs=function_ranges(ts,match)
    newlines=[m.start() for m in re.finditer("\n",source)]
    def line(i):
        return bisect_right(newlines,tok[i][1])+1
    def enclosing(i):
        matches=[f for f in funcs if f[0]<i<f[1]]
        return max(matches,key=lambda f:f[0]) if matches else None
    def owner(i):
        f=enclosing(i)
        return (f[2],line(f[3])) if f else ("<module>",0)
    def cfg_context(i):
        # Record syntax only, never evaluate feature reachability here.
        return [attr for start,end,attrs,_ in rust.attrs if start<=i<end
                for attr in attrs if attr.startswith(("cfg ","cfg_attr ","test"))]
    aliases=defaultdict(set)
    imports=defaultdict(set)
    for i,t in enumerate(ts):
        if t!="use" or (i and ts[i-1] in (".","::")):
            continue
        j=i+1
        while j<len(ts) and ts[j]!=";":
            if ts[j]=="as" and j>i+1 and j+1<len(ts) and IDENT.fullmatch(ts[j-1]) and IDENT.fullmatch(ts[j+1]):
                aliases[ts[j+1]].add(ts[j-1])
            if j>=2 and ts[j-1]=="::" and IDENT.fullmatch(ts[j]) and IDENT.fullmatch(ts[j-2]):
                imports[ts[j]].add(ts[j-2])
            j+=1
    namespaces={op.split(".",1)[0] for op in operations}
    sites=[]
    for i,t in enumerate(ts):
        found=[]
        category=None
        v=literal(t)
        if v is not None:
            if v in operations:
                found=[v];category="operation_literal"
            elif "{" in v:
                if v not in template_cache:
                    p=operation_template(v)
                    template_cache[v]=sorted(x for x in operations if p and p.fullmatch(x))
                found=template_cache[v]
                if found:
                    category="operation_template_candidate"
            if category is None and v.split(".",1)[0] in namespaces and re.search(r"\.v[0-9]+$",v):
                if DOTTED.fullmatch(v) or operation_template(v):
                    category="unmatched_operation_like_string"
        if t in TYPES:
            category="catalogue_type_reference"
        elif t=="resolve" and ts[i+1:i+2]==["("] and i and ts[i-1] in (".","::") and ("KernelCatalog" in ts or "LaunchRequest" in ts):
            category="catalogue_api_candidate"
        elif IDENT.fullmatch(t) and (t in SINKS or "dkr" in t.lower()):
            # Include calls/associated paths, not arbitrary fields or prose.
            following=ts[i+1:i+3]
            if following[:1] in (["("],["!"],["::"]) or following==["::","<"]:
                if i and ts[i-1]=="fn":
                    category="catalogue_api_definition"
                elif t in SINKS and (t!="catalog" or PRE.search(source)):
                    category="catalogue_api_candidate"
                else:
                    category="dkr_named_reference"
        if category:
            fn,fnline=owner(i)
            sites.append(dict(path=path,line=line(i),function=fn,function_line=fnline,
                              kind=category,token=v if v is not None else t,operations=found,
                              cfg_context=cfg_context(i)))
    return dict(tok=tok,ts=ts,funcs=funcs,sites=sites,owner=owner,line=line,
                aliases=aliases,imports=imports)

def module_names(path):
    p=Path(path)
    return {p.stem} if p.stem not in ("mod","lib","main") else {p.parent.name}

def analyse(sources,operations):
    cache={}
    parsed={}
    sites=[]
    for path,source in sorted(sources.items()):
        if PRE.search(source) or any(op in source for op in operations):
            r=scan_file(path,source,operations,cache)
            if r["sites"]:
                parsed[path]=r
                sites.extend(r["sites"])
    # Index functions that contain evidence; qualified and same-file references
    # are candidates only. Do not equate name matching with Rust resolution.
    by_func=defaultdict(list)
    by_module=defaultdict(list)
    function_ops=defaultdict(set)
    for site in sites:
        if site["function_line"]:
            key=(site["path"],site["function"],site["function_line"])
            function_ops[key].update(site["operations"])
    # Resolve explicit #[path] module declarations to tracked file names.
    # This still does not resolve Rust lexical scope or macro expansion.
    path_aliases=defaultdict(set)
    for path,source in sources.items():
        for filename,mod in re.findall(r'#\s*\[\s*path\s*=\s*"([^"]+\.rs)"\s*\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;',source):
            candidate=(Path(path).parent/filename).as_posix()
            if candidate in sources:
                path_aliases[candidate].add(mod)
    for key in function_ops:
        path,name,line=key
        by_func[name].append(key)
        for mod in module_names(path)|path_aliases[path]:
            by_module[(mod,name)].append(key)
    call_names=set(by_func)
    if call_names:
        pre_calls=re.compile(r"\b(?:"+"|".join(re.escape(n) for n in sorted(call_names))+r")\b")
    else:
        pre_calls=re.compile(r"(?!)")
    edges=[]
    unresolved=[]
    for path,source in sorted(sources.items()):
        if not pre_calls.search(source):
            continue
        r=parsed.get(path) or scan_file(path,source,operations,cache)
        ts=r["ts"]
        for i,name in enumerate(ts):
            if name not in by_func or (i and ts[i-1]=="fn"):
                continue
            j=i+1
            if ts[j:j+2]==["::","<"]:
                depth=1
                j+=2
                while j<len(ts) and depth:
                    if ts[j]=="<": depth+=1
                    elif ts[j]==">": depth-=1
                    j+=1
            if ts[j:j+1]!=["("]:
                continue
            qualifier=ts[i-2] if i>=2 and ts[i-1]=="::" else None
            if qualifier and qualifier not in ("self","Self","super","crate"):
                mods={qualifier}|r["aliases"].get(qualifier,set())
                candidates=sorted({k for mod in mods for k in by_module.get((mod,name),[])})
                reason="qualified_module_name_candidate"
            elif qualifier is None and (i==0 or ts[i-1]!="."):
                candidates=[k for k in by_func[name] if k[0]==path]
                reason="same_file_name_candidate"
                if not candidates and name in r["imports"]:
                    candidates=sorted({k for mod in r["imports"][name] for k in by_module.get((mod,name),[])})
                    reason="imported_name_candidate"
            else:
                candidates=[]
                reason="unresolved_method_or_path"
            fn,fnline=r["owner"](i)
            caller=(path,fn,fnline)
            candidates=[k for k in candidates if k!=caller]
            if candidates:
                edges.append(dict(caller=list(caller),line=r["line"](i),callee_candidates=[list(k) for k in candidates],
                    kind=reason,caller_operations=sorted(function_ops.get(caller,set())),
                    callee_operations=sorted(set().union(*(function_ops[k] for k in candidates))),
                    dependency_proven=False))
            elif qualifier or name in r["imports"] or (i and ts[i-1]=="."):
                # Keep only unresolved calls in files containing catalogue
                # evidence; generic methods elsewhere are too broad.
                if path in parsed:
                    unresolved.append(dict(path=path,line=r["line"](i),function=fn,token=name,
                                           qualifier=qualifier,reason="unresolved_name_or_alias"))
    hits=defaultdict(list)
    for s in sites:
        for op in s["operations"]:
            hits[op].append((s["path"],s["line"],s["kind"]))
    # Multiple operation literals inside a function can represent alternatives,
    # not mandatory stages. Keep them separately as review evidence.
    cooccurrence=[dict(path=k[0],function=k[1],line=k[2],operations=sorted(v),
                       dependency_proven=False) for k,v in sorted(function_ops.items()) if len(v)>1]
    dynamic=[s for s in sites if s["kind"]=="catalogue_api_candidate" and not
             function_ops.get((s["path"],s["function"],s["function_line"]))]
    return dict(sites=sites,edges=edges,unresolved_calls=unresolved,
                unmatched_operation_like_strings=[s for s in sites if s["kind"]=="unmatched_operation_like_string"],
                explicit_path_module_aliases={p:sorted(v) for p,v in sorted(path_aliases.items()) if v},
                dynamic_dispatch_candidates=dynamic,operation_cooccurrence=cooccurrence,
                hits=hits,files_with_evidence=len(parsed))

def audit(root,explicit=None):
    snap=source_snapshot(root)
    head=git(root,"rev-parse","HEAD")
    url,pin=candle_pin(root)
    checkout=candle_checkout(root,pin,explicit)
    sources=read_workspace(root)
    candle=read_candle(checkout,pin)
    require(not set(sources)&set(candle),"source namespace collision")
    sources.update(candle)
    prior=budget.audit(root)
    require(prior["source_head"]==head and all(prior[k]==v for k,v in snap.items()),"prior provenance mismatch")
    owners=defaultdict(set)
    target_ops={}
    for cc,r in prior["targets"].items():
        target_ops[cc]=set()
        for f in r["families"]:
            for op in f["operations"]:
                owners[op].add((cc,f["family"]))
                target_ops[cc].add(op)
    operations=set(owners)
    require(operations,"no catalogue operation evidence")
    result=analyse(sources,operations)
    hits=result.pop("hits")
    matched=set(hits)
    require(matched and result["sites"] and any(s["path"].startswith("candle@") for s in result["sites"]),
            "consumer inventory unexpectedly empty")
    families={}
    for cc,r in prior["targets"].items():
        ledger=[]
        for f in r["families"]:
            ops=set(f["operations"])
            ledger.append(dict(family=f["family"],status=f["status"],operations=len(ops),
                literal_or_template_candidates=sorted(ops&matched),
                unresolved_operations=sorted(ops-matched),reachability_proven=False))
        families[cc]=ledger
        print(f"DKR_R126_S9C3A2D2_TARGET cc={cc} operations={len(target_ops[cc])} matched_candidates={len(target_ops[cc]&matched)} unresolved_operations={len(target_ops[cc]-matched)} families={len(ledger)}",flush=True)
    by_component=Counter(component(s["path"]) for s in result["sites"])
    require(head==git(root,"rev-parse","HEAD") and snap==source_snapshot(root),"source changed during inventory")
    print(f"DKR_R126_S9C3A2D2_CONSUMERS workspace_rust={len(sources)-len(candle)} candle_rust={len(candle)} sites={len(result['sites'])} call_candidates={len(result['edges'])} dynamic_candidates={len(result['dynamic_dispatch_candidates'])} unresolved_calls={len(result['unresolved_calls'])}",flush=True)
    return dict(schema=SCHEMA,source_head=head,**snap,candle_url=url,candle_pin=pin,
        candle_committed_tree_read=True,workspace_rust_files=len(sources)-len(candle),candle_rust_files=len(candle),
        source_files_sha256=sha(scope_canonical([[p,sha(s.encode())] for p,s in sorted(sources.items())])),
        by_component=dict(sorted(by_component.items())),targets=families,
        operations=[dict(operation=op,owners=[list(x) for x in sorted(owners[op])],
                         candidate_sites=[list(x) for x in hits.get(op,[])],
                         classification="lexical_candidates" if op in matched else "unresolved")
                    for op in sorted(operations)],
        **result,compilation=False,native_verified=False,dependency_rules_emitted=False,
        consumer_reachability_proven=False,real_model_coverage_proven=False,full_closure=False)

def scope_canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()

def self_test():
    ops={"quant.foo.f16.v1","quant.foo.bf16.v1","quant.bar.v1","quant.missing.v1"}
    sources={"mistralrs-core/src/foo.rs":'''
// "quant.missing.v1" and kernel_cache()
/* nested /* "quant.missing.v1" */ comment */
fn prepare(){ let operation=format!("quant.foo.{tag}.v1"); kernel_cache().prepare_for_device(&request,device); }
fn other(){ let operation="quant.bar.v1"; prepare(); }
#[cfg(test)] fn fixture(){ let operation="quant.not_in_master.v1"; }
''',"mistralrs-core/src/bar.rs":'''
#[path = "foo.rs"] mod stages;
fn run(){ foo::prepare(); stages::prepare::<u32>(); }
fn via_alias(){ use stages as p; p::prepare(); }
fn dynamic(){ let request=LaunchRequest{operation:compute()}; cache.prepare_for_device(&request,device); }
'''}
    r=analyse(sources,ops)
    require(set(r["hits"])==ops-{"quant.missing.v1"},"comment or format matching drift")
    require(any(e["kind"]=="qualified_module_name_candidate" for e in r["edges"]),"qualified caller missing")
    require(any(e["caller"][1]=="via_alias" for e in r["edges"]),"module alias caller missing")
    require(r["explicit_path_module_aliases"]["mistralrs-core/src/foo.rs"]==["stages"],"path override missing")
    require(any(e["kind"]=="same_file_name_candidate" for e in r["edges"]),"same-file caller missing")
    require(any(s["function"]=="dynamic" for s in r["dynamic_dispatch_candidates"]),"dynamic sink omitted")
    require(all(not e["dependency_proven"] for e in r["edges"]),"candidate promoted to dependency")
    require(any(s["token"]=="quant.not_in_master.v1" and s["cfg_context"] for s in r["unmatched_operation_like_strings"]),
            "unmatched operation or cfg evidence missing")
    require(operation_template("{anything}.v1") is None and operation_template("quant.{bad}.v1") is not None,
            "template namespace guard")
    print("DKR_R126_S9C3A2D2_SELF_TEST=PASS comments=true templates=true dynamic=true call_candidates=true")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source-root",type=Path,default=ROOT)
    p.add_argument("--candle-root",type=Path)
    p.add_argument("--json-out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    r=audit(a.source_root.resolve(),a.candle_root)
    if a.json_out:
        a.json_out.parent.mkdir(parents=True,exist_ok=True)
        with a.json_out.open("x") as f:
            json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print("DKR_R126_S9C3A2D2_SOURCE=INVENTORY_COMPLETE candle_pin_verified=true dependency_rules_emitted=false compilation=false consumer_reachability_proven=false real_model_coverage_proven=false full_closure=false")
if __name__=="__main__":
    main()
