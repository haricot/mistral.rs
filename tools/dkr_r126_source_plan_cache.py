#!/usr/bin/env python3
"""Local content-addressed source-plan cache; never a native artifact cache.

A receipt is reusable only for the same family inputs, worker/interpreter,
lockfile and observed file/directory dependencies. Untracked inputs and
unobserved external dependencies cannot qualify a persistent entry. Cache
integrity is checked, not cryptographic authentication against the local user.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time

SCHEMA="dkr.source.plan.cache.v1"
MAX_BYTES=64*1024*1024
MAX_TRACE=8192
ENV={"PATH":os.defpath,"LANG":"C","LC_ALL":"C","TZ":"UTC","PYTHONHASHSEED":"0","PYTHONNOUSERSITE":"1"}

def require(ok,msg):
    if not ok:raise ValueError(msg)

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def inside(path,root):
    return path==root or root in path.parents

def trace_worker(root,scratch,worker):
    """Observe producer file reads and directory enumeration after startup.
    This is a conservative cache-eligibility check, not an OS sandbox.
    """
    root=Path(root).resolve()
    scratch=Path(scratch).resolve()
    files=set()
    dirs=set()
    unsafe=[]
    def record(value,directory=False):
        if isinstance(value,int):
            # shutil.rmtree uses descriptor-relative enumeration on Linux
            # while cleaning the synthetic legacy stamper's private scratch.
            try:value=os.readlink("/proc/self/fd/"+str(value))
            except OSError:
                unsafe.append("unresolved descriptor-relative observation")
                return
        if value is None:value=os.getcwd()
        try:p=Path(os.path.abspath(os.fsdecode(value)))
        except (TypeError,ValueError):
            unsafe.append("unrecognized filesystem observation")
            return
        if inside(p,scratch):return
        (dirs if directory else files).add(str(p))
    # Includes stdlib modules loaded before the hook. Fresh workers do not
    # import site packages or read previous bytecode caches.
    for mod in tuple(sys.modules.values()):
        p=getattr(mod,"__file__",None)
        if p:record(p)
    record(worker)
    # The cache module was imported from tools before the hook. Do not retain
    # a pre-hook FileFinder directory snapshot for a later producer import.
    for entry in tuple(sys.path_importer_cache):
        try:
            if inside(Path(os.path.abspath(entry)),root):
                sys.path_importer_cache.pop(entry,None)
        except (TypeError,ValueError):
            unsafe.append("unknown importer cache path")
    def hook(event,args):
        if event=="open":
            value,mode,flags=args
            if isinstance(value,int):return
            if not isinstance(value,(str,bytes,os.PathLike)):
                unsafe.append("unrecognized open path")
                return
            p=Path(os.path.abspath(os.fsdecode(value)))
            if inside(p,scratch):return
            if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                unsafe.append("write outside scratch")
            record(value)
        elif event in ("os.listdir","os.scandir"):
            record(args[0],True)
    sys.addaudithook(hook)
    def finish(path):
        require(len(files)+len(dirs)<=MAX_TRACE,"source dependency trace exceeds bound")
        Path(path).write_bytes(canonical(dict(files=sorted(files),dirs=sorted(dirs),unsafe=sorted(set(unsafe)))))
    return finish

def records_shape(rows,cc):
    require(isinstance(rows,list) and rows,"empty cache plan")
    seen=set()
    for rec in rows:
        require(isinstance(rec,dict) and set(rec)=={"image","manifest","rows","mode"},"invalid cache record shape")
        require(rec["mode"] in ("typed_plan","synthetic_legacy_stamper") and
                isinstance(rec["image"],str) and rec["image"] and isinstance(rec["manifest"],str),"invalid cache record")
        require(not Path(rec["manifest"]).is_absolute() and ".." not in Path(rec["manifest"]).parts,"cache manifest escape")
        require(isinstance(rec["rows"],list) and rec["rows"],"empty cache manifest")
        for r in rec["rows"]:
            require(isinstance(r,dict) and r.get("target_cc")==cc,"cache target mismatch")
            key=(r.get("operation"),r.get("implementation_id"),r.get("target_cc"))
            require(all(isinstance(x,str) and x for x in key[:2]) and key not in seen,"duplicate or invalid cache identity")
            seen.add(key)

class Store:
    def __init__(self,path,enabled):
        self.path=Path(path).absolute()
        self.enabled=enabled
        if enabled:
            self.path.mkdir(mode=0o700,parents=True,exist_ok=True)
            st=self.path.lstat()
            require(stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and not st.st_mode&0o077,
                    "source plan cache must be a private owned directory: "+str(self.path))

    def load(self,key):
        p=self.path/(key+".json")
        try:
            fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
            with os.fdopen(fd,"rb") as f:
                st=os.fstat(f.fileno())
                require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and
                        not st.st_mode&0o077 and st.st_size<=MAX_BYTES,"unsafe cache receipt")
                raw=f.read(MAX_BYTES+1)
            require(len(raw)<=MAX_BYTES,"oversize cache receipt")
            box=json.loads(raw)
            require(isinstance(box,dict) and set(box)=={"body","sha256"} and digest(box["body"])==box["sha256"],
                    "cache receipt digest mismatch")
            body=box["body"]
            require(isinstance(body,dict) and set(body)=={"schema","key","trace","rows"} and
                    body["schema"]==SCHEMA and body["key"]==key,"cache receipt key mismatch")
            return body,"hit"
        except FileNotFoundError:return None,"absent"
        except (OSError,ValueError,TypeError,KeyError,RecursionError):return None,"invalid_receipt"

    def save(self,key,trace,rows):
        body=dict(schema=SCHEMA,key=key,trace=trace,rows=rows)
        data=canonical(dict(body=body,sha256=digest(body)))
        require(len(data)<=MAX_BYTES,"cache receipt exceeds bound")
        fd,tmp=tempfile.mkstemp(prefix=".plan-",suffix=".tmp",dir=self.path)
        try:
            with os.fdopen(fd,"wb") as f:
                f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path/(key+".json"))
        finally:
            if os.path.exists(tmp):os.unlink(tmp)

class PlanCache:
    def __init__(self,root,worker,limits,enabled=True,path=None,shared=()):
        start=time.perf_counter()
        self.root=Path(root).resolve()
        self.worker=Path(worker).resolve()
        self.stdlib=Path(sysconfig.get_path("stdlib")).resolve()
        self.stdlib_zip=self.stdlib.parent/f"python{sys.version_info.major}{sys.version_info.minor}.zip"
        self.cache_module=Path(__file__).resolve()
        self.enabled=enabled
        self.store=Store(path or self.root/"target/dkr-r126-static-closure/source-plan-cache-v1",enabled)
        raw=subprocess.check_output(["git","-C",str(self.root),"ls-files","-z"])
        self.tracked={os.fsdecode(p) for p in raw.split(b"\0") if p}
        self.shared=tuple(sorted(set(shared)|{"Cargo.lock","Cargo.toml"}))
        self.base=dict(schema=SCHEMA,root=str(self.root),python=sys.version,platform=sys.platform,
            executable=str(Path(sys.executable).resolve()),executable_sha256=file_digest(Path(sys.executable).resolve()),
            stdlib=str(self.stdlib),environment=ENV,limits=limits,worker_sha256=file_digest(self.worker),
            cache_sha256=file_digest(Path(__file__)),
            shared=[self.input_row(p) for p in self.shared])
        self.rows=[]
        self.eligible={}
        self.fingerprint_seconds=time.perf_counter()-start

    def input_row(self,rel):
        p=self.root/rel
        require(rel in self.tracked and p.is_file() and not p.is_symlink() and inside(p.resolve(),self.root),
                "invalid tracked plan input: "+rel)
        return [rel,file_digest(p)]

    def key(self,family,cc,source,fast_math):
        prefix="kernel-packages/cuda/"+family+"/"
        files=sorted(p for p in self.tracked if p.startswith(prefix))
        require(prefix+"build.py" in files and prefix+source in files,"missing tracked package inputs")
        return digest(dict(base=self.base,family=family,cc=cc,source=source,fast_math=fast_math,
                           inputs=[self.input_row(p) for p in files]))

    def observe(self,raw):
        require(isinstance(raw,dict) and set(raw)=={"files","dirs","unsafe"} and not raw["unsafe"],
                "unsafe producer observation")
        require(all(isinstance(raw[k],list) for k in ("files","dirs")) and
                len(raw["files"])+len(raw["dirs"])<=MAX_TRACE,"invalid trace bounds")
        out=[]
        for kind in ("files","dirs"):
            require(all(isinstance(p,str) and len(p)<=8192 for p in raw[kind]),"invalid trace path")
            require(len(set(raw[kind]))==len(raw[kind]),"duplicate trace path")
            for name in sorted(raw[kind]):
                p=Path(name)
                require(p.is_absolute(),"relative dependency trace")
                real=p.resolve()
                require(inside(real,self.root) or inside(real,self.stdlib) or
                        real in (self.worker,self.cache_module,self.stdlib_zip),
                        "external plan dependency: "+name)
                if inside(real,self.root) and kind=="files" and real.exists():
                    require(real.relative_to(self.root).as_posix() in self.tracked,"untracked plan dependency: "+name)
                if not p.exists():
                    value=None
                elif kind=="files":
                    require(real.is_file() and not p.is_symlink(),"nonregular plan dependency: "+name)
                    value=file_digest(real)
                else:
                    require(real.is_dir() and not p.is_symlink(),"nonregular plan directory: "+name)
                    # Directory membership matters, including newly shadowing
                    # modules and ignored files. Do not elide new source names.
                    value=digest(sorted((x.name,x.is_symlink(),x.is_dir()) for x in real.iterdir()))
                out.append([kind,name,str(real),value])
        return out

    def lookup(self,key,cc):
        if not self.enabled:return None,"disabled"
        body,status=self.store.load(key)
        if body is None:return None,status
        try:
            trace=body["trace"]
            require(isinstance(trace,list) and len(trace)<=MAX_TRACE,"invalid cached trace")
            raw=dict(files=[],dirs=[],unsafe=[])
            for row in trace:
                require(isinstance(row,list) and len(row)==4 and row[0] in ("files","dirs"),"invalid cached observation")
                raw[row[0]].append(row[1])
            require(self.observe(raw)==trace,"observed input changed")
            records_shape(body["rows"],cc)
            return body["rows"],"hit"
        except (ValueError,OSError,TypeError,KeyError,RecursionError):return None,"changed_or_invalid_input"

    def run(self,family,cc,source,fast_math,runner):
        started=time.perf_counter()
        key=self.key(family,cc,source,fast_math)
        rows,status=self.lookup(key,cc)
        lookup_seconds=time.perf_counter()-started
        worker_seconds=0.0
        cacheable=False
        if rows is not None:
            cacheable=True
        else:
            t=time.perf_counter()
            rows,raw=runner()
            worker_seconds=time.perf_counter()-t
            records_shape(rows,cc)
            if self.enabled:
                try:
                    trace=self.observe(raw)
                    self.store.save(key,trace,rows)
                    cacheable=True
                except (ValueError,OSError,TypeError,KeyError) as exc:
                    print(f"DKR_R126_PLAN_CACHE_BYPASS cc={cc} family={family} reason={exc}",flush=True)
        if cacheable:self.eligible[(family,cc)]=(key,digest(rows),source,fast_math)
        elapsed=time.perf_counter()-started
        self.rows.append(dict(family=family,cc=cc,status=status,cacheable=cacheable,
            seconds=elapsed,lookup_seconds=lookup_seconds,worker_seconds=worker_seconds))
        print(f"DKR_R126_PLAN_PROFILE cc={cc} family={family} cache={status} cacheable={str(cacheable).lower()} worker_seconds={worker_seconds:.3f} total_seconds={elapsed:.3f}",flush=True)
        return rows

    def summary(self,verify=False):
        hits=sum(r["status"]=="hit" for r in self.rows)
        summary=dict(enabled=self.enabled,hits=hits,misses=len(self.rows)-hits,
            cacheable=len(self.eligible),families=len(self.rows),fingerprint_seconds=self.fingerprint_seconds,
            worker_seconds=sum(r["worker_seconds"] for r in self.rows),
            lookup_seconds=sum(r["lookup_seconds"] for r in self.rows),
            plan_seconds=sum(r["seconds"] for r in self.rows),profiles=self.rows,
            warm_verified=0,warm_seconds=0.0)
        if verify and self.enabled:
            t=time.perf_counter()
            # Fresh instance and on-disk lookup: no in-memory plan result is
            # used to satisfy the warm replay.
            other=PlanCache(self.root,self.worker,self.base["limits"],True,self.store.path,self.shared)
            for (family,cc),(key,expected,source,fast_math) in sorted(self.eligible.items()):
                require(other.key(family,cc,source,fast_math)==key,"warm input fingerprint drift: "+family)
                rows,status=other.lookup(key,cc)
                require(status=="hit" and digest(rows)==expected,"warm receipt replay mismatch: "+family)
                summary["warm_verified"]+=1
            summary["warm_seconds"]=time.perf_counter()-t
        print(f"DKR_R126_PLAN_CACHE_SUMMARY enabled={str(self.enabled).lower()} hits={hits} misses={summary['misses']} cacheable={summary['cacheable']} families={summary['families']} fingerprint_seconds={self.fingerprint_seconds:.3f} worker_seconds={summary['worker_seconds']:.3f} plan_seconds={summary['plan_seconds']:.3f} warm_verified={summary['warm_verified']} warm_seconds={summary['warm_seconds']:.3f}",flush=True)
        return summary

def run_worker(root,worker,script,family,cc):
    with tempfile.TemporaryDirectory(prefix="dkr-observed-plan-") as tmp:
        tmp=Path(tmp).resolve()
        out=tmp/"rows.json"
        trace=tmp/"trace.json"
        env={**ENV,"TMPDIR":str(tmp)}
        run=subprocess.run([sys.executable,"-P","-S","-B","-X","pycache_prefix="+str(tmp/"pycache"),
            str(worker),"--worker-observed",str(script),family,str(cc),str(out),str(trace),str(root),str(tmp)],
            cwd=root,env=env,capture_output=True,text=True,timeout=180)
        require(run.returncode==0,family+f" sm{cc}: "+run.stderr[-4000:])
        return json.loads(out.read_text()),json.loads(trace.read_text())
