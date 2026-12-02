#!/usr/bin/env python3
"""Isolated CUDA GLU/Q8_1 compiler-policy differential oracle (SM61).

No Mistral/Candle rebuild, no production dispatch, no catalogue mutation.
A = admitted CUBIN; B/C = same pinned typed source, strict/fast;
D/E = reconstructed pinned historical source, fast/strict.
Historical images are diagnostic recompilations, not recovered old binaries.
"""
import argparse
import ctypes as C
import hashlib
import itertools
import json
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

CURRENT = "6710eb89bdbd59f7a982b73e19fc5016c2b06296"
HISTORICAL = "556dca9fa4e3"
PTX_SHA = "72e51cd4178d4b6fa8df48e7e1114a78810b65060eec38822773de204c64490f"
CUBIN_SHA = "4a592b63f495e988187e5ea27501f958453bd61e122811aabf385d01c5d6bfd1"
KERNEL_DIR = "mistralrs-quant/kernels/mmq_gguf"
TYPED_SOURCE = "kernel-packages/cuda/gguf-glu-encode/gguf_glu_encode.cu"
HEADERS = ("mmq_common.cuh", "mmq_gguf.cuh", "mmq_vecdotq.cuh",
           "mmq_mma.cuh", "mmq_quantize.cu")
FLAGS = ["-std=c++17", "-O3", "--expt-relaxed-constexpr",
         "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
         "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]
U64, I64, I32 = C.c_uint64, C.c_int64, C.c_int32
P = C.c_void_p
GUARD = 64
VARIANTS = ("A_admitted", "B_typed_strict", "C_typed_fast",
            "D_historical_fast", "E_historical_strict")
PAIRS = ((0, 1), (1, 2), (3, 4), (2, 3), (1, 4), (0, 3))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args, cwd=None):
    return subprocess.check_output([str(x) for x in args], cwd=cwd)


def entries(ptx):
    result = {}
    for name, args in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)", ptx, re.S):
        widths = []
        for arg in args.split(",") if args.strip() else []:
            m = re.search(r"\.param\s+(?:\.align\s+\d+\s+)?\.[usb f](8|16|32|64)\b", arg)
            require(m is not None, "unrecognized PTX parameter: " + arg)
            widths.append(int(m.group(1)))
        require(name not in result, "duplicate PTX entry")
        result[name] = widths
    return result


def typed_entries(ptx):
    found = entries(ptx)
    names = {layout: "dkr_gguf_glu_" + layout + "_f16"
             for layout in ("d4", "ds4")}
    for name in names.values():
        require(found.get(name) == [64, 64, 64, 32, 32, 32, 32],
                "typed GLU ABI mismatch: " + name)
    return names


def historical_entries(ptx):
    found = entries(ptx)
    names = {}
    for name, widths in found.items():
        if "quantize_mmq_q8_1_glu" not in name:
            continue
        demangled = run(["c++filt", name]).decode().strip()
        match = re.search(
            r"quantize_mmq_q8_1_glu<\s*(?:__half|half)\s*,\s*"
            r"\(mmq_q8_1_ds_layout\)([01])\s*>", demangled)
        if not match:
            continue
        layout = ("d4", "ds4")[int(match.group(1))]
        require(layout not in names, "ambiguous historical entry: " + demangled)
        require(widths == [64]*7 + [32, 32], "historical GLU ABI mismatch: " + demangled)
        names[layout] = name
    require(set(names) == {"d4", "ds4"},
            "historical F16 entries not uniquely located; inspect historical PTX")
    return names


def admitted(scope):
    matches = set()
    for path in scope.rglob("manifest.json"):
        doc = json.loads(path.read_text())
        rows = doc.get("profiles", [doc])
        for r in rows:
            if r.get("operation") not in {
                "quant.gguf.glu.d4.encode.v1", "quant.gguf.glu.ds4.encode.v1"
            } or r.get("entry") not in {
                "dkr_gguf_glu_d4_f16", "dkr_gguf_glu_ds4_f16"
            }:
                continue
            require(r["target_cc"] == 61 and r["block"] == [128, 1, 1]
                    and r["shared_mem_bytes"] == 0, "unexpected admitted launch geometry")
            require(r["sha256"] == PTX_SHA and r["cubin_sha256"] == CUBIN_SHA,
                    "admitted image differs from the observed LFM3 image")
            ptx = (path.parent / r["artifact"]).resolve(strict=True)
            cubin = (path.parent / r["cubin_artifact"]).resolve(strict=True)
            require(ptx.is_relative_to(scope) and cubin.is_relative_to(scope),
                    "image outside scope")
            matches.add((r["entry"], ptx, cubin))
    require(len(matches) == 2, "expected exactly two admitted F16 entries")
    pairs = {(ptx, cubin) for _, ptx, cubin in matches}
    require(len(pairs) == 1, "expected common admitted GLU image")
    ptx, cubin = pairs.pop()
    require(sha(ptx.read_bytes()) == PTX_SHA and sha(cubin.read_bytes()) == CUBIN_SHA,
            "admitted image hash mismatch")
    return cubin, typed_entries(ptx.read_text())


def export_source(repo, root, ref, typed):
    revision = run(["git", "rev-parse", ref + "^{commit}"], repo).decode().strip()
    paths = [KERNEL_DIR + "/" + h for h in HEADERS]
    if typed:
        paths.append(TYPED_SOURCE)
    hashes = {}
    for rel in paths:
        data = run(["git", "show", revision + ":" + rel], repo)
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        hashes[rel] = sha(data)
    return {"revision": revision, "sources_sha256": hashes}


def compile_image(root, source, name, flags, log):
    ptx = root / (name + ".ptx")
    cubin = root / (name + ".cubin")
    cmds = [
        ["nvcc", "-arch=sm_61", "--ptx", *flags, str(source), "-o", str(ptx)],
        ["ptxas", "-arch=sm_61", str(ptx), "-o", str(cubin)],
    ]
    for cmd in cmds:
        with log.open("a") as out:
            out.write(json.dumps(cmd) + "\n")
            out.flush()
            subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
    return ptx, cubin, {"commands": cmds, "ptx_sha256": sha(ptx.read_bytes()),
                        "cubin_sha256": sha(cubin.read_bytes())}


class Driver:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        self.ctx = P()
        self.device = I32()
        self.modules = []
        self.bind("cuInit", C.c_uint)
        self.bind("cuDeviceGet", C.POINTER(I32), I32)
        self.bind("cuDeviceGetAttribute", C.POINTER(I32), I32, I32)
        self.bind("cuDevicePrimaryCtxRetain", C.POINTER(P), I32)
        self.bind("cuDevicePrimaryCtxRelease_v2", I32)
        self.bind("cuCtxSetCurrent", P)
        self.bind("cuCtxSynchronize")
        self.bind("cuModuleLoad", C.POINTER(P), C.c_char_p)
        self.bind("cuModuleUnload", P)
        self.bind("cuModuleGetFunction", C.POINTER(P), P, C.c_char_p)
        self.bind("cuMemAlloc_v2", C.POINTER(U64), C.c_size_t)
        self.bind("cuMemFree_v2", U64)
        self.bind("cuMemcpyHtoD_v2", U64, P, C.c_size_t)
        self.bind("cuMemcpyDtoH_v2", P, U64, C.c_size_t)
        self.bind("cuMemsetD8_v2", U64, C.c_ubyte, C.c_size_t)
        self.bind("cuLaunchKernel", P, *([C.c_uint]*7), P,
                  C.POINTER(P), C.POINTER(P))
        self.call("cuInit", 0)
        self.call("cuDeviceGet", C.byref(self.device), 0)
        major, minor = I32(), I32()
        self.call("cuDeviceGetAttribute", C.byref(major), 75, self.device)
        self.call("cuDeviceGetAttribute", C.byref(minor), 76, self.device)
        require((major.value, minor.value) == (6, 1), "SM61 required")
        self.call("cuDevicePrimaryCtxRetain", C.byref(self.ctx), self.device)
        self.call("cuCtxSetCurrent", self.ctx)

    def bind(self, name, *types):
        f = getattr(self.lib, name)
        f.argtypes = types
        f.restype = I32

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        require(status == 0, f"{name} returned CUDA error {status}")

    def close(self):
        for module in reversed(self.modules):
            self.call("cuModuleUnload", module)
        self.call("cuCtxSetCurrent", None)
        self.call("cuDevicePrimaryCtxRelease_v2", self.device)

    def load(self, path, names):
        m = P()
        self.call("cuModuleLoad", C.byref(m), str(path).encode())
        self.modules.append(m)
        functions = {}
        for layout, name in names.items():
            f = P()
            self.call("cuModuleGetFunction", C.byref(f), m, name.encode())
            functions[layout] = f
        return functions

    def alloc(self, size):
        p = U64()
        self.call("cuMemAlloc_v2", C.byref(p), size)
        return p.value

    def copy_in(self, ptr, data):
        buf = C.create_string_buffer(data)
        self.call("cuMemcpyHtoD_v2", ptr, buf, len(data))

    def copy_out(self, ptr, size):
        buf = C.create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", buf, ptr, size)
        return buf.raw

    def evaluate(self, functions, layout, gate, up, k, batch, padded):
        size = batch * (padded // 128) * 144
        allocations = []
        try:
            for n in (len(gate), len(up), size + 2*GUARD):
                allocations.append(self.alloc(n))
            g, u, base = allocations
            out = base + GUARD
            self.copy_in(g, gate)
            self.copy_in(u, up)
            results = {}
            for variant, fs in zip(VARIANTS, functions):
                outputs = []
                for fill in (0xA5, 0x5A):
                    self.call("cuMemsetD8_v2", base, fill, size + 2*GUARD)
                    if variant.startswith(("D_", "E_")):
                        args = [U64(g), U64(u), U64(0), U64(out),
                                I64(k), I64(k), I64(padded), I32(batch), I32(0)]
                    else:
                        args = [U64(g), U64(u), U64(out), I32(k),
                                I32(padded), I32(batch), I32(0)]
                    ptrs = (P * len(args))(*(C.addressof(a) for a in args))
                    self.call("cuLaunchKernel", fs[layout], batch, padded//512, 1,
                              128, 1, 1, 0, None, ptrs, None)
                    self.call("cuCtxSynchronize")
                    data = self.copy_out(base, size + 2*GUARD)
                    guard = bytes([fill])*GUARD
                    require(data[:GUARD] == data[-GUARD:] == guard,
                            f"output guard corruption: {variant}")
                    outputs.append(data[GUARD:-GUARD])
                require(outputs[0] == outputs[1],
                        f"nondeterministic or unwritten output: {variant}")
                results[variant] = outputs[0]
            require(self.copy_out(g, len(gate)) == gate
                    and self.copy_out(u, len(up)) == up, "input changed")
            return results
        finally:
            for p in reversed(allocations):
                self.call("cuMemFree_v2", p)


def inputs(batch, k, pattern):
    rng = random.Random(0x126000 + 17*batch + k)
    gate, up = bytearray(), bytearray()
    for row in range(batch):
        for col in range(k):
            if pattern == "threshold":
                # Fixed scale anchor in every group, other activations near Q8 ties.
                # F16 neighbors around half-integer quantization thresholds.
                q = rng.randrange(0, 127)
                x = 1.0 if col % 32 == 0 else (q + 0.5)/127
                bits = struct.unpack("<H", struct.pack("<e", x))[0]
                if col % 32:
                    bits += rng.choice((-1, 0, 1))
                x = struct.unpack("<e", struct.pack("<H", bits))[0]
                a, b = 4.0, x * rng.choice((-1, 1))
            elif pattern == "zero" and (col//32 + row) % 7 == 0:
                a, b = 0.0, 1.0
            else:
                a, b = rng.uniform(-5, 5), rng.uniform(-3, 3)
            gate.extend(struct.pack("<e", a))
            up.extend(struct.pack("<e", b))
    return bytes(gate), bytes(up)


def diff(a, b, batch, k, padded, layout, pattern):
    require(len(a) == len(b) == batch*(padded//128)*144, "packed length mismatch")
    results = {kind: {"groups": 0, "different_groups": 0, "scale_words": 0,
                      "sum_words": 0, "q_values": 0, "max_q_delta": 0,
                      "first": None} for kind in ("data", "padding", "zero")}
    for plane in range(padded//128):
        for row in range(batch):
            offset = (plane*batch + row)*144
            for group in range(4):
                col = plane*128 + group*32
                kind = ("padding" if col >= k else "zero"
                        if pattern == "zero" and (col//32+row)%7 == 0 else "data")
                r = results[kind]
                r["groups"] += 1
                m = offset + 4*group
                q = offset + 16 + 32*group
                scale_size = 4 if layout == "d4" else 2
                sd = a[m:m+scale_size] != b[m:m+scale_size]
                ss = layout == "ds4" and a[m+2:m+4] != b[m+2:m+4]
                av = struct.unpack_from("<32b", a, q)
                bv = struct.unpack_from("<32b", b, q)
                delta = [abs(x-y) for x, y in zip(av, bv)]
                nd = sum(x != 0 for x in delta)
                r["scale_words"] += int(sd)
                r["sum_words"] += int(ss)
                r["q_values"] += nd
                r["max_q_delta"] = max(r["max_q_delta"], max(delta))
                if sd or ss or nd:
                    r["different_groups"] += 1
                    if r["first"] is None:
                        r["first"] = {"row": row, "column": col,
                                      "scale_a": a[m:m+scale_size].hex(),
                                      "scale_b": b[m:m+scale_size].hex(),
                                      "sum_a": a[m+2:m+4].hex() if layout=="ds4" else None,
                                      "sum_b": b[m+2:m+4].hex() if layout=="ds4" else None,
                                      "q_a": list(av), "q_b": list(bv)}
    require((a == b) == all(not r["different_groups"] for r in results.values()),
            "diff accounting incomplete")
    return {"exact": a == b, "regions": results}


def self_test():
    a = bytes(4*144)
    b = bytearray(a)
    b[0], b[2], b[16], b[2*144+16] = 1, 2, 255, 1
    d = diff(a, b, 1, 256, 512, "ds4", "ordinary")
    require(d["regions"]["data"]["scale_words"] == 1, "scale test")
    require(d["regions"]["data"]["sum_words"] == 1, "sum test")
    require(d["regions"]["data"]["q_values"] == 1, "signed q test")
    require(d["regions"]["padding"]["q_values"] == 1, "padding test")
    require(diff(a, a, 1, 256, 512, "d4", "ordinary")["exact"], "identity")
    require(inputs(17, 512, "threshold") == inputs(17, 512, "threshold"), "input determinism")
    synthetic = ".visible .entry dkr_gguf_glu_d4_f16(.param .u64 a,.param .u64 b,.param .u64 c,.param .u32 d,.param .u32 e,.param .u32 f,.param .u32 g) {}"
    require(entries(synthetic)["dkr_gguf_glu_d4_f16"] == [64]*3+[32]*4, "ABI test")
    print("DKR_R126_S3B2C4_SELF_TEST=PASS gpu=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.scope is not None and args.output is not None,
            "--scope and --output required")
    repo = Path(run(["git", "rev-parse", "--show-toplevel"]).decode().strip())
    scope = args.scope.resolve(strict=True)
    out = args.output.resolve()
    require(not out.is_relative_to(scope) and not scope.is_relative_to(out),
            "output must be separate from admitted scope")
    for tool in ("nvcc", "ptxas", "c++filt", "git"):
        require(shutil.which(tool), "missing executable: " + tool)
    a, names = admitted(scope)
    out.mkdir(parents=True, exist_ok=False)
    current = out / "typed"
    historical = out / "historical"
    report = {
        "schema": "DKR-R126-S3B2C4-MATH-ORACLE-V1",
        "scope": str(scope), "admitted": {"path": str(a), "sha256": CUBIN_SHA,
                                        "ptx_sha256": PTX_SHA},
        "nvcc": run(["nvcc", "--version"]).decode(),
        "ptxas": run(["ptxas", "--version"]).decode(),
        "typed": export_source(repo, current, CURRENT, True),
        "historical": export_source(repo, historical, HISTORICAL, False),
        "historical_binary_recovered": False, "model_attribution": False,
        "cases": [], "status": "INCOMPLETE",
    }
    log = out / "compile.log"
    images = [(a, names)]
    for variant, tree, source, flags, is_typed in (
        (VARIANTS[1], current, TYPED_SOURCE, FLAGS+["-DALLOW_LEGACY_BF16"], True),
        (VARIANTS[2], current, TYPED_SOURCE, FLAGS+["-DALLOW_LEGACY_BF16", "--use_fast_math"], True),
        (VARIANTS[3], historical, KERNEL_DIR+"/mmq_quantize.cu",
         FLAGS+["--expt-extended-lambda", "--use_fast_math"], False),
        (VARIANTS[4], historical, KERNEL_DIR+"/mmq_quantize.cu",
         FLAGS+["--expt-extended-lambda"], False),
    ):
        print("BUILD", variant, flush=True)
        ptx, cubin, info = compile_image(out, tree/source, variant, flags, log)
        symbols = (typed_entries if is_typed else historical_entries)(ptx.read_text())
        images.append((cubin, symbols))
        report[variant] = dict(info, entries=symbols)
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report, indent=2)+"\n")
    driver = Driver()
    try:
        functions = [driver.load(path, symbols) for path, symbols in images]
        for batch, k, layout, pattern in itertools.product(
                (17, 76), (512, 768), ("d4", "ds4"),
                ("ordinary", "threshold", "zero")):
            padded = (k+511)//512*512
            name = f"b{batch}-k{k}-{layout}-{pattern}"
            gate, up = inputs(batch, k, pattern)
            result = driver.evaluate(functions, layout, gate, up, k, batch, padded)
            row = {"case": name, "batch": batch, "k": k, "padded": padded,
                   "layout": layout, "pattern": pattern, "repeat_exact": True,
                   "gate_sha256": sha(gate), "up_sha256": sha(up),
                   "output_sha256": {v: sha(d) for v, d in result.items()},
                   "comparisons": {}}
            for i, j in PAIRS:
                label = VARIANTS[i] + "__" + VARIANTS[j]
                row["comparisons"][label] = diff(result[VARIANTS[i]], result[VARIANTS[j]],
                                                batch, k, padded, layout, pattern)
            report["cases"].append(row)
            report_path.write_text(json.dumps(report, indent=2)+"\n")
            print("CASE", name, json.dumps({
                label: {kind: d["different_groups"] for kind, d in c["regions"].items()}
                for label, c in row["comparisons"].items()}), flush=True)
    finally:
        driver.close()
    summary = {}
    for i, j in PAIRS:
        label = VARIANTS[i] + "__" + VARIANTS[j]
        summary[label] = {
            region: sum(c["comparisons"][label]["regions"][region]["different_groups"]
                        for c in report["cases"])
            for region in ("data", "padding", "zero")}
    report["summary"] = summary
    report["status"] = "COMPLETE"
    report_path.write_text(json.dumps(report, indent=2)+"\n")
    for label, counts in summary.items():
        print("SUMMARY", label, json.dumps(counts))
    baseline = summary[VARIANTS[0]+"__"+VARIANTS[1]]
    policy = summary[VARIANTS[1]+"__"+VARIANTS[2]]
    print("DKR_R126_S3B2C4_BASELINE_REPRODUCTION="+
          ("EXACT" if not any(baseline.values()) else "DIVERGENCE"))
    print("DKR_R126_S3B2C4_MATH_EFFECT="+
          ("OBSERVED" if any(policy.values()) else "NOT_OBSERVED"))
    print("REPORT=", report_path)
    print("DKR_R126_S3B2C4_ORACLE=COMPLETE cases=24 repeat_exact=true model_attribution=false")
    return 0 if not any(baseline.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
