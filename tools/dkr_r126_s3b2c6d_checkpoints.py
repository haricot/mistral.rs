#!/usr/bin/env python3
"""Opt-in LFM3 checkpoint instrumentation for isolated diagnostic worktrees."""
import argparse
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import tempfile

PATH = "mistralrs-core/src/models/lfm3.rs"
BLOB = "5729284bdcb415d8e272f3e10b0c3dd81574bd8c"
REVISIONS = {
    "c796899adb78006173452223549bfbf8e927d1ed",
    "556dca9fa4e31ec80b77c642ded8c03a76d690e1",
    "25b4bd139e1e3488fbeb4f81e6aca206e1e36766",
}
HELPER = r'''
// Diagnostic only. Canonical little-endian F32 words, not native storage bytes.
fn dkr_checkpoint(label: &str, t: &Tensor) -> Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let Some(dir) = std::env::var_os("DKR_LFM3_CHECKPOINT_DIR") else {
        return Ok(());
    };
    let id = NEXT.fetch_add(1, Ordering::SeqCst);
    let values = t.to_dtype(candle_core::DType::F32)?
        .flatten_all()?.to_vec1::<f32>()?;
    let path = std::path::Path::new(&dir).join(format!("{id:08}.bin"));
    let file = std::fs::OpenOptions::new().write(true).create_new(true)
        .open(path).map_err(candle_core::Error::wrap)?;
    let mut out = std::io::BufWriter::new(file);
    for value in values {
        out.write_all(&value.to_bits().to_le_bytes()).map_err(candle_core::Error::wrap)?;
    }
    out.flush().map_err(candle_core::Error::wrap)?;
    eprintln!("DKR_LFM3_CHECKPOINT {} {} {:?} {:?}", id, label, t.dtype(), t.dims());
    Ok(())
}
'''
PATCHES = [
    ("let mut x = input_embeds;", 'let mut x = input_embeds;\n        dkr_checkpoint("embedding", &x)?;\n        dkr_checkpoint("input_ids", input_ids)?;'),
    ("x = self.mapper.map(x, layer_idx)?;", 'x = self.mapper.map(x, layer_idx)?;\n            dkr_checkpoint(&format!("layer.{layer_idx}.input"), &x)?;'),
    ("let projected = self.in_proj.forward(x)?;", 'let projected = self.in_proj.forward(x)?;\n        dkr_checkpoint("conv.projected", &projected)?;'),
    ("self.out_proj.forward(&output)", 'dkr_checkpoint("conv.output", &output)?;\n        dkr_checkpoint("conv.state_out", conv_state)?;\n        self.out_proj.forward(&output)'),
    ("let normalized = self.operator_norm.forward(x)?;\n        let conv_out", 'let normalized = self.operator_norm.forward(x)?;\n        dkr_checkpoint("conv.norm", &normalized)?;\n        dkr_checkpoint("conv.state_in", conv_state)?;\n        let conv_out'),
    ("let attn_out = attn.forward(\n            &self.operator_norm.forward(x)?,", 'let normalized = self.operator_norm.forward(x)?;\n        dkr_checkpoint("attention.norm", &normalized)?;\n        let attn_out = attn.forward(\n            &normalized,'),
    ("let (q, k, v) = self.qkv(x, rope_positions)?;", 'let (q, k, v) = self.qkv(x, rope_positions)?;\n        dkr_checkpoint("attention.q", &q)?;\n        dkr_checkpoint("attention.k", &k)?;\n        dkr_checkpoint("attention.v", &v)?;'),
    ("let ffn_out = self.feed_forward.forward(&normed)?;", 'dkr_checkpoint("operator.output", operator)?;\n        dkr_checkpoint("residual", &x)?;\n        dkr_checkpoint("ffn.norm", &normed)?;\n        let ffn_out = self.feed_forward.forward(&normed)?;\n        dkr_checkpoint("ffn.output", &ffn_out)?;'),
    ("            }\n        }\n\n        let x = x.to_device(&self.device)?;\n        let x = self.embedding_norm.forward(&x)?;", '            }\n            dkr_checkpoint(&format!("layer.{layer_idx}.output"), &x)?;\n        }\n\n        let x = x.to_device(&self.device)?;\n        let x = self.embedding_norm.forward(&x)?;\n        dkr_checkpoint("final.norm", &x)?;'),
    ("ctx.lm_head(&*self.lm_head, hidden)", 'let logits = ctx.lm_head(&*self.lm_head, hidden)?;\n        dkr_checkpoint("logits", &logits)?;\n        Ok(logits)'),
]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

def instrument(source):
    for old, new in PATCHES:
        require(source.count(old) == 1, "anchor not unique: " + old)
        source = source.replace(old, new, 1)
    return source + HELPER

def apply(root):
    require(git(root, "rev-parse", "HEAD") in REVISIONS, "unsupported revision")
    require(not git(root, "status", "--porcelain", "--untracked-files=no"), "dirty worktree")
    require(git(root, "hash-object", PATH) == BLOB, "unexpected source blob")
    p = root / PATH
    p.write_text(instrument(p.read_text()))
    print("DKR_R126_S3B2C6D_CHECKPOINT_PATCH=PASS")

def records(directory, log):
    rows = []
    for line in log.read_text().splitlines():
        if not line.startswith("DKR_LFM3_CHECKPOINT "):
            continue
        _, idx, label, dtype, dims = line.split(" ", 4)
        require(int(idx) == len(rows), "nonsequential checkpoint stream")
        shape = json.loads(dims)
        raw = (directory / f"{int(idx):08}.bin").read_bytes()
        require(len(raw) == 4 * math.prod(shape), "invalid tensor length")
        rows.append((label, dtype, shape, raw))
    require(rows and len(list(directory.glob("*.bin"))) == len(rows), "missing or extra checkpoints")
    return rows

def compare(a, b):
    require(len(a) == len(b), "checkpoint count mismatch")
    results = []
    for i, (x, y) in enumerate(zip(a, b)):
        require(x[:3] == y[:3], f"checkpoint identity mismatch at {i}")
        av = struct.iter_unpack("<f", x[3])
        bv = struct.iter_unpack("<f", y[3])
        n = len(x[3]) // 4
        require(n > 0, "empty tensor")
        max_abs = sum_sq = 0.0
        changed = 0
        for (u,), (v,) in zip(av, bv):
            require(math.isfinite(u) and math.isfinite(v), "nonfinite tensor")
            d = abs(u-v)
            max_abs = max(max_abs, d)
            sum_sq += d*d
            changed += u != v
        results.append(dict(index=i, label=x[0], dtype=x[1], shape=x[2],
                            exact=x[3]==y[3], changed=changed, max_abs=max_abs,
                            rmse=math.sqrt(sum_sq/n),
                            sha_a=hashlib.sha256(x[3]).hexdigest(),
                            sha_b=hashlib.sha256(y[3]).hexdigest()))
    return dict(first_difference=next((r for r in results if not r["exact"]), None),
                checkpoints=results, attribution_qualified=False,
                significant_threshold_qualified=False)

def self_test():
    a = [("x", "F16", [1], struct.pack("<f", 1))]
    b = [("x", "F16", [1], struct.pack("<f", 1.5))]
    require(compare(a,a)["first_difference"] is None, "exact test")
    require(compare(a,b)["first_difference"]["max_abs"] == .5, "difference test")
    for bad in [[], [("y", *b[0][1:])]]:
        try:
            compare(a,bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid alignment accepted")
    print("DKR_R126_S3B2C6D_CHECKPOINT_SELF_TEST=PASS")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--apply", type=pathlib.Path)
    p.add_argument("--compare", nargs=4, type=pathlib.Path, metavar=("DIR_A","LOG_A","DIR_B","LOG_B"))
    p.add_argument("--output", type=pathlib.Path)
    a = p.parse_args()
    require(sum(bool(v) for v in (a.self_test,a.apply,a.compare)) == 1, "select one mode")
    if a.self_test:
        self_test()
    elif a.apply:
        apply(a.apply)
    else:
        require(a.output is not None, "output required")
        d1,l1,d2,l2 = a.compare
        report = compare(records(d1,l1), records(d2,l2))
        with a.output.open("x") as f:
            json.dump(report,f,indent=2)
        print("DKR_R126_S3B2C6D_CHECKPOINT_COMPARE=COMPLETE", report["first_difference"])

if __name__ == "__main__":
    main()
