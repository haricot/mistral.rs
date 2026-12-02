#!/usr/bin/env python3
"""Build-time math-policy receipt validation and exact image projection.

This is build metadata, not a signature or a new runtime ABI. A missing
receipt is never inferred from filenames, current source, or existing PTX.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

FILENAME = "dkr-math-policy.json"
SCHEMA = "DKR-CUDA-MATH-POLICY-V1"
MAX_BYTES = 16 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")
FIELDS = {"fast_math", "fmad", "ftz", "prec_div", "prec_sqrt"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate JSON key: " + key)
        obj[key] = value
    return obj


def encoded(receipt):
    return (json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def image_pairs(rows):
    pairs = set()
    for row in rows:
        a, b = row.get("sha256"), row.get("cubin_sha256")
        require(isinstance(a, str) and HEX.fullmatch(a)
                and isinstance(b, str) and HEX.fullmatch(b),
                "policy receipt requires paired canonical image hashes")
        pairs.add((a, b))
    return pairs


def validate(receipt, expected, cc):
    require(isinstance(receipt, dict)
            and set(receipt) == {"schema", "target_cc", "producer", "images"},
            "invalid receipt fields")
    require(receipt["schema"] == SCHEMA and receipt["producer"] == "cudaforge"
            and type(receipt["target_cc"]) is int and receipt["target_cc"] == cc,
            "receipt schema, producer or target mismatch")
    require(isinstance(receipt["images"], list)
            and 0 < len(receipt["images"]) <= 16384, "invalid image count")
    pairs = {}
    per_ptx = {}
    for row in receipt["images"]:
        require(isinstance(row, dict)
                and set(row) == {"ptx_sha256", "cubin_sha256", "math_policy"},
                "unknown image metadata fields")
        a, b = row["ptx_sha256"], row["cubin_sha256"]
        require(isinstance(a, str) and HEX.fullmatch(a)
                and isinstance(b, str) and HEX.fullmatch(b), "bad digest")
        key = (a, b)
        require(key not in pairs, "duplicate image pair")
        policy = row["math_policy"]
        require(isinstance(policy, dict) and set(policy) == FIELDS
                and all(type(v) is bool for v in policy.values()),
                "invalid explicit math flags")
        fast = policy["fast_math"]
        require(policy == dict(fast_math=fast, fmad=True, ftz=fast,
                               prec_div=not fast, prec_sqrt=not fast),
                "unsupported or inconsistent math policy")
        require(a not in per_ptx or per_ptx[a] == policy,
                "conflicting math policy for same PTX")
        per_ptx[a] = policy
        pairs[key] = row
    require(set(pairs) == expected, "receipt image coverage mismatch")
    return pairs


def load(root, rows, cc):
    path = root / FILENAME
    if not path.exists() and not path.is_symlink():
        return None
    require(path.is_file() and not path.is_symlink(), "invalid receipt file")
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, "receipt too large")
    doc = json.loads(raw, object_pairs_hook=unique)
    validate(doc, image_pairs(rows), cc)
    return doc


def project(doc, source_rows, selected_rows, cc, exact=False):
    pairs = validate(doc, image_pairs(source_rows), cc)
    requested = image_pairs(selected_rows)
    require(bool(requested) and requested <= pairs.keys(), "missing selected policy")
    require(not exact or requested == set(pairs), "consolidation lost image metadata")
    result = dict(schema=SCHEMA, target_cc=cc, producer="cudaforge",
                  images=[pairs[k] for k in sorted(requested)])
    validate(result, requested, cc)
    return result


def verify_files(root, records):
    seen = {}
    for manifest, row in records.values():
        for artifact, key in (("artifact", "sha256"), ("cubin_artifact", "cubin_sha256")):
            name = row[artifact]
            path = manifest.parent / name
            expected = row[key]
            if path in seen:
                require(seen[path] == expected, "conflicting image hashes")
                continue
            require(path.is_file() and not path.is_symlink(), "invalid image file")
            with path.open("rb") as file:
                data = file.read(32*1024*1024 + 1)
            require(len(data) <= 32*1024*1024 and digest(data) == expected,
                    "image bytes differ: " + str(path.relative_to(root)))
            seen[path] = expected


def self_test():
    from copy import deepcopy
    rows = [{"sha256": "1"*64, "cubin_sha256": "2"*64},
            {"sha256": "3"*64, "cubin_sha256": "4"*64}]
    doc = dict(schema=SCHEMA, target_cc=61, producer="cudaforge", images=[
        dict(ptx_sha256=r["sha256"], cubin_sha256=r["cubin_sha256"],
             math_policy=dict(fast_math=fast, fmad=True, ftz=fast,
                              prec_div=not fast, prec_sqrt=not fast))
        for r, fast in zip(rows, (False, True))])
    assert len(validate(doc, image_pairs(rows), 61)) == 2
    assert len(project(doc, rows, rows[:1], 61)["images"]) == 1
    assert project(doc, rows, rows, 61, True) == doc
    bad = []
    for field, value in (("target_cc", 80), ("schema", "bad"), ("producer", "unknown")):
        d = deepcopy(doc); d[field] = value; bad.append(d)
    d = deepcopy(doc); d["images"].pop(); bad.append(d)
    d = deepcopy(doc); d["images"].append(d["images"][0]); bad.append(d)
    d = deepcopy(doc); d["images"][0]["math_policy"]["ftz"] = True; bad.append(d)
    d = deepcopy(doc); d["images"][0]["math_policy"]["fmad"] = 1; bad.append(d)
    d = deepcopy(doc); d["images"][0]["cubin_sha256"] = "9"*64; bad.append(d)
    for d in bad:
        try:
            validate(d, image_pairs(rows), 61)
        except ValueError:
            continue
        raise AssertionError("invalid receipt accepted")
    try:
        project(doc, rows, rows[:1], 61, True)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete exact projection accepted")
    print("DKR_R126_MATH_POLICY_SELF_TEST=PASS negative_cases=9")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--project-to", type=Path)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.root is None:
        parser.error("--root required")
    from dkr_r126_model_catalog_scope import inventory
    root, records, _ = inventory(args.root)
    rows = [r for _, r in records.values()]
    ccs = {r["target_cc"] for r in rows}
    require(len(ccs) == 1, "mixed targets")
    cc = ccs.pop()
    doc = load(root, rows, cc)
    require(doc is not None, "math policy not recorded; rebuild required")
    verify_files(root, records)
    if args.project_to:
        dst, selected, _ = inventory(args.project_to)
        require(root != dst and not root.is_relative_to(dst)
                and not dst.is_relative_to(root), "overlapping catalogue roots")
        result = project(doc, rows, [r for _, r in selected.values()], cc, args.exact)
        verify_files(dst, selected)
        path = dst / FILENAME
        with path.open("xb") as file:
            file.write(encoded(result))
        doc = result
    counts = {str(fast).lower(): sum(r["math_policy"]["fast_math"] == fast
                                    for r in doc["images"]) for fast in (False, True)}
    print("DKR_R126_MATH_POLICY=VERIFIED target_cc=%d images=%d strict=%d fast=%d receipt_sha256=%s"
          % (cc, len(doc["images"]), counts["false"], counts["true"], digest(encoded(doc))))


if __name__ == "__main__":
    main()
