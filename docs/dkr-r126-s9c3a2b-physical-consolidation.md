# S9C.3A.2B — Physical Shard Consolidation

## Contract

The S9C.3A.2A source inventory is the baseline: SM61 4542 profiles, 574 physical
manifests, projected 191; SM80 3835 profiles, 549 physical manifests, projected
166. No logical profile may disappear or change. No CUDA source, ABI, runtime
limit or model-scope resolution is changed here.

The offline layout transform preserves existing shards and unmerged V1
manifest bytes. It merges only V1 manifests from the same family with identical
relative artifact names and verified SHA256 plus byte equality for PTX and
optional CUBIN. MoE compiler variants are isolated. It enforces 64 profiles
per shard, 256 KiB manifest including pairing allowance, 32 MiB artifacts,
and 512 physical manifests in the result. The full SM61 master is not an
active catalogue (4542 > 4096).

The raw staging tree is never rewritten by consolidation. The destination
must be fresh and disjoint. Only manifests and their referenced artifacts
are copied: compiler caches, stamps and qualification receipts are not
carried over. Active scope inputs are refused. V1-to-shard module fingerprints
change; regenerate qualification evidence rather than reusing old receipts.

## Source-only acceptance

```bash
python3 tools/dkr_r126_s9c3a2b_consolidate.py --self-test
python3 tools/dkr_r126_s9c3a2b_consolidate.py --source-audit --source-root "$PWD" \
  --json-out "target/dkr-r126-static-closure/s9c3a2b-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S).json"
```

The source replay materializes all source-plan rows using explicitly synthetic
bytes, tests PTX-only and paired layouts, and re-consolidates them into fresh
roots to establish idempotence. Expected physical savings are 383 per target.
This does not validate executable PTX, CUBIN, linkage, numerical parity or
model coverage.

## Deferred native integration

The existing Cudaforge builder gains an explicit `--consolidate-to DIR`
option. The old `--output DIR` remains the raw staging/cache root. Do not
combine it with `--family`. Following production (and optional CUBIN pairing),
Rust verifies all physical manifests individually with VerifiedKernel, invokes
the Python offline packager into a private staging directory, re-verifies all
rows and publishes only on exact equality. No active catalogue discovery is
used for the oversized master. The output is DIR/smCC. Use a fresh output
location; do not run concurrent publishers for that location.

Standalone Python `--input RAW_SM_DIR --output NEW_SM_DIR --cc CC` is a
layout-only tool; it checks hashes and rows but does not replace the Rust
native validation boundary.

Deferred Rust fixture (synthetic PTX and ELF header, no kernel execution):
```bash
cargo test --locked -p mistralrs-kernel-runtime --features builder-cudaforge \
  --bin dkr_package_builder consolidation_tests
```

Native campaign: invoke the existing builder with `--output RAW_ROOT
--consolidate-to MASTER_ROOT --cc 61 --cubin` (repeat SM80 when appropriate).
Do not execute the full campaign during this source tranche. A successful
layout transform alone does not establish full native inventory completeness,
linkage or active model scope fit. S9C.3A.2C handles model selections.
