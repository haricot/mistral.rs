# S9C.3A.2C — Bound Master Catalogue & Model Scope

## Scope and limits

Reuse S9C.2E.0's Python exact-selection materializer and S9C.2E.1's
model-neutral Rust resolver. No new runtime selection policy, no SM-specific
Candle code, no new kernels, no change to 4096 active profiles / 512 active
manifests. The consolidated master stays offline. A descriptor is an explicit
producer declaration, not proof of actual model reachability.

The new orchestration tool fingerprints sorted complete manifest semantic rows,
relative manifest paths and raw manifest SHA256, plus target CC. All referenced
PTX and optional CUBIN digests are checked, including unselected images.
The descriptor must name this exact catalogue revision and target. The
existing Rust CLI gains --bound and rejects missing/stale revision or mixed
target CC. Legacy unbound inputs retain their old behavior. This is a trusted
offline content identity, not a signature; the CLI trusts the supplied index.
Use the orchestrator to recompute the index from the actual master.

The orchestrator independently computes a set fixed point from operation
requirements, exact optional implementation filters and profile dependency
edges. Production materialization requires the built Rust resolver and exact
equality with the oracle. Target, draft, auxiliary/adapter components and
request requirements are unioned. Partial or unresolved declarations fail.
No implicit dependencies are guessed.

Publication stages into a fresh root, filters shards without changing
profile rows, compares the complete selected set, checks the selected image
hashes and canonical scope receipt again, and rechecks the full master
revision before publishing. The master is not modified. The existing Rust
runtime/embedded admission remains authoritative for native ABI and receipt
verification. Scope receipts are content identities, not qualification
certificates. Do not switch a live process scope.

## Source acceptance (no compilation)

```bash
python3 tools/dkr_r126_s9c3a2c_scope.py --self-test
python3 tools/dkr_r126_s9c3a2c_scope.py --source-audit --source-root "$PWD" \
  --json-out "target/dkr-r126-static-closure/s9c3a2c-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S).json"
```

Source replay consolidates synthetic paired packages for all 4542 SM61 and
3835 SM80 profiles. Three explicit fixture scopes per target exercise full
operation filters, exact identities, dependency cycles and target/draft/request
union. Two partitions together cover every master identity while individually
respecting the active bounds. Whole-master SM61 selection must fail. Stale
revision, wrong target, partial descriptors, unresolved facts, missing
operations/implementations, malformed dependency owners, logical overflow,
wrong resolver output and drift in an unselected profile are rejected.
These partitions are not real model descriptors. Native resolver execution is
not required for this source gate.

## Deferred native / CPU gate

```bash
cargo test --locked -p mistralrs-kernel-runtime --bin dkr_model_scope_resolve
cargo test --locked -p mistralrs-kernel-runtime dkr_model_scope
cargo build --locked -p mistralrs-kernel-runtime --bin dkr_model_scope_resolve
python3 tools/dkr_r126_s9c3a2c_scope.py --source-audit \
  --resolver target/debug/dkr_model_scope_resolve
```

With a built resolver and an actual consolidated master, use
`--master-root MASTER_SM_DIR --cc CC --inventory-out inventory.json`
to export the bound revision. Supply a descriptor and dependencies derived
from model/weight/request metadata and call the same tool with
`--master-root MASTER_SM_DIR --cc CC --descriptor descriptor.json
--dependencies dependencies.json --resolver PATH --materialize ACTIVE_DIR
--json-out report.json`. Runtime admission is still required. Do not use
synthetic output for deployment.

## Remaining work

The loader's earlier configuration-only capability API is partial; this
change does not populate real model requirements or establish actual dependency
coverage. Before claiming model fit, source/loader producers must enumerate
checkpoint quantization, attention/cache/state geometry, adapters, request
policy, staged operation edges and all reachable paths. Real Qwen/LFM3/MoE
descriptors, their dependency evidence and cumulative coverage remain open.
Neither the fixture union nor a producer's declared_complete flag proves
real model reachability. Native compilation/linkage and numerical/GPU tests
remain deferred.
