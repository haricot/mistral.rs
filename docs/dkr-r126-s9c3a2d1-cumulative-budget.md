# S9C.3A.2D.1 — Cumulative Budget & Coverage Audit

The source audit reruns the cumulative typed FFI closure and registered source
plans (S9C.3A.2A) once, supplies the same in-process inventory to S9C.3A.2C,
and independently replays consolidation (S9C.3A.2B) in both PTX-only and
paired synthetic modes. It checks exact source identity and semantic row
equality, per-family savings, physical bounds and repeat consolidation.
Only synthetic artifact hash/pairing fields are excluded from source-row
comparison. The paired master revision must match the one used for scope
materialization; every fixture selection is reconciled by exact identity.

The report contains 82 family rows per architecture, including explicitly
excluded families, source/planner SHA256, planned compile-input counts
(not verified native image counts), operations, profile counts, before/after
manifests, savings and fixture identity coverage. Limits come from Rust and
are pinned against the current contract. Early architecture exclusions are
independently parsed from the Cudaforge builder. Neither SM61-only GGUF source
packages nor SM80+ Marlin/routed WMMA exclusions are silently treated as
supported on other targets.

| Target | Planned families | Excluded | Logical | Before | After | Savings | Largest fixture |
|---|---:|---:|---:|---:|---:|---:|---:|
| SM61 | 80 | 2 | 4542 | 574 | 191 | 383 | 2272 |
| SM80 | 74 | 8 | 3835 | 549 | 166 | 383 | 1919 |

The table is the pinned acceptance baseline from earlier source gates.
SM61's full master exceeds the active logical budget by 446; do not admit
it directly. Physical headroom is 321 / 346. Three fixture scopes per target
cover all planned identities in union, not the reachable paths of real models.
The two residual vendor APIs cudaProfilerStart/cudaProfilerStop are still
pending link qualification; zero custom residual source candidates is not
proof that native linking or all dispatch consumers are closed.

## Source acceptance

```bash
python3 tools/dkr_r126_s9c3a2d1_audit.py --self-test
python3 tools/dkr_r126_s9c3a2d1_audit.py --source-root "$PWD" \
  --json-out "target/dkr-r126-static-closure/s9c3a2d1-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S).json"
```

The self-test rejects six invalid coverage cases. The cumulative audit
requires tracked sources to be clean except the fingerprinted root Cargo.lock.
It regenerates evidence at one source HEAD instead of trusting old JSON
reports. No compiler, native resolver, GPU, CI or external checkpoint required.

## Next gate

D.2 must inventory actual consumers and explicit staged operation dependencies.
D.3 must derive real model requirements from weight/config/request capabilities.
D.4 must reconcile those against the full source inventory, including unsupported
paths. D.5 prepares grouped native compilation/linkage. Do not equate fixture
coverage, declarations of producer completeness or offline master counts with
actual model reachability, native image identity or numerical/graph qualification.
