# S9C.3A.2D.2 — Consumer & Dependency Inventory

## Source boundary

Recompute D.1 at the current Mistral.rs HEAD (82 registered families).
Inventory tracked Rust files in every workspace member and the pinned
haricot/candle revision, including candle-core, candle-nn, candle-kernels,
candle-flash-attn-v3, candle-metal-kernels and dkr-kernel-registry when present.
All five pinned workspace dependencies must agree. Candle is read from the
committed Git tree at the revision in Cargo.toml, not the current contents
of its checkout. No Cargo invocation, network fetch, CUDA build or GPU call.
The root Cargo.lock is fingerprinted as in earlier source gates; this does not
prove Cargo metadata or actual dependency resolution.

The default lookup searches sibling checkouts, CARGO_HOME/git/checkouts/candle-*
and CARGO_HOME/git/db/candle-* for the exact commit object. An explicit
--candle-root PATH can point to a local checkout or bare Git object store.
If the pin is absent, fail rather than substitute another Candle revision.

## Evidence classes

* Exact operation literals and simple namespace-anchored Rust format templates
  are reconciled against the union of operation IDs in the source plans.
  A template match is a possible ID, not a resolved dtype/shape specialization.
* Typed request, cache, preparation, prevalidation, cooperative, image loading,
  scope and DKR-named API references are collected with path, line, enclosing
  function and syntactic cfg context.
* Legacy Candle native function lookup APIs are included as separate review
  candidates, not assumed to be typed master profiles.
* Explicit #[path] module declarations, simple use aliases, qualified calls,
  same-file and simple imported name references form candidate caller/callee
  edges. Generic calls with turbofish are also inventoried. Names may be
  ambiguous; lexical aliases are not Rust compiler name resolution.
* Multiple operations in one function are co-occurrence evidence only. They
  may be alternative dispatches or actual stages. Dynamic dispatch, unmatched
  operation-like strings and unresolved calls remain visible.
* Each architecture's 82 family ledger records matched and unresolved
  operations; exact path/line evidence and source-set SHA256 are in the report.

No ProfileDependency deployment rules are emitted by this tranche. Unmatched
operations must be investigated, not dropped. Even exact string matches can
come from tests, definitions or unreachable branches. D.2 is a conservative
source inventory, not a complete call graph or reachability proof. Macro
expansion, trait/method resolution, grouped/glob imports, dynamic construction,
configuration and source-to-native consumer coverage require further review.
The Candle legacy/native catalogue is not silently equated with the Mistral.rs
typed catalogue. The two need explicit mapping and qualification.

## Commands

```bash
python3 tools/dkr_r126_s9c3a2d2_consumers.py --self-test
python3 tools/dkr_r126_s9c3a2d2_consumers.py --source-root "$PWD" \
  --json-out "target/dkr-r126-static-closure/s9c3a2d2-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S).json"
```

The self-test checks comment removal, operation templates, unmatched strings,
cfg context, explicit module path and use alias, candidate calls, and dynamic
request sinks. Counts for real sources are not pinned until the first replay.
The final marker is INVENTORY_COMPLETE, not reachability closure.

## Follow-on

Review candidate edges and dynamic ID builders against implementation code
and existing typed family oracles. Only emit explicit dependencies justified
by mandatory execution stages, not co-occurrence or lexical resemblance.
Resolve or retain all variants when facts are unknown. D.3 model descriptor
requirements and D.4 reachability must remain blocked for unresolved coverage.
Native linkage, runtime/embedded admission, numerical and GPU tests are
still deferred.
