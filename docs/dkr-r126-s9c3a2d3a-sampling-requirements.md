# S9C.3A.2D.3A — Sampling capability producer pilot

D.2 remains lexical evidence, not a call graph. D.3A reviews the existing
`dkr_sampling_requirements` producer in `sampling_dynamic.rs` against its
selector and launch routes. The reviewed source blob is pinned; edits require
another review. The independent Python oracle enumerates 35 valid route/dtype
combinations and all 32 exact operation/implementation pairs. Top1 and
categorical include both stages; ranked, DFlash selection and rejection cover
only their own adapter, not upstream preparation.

No new dispatch policy or deployment descriptor is introduced. Existing Rust
producer remains authoritative. The audit checks exact identities against both
source-planned masters, and compares unresolved operation sets from D.2.
It never infers reachability from a literal or declares a model complete.
The existing Rust producer tests and real dispatch remain to be executed in
the grouped qualification. No Cargo/CUDA build, lockfile change or workflow
is requested here.

Next: review additional producer adapters, request-policy reachability,
component metadata (target/draft/encoder), dynamic calls, and profile
dependencies before binding a declared-complete descriptor to a master.
