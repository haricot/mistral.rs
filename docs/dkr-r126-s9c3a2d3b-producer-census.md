# S9C.3A.2D.3B — Capability producer census

Global lexical census over tracked workspace Rust and the pinned Candle tree,
bound to D.2 source fingerprints. Function signatures, bodies and dispatch
sinks are review candidates, not resolved call graphs. Every catalogue family
has a per-target exact profile ledger, including excluded families.

Reviewed adapter contracts: sampling (D.3A), router and small top-k (shared
names helper), argsort (shared init/compare/finish/gather helpers), large top-k
(shared iterative, CUB and cooperative helpers). The latter is a conservative
union of variants, not a requirement to execute all of them. Source blob
identities are pinned; changes require review. The oracle checks 215 semantic
cases and 226 distinct exact profile pairs per target. It is not a production
selector and does not execute Rust.

Other producers and dispatch candidates remain explicitly unreviewed. A
missing lexical candidate does not prove absence of a producer. No model
descriptor is declared complete, no profile dependency rules are emitted,
and no runtime, Cargo.lock, CUDA source or CI configuration is changed.
