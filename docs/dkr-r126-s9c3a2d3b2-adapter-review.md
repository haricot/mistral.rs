# S9C.3A.2D.3B.2 — Adapter semantic review, first grouped batch

Review four PLE/QSA exact identity domains and eight operation-only adapter
envelopes against the existing source master. Exact identities are enumerated
independently from reviewed Rust naming helpers. Operation envelopes include
all variants, not a proof of dtype/shape reachability. QSA floating activations
are restricted to F16/BF16 by the consumer guards; PLE also supports F32.

The cumulative ledger separates exact identity review, conservative operation
envelopes and residual identities for all 82 families. No lexical candidate
is promoted automatically. The 41 producer candidates and 217 dispatch
candidates are not asserted resolved. Attention, quantization and recurrence
families still need semantic review. No deployment rules, Rust producer
changes, compilation or native qualification are claimed.
