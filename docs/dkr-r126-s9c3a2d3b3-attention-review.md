# S9C.3A.2D.3B.3 — Attention and KV cache adapter review

Sixteen catalogue families are reconciled against source-reviewed adapters.
FlashInfer decode/merge identities, block geometry and shared bytes are
checked against an independent finite search of the reviewed Rust geometry
policy. The 216 geometry candidates per target are partitioned into eligible
and quarantined candidates. Partition decode profiles are paired with exact
dtype/head merge identities as adapter-local evidence, not deployment rules.

Fourteen other families receive conservative operation envelopes, retaining
all planned implementations. The paged v2 merge is shared with FP8 v2 and
non-sink paged-options routes; it must not be inferred to belong to those
producer families. Attention-prep includes rotary consumers in quant and
GDN normalization. These envelopes do not prove dtype/shape reachability.

The cumulative ledger reconciles all 82 families and retains every residual
identity. The reviewed source blobs are pinned. No Rust producer, runtime,
CUDA, lockfile or CI configuration is changed. No actual model descriptor,
dependency rules, native execution or complete model coverage is claimed.

## Safe2 baseline correction

S9B4D5 supersedes S9B4D3's 139 eligible SM61 geometries. The current
adapter and builder use safe2: SM61 has 215 eligible / 1 quarantined,
SM80 has 209 eligible / 7 quarantined. Decode counts are 1720 and 1672,
respectively; both retain 12 merge identities. The self-test pins these
counts and the SM61 quarantine identity. The independent geometry oracle
and exact master reconciliation are unchanged.
