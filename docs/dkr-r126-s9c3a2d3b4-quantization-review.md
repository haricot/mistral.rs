# S9C.3A.2D.3B.4 — Quantization, MMQ, MMVQ and MoE adapter review

The source audit checks exact identity domains of the typed quantization
helper, embedding gather/pack, mapped memory, and quant MoE. Marlin has
132 GEMM tile/dtype identities plus 12 repack identities on SM80, and no
profiles on SM61. MXFP8 WMMA is excluded on SM61. AFQ qmm profiles are
retained as residual: the reviewed CUDA adapter invokes qmv but not qmm.

The GGUF operation envelopes independently enumerate formats, batch/tile
tiers, bounds, staged variants, and architecture exclusions. They retain
all planned implementations; count checks alone do not prove ABI,
geometry, or model reachability. Dense, routed, FP4 and FP8 envelopes
are likewise conservative. Encoder alternatives are adapter-local evidence,
not executable dependency rules. In particular compact MMQ metadata
ownership and shared scratch must be handled at the model/request layer.

The cumulative ledger reconciles all 82 families and retains every
unreviewed identity. Reviewed source blobs are pinned. No runtime, Rust
producer, CUDA, lockfile or CI configuration changes. No compilation or
real-model closure is claimed.

## Source pin correction

The quant MoE adapter pin was transcribed with two hexadecimal characters
missing. All 25 pins were compared against the immutable Git tree of
99c1bdd0; only this pin differed. Validate full SHA-1 syntax in the self-test
and reject source drift before running the cumulative inventories. No
identity, envelope, or architecture contract has been relaxed.
