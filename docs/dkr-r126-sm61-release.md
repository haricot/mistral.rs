# DKR R1.26 SM61 — bounded qualification publication

Date: 2026-12-05. Status: SEALED_BOUNDED (not production promotion).
Qualified source: `2bd806f26c189450b5fcb5c9ccce1f8369ab9fc5`.
Candle and dkr-kernel-registry pin: `d40ac1b4d69a209d08f76c5b5bd4e267ec63b4f0`.

## Public evidence projection (local paths omitted)

This is a human-readable projection of the locally validated 6E receipt, not a replacement for the original receipt or a distribution of the CUDA binaries.

| Item | SHA-256 or identity |
|---|---|
| Scope ID | 3590a3919e92aedf1bf251c3932c77a6c9b6607d4516ede50e0f057bf2d139b8 |
| Scope receipt | c52b082c419c48a96d94653da337504f8e25de78be3d9523c1c67bfcadfbc0e7 |
| MathPolicy | b8213f9000b2393c72a3fde6dd96a7d61dd3de3664fbb8be205fb74a4338c9c6 |
| Candidate | 8252d6f125fd0eb1330312fe6f87969fae7f575da734e87057a46ecf70c91709 |
| Embedded qualification | b01b7b020f8d337ece8e2aa3be61697e046a022ef396ef2f72af80390ba971fb |
| Native receipt | 24588d2c0ee84f3970fea232088e8499a77aaa43f043a62cba54810af6c54a19 |
| GGUF | 3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4 |
| Runtime 6C | d1cb3a3c2d35a7acc5e850a62cfe8e60a2080e8958cfa185cce673af93ad8932 |
| Replay 6D.2B | fc0ef1d1523f4f5bf86fb95c7a9219d1c5833b3eb468632576fe178965b288dc |
| Screen 6D.3A | a3e2b7a296d49a216b07001817cb455290db8a9db5b9bf893a2b8321f1f37359 |
| Performance 6D.3B | 31d32b02ec409950b42d912ed42a33d71afd67836e9a65b7825f19fb01291a0e |
| Retained model executable | e99ee932877ceffd3442e22570fc5b2a9540a8b46b0ca9b1d92401fdceb51b2a |
| Retained model output | e410cdfcb9acf402a37bf2060cdf2c493c84be2f72fc5f3f949c2cc228300f7f |
| Retained trace | c05df3f4107451d66ec626d7530225dd0f310d4815cf7e6a040666a5a112e019 |

2891 profiles, 143 PTX/CUBIN pairs; 142 OPERATOR_EVIDENCE, 2729 PROVENANCE_ONLY, 16 REVIEW_REQUIRED, 4 HISTORICAL_EXCEPTION. Variant A retained; MMQ/MMVQ encoders use fast_math=false, fmad=true, ftz=false, prec_div=true, prec_sqrt=true. No policy changes.

LFM3-1.7B Q4_K_M contiguous, GTX 1080 Max-Q SM61, driver 580.196.07: exact current PTX/CUBIN and repeat parity. Median short prefill/decode 850/96.39 tok/s; medium 1727.27/91.08 tok/s. Historical parity failed and attribution remains unresolved; waived only for bounded seal. No universal dtype, paged, recurrent-state, formal error bound or performance regression qualification. No production promotion.

## Reproduction

Use the qualified source and exact pinned Candle dependency. Preserve the original local evidence and catalogue. Run tools/dkr_r126_s3b2c6e_release_seal.py --self-test, then use --help for the required scope, candidate, receipt, native-receipt, gguf, historical, previous, runtime, replay, screen, performance and output arguments. Verify release.sha256 in the resulting directory. This is a local evidence replay, not a clean-room artifact build. The runtime model example uses feature dkr-r126-native-qualification, offline locked Cargo, and the original embedded typed/native catalogue and qualification receipt. See tools/dkr_r126_s3b2c6c_runtime_model.py for exact environment and build commands. No CUDA rebuild is required for 6E.

## Upstream readiness snapshot

Compared on 2026-12-05 before this documentation commit:

| Repository | Qualified head | Upstream head | Ahead / behind |
|---|---|---|---|
| Mistral.rs | 2bd806f26c189450b5fcb5c9ccce1f8369ab9fc5 | EricLBuehler/master 3de766de0d2742f8362eef532d76f2be354bf9aa | 729 / 6 |
| Candle | d40ac1b4d69a209d08f76c5b5bd4e267ec63b4f0 | huggingface/main 27c71477232e245c413d7f8d8ce8d466d97fe5a5 | 141 / 5 |

Merge bases: Mistral.rs 095991a7d680a6994e6f1554156ebef5d09db049; Candle cfcbd7186d13271843ce7eb41d25659bd0835850. Mistral comparison returned 300 files (not exhaustive).

Do not merge or rebase the sealed source. Reconcile on separate R1.27 branches, Candle generic transport first, then Mistral runtime/catalogue integration. Preserve ABI and profile identities; audit static fallback paths and feature closure; replay qualification after any relevant change. No architecture-specific kernels or policy tables should migrate into Candle. Upstream PR readiness is not established by this snapshot; no PR or merge is implied.
