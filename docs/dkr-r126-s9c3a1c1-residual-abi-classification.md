# S9C.3A.1C.1 — Residual ABI Classification

Classification-only checkpoint at the 51-record residual inventory following QSA. No kernel changes, no feature fences, no provider removal, no catalogue profile or image additions, no limits changed. Exact source paths and symbol names are checked; aliases, unknown paths, extra/missing declarations and macro count drift fail the gate. All records remain open pending actual migration or provider/link qualification.

| Family | Residual records | Follow-up |
|---|---:|---|
| AFQ | 1 macro block (144 invocation candidates) | C.2 |
| MXFP8 | 1 macro block (12 candidates) | C.2 |
| HQQ | 5 explicit bitpack + 5 macro blocks (15 dequant candidates) | C.3 |
| Bitsandbytes | 9 | C.3 |
| Embedding gather/pack | 2 | C.4 |
| Mapped-memory prefault | 1 | C.4 |
| GPTQ/ExLlama | 4 | C.5 |
| GPTQ/AWQ Marlin | 6 | C.5 |
| Dense dynamic LoRA | 2 | C.6 |
| Routed dynamic LoRA | 13 (one host workspace helper) | C.6 |
| CUDA profiler API | 2 | 3B |

44 literal records + 7 macro blocks = 51. The 7 macro blocks represent 171 explicit invocation-level symbol candidates (AFQ 144, HQQ 15, MXFP8 12); the resulting estimate of 215 is NOT a rustc-expanded symbol inventory, kernel count, or required profile count. 49 project-local records require resolution, including 47 custom kernel records (40 literal + 7 macro), one local host workspace-size helper and one mixed host/device mapped-memory launcher. Two CUDA runtime profiling APIs in the CLI benchmark are genuine vendor ABI candidates, not custom producers; exact dependency/link/status qualification is still mandatory.

Reuse must preserve representation and semantics. Routed MXFP8 already has typed E4M3/E8M0 support, but that does not cover dense MXFP8, packed quantize, fake quantize or dequantize. AFQ is explicitly not supported in the typed routed adapter. HQQ bitpacking and bitsandbytes NF4/FP4 codebooks must not be conflated with MXFP4/NVFP4. Embedding gather needs codec-aware handling, including mapped memory lifetime; prefault is synchronous and requires shared host page tables, so do not equate it with ordinary GPU tensor launches. GPTQ/ExLlama and Marlin layouts require independent qualification, and Marlin is not an SM61 default; do not admit dummy launchers. Dynamic LoRA requires per-adapter metadata and accumulation semantics, including WMMA-specific admission. A host sizing helper should not consume a GPU profile.

Suggested next: C.2 first (MXFP8 existing typed reuse and AFQ separate exact ABI planning); then C.3/C.4/C.5/C.6 as listed. The sequence is a proposal, not a commitment to implement all variants regardless of scope. First prove reuse or explicit unsupported policy and quantify profile cost. Master projection remains 4401 logical / 562 physical against 4096 / 512 active limits. Six prior FP8 unsupported signatures remain.

Validation: python3 tools/dkr_r126_s9c3a1c1_audit.py --self-test; then --source-root ROOT --json-out a new path. This reuses the cumulative QSA gate and complete workspace inventory, checks native producer paths, invocation-level macro matrices and selected source reuse markers. It does not execute CUDA, prove reachability, resolve Cargo metadata, or qualify vendor symbols. No compilation or GPU campaign.
