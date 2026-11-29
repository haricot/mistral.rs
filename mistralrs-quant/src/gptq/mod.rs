#[cfg(feature = "cuda")]
mod ffi;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod reconstruct_dynamic;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod marlin_repack_dynamic;
#[cfg(all(feature = "cuda", feature = "dkr-static-closure-probe"))]
mod marlin_dynamic;
#[cfg(not(feature = "cuda"))]
mod gptq_cpu;
#[cfg(feature = "cuda")]
mod gptq_cuda;
#[cfg(feature = "cuda")]
mod marlin_backend;
#[cfg(feature = "cuda")]
mod marlin_ffi;

#[cfg(not(feature = "cuda"))]
pub use gptq_cpu::{gptq_linear, GptqLayer};
#[cfg(feature = "cuda")]
pub use gptq_cuda::{gptq_linear, GptqLayer};
