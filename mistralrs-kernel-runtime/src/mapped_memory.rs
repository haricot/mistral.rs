//! Synchronous ATS page touching of a borrowed host byte slice.
//! The private non-blocking stream is never exposed or captured by callers.
use crate::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::KernelExecutionCache,
};
use candle_core::{
    cuda::cudarc::driver::{result, sys, CudaStream, PushKernelArg},
    Device, Result,
};

const STRIDE: usize = 4096;
const THREADS: u32 = 256;
const MAX_BLOCKS: usize = 4096;
const CHUNK_BYTES: usize = (MAX_TENSOR_BYTES / STRIDE) * STRIDE;
const REPR: &str = "ats_borrowed_host_bytes.v1";
const OP: &str = "memory.mapped.touch_pages.v1";
const ENTRY: &str = "dkr_mapped_memory_touch_pages";

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn outside_capture(stream: &CudaStream) -> Result<()> {
    let status = unsafe { result::stream::is_capturing(stream.cu_stream()) }.map_err(err)?;
    if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
        candle_core::bail!("mapped memory prefault must run outside CUDA graph capture");
    }
    Ok(())
}
fn geometry(bytes: usize) -> Result<(u32, [u32; 3])> {
    if bytes == 0 || bytes > CHUNK_BYTES {
        candle_core::bail!("mapped memory touch chunk exceeds typed byte budget");
    }
    let count = u32::try_from(bytes).map_err(err)?;
    let blocks = bytes
        .div_ceil(STRIDE)
        .div_ceil(THREADS as usize)
        .min(MAX_BLOCKS);
    Ok((count, [u32::try_from(blocks).map_err(err)?, 1, 1]))
}

// The raw pointer is borrowed from an ordinary Rust slice rather than a CudaSlice.
// Even on an error or unwinding, never return while the device might still read it.
struct Completion<'a> {
    stream: &'a CudaStream,
    armed: bool,
}
impl Completion<'_> {
    fn drain(&mut self) -> Result<()> {
        if !self.armed {
            return Ok(());
        }
        match self.stream.synchronize() {
            Ok(()) => {
                self.armed = false;
                Ok(())
            }
            Err(error) => {
                // A failed stream synchronization alone is not a lifetime proof.
                // Try the stronger context barrier; if also unconfirmed, returning
                // would let the caller unmap/free a slice still used by CUDA.
                if self.stream.context().synchronize().is_err() {
                    std::process::abort();
                }
                self.armed = false;
                Err(err(error))
            }
        }
    }
}
impl Drop for Completion<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

fn touch_chunk(
    bytes: &[u8],
    device: &Device,
    stream: &CudaStream,
    catalog: &KernelExecutionCache,
) -> Result<()> {
    let (count, grid) = geometry(bytes.len())?;
    let pointer = u64::try_from(bytes.as_ptr() as usize).map_err(err)?;
    if pointer == 0 || pointer.checked_add(u64::from(count)).is_none() {
        candle_core::bail!("mapped memory invalid host span");
    }
    let args = vec![
        Argument::Tensor {
            dtype: ElementType::U8,
            shape: vec![bytes.len()],
            contiguous: true,
            start_offset: 0,
            representation: Some(REPR.into()),
        },
        Argument::Scalar {
            dtype: ElementType::U32,
        },
    ];
    let params = vec![
        Parameter::Tensor {
            name: "data".into(),
            dtype: ElementType::U8,
            rank: 1,
            access: Access::Read,
            representation: Some(REPR.into()),
        },
        Parameter::Scalar {
            name: "bytes".into(),
            dtype: ElementType::U32,
        },
    ];
    let mut request = LaunchRequest {
        operation: OP.into(),
        cc: 0,
        args,
        grid,
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    if p.manifest.arguments != params
        || p.manifest.entry != ENTRY
        || p.manifest.implementation_id != "cuda.dkr_mapped_memory_touch_pages.v1"
        || p.manifest.block != [THREADS, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("mapped memory exact typed manifest mismatch");
    }
    let plan =
        unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)?;
    // The function was admitted for the caller's device; this stream has exactly
    // the same CUDA context but is private and cannot be captured by other threads.
    if stream.context().cu_ctx() != device.as_cuda_device()?.cuda_stream().context().cu_ctx() {
        candle_core::bail!("mapped memory touch context mismatch");
    }
    outside_capture(stream)?;
    let mut completion = Completion {
        stream,
        armed: true,
    };
    let launched = unsafe {
        plan.with_prevalidated_launch(|func, cfg| {
            let mut launch = stream.launch_builder(func);
            launch.arg(&pointer);
            launch.arg(&count);
            launch.launch(cfg)?;
            Ok(())
        })
    }
    .map_err(err);
    // Always drain, including a failed submission. RAII also covers unwinding.
    let drained = completion.drain();
    launched?;
    drained?;
    Ok(())
}

/// Returns false for non-CUDA or without pageable access AND shared host page
/// tables. No catalogue lookup or host touch occurs on those paths.
/// The slice remains borrowed until every read finishes. No pinning/migration.
pub fn prefault_mapped_memory<'a>(
    bytes: &[u8],
    device: &Device,
    catalog: impl FnOnce() -> Result<&'a KernelExecutionCache>,
) -> Result<bool> {
    let Device::Cuda(cuda) = device else {
        return Ok(false);
    };
    let caller = cuda.cuda_stream();
    let context = caller.context();
    context.bind_to_thread().map_err(err)?;
    for attr in [
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
    ] {
        if context.attribute(attr).map_err(err)? != 1 {
            return Ok(false);
        }
    }
    // Preserve the old empty-slice contract (capability probe).
    if bytes.is_empty() {
        return Ok(true);
    }
    outside_capture(&caller)?;
    let catalog = catalog()?;
    // Complete preceding work before using a private stream; do not attach a
    // borrowed host address to any caller-owned stream or CUDA graph.
    caller.synchronize().map_err(err)?;
    let private = context.new_stream().map_err(err)?;
    for chunk in bytes.chunks(CHUNK_BYTES) {
        for byte in chunk.iter().step_by(STRIDE) {
            std::hint::black_box(*byte);
        }
        std::hint::black_box(chunk[chunk.len() - 1]);
        touch_chunk(chunk, device, &private, catalog)?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cpu_path_never_resolves_catalog() -> Result<()> {
        assert!(!prefault_mapped_memory(&[1, 2], &Device::Cpu, || panic!(
            "CPU catalog lookup"
        ))?);
        assert!(!prefault_mapped_memory(&[], &Device::Cpu, || panic!(
            "CPU empty catalog lookup"
        ))?);
        Ok(())
    }
    #[test]
    fn mapped_touch_geometry_bounds() -> Result<()> {
        for (n, blocks) in [
            (1, 1),
            (4096, 1),
            (4097, 1),
            (256 * 4096, 1),
            (256 * 4096 + 1, 2),
            (
                CHUNK_BYTES,
                CHUNK_BYTES.div_ceil(STRIDE).div_ceil(THREADS as usize),
            ),
        ] {
            let (count, grid) = geometry(n)?;
            assert_eq!(count as usize, n);
            assert_eq!(grid, [blocks.min(MAX_BLOCKS) as u32, 1, 1]);
        }
        assert!(geometry(0).is_err());
        assert!(geometry(CHUNK_BYTES + 1).is_err());
        Ok(())
    }
}
