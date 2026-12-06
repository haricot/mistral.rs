//! Strict mapped-memory preparation. Capability checks precede catalogue admission.
use candle_core::{Device, Result};

pub fn prefault_mapped_memory(bytes: &[u8], device: &Device) -> Result<bool> {
    mistralrs_kernel_runtime::mapped_memory::prefault_mapped_memory(
        bytes,
        device,
        crate::dkr_cuda::catalog,
    )
}

pub fn stream_capturing(device: &candle_core::CudaDevice) -> bool {
    use candle_core::cuda::cudarc::driver::{result, sys};
    let stream = device.cuda_stream();
    matches!(
        unsafe { result::stream::is_capturing(stream.cu_stream()) },
        Ok(status) if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::cuda::cudarc::driver::sys;
    const PREFAULT_STRIDE_BYTES: usize = 4096;

    const PATTERN: u8 = 137;

    #[test]
    #[ignore = "requires CUDA with shared host page tables"]
    fn mapped_prefault_rejects_capture_of_borrowed_memory() -> Result<()> {
        let device = Device::new_cuda_with_stream(0)?;
        if !prefault_mapped_memory(&[], &device)? {
            return Ok(());
        }
        let bytes = vec![PATTERN; PREFAULT_STRIDE_BYTES + 1];
        let stream = device.as_cuda_device()?.cuda_stream();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(candle_core::Error::wrap)?;
        let result = prefault_mapped_memory(&bytes[1..], &device);
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        assert!(result.is_err());
        drop(graph.map_err(candle_core::Error::wrap)?);
        assert!(prefault_mapped_memory(&bytes[1..], &device)?);
        assert!(bytes.iter().all(|byte| *byte == PATTERN));
        std::thread::spawn(move || -> Result<()> {
            assert!(prefault_mapped_memory(&bytes[1..], &device)?);
            assert!(bytes.iter().all(|byte| *byte == PATTERN));
            Ok(())
        })
        .join()
        .unwrap()?;
        Ok(())
    }
}
