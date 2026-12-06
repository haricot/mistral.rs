use candle_core::{
    cuda::cudarc::driver::{CudaStream, SyncOnDrop},
    DType, Result, Storage, StorageRef, Tensor,
};

use super::slice_ptr_on_stream;

pub(crate) struct CudaReadView<'a> {
    storage: StorageRef<'a>,
    offset: usize,
}

impl<'a> CudaReadView<'a> {
    pub(crate) fn new(tensor: &'a Tensor) -> Result<Self> {
        let (storage, layout) = tensor.storage_and_layout();
        if !matches!(&*storage, Storage::Cuda(_)) || !layout.is_contiguous() {
            candle_core::bail!("CUDA read view requires a contiguous CUDA tensor");
        }
        Ok(Self {
            storage,
            offset: layout.start_offset(),
        })
    }

    pub(crate) fn optional(tensor: Option<&'a Tensor>) -> Result<Option<Self>> {
        tensor.map(Self::new).transpose()
    }

    pub(crate) fn read<'b>(&'b self, stream: &'b CudaStream) -> Result<(u64, SyncOnDrop<'b>)> {
        let Storage::Cuda(storage) = &*self.storage else {
            unreachable!()
        };
        macro_rules! read {
            ($ty:ty) => {
                slice_ptr_on_stream(storage.as_cuda_slice::<$ty>()?, self.offset, stream)
            };
        }
        Ok(match self.storage.dtype() {
            DType::U8 => read!(u8),
            DType::U32 => read!(u32),
            DType::I32 => read!(i32),
            DType::I64 => read!(i64),
            DType::BF16 => read!(half::bf16),
            DType::F16 => read!(half::f16),
            DType::F32 => read!(f32),
            DType::F8E4M3 => read!(float8::F8E4M3),
            dtype => candle_core::bail!("unsupported CUDA read dtype {dtype:?}"),
        })
    }

    // Byte-span checked view for typed encoded rows. The allocation remains
    // owned by Candle and the returned guard records usage on the launch stream.
    #[cfg(feature = "dkr-static-closure-probe")]
    pub(crate) fn read_checked_bytes<'b>(
        &'b self,
        stream: &'b CudaStream,
        bytes: usize,
    ) -> Result<(u64, SyncOnDrop<'b>)> {
        use candle_core::cuda::cudarc::driver::{DevicePtr, DeviceSlice};
        let Storage::Cuda(storage) = &*self.storage else {
            unreachable!()
        };
        macro_rules! read {
            ($ty:ty) => {{
                let slice = storage.as_cuda_slice::<$ty>()?;
                let width = std::mem::size_of::<$ty>();
                if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                    || self
                        .offset
                        .checked_mul(width)
                        .and_then(|start| start.checked_add(bytes))
                        .zip(slice.len().checked_mul(width))
                        .is_none_or(|(end, len)| end > len)
                {
                    candle_core::bail!("embedding raw view exceeds allocation or context");
                }
                let (base, guard) = slice.device_ptr(stream);
                let offset = self
                    .offset
                    .checked_mul(width)
                    .ok_or_else(|| candle_core::Error::msg("embedding raw offset overflow"))?;
                let ptr = base
                    .checked_add(u64::try_from(offset).map_err(candle_core::Error::wrap)?)
                    .ok_or_else(|| candle_core::Error::msg("embedding raw address overflow"))?;
                if base == 0
                    || ptr == 0
                    || ptr
                        .checked_add(u64::try_from(bytes).map_err(candle_core::Error::wrap)?)
                        .is_none()
                {
                    candle_core::bail!("embedding raw pointer span invalid");
                }
                (ptr, guard)
            }};
        }
        Ok(match self.storage.dtype() {
            DType::U8 => read!(u8),
            DType::U32 => read!(u32),
            DType::I32 => read!(i32),
            DType::I64 => read!(i64),
            DType::F32 => read!(f32),
            DType::F16 => read!(half::f16),
            DType::BF16 => read!(half::bf16),
            DType::F8E4M3 => read!(float8::F8E4M3),
            dt => candle_core::bail!("unsupported embedding raw dtype {dt:?}"),
        })
    }

    pub(crate) fn read_optional<'b>(
        view: Option<&'b Self>,
        stream: &'b CudaStream,
    ) -> Result<(u64, SyncOnDrop<'b>)> {
        view.map_or_else(
            || Ok((0, SyncOnDrop::Record(None))),
            |view| view.read(stream),
        )
    }
}
