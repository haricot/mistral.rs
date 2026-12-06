//! Stable row-major NonZero. The exact result shape needs a single scalar
//! readback, so nonempty inputs are deliberately rejected during graph capture.
use crate::dkr_cuda::{catalog, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{sys, DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Layout, Result, Shape,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::{cell::RefCell, sync::Arc};

const BLOCK: u32 = 256;
const TILE: u32 = 1024;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn dtype(dt: DType) -> Result<(ElementType, &'static str)> {
    match dt {
        DType::U8 => Ok((ElementType::U8, "u8")),
        DType::U32 => Ok((ElementType::U32, "u32")),
        DType::I16 => Ok((ElementType::I16, "i16")),
        DType::I32 => Ok((ElementType::I32, "i32")),
        DType::I64 => Ok((ElementType::I64, "i64")),
        DType::F16 => Ok((ElementType::F16, "f16")),
        DType::BF16 => Ok((ElementType::Bf16, "bf16")),
        DType::F32 => Ok((ElementType::F32, "f32")),
        DType::F64 => Ok((ElementType::F64, "f64")),
        _ => candle_core::bail!("nonzero unsupported dtype {dt:?}"),
    }
}

fn budget(parts: &[(usize, usize)]) -> Result<()> {
    let bytes = parts.iter().try_fold(0usize, |sum, &(n, width)| {
        sum.checked_add(n.checked_mul(width)?)
    });
    if bytes.is_none_or(|b| b > MAX_TENSOR_BYTES) {
        candle_core::bail!("nonzero aggregate tensor budget exceeded")
    }
    Ok(())
}

#[derive(Debug)]
struct Geometry {
    n: u32,
    tiles: u32,
    dims: Vec<u32>,
}
impl Geometry {
    fn new(layout: &Layout, dt: ElementType) -> Result<Self> {
        if !layout.is_contiguous() {
            candle_core::bail!("typed nonzero requires contiguous input")
        }
        let dims = layout
            .dims()
            .iter()
            .map(|&d| u32::try_from(d).map_err(err))
            .collect::<Result<Vec<_>>>()?;
        u32::try_from(dims.len()).map_err(err)?;
        let n = if dims.contains(&0) {
            0
        } else {
            dims.iter()
                .try_fold(1u32, |n, &d| n.checked_mul(d))
                .ok_or_else(|| err("nonzero element count overflow"))?
        };
        let tiles = n.div_ceil(TILE);
        budget(&[(n as usize, dt.size_bytes()), (tiles as usize, 4), (1, 4)])?;
        Ok(Self { n, tiles, dims })
    }
    fn output_elements(&self, count: u32, dt: ElementType) -> Result<usize> {
        if count > self.n {
            candle_core::bail!("nonzero count exceeds input")
        }
        let out = (count as usize)
            .checked_mul(self.dims.len())
            .ok_or_else(|| err("nonzero output size overflow"))?;
        budget(&[
            (self.n as usize, dt.size_bytes()),
            (self.tiles as usize, 4),
            (self.dims.len(), 4),
            (out, 4),
        ])?;
        Ok(out)
    }
}

fn span(base: u64, offset: usize, n: usize, len: usize, width: usize) -> Result<u64> {
    if base == 0 || base % (width as u64) != 0 || offset.checked_add(n).is_none_or(|e| e > len) {
        candle_core::bail!("nonzero invalid storage span")
    }
    let start = offset
        .checked_mul(width)
        .and_then(|b| u64::try_from(b).ok())
        .and_then(|b| base.checked_add(b))
        .ok_or_else(|| err("nonzero pointer overflow"))?;
    let size = n
        .checked_mul(width)
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| err("nonzero byte overflow"))?;
    start
        .checked_add(size)
        .ok_or_else(|| err("nonzero end address overflow"))?;
    Ok(start)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Stage {
    Count,
    Prefix,
    Emit,
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    stage: Stage,
    dt: ElementType,
    tag: &'static str,
    n: u32,
    tiles: u32,
    rank: u32,
    count: u32,
}
thread_local! {
    static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());
}
fn tensor(name: &str, dt: ElementType, shape: Vec<usize>, access: Access) -> (Parameter, Argument) {
    (
        Parameter::Tensor {
            name: name.into(),
            dtype: dt,
            rank: shape.len(),
            access,
            representation: None,
        },
        Argument::Tensor {
            dtype: dt,
            shape,
            contiguous: true,
            start_offset: 0,
            representation: None,
        },
    )
}
fn scalar(name: &str) -> (Parameter, Argument) {
    (
        Parameter::Scalar {
            name: name.into(),
            dtype: ElementType::U32,
        },
        Argument::Scalar {
            dtype: ElementType::U32,
        },
    )
}
fn prepare(device: &Device, k: Key) -> Result<PrevalidatedLaunchPlan> {
    let n = k.n as usize;
    let tiles = k.tiles as usize;
    let rank = k.rank as usize;
    let u = ElementType::U32;
    let (tag, op, grid, bindings) = match k.stage {
        Stage::Count => (
            format!("count_{}", k.tag),
            format!("count.{}", k.tag),
            k.tiles,
            vec![
                tensor("input", k.dt, vec![n], Access::Read),
                tensor("counts", u, vec![tiles], Access::Write),
                scalar("elements"),
            ],
        ),
        Stage::Prefix => (
            "prefix".into(),
            "prefix".into(),
            1,
            vec![
                tensor("offsets", u, vec![tiles], Access::ReadWrite),
                tensor("total", u, vec![1], Access::Write),
                scalar("tiles"),
            ],
        ),
        Stage::Emit => (
            format!("emit_{}", k.tag),
            format!("emit.{}", k.tag),
            k.tiles,
            vec![
                tensor("input", k.dt, vec![n], Access::Read),
                tensor("offsets", u, vec![tiles], Access::Read),
                tensor("dims", u, vec![rank], Access::Read),
                tensor("output", u, vec![k.count as usize, rank], Access::Write),
                scalar("elements"),
                scalar("rank"),
                scalar("count"),
            ],
        ),
    };
    let (params, args): (Vec<_>, Vec<_>) = bindings.into_iter().unzip();
    let mut request = LaunchRequest {
        operation: format!("tensor.nonzero.{op}.v1"),
        cc: 0,
        args,
        grid: [grid, 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    let entry = format!("dkr_nonzero_{tag}");
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [BLOCK, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("nonzero exact typed profile mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}

pub(super) fn cuda_fwd(storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
    let (dt, tag) = dtype(storage.dtype())?;
    let g = Geometry::new(layout, dt)?;
    let rank = u32::try_from(g.dims.len()).map_err(err)?;
    let dev = storage.device();
    let stream = dev.cuda_stream();
    let device = Device::Cuda(dev.clone());
    stream.context().bind_to_thread().map_err(err)?;
    if stream.capture_status().map_err(err)?
        != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    {
        candle_core::bail!(
            "DKR nonzero dynamic output requires host count; CUDA Graph capture unsupported"
        )
    }

    macro_rules! run {
        ($ty:ty) => {{
            let src = storage.as_cuda_slice::<$ty>()?;
            if !Arc::ptr_eq(src.stream().context(), stream.context())
                || src.stream().cu_stream() != stream.cu_stream()
                || layout
                    .start_offset()
                    .checked_add(g.n as usize)
                    .is_none_or(|end| end > src.len())
            {
                candle_core::bail!("nonzero invalid storage/stream")
            }
            if g.n == 0 {
                let output = dev.alloc_zeros::<u32>(0)?;
                return Ok((
                    CudaStorage::wrap_cuda_slice(output, dev.clone()),
                    Shape::from_dims(&[0, rank as usize]),
                ));
            }
            let (src_base, _src_guard) = src.device_ptr(&stream);
            let input = span(
                src_base,
                layout.start_offset(),
                g.n as usize,
                src.len(),
                dt.size_bytes(),
            )?;
            let mut offsets = unsafe { dev.alloc::<u32>(g.tiles as usize) }?;
            let mut total = unsafe { dev.alloc::<u32>(1) }?;
            let key = Key {
                stage: Stage::Count,
                dt,
                tag,
                n: g.n,
                tiles: g.tiles,
                rank: 0,
                count: 0,
            };
            {
                let (ptr, _guard) = offsets.device_ptr_mut(&stream);
                PLANS.with(|cache| {
                    cache.borrow_mut().with_plan(
                        key,
                        &device,
                        || prepare(&device, key),
                        |plan| {
                            unsafe {
                                plan.with_prevalidated_launch(|func, cfg| {
                                    let mut b = stream.launch_builder(func);
                                    b.arg(&input).arg(&ptr).arg(&g.n);
                                    b.launch(cfg)?;
                                    Ok(())
                                })
                            }
                            .map_err(err)
                        },
                    )
                })?;
            }
            {
                let (ptr, _guard) = offsets.device_ptr_mut(&stream);
                let (total_ptr, _total_guard) = total.device_ptr_mut(&stream);
                // Prefix uses only tile count, so share this plan across input dtypes.
                let key = Key {
                    stage: Stage::Prefix,
                    dt: ElementType::U32,
                    tag: "u32",
                    n: 0,
                    tiles: g.tiles,
                    rank: 0,
                    count: 0,
                };
                PLANS.with(|cache| {
                    cache.borrow_mut().with_plan(
                        key,
                        &device,
                        || prepare(&device, key),
                        |plan| {
                            unsafe {
                                plan.with_prevalidated_launch(|func, cfg| {
                                    let mut b = stream.launch_builder(func);
                                    b.arg(&ptr).arg(&total_ptr).arg(&g.tiles);
                                    b.launch(cfg)?;
                                    Ok(())
                                })
                            }
                            .map_err(err)
                        },
                    )
                })?;
            }
            // The one mandatory DtoH scalar count. No input/output tensor
            // materialization on the host and no CPU fallback.
            let count = dev.clone_dtoh(&total)?[0];
            drop(total);
            let out_elements = g.output_elements(count, dt)?;
            let shape = Shape::from_dims(&[count as usize, rank as usize]);
            if out_elements == 0 {
                let output = dev.alloc_zeros::<u32>(0)?;
                return Ok((CudaStorage::wrap_cuda_slice(output, dev.clone()), shape));
            }
            let mut dims = unsafe { dev.alloc::<u32>(rank as usize) }?;
            dev.memcpy_htod(&g.dims, &mut dims)?;
            let mut output = unsafe { dev.alloc::<u32>(out_elements) }?;
            let key = Key {
                stage: Stage::Emit,
                rank,
                count,
                ..key
            };
            {
                let (offset_ptr, _offset_guard) = offsets.device_ptr(&stream);
                let (dims_ptr, _dims_guard) = dims.device_ptr(&stream);
                let (out_ptr, _out_guard) = output.device_ptr_mut(&stream);
                PLANS.with(|cache| {
                    cache.borrow_mut().with_plan(
                        key,
                        &device,
                        || prepare(&device, key),
                        |plan| {
                            unsafe {
                                plan.with_prevalidated_launch(|func, cfg| {
                                    let mut b = stream.launch_builder(func);
                                    b.arg(&input)
                                        .arg(&offset_ptr)
                                        .arg(&dims_ptr)
                                        .arg(&out_ptr)
                                        .arg(&g.n)
                                        .arg(&rank)
                                        .arg(&count);
                                    b.launch(cfg)?;
                                    Ok(())
                                })
                            }
                            .map_err(err)
                        },
                    )
                })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(output, dev.clone()), shape))
        }};
    }
    match storage.dtype() {
        DType::U8 => run!(u8),
        DType::U32 => run!(u32),
        DType::I16 => run!(i16),
        DType::I32 => run!(i32),
        DType::I64 => run!(i64),
        DType::F16 => run!(half::f16),
        DType::BF16 => run!(half::bf16),
        DType::F32 => run!(f32),
        DType::F64 => run!(f64),
        _ => candle_core::bail!("typed nonzero unsupported storage"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::NonZeroOp;
    use candle_core::Tensor;

    #[test]
    fn dkr_nonzero_geometry_contract() -> Result<()> {
        let g = Geometry::new(
            &Layout::contiguous(Shape::from_dims(&[2, 1025])),
            ElementType::I32,
        )?;
        assert_eq!((g.n, g.tiles), (2050, 3));
        assert_eq!(g.output_elements(7, ElementType::I32)?, 14);
        assert!(g.output_elements(2051, ElementType::I32).is_err());
        assert_eq!(span(256, 2, 4, 6, 2)?, 260);
        assert!(span(256, 3, 4, 6, 2).is_err());
        assert!(span(u64::MAX - 1, 1, 1, 2, 2).is_err());
        let scalar = Geometry::new(&Layout::contiguous(Shape::from_dims(&[])), ElementType::F64)?;
        assert_eq!(scalar.n, 1);
        assert_eq!(scalar.output_elements(1, ElementType::F64)?, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and paired typed nonzero catalogue"]
    fn dkr_nonzero_gpu_stable_offset_parity() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let n = 2 * 1025;
        let values = (0..n + 4)
            .map(|i| {
                if i % 7 == 0 || i % 1024 == 0 {
                    1f32
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>();
        let expected = (0..n)
            .filter(|&i| values[i + 2] != 0.)
            .flat_map(|i| [(i / 1025) as u32, (i % 1025) as u32])
            .collect::<Vec<_>>();
        for dt in [
            DType::U8,
            DType::U32,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::F16,
            DType::BF16,
            DType::F32,
            DType::F64,
        ] {
            let x = Tensor::from_vec(values.clone(), n + 4, &dev)?
                .to_dtype(dt)?
                .narrow(0, 2, n)?
                .reshape((2, 1025))?;
            let y = x.nonzero()?;
            assert_eq!(y.dims(), [expected.len() / 2, 2]);
            assert_eq!(y.dtype(), DType::U32);
            assert_eq!(y.flatten_all()?.to_vec1::<u32>()?, expected);
        }
        let x = Tensor::from_vec(vec![0i64, i64::MIN, 0, 1i64 << 40], 4, &dev)?;
        assert_eq!(x.nonzero()?.flatten_all()?.to_vec1::<u32>()?, vec![1, 3]);
        let x = Tensor::from_vec(
            vec![0f64, -0., f64::from_bits(1), f64::NAN, f64::INFINITY],
            5,
            &dev,
        )?;
        assert_eq!(x.nonzero()?.flatten_all()?.to_vec1::<u32>()?, vec![2, 3, 4]);
        let x = Tensor::zeros((3, 4), DType::I32, &dev)?;
        assert_eq!(x.nonzero()?.dims(), [0, 2]);
        Ok(())
    }
}
