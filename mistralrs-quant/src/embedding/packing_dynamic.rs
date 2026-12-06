//! Two destination-locked passes into preallocated embedding row views.
//! Never derive writable pointers from a Candle read lock.
use super::SYMMETRIC_GROUP;
use crate::{
    dkr_cuda::{catalog, LaunchPlanCache},
    typed_quant_launch as q,
};
use candle_core::{
    backend::BackendStorage,
    cuda::cudarc::driver::{
        CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DeviceSlice, PushKernelArg,
        SyncOnDrop,
    },
    CpuStorage, CudaStorage, DType, Device, InplaceOp2, InplaceOp3, Layout, Result, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

const SCALE: &str = "embedding_sym_group32_f16_scale.v1";
const BLOCK: [u32; 3] = [256, 1, 1];
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Pass {
    Scale,
    Int4,
    Int8,
}
impl Pass {
    fn tag(self) -> &'static str {
        match self {
            Self::Scale => "scale",
            Self::Int4 => "int4",
            Self::Int8 => "int8",
        }
    }
    fn repr(self) -> &'static str {
        match self {
            Self::Int4 => "embedding_sym_int4_group32.v1",
            Self::Int8 => "embedding_sym_int8_group32.v1",
            Self::Scale => SCALE,
        }
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    pass: Pass,
    dt: DType,
    groups: usize,
}
thread_local! {static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());}
fn prepare(key: Key, device: &Device) -> Result<PrevalidatedLaunchPlan> {
    let tag = q::activation(key.dt)?;
    let op = key.pass.tag();
    let entry = format!("dkr_embedding_pack_{op}_{tag}");
    let mut params = Vec::new();
    let mut args = Vec::new();
    let mut t = |name: &str, dtype: ElementType, n: usize, access: Access, repr: Option<&str>| {
        params.push(Parameter::Tensor {
            name: name.into(),
            dtype,
            rank: 1,
            access,
            representation: repr.map(str::to_owned),
        });
        args.push(Argument::Tensor {
            dtype,
            shape: vec![n],
            contiguous: true,
            start_offset: 0,
            representation: repr.map(str::to_owned),
        });
    };
    t(
        "source",
        crate::dkr_cuda::dtype(key.dt)?,
        q::mul(key.groups, SYMMETRIC_GROUP)?,
        Access::Read,
        None,
    );
    t(
        "scales",
        ElementType::F16,
        key.groups,
        if key.pass == Pass::Scale {
            Access::Write
        } else {
            Access::Read
        },
        Some(SCALE),
    );
    if key.pass != Pass::Scale {
        t(
            "data",
            ElementType::U8,
            q::mul(key.groups, if key.pass == Pass::Int4 { 16 } else { 32 })?,
            Access::Write,
            Some(key.pass.repr()),
        );
    }
    drop(t);
    for name in if key.pass == Pass::Scale {
        &["groups", "bits"][..]
    } else {
        &["groups"][..]
    } {
        params.push(Parameter::Scalar {
            name: (*name).into(),
            dtype: ElementType::U32,
        });
        args.push(Argument::Scalar {
            dtype: ElementType::U32,
        });
    }
    let grid = [q::dim(key.groups.div_ceil(8))?, 1, 1];
    let mut req = LaunchRequest {
        operation: format!("quant.embedding_pack.{op}.{tag}.v1"),
        cc: 0,
        args,
        grid,
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog()?
        .prepare_for_device(&mut req, device)
        .map_err(q::err)?;
    if p.manifest.arguments != params
        || p.manifest.entry != entry
        || p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.block != BLOCK
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("embedding packing exact manifest mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&req, device, 0) }.map_err(q::err)
}
fn span(base: u64, len: usize, l: &Layout, n: usize, width: usize) -> Result<u64> {
    if !l.is_contiguous()
        || q::count(l.dims())? != n
        || base == 0
        || base % width as u64 != 0
        || l.start_offset().checked_add(n).is_none_or(|end| end > len)
    {
        candle_core::bail!("embedding packing invalid allocation span")
    }
    let ptr = base
        .checked_add(u64::try_from(q::mul(l.start_offset(), width)?).map_err(q::err)?)
        .ok_or_else(|| q::err("embedding packing address overflow"))?;
    ptr.checked_add(u64::try_from(q::mul(n, width)?).map_err(q::err)?)
        .ok_or_else(|| q::err("embedding packing end address overflow"))?;
    Ok(ptr)
}
fn read<'a, T: DeviceRepr>(
    s: &'a CudaSlice<T>,
    l: &Layout,
    n: usize,
    stream: &'a CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    if s.stream().context().cu_ctx() != stream.context().cu_ctx() {
        candle_core::bail!("embedding packing context mismatch")
    }
    let (base, guard) = s.device_ptr(stream);
    Ok((span(base, s.len(), l, n, std::mem::size_of::<T>())?, guard))
}
fn write<'a, T: DeviceRepr>(
    s: &'a mut CudaSlice<T>,
    l: &Layout,
    n: usize,
    stream: &'a CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    if s.stream().context().cu_ctx() != stream.context().cu_ctx() {
        candle_core::bail!("embedding packing context mismatch")
    }
    let len = s.len();
    let (base, guard) = s.device_ptr_mut(stream);
    Ok((span(base, len, l, n, std::mem::size_of::<T>())?, guard))
}
fn source_read<'a>(
    s: &'a CudaStorage,
    l: &Layout,
    n: usize,
    stream: &'a CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    match s.dtype() {
        DType::F32 => read(s.as_cuda_slice::<f32>()?, l, n, stream),
        DType::F16 => read(s.as_cuda_slice::<half::f16>()?, l, n, stream),
        DType::BF16 => read(s.as_cuda_slice::<half::bf16>()?, l, n, stream),
        dt => candle_core::bail!("embedding packing source dtype {dt:?}"),
    }
}
fn run(key: Key, device: &Device, stream: &CudaStream, ptrs: &[u64], bits: u32) -> Result<()> {
    let groups = q::dim(key.groups)?;
    PLANS.with(|cache| {
        cache.borrow_mut().with_plan(
            key,
            device,
            || prepare(key, device),
            |plan| {
                unsafe {
                    plan.with_prevalidated_launch(|func, cfg| {
                        let mut launch = stream.launch_builder(func);
                        for p in ptrs {
                            launch.arg(p);
                        }
                        launch.arg(&groups);
                        if key.pass == Pass::Scale {
                            launch.arg(&bits);
                        }
                        launch.launch(cfg)?;
                        Ok(())
                    })
                }
                .map_err(q::err)
            },
        )
    })
}
struct ScaleOp {
    groups: usize,
    bits: u32,
}
impl InplaceOp2 for ScaleOp {
    fn name(&self) -> &'static str {
        "dkr-embedding-pack-scales"
    }
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<()> {
        candle_core::bail!("embedding packing requires CUDA")
    }
    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dl: &Layout,
        src: &CudaStorage,
        sl: &Layout,
    ) -> Result<()> {
        let device = Device::Cuda(dst.device().clone());
        let stream = device.as_cuda_device()?.cuda_stream();
        stream.context().bind_to_thread().map_err(q::err)?;
        let (source, _source_guard) =
            source_read(src, sl, q::mul(self.groups, SYMMETRIC_GROUP)?, &stream)?;
        let (scales, guard) = write(
            dst.as_cuda_slice_mut::<half::f16>()?,
            dl,
            self.groups,
            &stream,
        )?;
        run(
            Key {
                pass: Pass::Scale,
                dt: src.dtype(),
                groups: self.groups,
            },
            &device,
            &stream,
            &[source, scales],
            self.bits,
        )?;
        drop(guard);
        Ok(())
    }
}
struct PackOp {
    groups: usize,
    bits: usize,
}
impl InplaceOp3 for PackOp {
    fn name(&self) -> &'static str {
        "dkr-embedding-pack-data"
    }
    fn cpu_fwd(
        &self,
        _: &mut CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<()> {
        candle_core::bail!("embedding packing requires CUDA")
    }
    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dl: &Layout,
        src: &CudaStorage,
        sl: &Layout,
        scales: &CudaStorage,
        cl: &Layout,
    ) -> Result<()> {
        let device = Device::Cuda(dst.device().clone());
        let stream = device.as_cuda_device()?.cuda_stream();
        stream.context().bind_to_thread().map_err(q::err)?;
        let (source, _source_guard) =
            source_read(src, sl, q::mul(self.groups, SYMMETRIC_GROUP)?, &stream)?;
        let (scale, _scale_guard) = read(
            scales.as_cuda_slice::<half::f16>()?,
            cl,
            self.groups,
            &stream,
        )?;
        let (data, guard) = write(
            dst.as_cuda_slice_mut::<u8>()?,
            dl,
            q::mul(self.groups, SYMMETRIC_GROUP * self.bits / 8)?,
            &stream,
        )?;
        let pass = if self.bits == 4 {
            Pass::Int4
        } else {
            Pass::Int8
        };
        run(
            Key {
                pass,
                dt: src.dtype(),
                groups: self.groups,
            },
            &device,
            &stream,
            &[source, scale, data],
            self.bits as u32,
        )?;
        drop(guard);
        Ok(())
    }
}
pub(super) fn quantize(source: &Tensor, data: &Tensor, scales: &Tensor, bits: usize) -> Result<()> {
    let (rows, columns) = source.dims2()?;
    q::activation(source.dtype())?;
    if !matches!(bits, 4 | 8) || columns % SYMMETRIC_GROUP != 0 || SYMMETRIC_GROUP != 32 {
        candle_core::bail!("embedding packing invalid group/bit width")
    }
    let width = q::mul(columns, bits)? / 8;
    let scale_columns = columns / SYMMETRIC_GROUP;
    let device = source.device();
    let stream = device.as_cuda_device()?.cuda_stream();
    for (t, dt, shape) in [
        (source, source.dtype(), [rows, columns]),
        (data, DType::U8, [rows, width]),
        (scales, DType::F16, [rows, scale_columns]),
    ] {
        if !t.device().same_device(device)
            || t.dtype() != dt
            || t.dims() != shape
            || !t.is_contiguous()
        {
            candle_core::bail!("embedding packing tensor shape/dtype/device/layout mismatch")
        }
        let other = t.device().as_cuda_device()?.cuda_stream();
        if other.context().cu_ctx() != stream.context().cu_ctx()
            || other.cu_stream() != stream.cu_stream()
        {
            candle_core::bail!("embedding packing destination launch stream mismatch")
        }
    }
    let groups = q::mul(rows, scale_columns)?;
    if groups == 0 {
        return Ok(());
    }
    q::dim(groups)?;
    let source_bytes = q::mul(q::mul(rows, columns)?, source.dtype().size_in_bytes())?;
    let data_bytes = q::mul(rows, width)?;
    let scale_bytes = q::mul(groups, 2)?;
    let total = source_bytes
        .checked_add(data_bytes)
        .and_then(|n| n.checked_add(scale_bytes))
        .ok_or_else(|| q::err("embedding packing budget overflow"))?;
    if total > MAX_TENSOR_BYTES {
        candle_core::bail!("embedding packing aggregate tensor budget")
    }
    // Candle locks each destination for writing and rejects aliasing with sources.
    // The second pass reads the rounded F16 scales written by the first on the same stream.
    scales.inplace_op2(
        source,
        &ScaleOp {
            groups,
            bits: bits as u32,
        },
    )?;
    data.inplace_op3(source, scales, &PackOp { groups, bits })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_pack_narrowed_views_and_ties() -> Result<()> {
        let device = Device::new_cuda_with_stream(0)?;
        let cols = 9 * 32; // non-multiple of eight groups
        for dt in [DType::F32, DType::F16, DType::BF16] {
            for bits in [4usize, 8] {
                let max = if bits == 4 { 7.0f32 } else { 127.0 };
                let pattern = [max, -max, 0.5, -0.5, 1.5, -1.5, 0.0, 2.0];
                let row = (0..cols).map(|i| pattern[i % 8]).collect::<Vec<_>>();
                let mut src = vec![0.0f32; 3 * cols];
                src[cols..2 * cols].copy_from_slice(&row);
                let source = Tensor::from_vec(src, (3, cols), &device)?.to_dtype(dt)?;
                let width = cols * bits / 8;
                let data = Tensor::from_vec(vec![0xa5u8; 3 * width], (3, width), &device)?;
                let scales = Tensor::from_vec(vec![half::f16::from_f32(3.0); 27], (3, 9), &device)?;
                quantize(
                    &source.narrow(0, 1, 1)?,
                    &data.narrow(0, 1, 1)?,
                    &scales.narrow(0, 1, 1)?,
                    bits,
                )?;
                let raw = data.to_vec2::<u8>()?;
                let s = scales.to_vec2::<half::f16>()?;
                assert!(raw[0].iter().chain(&raw[2]).all(|&b| b == 0xa5));
                assert!(s[0].iter().chain(&s[2]).all(|v| v.to_f32() == 3.0));
                assert!(s[1].iter().all(|v| v.to_f32() == 1.0));
                let q = row.iter().map(|v| v.round() as i32).collect::<Vec<_>>();
                let expected = if bits == 8 {
                    q.iter().map(|&v| v as i8 as u8).collect::<Vec<_>>()
                } else {
                    q.chunks_exact(2)
                        .map(|v| ((v[0] + 8) | ((v[1] + 8) << 4)) as u8)
                        .collect()
                };
                assert_eq!(raw[1], expected);
            }
        }
        Ok(())
    }
}
