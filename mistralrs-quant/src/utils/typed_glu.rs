//! Shared, architecture-neutral GLU, GPT-OSS and group-major FP8 routes.
use super::ops::GluActivationType;
use crate::dkr_cuda::{catalog, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Layout, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::{cell::RefCell, sync::Arc};

const BLOCK: u32 = 256;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn u32v(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(err)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| err("GLU geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| err("GLU geometry overflow"))
}
fn dtype(dt: DType) -> Result<(ElementType, &'static str)> {
    match dt {
        DType::F16 => Ok((ElementType::F16, "f16")),
        DType::BF16 => Ok((ElementType::Bf16, "bf16")),
        DType::F32 => Ok((ElementType::F32, "f32")),
        _ => candle_core::bail!("typed GLU unsupported dtype {dt:?}"),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct View {
    offset: usize,
    pitch: u32,
    step: u32,
    span: usize,
}
impl View {
    fn new(offset: usize, rows: usize, cols: usize, pitch: usize, step: usize) -> Result<Self> {
        if step == 0 {
            candle_core::bail!("GLU zero column step")
        }
        let row = if cols == 0 {
            0
        } else {
            add(mul(cols - 1, step)?, 1)?
        };
        if rows > 1 && pitch < row {
            candle_core::bail!("GLU overlapping rows")
        }
        let span = if rows == 0 || cols == 0 {
            0
        } else {
            add(mul(rows - 1, pitch)?, row)?
        };
        add(offset, span)?;
        Ok(Self {
            offset,
            pitch: u32v(pitch)?,
            step: u32v(step)?,
            span,
        })
    }
    fn ptr(self, base: u64, len: usize, width: usize) -> Result<u64> {
        if base == 0 || base % (width as u64) != 0 || add(self.offset, self.span)? > len {
            candle_core::bail!("GLU invalid allocation span")
        }
        let start = base
            .checked_add(u64::try_from(mul(self.offset, width)?).map_err(err)?)
            .ok_or_else(|| err("GLU pointer overflow"))?;
        start
            .checked_add(u64::try_from(mul(self.span, width)?).map_err(err)?)
            .ok_or_else(|| err("GLU end pointer overflow"))?;
        Ok(start)
    }
}
#[derive(Debug)]
struct Geometry {
    rows: u32,
    cols: u32,
    gate: View,
    up: View,
    shape: Shape,
}
fn dense(layout: &Layout) -> Result<(usize, usize, View)> {
    let Some((&cols, leading)) = layout.dims().split_last() else {
        return Ok((1, 1, View::new(layout.start_offset(), 1, 1, 1, 1)?));
    };
    let strides = layout.stride();
    if cols > 1 && strides[leading.len()] != 1 {
        candle_core::bail!("GLU last axis must be dense")
    }
    let rows = leading.iter().try_fold(1usize, |n, &d| mul(n, d))?;
    let mut pitch = None;
    let mut expected = None;
    for (&d, &s) in leading.iter().zip(&strides[..leading.len()]).rev() {
        if d <= 1 {
            continue;
        }
        match expected {
            None => pitch = Some(s),
            Some(e) if e != s => candle_core::bail!("GLU nonuniform row pitch"),
            _ => (),
        }
        expected = Some(mul(d, s)?);
    }
    Ok((
        rows,
        cols,
        View::new(layout.start_offset(), rows, cols, pitch.unwrap_or(cols), 1)?,
    ))
}
impl Geometry {
    fn pair(a: &Layout, b: &Layout) -> Result<Self> {
        if a.shape() != b.shape() {
            candle_core::bail!("GLU input shapes differ")
        }
        let (r, c, gate) = dense(a)?;
        let (rr, cc, up) = dense(b)?;
        if (r, c) != (rr, cc) {
            candle_core::bail!("GLU geometry mismatch")
        }
        Ok(Self {
            rows: u32v(r)?,
            cols: u32v(c)?,
            gate,
            up,
            shape: a.shape().clone(),
        })
    }
    fn packed(l: &Layout, cols: usize, interleaved: bool) -> Result<Self> {
        if cols == 0 || !l.is_contiguous() {
            candle_core::bail!("GLU packed input must be contiguous and nonempty in last axis")
        }
        let pitch = mul(cols, 2)?;
        let dims = l.dims();
        let leading = if interleaved {
            if dims.len() != 3 || dims[1] != cols || dims[2] != 2 {
                candle_core::bail!("GPT-OSS interleaved shape mismatch")
            }
            &dims[..1]
        } else {
            if dims.last().copied() != Some(pitch) {
                candle_core::bail!("GLU split shape mismatch")
            }
            &dims[..dims.len() - 1]
        };
        let rows = leading.iter().try_fold(1usize, |n, &d| mul(n, d))?;
        let step = if interleaved { 2 } else { 1 };
        let off = l.start_offset();
        let gate = View::new(off, rows, cols, pitch, step)?;
        let up = View::new(
            if rows == 0 {
                off
            } else {
                add(off, if interleaved { 1 } else { cols })?
            },
            rows,
            cols,
            pitch,
            step,
        )?;
        let mut shape = leading.to_vec();
        shape.push(cols);
        Ok(Self {
            rows: u32v(rows)?,
            cols: u32v(cols)?,
            gate,
            up,
            shape: Shape::from(shape),
        })
    }
    fn elements(&self) -> Result<usize> {
        mul(self.rows as usize, self.cols as usize)
    }
    fn budget(&self, dt: ElementType, output_bytes: usize, scale_bytes: usize) -> Result<()> {
        let bytes = add(
            add(
                mul(add(self.gate.span, self.up.span)?, dt.size_bytes())?,
                output_bytes,
            )?,
            scale_bytes,
        )?;
        if bytes > MAX_TENSOR_BYTES {
            candle_core::bail!("GLU aggregate tensor budget exceeded")
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum Mode {
    Pair,
    Gptoss,
    Quant,
}
impl Mode {
    fn tag(self) -> &'static str {
        match self {
            Self::Pair => "pair",
            Self::Gptoss => "gptoss",
            Self::Quant => "quant",
        }
    }
}
#[derive(Clone, Copy)]
enum Activation {
    Plain(GluActivationType),
    Gptoss { alpha: f32, limit: f32 },
}
impl Activation {
    fn mode(self) -> Mode {
        match self {
            Self::Plain(_) => Mode::Pair,
            Self::Gptoss { .. } => Mode::Gptoss,
        }
    }
    fn validate(self) -> Result<()> {
        if let Self::Gptoss { alpha, limit } = self {
            if !alpha.is_finite() || !limit.is_finite() || limit <= 0. {
                candle_core::bail!("invalid GPT-OSS alpha/limit")
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    mode: Mode,
    dt: ElementType,
    tag: &'static str,
    rows: u32,
    cols: u32,
    gate: usize,
    up: usize,
    scale_stride: u32,
}
impl Key {
    fn new(
        g: &Geometry,
        dt: ElementType,
        tag: &'static str,
        mode: Mode,
        scale_stride: u32,
    ) -> Self {
        Self {
            mode,
            dt,
            tag,
            rows: g.rows,
            cols: g.cols,
            gate: g.gate.span,
            up: g.up.span,
            scale_stride,
        }
    }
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
fn scalar(name: &str, dt: ElementType) -> (Parameter, Argument) {
    (
        Parameter::Scalar {
            name: name.into(),
            dtype: dt,
        },
        Argument::Scalar { dtype: dt },
    )
}
fn prepare(device: &Device, k: Key) -> Result<PrevalidatedLaunchPlan> {
    let n = mul(k.rows as usize, k.cols as usize)?;
    let mut args = vec![
        tensor("gate", k.dt, vec![k.gate], Access::Read),
        tensor("up", k.dt, vec![k.up], Access::Read),
    ];
    let grid = if k.mode == Mode::Quant {
        let padded = k.scale_stride as usize;
        let cols = k.cols as usize;
        args.push(tensor(
            "out",
            ElementType::Fp8E4m3,
            vec![padded, cols],
            Access::Write,
        ));
        args.push(tensor(
            "scales",
            ElementType::F32,
            vec![cols / 128, padded],
            Access::Write,
        ));
        u32v(mul(padded, cols / 128)?)?.div_ceil(8)
    } else {
        args.push(tensor("out", k.dt, vec![n], Access::Write));
        u32v(n)?.div_ceil(BLOCK)
    };
    for name in ["rows", "cols", "gate_pitch", "up_pitch"] {
        args.push(scalar(name, ElementType::U32))
    }
    if k.mode == Mode::Quant {
        args.push(scalar("scale_stride", ElementType::U32))
    } else {
        for name in ["gate_step", "up_step"] {
            args.push(scalar(name, ElementType::U32))
        }
    }
    if k.mode == Mode::Gptoss {
        for name in ["alpha", "limit"] {
            args.push(scalar(name, ElementType::F32))
        }
    } else {
        args.push(scalar("act", ElementType::I32))
    }
    let (params, args): (Vec<_>, Vec<_>) = args.into_iter().unzip();
    let mode = k.mode.tag();
    let tag = k.tag;
    let mut request = LaunchRequest {
        operation: format!("quant.glu.{mode}.{tag}.v1"),
        cc: 0,
        args,
        grid: [grid, 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    let entry = format!("dkr_fused_glu_{mode}_{tag}");
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [BLOCK, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("GLU exact typed ABI mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}

// The packed path borrows one allocation exactly once; separate inputs may
// alias read-only, with their own checked spans and stream guards.
macro_rules! bind_pair {
    ($a:expr,$b:expr,$g:expr,$stream:expr,$ty:ty,$width:expr,$body:expr) => {{
        let a = $a.as_cuda_slice::<$ty>()?;
        let other = $b.map(|s| s.as_cuda_slice::<$ty>()).transpose()?;
        let b = other.unwrap_or(a);
        for s in [a, b] {
            if !Arc::ptr_eq(s.stream().context(), $stream.context())
                || s.stream().cu_stream() != $stream.cu_stream()
            {
                candle_core::bail!("GLU allocation stream mismatch")
            }
        }
        if add($g.gate.offset, $g.gate.span)? > a.len() || add($g.up.offset, $g.up.span)? > b.len()
        {
            candle_core::bail!("GLU allocation bounds")
        }
        let (abase, _ag) = a.device_ptr(&$stream);
        let ap = $g.gate.ptr(abase, a.len(), $width)?;
        let binding = other.map(|s| s.device_ptr(&$stream));
        let bbase = binding.as_ref().map_or(abase, |(p, _)| *p);
        let bp = $g.up.ptr(bbase, b.len(), $width)?;
        ($body)(ap, bp)
    }};
}
fn check_device(a: &CudaStorage, b: Option<&CudaStorage>) -> Result<Device> {
    let dev = Device::Cuda(a.device().clone());
    let stream = a.device().cuda_stream();
    if let Some(b) = b {
        let other = b.device().cuda_stream();
        if a.dtype() != b.dtype()
            || !dev.same_device(&Device::Cuda(b.device().clone()))
            || !Arc::ptr_eq(stream.context(), other.context())
            || stream.cu_stream() != other.cu_stream()
        {
            candle_core::bail!("GLU inputs require same dtype/context/stream")
        }
    }
    stream.context().bind_to_thread().map_err(err)?;
    Ok(dev)
}
fn execute(
    a: &CudaStorage,
    b: Option<&CudaStorage>,
    g: Geometry,
    activation: Activation,
) -> Result<(CudaStorage, Shape)> {
    activation.validate()?;
    let (dt, tag) = dtype(a.dtype())?;
    let device = check_device(a, b)?;
    let dev = a.device();
    let stream = dev.cuda_stream();
    let n = g.elements()?;
    g.budget(dt, mul(n, dt.size_bytes())?, 0)?;
    let key = Key::new(&g, dt, tag, activation.mode(), 0);
    macro_rules! run {
        ($ty:ty) => {{
            if n == 0 {
                // Empty allocations need no pointer binding or zero-grid launch.
                return Ok((
                    CudaStorage::wrap_cuda_slice(dev.alloc_zeros::<$ty>(0)?, dev.clone()),
                    g.shape,
                ));
            }
            bind_pair!(a, b, g, stream, $ty, dt.size_bytes(), |ap: u64,
                                                               bp: u64|
             -> Result<(
                CudaStorage,
                Shape
            )> {
                let mut out = unsafe { dev.alloc::<$ty>(n) }?;
                {
                    let (op, _og) = out.device_ptr_mut(&stream);
                    PLANS.with(|cache| {
                        cache.borrow_mut().with_plan(
                            key,
                            &device,
                            || prepare(&device, key),
                            |plan| {
                                unsafe {
                                    plan.with_prevalidated_launch(|func, cfg| {
                                        let (act, alpha, limit) = match activation {
                                            Activation::Plain(v) => (v as i32, 0f32, 0f32),
                                            Activation::Gptoss { alpha, limit } => {
                                                (0, alpha, limit)
                                            }
                                        };
                                        let mut l = stream.launch_builder(func);
                                        l.arg(&ap)
                                            .arg(&bp)
                                            .arg(&op)
                                            .arg(&g.rows)
                                            .arg(&g.cols)
                                            .arg(&g.gate.pitch)
                                            .arg(&g.up.pitch)
                                            .arg(&g.gate.step)
                                            .arg(&g.up.step);
                                        match activation {
                                            Activation::Plain(_) => {
                                                l.arg(&act);
                                            }
                                            Activation::Gptoss { .. } => {
                                                l.arg(&alpha).arg(&limit);
                                            }
                                        }
                                        l.launch(cfg)?;
                                        Ok(())
                                    })
                                }
                                .map_err(err)
                            },
                        )
                    })?;
                }
                Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), g.shape))
            })
        }};
    }
    match a.dtype() {
        DType::F16 => run!(half::f16),
        DType::BF16 => run!(half::bf16),
        DType::F32 => run!(f32),
        _ => candle_core::bail!("typed GLU dtype"),
    }
}
pub(super) fn pair(
    a: &CudaStorage,
    al: &Layout,
    b: &CudaStorage,
    bl: &Layout,
    act: GluActivationType,
) -> Result<(CudaStorage, Shape)> {
    execute(a, Some(b), Geometry::pair(al, bl)?, Activation::Plain(act))
}
pub(super) fn split(
    a: &CudaStorage,
    l: &Layout,
    cols: usize,
    act: GluActivationType,
) -> Result<(CudaStorage, Shape)> {
    execute(
        a,
        None,
        Geometry::packed(l, cols, false)?,
        Activation::Plain(act),
    )
}
fn tensor_output(s: CudaStorage, shape: Shape) -> Tensor {
    Tensor::from((Storage::Cuda(s), shape))
}
pub(super) fn gptoss_pair(gate: &Tensor, up: &Tensor, alpha: f32, limit: f32) -> Result<Tensor> {
    if !gate.device().is_cuda() || !gate.device().same_device(up.device()) {
        candle_core::bail!("GPT-OSS requires same CUDA device")
    }
    let gate = gate.contiguous()?;
    let up = up.contiguous()?;
    let (a, al) = gate.storage_and_layout();
    let (b, bl) = up.storage_and_layout();
    let (Storage::Cuda(a), Storage::Cuda(b)) = (&*a, &*b) else {
        candle_core::bail!("GPT-OSS CUDA storage")
    };
    let (out, shape) = execute(
        a,
        Some(b),
        Geometry::pair(al, bl)?,
        Activation::Gptoss { alpha, limit },
    )?;
    Ok(tensor_output(out, shape))
}
pub(super) fn gptoss_interleaved(
    input: &Tensor,
    cols: usize,
    alpha: f32,
    limit: f32,
) -> Result<Tensor> {
    let input = input.contiguous()?;
    let (a, l) = input.storage_and_layout();
    let Storage::Cuda(a) = &*a else {
        candle_core::bail!("GPT-OSS CUDA storage")
    };
    let (out, shape) = execute(
        a,
        None,
        Geometry::packed(l, cols, true)?,
        Activation::Gptoss { alpha, limit },
    )?;
    Ok(tensor_output(out, shape))
}

fn quant(
    a: &CudaStorage,
    b: Option<&CudaStorage>,
    g: Geometry,
    padded: usize,
    act: GluActivationType,
) -> Result<(Tensor, Tensor)> {
    if a.dtype() != DType::BF16
        || g.rows == 0
        || g.cols == 0
        || g.cols % 128 != 0
        || padded < g.rows as usize
        || g.gate.step != 1
        || g.up.step != 1
    {
        candle_core::bail!("invalid fused GLU FP8 geometry")
    }
    let device = check_device(a, b)?;
    let dev = a.device();
    let stream = dev.cuda_stream();
    let cols = g.cols as usize;
    let groups = cols / 128;
    let n = mul(padded, cols)?;
    let sn = mul(groups, padded)?;
    g.budget(ElementType::Bf16, n, mul(sn, 4)?)?;
    let scale_stride = u32v(padded)?;
    let key = Key::new(&g, ElementType::Bf16, "bf16", Mode::Quant, scale_stride);
    bind_pair!(a, b, g, stream, half::bf16, 2, |ap: u64,
                                                bp: u64|
     -> Result<(
        Tensor,
        Tensor
    )> {
        let mut out = unsafe { dev.alloc::<float8::F8E4M3>(n) }?;
        let mut scales = unsafe { dev.alloc::<f32>(sn) }?;
        {
            let (op, _og) = out.device_ptr_mut(&stream);
            let (sp, _sg) = scales.device_ptr_mut(&stream);
            let act = act as i32;
            PLANS.with(|cache| {
                cache.borrow_mut().with_plan(
                    key,
                    &device,
                    || prepare(&device, key),
                    |plan| {
                        unsafe {
                            plan.with_prevalidated_launch(|func, cfg| {
                                let mut l = stream.launch_builder(func);
                                l.arg(&ap)
                                    .arg(&bp)
                                    .arg(&op)
                                    .arg(&sp)
                                    .arg(&g.rows)
                                    .arg(&g.cols)
                                    .arg(&g.gate.pitch)
                                    .arg(&g.up.pitch)
                                    .arg(&scale_stride)
                                    .arg(&act);
                                l.launch(cfg)?;
                                Ok(())
                            })
                        }
                        .map_err(err)
                    },
                )
            })?;
        }
        let out = tensor_output(
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&[padded, cols]),
        )
        .narrow(0, 0, g.rows as usize)?;
        let scales = tensor_output(
            CudaStorage::wrap_cuda_slice(scales, dev.clone()),
            Shape::from_dims(&[groups, padded]),
        );
        Ok((out, scales))
    })
}
pub(super) fn quant_pair(
    gate: &Tensor,
    up: &Tensor,
    group: usize,
    padded: usize,
    act: GluActivationType,
) -> Result<Option<(Tensor, Tensor)>> {
    if group != 128
        || gate.dtype() != DType::BF16
        || up.dtype() != DType::BF16
        || !gate.device().is_cuda()
        || !gate.device().same_device(up.device())
        || gate.shape() != up.shape()
    {
        return Ok(None);
    }
    let Ok(g) = Geometry::pair(gate.layout(), up.layout()) else {
        return Ok(None);
    };
    if g.rows == 0 || g.cols == 0 || g.cols % 128 != 0 || padded < g.rows as usize {
        return Ok(None);
    }
    let (a, _) = gate.storage_and_layout();
    let (b, _) = up.storage_and_layout();
    let (Storage::Cuda(a), Storage::Cuda(b)) = (&*a, &*b) else {
        candle_core::bail!("GLU FP8 CUDA storage")
    };
    Ok(Some(quant(a, Some(b), g, padded, act)?))
}
pub(super) fn quant_split(
    input: &Tensor,
    cols: usize,
    group: usize,
    padded: usize,
    act: GluActivationType,
) -> Result<(Tensor, Tensor)> {
    if group != 128 || input.dtype() != DType::BF16 {
        candle_core::bail!("GLU FP8 requires BF16 and group 128")
    }
    let input = input.contiguous()?;
    let (a, l) = input.storage_and_layout();
    let Storage::Cuda(a) = &*a else {
        candle_core::bail!("GLU FP8 CUDA storage")
    };
    let g = Geometry::packed(l, cols, false)?;
    let shape = g.shape.clone();
    let (out, scales) = quant(a, None, g, padded, act)?;
    Ok((out.reshape(shape)?, scales))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_fused_glu_geometry_contract() -> Result<()> {
        let l = Layout::contiguous_with_offset(Shape::from_dims(&[3, 8]), 5);
        let g = Geometry::packed(&l, 4, false)?;
        assert_eq!((g.rows, g.cols, g.gate.span, g.up.offset), (3, 4, 20, 9));
        let l = Layout::contiguous_with_offset(Shape::from_dims(&[3, 4, 2]), 7);
        let g = Geometry::packed(&l, 4, true)?;
        assert_eq!((g.gate.step, g.up.offset, g.gate.span), (2, 8, 23));
        assert!(Geometry::packed(&l, 5, true).is_err());
        assert!(View::new(0, 3, 4, 3, 1).is_err());
        assert!(g.gate.ptr(256, 29, 2).is_err());
        assert_eq!(g.gate.ptr(256, 30, 2)?, 270);
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and paired fused-glu catalogue"]
    fn dkr_fused_glu_gpu_layout_parity() -> Result<()> {
        use super::super::ops::{
            fused_glu, fused_split_glu, gptoss_swiglu_fused, gptoss_swiglu_interleaved,
        };
        let dev = Device::new_cuda_with_stream(0)?;
        for dt in [DType::F16, DType::BF16, DType::F32] {
            let raw = Tensor::from_vec(
                (0..26).map(|i| (i as f32 - 13.) / 5.).collect::<Vec<_>>(),
                26,
                &dev,
            )?
            .to_dtype(dt)?
            .narrow(0, 1, 24)?
            .reshape((3, 8))?;
            let a = raw.narrow(1, 0, 4)?;
            let b = raw.narrow(1, 4, 4)?;
            for act in [
                GluActivationType::Silu,
                GluActivationType::Gelu,
                GluActivationType::Relu,
                GluActivationType::GeluErf,
                GluActivationType::Sigmoid,
            ] {
                let x = fused_glu(&a, &b, act)?;
                let y = fused_split_glu(&raw, 4, act)?;
                assert_eq!(
                    x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                    y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
                );
            }
            let inter = Tensor::stack(&[&a, &b], 2)?;
            let x = gptoss_swiglu_fused(&a, &b, 1.702, 7.)?;
            let y = gptoss_swiglu_interleaved(&inter, 4, 1.702, 7.)?;
            let actual = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(
                actual,
                y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
            );
            let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for ((g, u), out) in av.into_iter().zip(bv).zip(actual) {
                let g = g.min(7.);
                let u = u.clamp(-7., 7.);
                let reference = (u + 1.) * g / (1. + (-g * 1.702).exp());
                let reference = match dt {
                    DType::F16 => half::f16::from_f32(reference).to_f32(),
                    DType::BF16 => half::bf16::from_f32(reference).to_f32(),
                    _ => reference,
                };
                assert!((out - reference).abs() <= 0.016 * reference.abs().max(1.));
            }
        }
        let x = Tensor::ones((3, 256), DType::BF16, &dev)?;
        let a = x.narrow(1, 0, 128)?;
        let b = x.narrow(1, 128, 128)?;
        let (q, s) = quant_pair(&a, &b, 128, 8, GluActivationType::Silu)?
            .ok_or_else(|| err("quant pair rejected"))?;
        let (qq, ss) = quant_split(&x, 128, 128, 8, GluActivationType::Silu)?;
        assert_eq!(q.dims(), [3, 128]);
        assert_eq!(s.dims(), [1, 8]);
        assert_eq!(
            q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            qq.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
        );
        let sv = s.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(sv, ss.flatten_all()?.to_vec1::<f32>()?);
        assert_eq!(&sv[3..], &[1.; 5]);
        Ok(())
    }
}
