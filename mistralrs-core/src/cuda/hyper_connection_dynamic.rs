//! Exact typed Hyper Connection. All buffers are admitted with their real
//! spans; optional normalization has its own non-null ABI.
use super::kernel_runtime::{kernel_cache, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{sys, DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| err("HC geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| err("HC geometry overflow"))
}
fn u32v(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(err)
}
fn signed(n: usize) -> Result<u32> {
    if n > i32::MAX as usize {
        candle_core::bail!("HC signed geometry overflow")
    }
    u32v(n)
}
fn dt(t: DType) -> Result<ElementType> {
    match t {
        DType::F16 => Ok(ElementType::F16),
        DType::BF16 => Ok(ElementType::Bf16),
        DType::F32 => Ok(ElementType::F32),
        _ => candle_core::bail!("HC unsupported dtype {t:?}"),
    }
}
fn tag(d: ElementType) -> &'static str {
    match d {
        ElementType::F16 => "f16",
        ElementType::Bf16 => "bf16",
        ElementType::F32 => "f32",
        _ => unreachable!(),
    }
}
fn count(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1, |n, &d| mul(n, d))
}
fn last(t: &Tensor) -> Result<(usize, usize)> {
    let Some((&cols, leading)) = t.dims().split_last() else {
        candle_core::bail!("HC needs rank >=1")
    };
    if cols == 0 {
        candle_core::bail!("HC zero columns")
    }
    Ok((count(leading)?, cols))
}
fn grouped(t: &Tensor, hc: usize) -> Result<(usize, usize, usize)> {
    let (tokens, width) = last(t)?;
    if hc == 0 || width % hc != 0 {
        candle_core::bail!("HC width must be divisible by streams")
    }
    let hidden = width / hc;
    signed(hc)?;
    signed(hidden)?;
    signed(width)?;
    Ok((tokens, hidden, width))
}
fn with_last(t: &Tensor, n: usize) -> Shape {
    let mut shape = t.dims().to_vec();
    *shape.last_mut().expect("checked rank") = n;
    Shape::from(shape)
}
fn eps32(eps: f64) -> Result<f32> {
    let e = eps as f32;
    if !e.is_finite() || e <= 0. {
        candle_core::bail!("HC invalid epsilon")
    }
    Ok(e)
}
fn row_geometry(t: &Tensor) -> Result<Option<(usize, usize)>> {
    let (rows, cols) = last(t)?;
    let strides = t.stride();
    if cols > 1 && strides[t.rank() - 1] != 1 {
        return Ok(None);
    }
    if rows == 0 {
        return Ok(Some((cols, 0)));
    }
    let mut pitch = None;
    let mut expected = None;
    for (&d, &s) in t.dims()[..t.rank() - 1]
        .iter()
        .zip(&strides[..t.rank() - 1])
        .rev()
    {
        if d <= 1 {
            continue;
        }
        if let Some(e) = expected {
            if e != s {
                return Ok(None);
            }
        } else {
            pitch = Some(s)
        }
        expected = Some(mul(d, s)?);
    }
    let p = pitch.unwrap_or(cols);
    if p < cols {
        return Ok(None);
    }
    Ok(Some((p, add(mul(rows - 1, p)?, cols)?)))
}
fn dense_rows(t: &Tensor) -> Result<(Tensor, usize, usize)> {
    if let Some((p, n)) = row_geometry(t)? {
        return Ok((t.clone(), p, n));
    }
    let t = t.contiguous()?;
    let (p, n) = row_geometry(&t)?.ok_or_else(|| err("HC row layout not dense"))?;
    Ok((t, p, n))
}
fn check_shape(t: &Tensor, shape: &Shape, dtype: DType) -> Result<()> {
    if t.shape() != shape || t.dtype() != dtype {
        candle_core::bail!("HC shape/dtype mismatch")
    }
    Ok(())
}
fn check_weight(w: &Tensor, width: usize) -> Result<()> {
    check_shape(w, &Shape::from_dims(&[width]), DType::F32)
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum Mode {
    Silu,
    Norm,
    Mix,
    Combine,
    CombineNorm,
    UpScalar,
    UpVector,
}
impl Mode {
    fn entry(self) -> &'static str {
        match self {
            Self::Silu => "silu",
            Self::Norm => "norm",
            Self::Mix => "mix",
            Self::Combine => "combine",
            Self::CombineNorm => "combine_norm",
            Self::UpScalar => "up_scalar",
            Self::UpVector => "up_vector",
        }
    }
    fn op(self) -> &'static str {
        match self {
            Self::CombineNorm => "combine.norm",
            Self::UpScalar => "up.scalar",
            Self::UpVector => "up.vector",
            _ => self.entry(),
        }
    }
    fn block(self) -> u32 {
        if self == Self::UpScalar {
            128
        } else {
            256
        }
    }
    fn up(self) -> bool {
        matches!(self, Self::UpScalar | Self::UpVector)
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    mode: Mode,
    dtype: ElementType,
    weight: ElementType,
    grid: [u32; 3],
    spans: [usize; 6],
}
thread_local! {
    static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());
}
#[derive(Clone, Copy)]
enum Bind {
    In(&'static str, usize),
    Out(&'static str, usize),
    U(&'static str, u32),
    F(&'static str, f32),
}
use Bind::{In, Out, F, U};
enum Value {
    Ptr(u64),
    U(u32),
    F(f32),
}
fn prepare(
    device: &Device,
    k: Key,
    params: Vec<Parameter>,
    args: Vec<Argument>,
) -> Result<PrevalidatedLaunchPlan> {
    let suffix = if k.mode.up() {
        format!("{}.{}", tag(k.dtype), tag(k.weight))
    } else {
        tag(k.dtype).into()
    };
    let entry = format!("dkr_hc_{}_{}", k.mode.entry(), suffix.replace('.', "_"));
    let mut request = LaunchRequest {
        operation: format!("hyper.connection.{}.{suffix}.v1", k.mode.op()),
        cc: 0,
        args,
        grid: k.grid,
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = kernel_cache()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [k.mode.block(), 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("HC exact typed ABI mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}
fn tensor_arg(name: &str, dtype: ElementType, n: usize, access: Access) -> (Parameter, Argument) {
    (
        Parameter::Tensor {
            name: name.into(),
            dtype,
            rank: 1,
            access,
            representation: None,
        },
        Argument::Tensor {
            dtype,
            shape: vec![n],
            contiguous: true,
            start_offset: 0,
            representation: None,
        },
    )
}
fn scalar(name: &str, dtype: ElementType) -> (Parameter, Argument) {
    (
        Parameter::Scalar {
            name: name.into(),
            dtype,
        },
        Argument::Scalar { dtype },
    )
}
fn span(base: u64, len: usize, offset: usize, n: usize, width: usize) -> Result<u64> {
    if base == 0 || base % (width as u64) != 0 || add(offset, n)? > len {
        candle_core::bail!("HC invalid allocation span")
    }
    let p = base
        .checked_add(u64::try_from(mul(offset, width)?).map_err(err)?)
        .ok_or_else(|| err("HC pointer overflow"))?;
    p.checked_add(u64::try_from(mul(n, width)?).map_err(err)?)
        .ok_or_else(|| err("HC end pointer overflow"))?;
    Ok(p)
}
// The geometry is independent of pointer values. Each caller has a fixed
// binding order, including separate signatures for combine with/without norm.
fn run(
    mode: Mode,
    device: &Device,
    dtype: DType,
    weight: ElementType,
    inputs: &[(&Tensor, usize)],
    shapes: &[Shape],
    grid: [u32; 3],
    bindings: &[Bind],
) -> Result<Vec<Tensor>> {
    let dtype_id = dt(dtype)?;
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().map_err(err)?;
    if inputs.len() + shapes.len() > 6 {
        candle_core::bail!("HC binding capacity")
    }
    let mut spans = [0; 6];
    let mut bytes = 0usize;
    for (i, (t, n)) in inputs.iter().enumerate() {
        spans[i] = *n;
        bytes = add(bytes, mul(*n, dt(t.dtype())?.size_bytes())?)?;
        let source = t.device().as_cuda_device()?.cuda_stream();
        if source.context().cu_ctx() != stream.context().cu_ctx() {
            candle_core::bail!("HC inputs must share CUDA context")
        }
        // Different Candle device IDs can wrap the same primary context.
        // DevicePtr guards order the read on the consumer stream.
        if source.cu_stream() != stream.cu_stream()
            && !source.context().is_managing_stream_synchronization()
        {
            candle_core::bail!("HC cross-stream input requires tracked events")
        }
    }
    let sizes = shapes
        .iter()
        .map(|s| count(s.dims()))
        .collect::<Result<Vec<_>>>()?;
    for (i, &n) in sizes.iter().enumerate() {
        spans[inputs.len() + i] = n;
        bytes = add(bytes, mul(n, dtype_id.size_bytes())?)?;
    }
    if bytes > MAX_TENSOR_BYTES {
        candle_core::bail!("HC aggregate tensor budget exceeded")
    }
    let mut outputs = Vec::with_capacity(shapes.len());
    for &n in &sizes {
        macro_rules! alloc {
            ($ty:ty) => {
                CudaStorage::wrap_cuda_slice(
                    if n == 0 {
                        dev.alloc_zeros::<$ty>(0)?
                    } else {
                        unsafe { dev.alloc::<$ty>(n) }?
                    },
                    dev.clone(),
                )
            };
        }
        outputs.push(match dtype {
            DType::F16 => alloc!(half::f16),
            DType::BF16 => alloc!(half::bf16),
            DType::F32 => alloc!(f32),
            _ => unreachable!(),
        });
    }
    if sizes.iter().all(|&n| n == 0) {
        return Ok(outputs
            .into_iter()
            .zip(shapes)
            .map(|(s, sh)| Tensor::from((Storage::Cuda(s), sh.clone())))
            .collect());
    }
    if grid.contains(&0) || sizes.contains(&0) {
        candle_core::bail!("HC invalid nonempty launch geometry")
    }
    let storages = inputs
        .iter()
        .map(|(t, _)| t.storage_and_layout())
        .collect::<Vec<_>>();
    let mut ptrs = Vec::with_capacity(inputs.len());
    let mut guards = Vec::with_capacity(inputs.len());
    for ((t, n), (s, l)) in inputs.iter().zip(&storages) {
        let Storage::Cuda(s) = &**s else {
            candle_core::bail!("HC CUDA storage expected")
        };
        macro_rules! read {
            ($ty:ty) => {{
                let slice = s.as_cuda_slice::<$ty>()?;
                if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                    || (slice.stream().cu_stream() != stream.cu_stream()
                        && !slice
                            .stream()
                            .context()
                            .is_managing_stream_synchronization())
                {
                    candle_core::bail!("HC allocation context/event tracking mismatch")
                }
                let (base, g) = slice.device_ptr(&stream);
                let p = span(
                    base,
                    slice.len(),
                    l.start_offset(),
                    *n,
                    std::mem::size_of::<$ty>(),
                )?;
                guards.push(g);
                p
            }};
        }
        ptrs.push(match t.dtype() {
            DType::F16 => read!(half::f16),
            DType::BF16 => read!(half::bf16),
            DType::F32 => read!(f32),
            _ => unreachable!(),
        });
    }
    {
        let mut out_ptrs = Vec::with_capacity(outputs.len());
        let mut out_guards = Vec::with_capacity(outputs.len());
        for out in &mut outputs {
            macro_rules! write {
                ($ty:ty) => {{
                    let (p, g) = out.as_cuda_slice_mut::<$ty>()?.device_ptr_mut(&stream);
                    out_guards.push(g);
                    p
                }};
            }
            out_ptrs.push(match dtype {
                DType::F16 => write!(half::f16),
                DType::BF16 => write!(half::bf16),
                DType::F32 => write!(f32),
                _ => unreachable!(),
            });
        }
        let mut params = Vec::with_capacity(bindings.len());
        let mut args = Vec::with_capacity(bindings.len());
        let mut values = Vec::with_capacity(bindings.len());
        for &binding in bindings {
            let ((p, a), v) = match binding {
                In(name, i) => (
                    tensor_arg(name, dt(inputs[i].0.dtype())?, inputs[i].1, Access::Read),
                    Value::Ptr(ptrs[i]),
                ),
                Out(name, i) => (
                    tensor_arg(name, dtype_id, sizes[i], Access::Write),
                    Value::Ptr(out_ptrs[i]),
                ),
                U(name, n) => (scalar(name, ElementType::U32), Value::U(n)),
                F(name, n) => (scalar(name, ElementType::F32), Value::F(n)),
            };
            params.push(p);
            args.push(a);
            values.push(v);
        }
        let key = Key {
            mode,
            dtype: dtype_id,
            weight,
            grid,
            spans,
        };
        PLANS.with(|cache| {
            cache.borrow_mut().with_plan(
                key,
                device,
                || prepare(device, key, params, args),
                |plan| {
                    unsafe {
                        plan.with_prevalidated_launch(|func, cfg| {
                            let mut b = stream.launch_builder(func);
                            for v in &values {
                                match v {
                                    Value::Ptr(p) => {
                                        b.arg(p);
                                    }
                                    Value::U(n) => {
                                        b.arg(n);
                                    }
                                    Value::F(n) => {
                                        b.arg(n);
                                    }
                                }
                            }
                            b.launch(cfg)?;
                            Ok(())
                        })
                    }
                    .map_err(err)
                },
            )
        })?;
    }
    drop(guards);
    Ok(outputs
        .into_iter()
        .zip(shapes)
        .map(|(s, sh)| Tensor::from((Storage::Cuda(s), sh.clone())))
        .collect())
}
fn one(mut outputs: Vec<Tensor>) -> Result<Tensor> {
    outputs.pop().ok_or_else(|| err("HC missing output"))
}

pub(crate) fn hc_silu(lo: &Tensor, hc: usize) -> Result<Tensor> {
    if hc == 0 {
        candle_core::bail!("HC zero streams")
    }
    let (lo, pitch, span) = dense_rows(lo)?;
    let (rows, cols) = last(&lo)?;
    let n = mul(rows, cols)?;
    let bindings = [
        In("input", 0),
        Out("out", 0),
        U("elements", u32v(n)?),
        U("columns", u32v(cols)?),
        U("pitch", u32v(pitch)?),
        U("hc", signed(hc)?),
    ];
    one(run(
        Mode::Silu,
        lo.device(),
        lo.dtype(),
        dt(lo.dtype())?,
        &[(&lo, span)],
        &[lo.shape().clone()],
        [u32v(n)?.div_ceil(256), 1, 1],
        &bindings,
    )?)
}
pub(crate) fn hc_norm(x: &Tensor, weight: &Tensor, hc: usize, eps: f64) -> Result<Tensor> {
    let (tokens, hidden, width) = grouped(x, hc)?;
    check_weight(weight, width)?;
    let e = eps32(eps)?;
    let n = mul(tokens, width)?;
    let rows = mul(tokens, hc)?;
    let x = x.contiguous()?;
    let weight = weight.contiguous()?;
    let bindings = [
        In("input", 0),
        In("weight", 1),
        Out("out", 0),
        U("hc", signed(hc)?),
        U("hidden", signed(hidden)?),
        F("eps", e),
    ];
    one(run(
        Mode::Norm,
        x.device(),
        x.dtype(),
        ElementType::F32,
        &[(&x, n), (&weight, width)],
        &[x.shape().clone()],
        [u32v(rows)?, 1, 1],
        &bindings,
    )?)
}
pub(crate) fn hc_mix(xn: &Tensor, gate: &Tensor, hc: usize) -> Result<Tensor> {
    let (tokens, hidden, width) = grouped(xn, hc)?;
    check_shape(gate, xn.shape(), xn.dtype())?;
    let n = mul(tokens, width)?;
    let m = mul(tokens, hidden)?;
    let xn = xn.contiguous()?;
    let gate = gate.contiguous()?;
    let bindings = [
        In("input", 0),
        In("gate", 1),
        Out("out", 0),
        U("elements", u32v(m)?),
        U("hc", signed(hc)?),
        U("hidden", signed(hidden)?),
    ];
    one(run(
        Mode::Mix,
        xn.device(),
        xn.dtype(),
        dt(xn.dtype())?,
        &[(&xn, n), (&gate, n)],
        &[with_last(&xn, hidden)],
        [u32v(m)?.div_ceil(256), 1, 1],
        &bindings,
    )?)
}
pub(crate) fn hc_combine(
    res: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
) -> Result<(Tensor, Option<Tensor>)> {
    let (tokens, hidden, width) = grouped(res, hc)?;
    check_shape(block_out, &with_last(res, hidden), res.dtype())?;
    check_shape(inject, &with_last(res, hc), res.dtype())?;
    if let Some(w) = next_norm {
        check_weight(w, width)?;
    }
    let n = mul(tokens, width)?;
    let m = mul(tokens, hidden)?;
    let rows = mul(tokens, hc)?;
    let res = res.contiguous()?;
    let block = block_out.contiguous()?;
    let (inject, pitch, span) = dense_rows(inject)?;
    let weight = next_norm.map(Tensor::contiguous).transpose()?;
    let mut inputs = vec![(&res, n), (&block, m), (&inject, span)];
    let mut shapes = vec![res.shape().clone()];
    let mut bindings = vec![In("res", 0), In("block", 1), In("inject", 2), Out("out", 0)];
    let mode = if let Some(w) = &weight {
        inputs.push((w, width));
        shapes.push(res.shape().clone());
        bindings.extend([In("weight", 3), Out("normed", 1)]);
        Mode::CombineNorm
    } else {
        Mode::Combine
    };
    bindings.extend([
        U("pitch", u32v(pitch)?),
        U("hc", signed(hc)?),
        U("hidden", signed(hidden)?),
    ]);
    if weight.is_some() {
        bindings.push(F("eps", eps32(eps)?));
    }
    let mut outputs = run(
        mode,
        res.device(),
        res.dtype(),
        ElementType::F32,
        &inputs,
        &shapes,
        [u32v(rows)?, 1, 1],
        &bindings,
    )?
    .into_iter();
    Ok((
        outputs.next().ok_or_else(|| err("HC missing residual"))?,
        outputs.next(),
    ))
}
fn aligned_16(t: &Tensor) -> Result<bool> {
    let (s, l) = t.storage_and_layout();
    let Storage::Cuda(s) = &*s else {
        return Ok(false);
    };
    let stream = s.device().cuda_stream();
    macro_rules! aligned {
        ($ty:ty) => {{
            let slice = s.as_cuda_slice::<$ty>()?;
            let (p, _g) = slice.device_ptr(&stream);
            span(p, slice.len(), l.start_offset(), count(t.dims())?, 2)? % 16 == 0
        }};
    }
    Ok(match t.dtype() {
        DType::F16 => aligned!(half::f16),
        DType::BF16 => aligned!(half::bf16),
        _ => false,
    })
}
pub(crate) fn try_hc_up_mix(
    xn: &Tensor,
    lo: &Tensor,
    projection: &dyn mistralrs_quant::QuantMethod,
    hc: usize,
) -> Result<Option<Tensor>> {
    if !xn.device().is_cuda()
        || !matches!(xn.dtype(), DType::BF16 | DType::F16)
        || projection.has_bias()
        || projection.is_dynamic_lora_active()
        || projection.stats_snapshot().is_some()
    {
        return Ok(None);
    }
    let (tokens, hidden, width) = grouped(xn, hc)?;
    if tokens > 1 {
        #[cfg(feature = "cutile")]
        if let Some(weight) = projection.unquant_forward_weight() {
            return mistralrs_quant::cutile::try_hc_prefill_up_mix(xn, lo, &weight, hc);
        }
        return Ok(None);
    }
    if tokens == 0 {
        return Ok(None);
    }
    let Some((weight, _)) = projection.unquant_weight_bias() else {
        return Ok(None);
    };
    if !weight.device().same_device(xn.device())
        || !weight.is_contiguous()
        || !matches!(weight.dtype(), DType::F16 | DType::BF16)
    {
        return Ok(None);
    }
    let (lt, rank) = last(lo)?;
    if lt != tokens
        || lo.dtype() != xn.dtype()
        || lo.shape() != &with_last(xn, rank)
        || weight.dims2()? != (width, rank)
    {
        candle_core::bail!("HC up-mix shape/dtype mismatch")
    }
    let xn = xn.contiguous()?;
    let lo = lo.contiguous()?;
    let dev = xn.device().as_cuda_device()?;
    let mp = dev
        .cuda_stream()
        .context()
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map_err(err)?;
    let threshold = mul(usize::try_from(mp).map_err(err)?, 32)?;
    // Preserve the historical vector eligibility, not a hard-coded SM table.
    let vector = rank >= 64
        && rank % 8 == 0
        && hidden >= threshold
        && aligned_16(&lo)?
        && aligned_16(&weight)?;
    let mode = if vector {
        Mode::UpVector
    } else {
        Mode::UpScalar
    };
    let grid = [
        u32v(hidden)?.div_ceil(if vector { 32 } else { 4 }),
        u32v(tokens)?,
        1,
    ];
    let bindings = [
        In("lo", 0),
        In("weight", 1),
        In("input", 2),
        Out("out", 0),
        U("hidden", signed(hidden)?),
        U("rank", signed(rank)?),
        U("hc", signed(hc)?),
    ];
    Ok(Some(one(run(
        mode,
        xn.device(),
        xn.dtype(),
        dt(weight.dtype())?,
        &[
            (&lo, mul(tokens, rank)?),
            (&weight, mul(width, rank)?),
            (&xn, mul(tokens, width)?),
        ],
        &[with_last(&xn, hidden)],
        grid,
        &bindings,
    )?)?))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_hc_checked_span_and_geometry() -> Result<()> {
        assert_eq!(span(256, 20, 3, 7, 2)?, 262);
        assert!(span(256, 9, 3, 7, 2).is_err());
        assert!(span(u64::MAX - 1, 4, 1, 1, 2).is_err());
        assert!(eps32(f64::NAN).is_err());
        assert!(signed(i32::MAX as usize + 1).is_err());
        Ok(())
    }
}
