//! Strict MXFP8 dense CUDA operations; routed MXFP8 reuses routed-quant.
use crate::typed_quant_launch::{self as q, Output};
use candle_core::{
    backend::BackendStorage, CudaStorage, DType, Device, Layout, Result, Shape, Tensor,
};
const W: Option<&str> = Some("mxfp8_e4m3_group32.v1");
const S: Option<&str> = Some("mxfp8_e8m0_group32.v1");
fn groups(l: &Layout) -> Result<usize> {
    let k = *l.dims().last().ok_or_else(|| q::err("MXFP8 rank"))?;
    if k == 0 || k % 32 != 0 || !l.is_contiguous() {
        candle_core::bail!("MXFP8 contiguous full groups required")
    }
    q::count(l.dims())
}
fn zeros(storage: &CudaStorage, dt: DType, shape: &Shape) -> Result<CudaStorage> {
    let _ = shape; // Empty tensors never launch a CUDA kernel.
    let dev = storage.device();
    macro_rules! empty {
        ($ty:ty) => {
            CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<$ty>(0) }?, dev.clone())
        };
    }
    Ok(match dt {
        DType::F32 => empty!(f32),
        DType::F16 => empty!(half::f16),
        DType::BF16 => empty!(half::bf16),
        DType::F8E4M3 => empty!(float8::F8E4M3),
        DType::U8 => empty!(u8),
        _ => candle_core::bail!("MXFP8 output dtype"),
    })
}
pub(super) fn quantize(storage: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
    let n = groups(l)?;
    let dt = storage.dtype();
    q::activation(dt)?;
    let shape = l.shape().clone();
    let device = Device::Cuda(storage.device().clone());
    if n == 0 {
        return Ok((zeros(storage, dt, &shape)?, shape));
    }
    let mut out = q::launch(
        "mxfp8",
        "quantize",
        dt,
        &device,
        &[(storage, l, "input", None)],
        &[Output::new("output", dt, n, None)],
        &[("elements", q::dim(n)?)],
        [q::dim(n.div_ceil(128))?, 1, 1],
        [128, 1, 1],
    )?;
    Ok((out.pop().unwrap(), shape))
}
pub(super) fn quantize_packed(
    storage: &CudaStorage,
    l: &Layout,
) -> Result<(CudaStorage, CudaStorage)> {
    let n = groups(l)?;
    let dt = storage.dtype();
    q::activation(dt)?;
    let device = Device::Cuda(storage.device().clone());
    if n == 0 {
        return Ok((
            zeros(storage, DType::F8E4M3, &Shape::from(0))?,
            zeros(storage, DType::U8, &Shape::from(0))?,
        ));
    }
    let mut out = q::launch(
        "mxfp8",
        "packed",
        dt,
        &device,
        &[(storage, l, "input", None)],
        &[
            Output::new("output", DType::F8E4M3, n, W),
            Output::new("scales", DType::U8, n / 32, S),
        ],
        &[("elements", q::dim(n)?)],
        [q::dim(n.div_ceil(128))?, 1, 1],
        [128, 1, 1],
    )?;
    let scales = out.pop().unwrap();
    Ok((out.pop().unwrap(), scales))
}
fn weight_geometry(w: &CudaStorage, wl: &Layout, s: &CudaStorage, sl: &Layout) -> Result<usize> {
    let n = groups(wl)?;
    let mut shape = wl.dims().to_vec();
    *shape.last_mut().unwrap() /= 32;
    if w.dtype() != DType::F8E4M3
        || s.dtype() != DType::U8
        || sl.dims() != shape.as_slice()
        || !sl.is_contiguous()
    {
        candle_core::bail!("MXFP8 weight/scale shape or dtype mismatch")
    }
    let a = w.device().cuda_stream();
    let b = s.device().cuda_stream();
    if a.context().cu_ctx() != b.context().cu_ctx() || a.cu_stream() != b.cu_stream() {
        candle_core::bail!("MXFP8 weight/scale context mismatch")
    }
    Ok(n)
}
pub(super) fn dequantize(
    w: &CudaStorage,
    wl: &Layout,
    s: &CudaStorage,
    sl: &Layout,
    dt: DType,
) -> Result<(CudaStorage, Shape)> {
    let n = weight_geometry(w, wl, s, sl)?;
    q::activation(dt)?;
    let shape = wl.shape().clone();
    let device = Device::Cuda(w.device().clone());
    if n == 0 {
        return Ok((zeros(w, dt, &shape)?, shape));
    }
    let mut out = q::launch(
        "mxfp8",
        "dequantize",
        dt,
        &device,
        &[(w, wl, "weight", W), (s, sl, "scales", S)],
        &[Output::new("output", dt, n, None)],
        &[("elements", q::dim(n)?)],
        [q::dim(n.div_ceil(128))?, 1, 1],
        [128, 1, 1],
    )?;
    Ok((out.pop().unwrap(), shape))
}
pub(super) struct Operands<'a> {
    pub input: &'a CudaStorage,
    pub input_layout: &'a Layout,
    pub weight: &'a CudaStorage,
    pub weight_layout: &'a Layout,
    pub scales: &'a CudaStorage,
    pub scale_layout: &'a Layout,
    pub indices: Option<&'a Tensor>,
}
pub(super) fn matmul(a: Operands<'_>) -> Result<(CudaStorage, Shape)> {
    if a.indices.is_some() {
        candle_core::bail!("DKR_STATIC_CLOSURE: MXFP8 routed signature requires typed routed-quant")
    }
    let (m, k) = a.input_layout.shape().dims2()?;
    let (n, wk) = a.weight_layout.shape().dims2()?;
    if k != wk || k == 0 || n == 0 || !a.input_layout.is_contiguous() {
        candle_core::bail!("MXFP8 dense geometry")
    }
    let dt = a.input.dtype();
    q::activation(dt)?;
    weight_geometry(a.weight, a.weight_layout, a.scales, a.scale_layout)?;
    let dev = a.input.device();
    let device = Device::Cuda(dev.clone());
    let elements = q::mul(m, n)?;
    let shape = Shape::from((m, n));
    q::dim(q::mul(m, k)?)?;
    q::dim(q::mul(n, k)?)?;
    q::dim(elements)?;
    if m == 0 {
        return Ok((zeros(a.input, dt, &shape)?, shape));
    }
    // Preserve original vector selection. CUDA allocations are aligned;
    // a non-aligned view uses the scalar path.
    let (op, grid, block) = if m == 1 && k >= 512 && a.weight_layout.start_offset() % 4 == 0 {
        if k <= 1024 {
            (
                "vector4",
                [q::dim(elements.div_ceil(2))?, 1, 1],
                [256, 1, 1],
            )
        } else {
            ("vector8", [q::dim(elements)?, 1, 1], [256, 1, 1])
        }
    } else if m > 1 && dt != DType::F32 && crate::cuda_device::cuda_device_info(dev).has_bf16_mma()
    {
        (
            "wmma",
            [q::dim(n.div_ceil(64))?, q::dim(m.div_ceil(16))?, 1],
            [128, 1, 1],
        )
    } else {
        ("dense", [q::dim(elements.div_ceil(4))?, 1, 1], [128, 1, 1])
    };
    let mut out = q::launch(
        "mxfp8",
        op,
        dt,
        &device,
        &[
            (a.input, a.input_layout, "input", None),
            (a.weight, a.weight_layout, "weight", W),
            (a.scales, a.scale_layout, "scales", S),
        ],
        &[Output::new("output", dt, elements, None)],
        &[("m", q::dim(m)?), ("n", q::dim(n)?), ("k", q::dim(k)?)],
        grid,
        block,
    )?;
    Ok((out.pop().unwrap(), shape))
}
