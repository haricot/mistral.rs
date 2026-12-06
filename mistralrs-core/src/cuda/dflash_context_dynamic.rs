//! Exact typed DFlash context; no pointer-table ABI or legacy host FFI.
use super::kernel_runtime::{kernel_cache, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{
        CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DeviceSlice, PushKernelArg,
        SyncOnDrop,
    },
    CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::{cell::RefCell, sync::Arc};

const BLOCK: u32 = 256;
const MAX_TAPS: usize = 64;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("DFlash geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err("DFlash geometry overflow"))
}
fn u32v(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(err)
}
fn budget(parts: &[(usize, usize)]) -> Result<()> {
    let b = parts
        .iter()
        .try_fold(0usize, |sum, &(n, w)| sum.checked_add(n.checked_mul(w)?));
    if b.is_none_or(|b| b > MAX_TENSOR_BYTES) {
        candle_core::bail!("DFlash aggregate typed budget exceeded")
    }
    Ok(())
}
fn dtype(dt: DType) -> Option<(ElementType, &'static str)> {
    match dt {
        DType::F16 => Some((ElementType::F16, "f16")),
        DType::BF16 => Some((ElementType::Bf16, "bf16")),
        DType::F32 => Some((ElementType::F32, "f32")),
        _ => None,
    }
}
fn range(indices: &[u32]) -> Option<u32> {
    let start = *indices.first()?;
    indices
        .iter()
        .enumerate()
        .all(|(i, &r)| u32::try_from(i).ok().and_then(|i| start.checked_add(i)) == Some(r))
        .then_some(start)
}
fn same_stream(a: &CudaStream, b: &CudaStream) -> bool {
    Arc::ptr_eq(a.context(), b.context()) && a.cu_stream() == b.cu_stream()
}
fn read<'a, T: DeviceRepr>(
    s: &'a CudaSlice<T>,
    offset: usize,
    n: usize,
    stream: &'a CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    if !same_stream(s.stream(), stream) || add(offset, n)? > s.len() {
        candle_core::bail!("DFlash allocation bounds or stream mismatch")
    }
    let (base, guard) = s.device_ptr(stream);
    let w = std::mem::size_of::<T>();
    if base == 0 || base % (w as u64) != 0 {
        candle_core::bail!("DFlash invalid pointer")
    }
    let start = base
        .checked_add(u64::try_from(mul(offset, w)?).map_err(err)?)
        .ok_or_else(|| err("DFlash pointer overflow"))?;
    start
        .checked_add(u64::try_from(mul(n, w)?).map_err(err)?)
        .ok_or_else(|| err("DFlash pointer end overflow"))?;
    Ok((start, guard))
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum Geometry {
    Pack {
        source: u32,
        rows: u32,
        width: u32,
        out_width: u32,
        gather: bool,
    },
    Keys {
        layers: u32,
        heads: u32,
        rows: u32,
        head_dim: u32,
        rot_dim: u32,
        rope_rows: u32,
    },
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    dt: ElementType,
    tag: &'static str,
    g: Geometry,
}
thread_local! {
    static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());
}
type Binding = (Parameter, Argument);
fn tensor(name: &str, dt: ElementType, shape: Vec<usize>, access: Access) -> Binding {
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
fn scalar(name: &str, dt: ElementType) -> Binding {
    (
        Parameter::Scalar {
            name: name.into(),
            dtype: dt,
        },
        Argument::Scalar { dtype: dt },
    )
}
fn prepare(device: &Device, k: Key) -> Result<PrevalidatedLaunchPlan> {
    use Access::{Read, Write};
    use ElementType::{F32, U32};
    let (entry, op, grid, bindings) = match k.g {
        Geometry::Pack {
            source,
            rows,
            width,
            out_width,
            gather,
        } => {
            let mut v = vec![tensor(
                "input",
                k.dt,
                vec![source as usize, width as usize],
                Read,
            )];
            if gather {
                v.push(tensor("indices", U32, vec![rows as usize], Read))
            }
            v.push(tensor(
                "out",
                k.dt,
                vec![rows as usize, out_width as usize],
                Write,
            ));
            for name in ["source_rows", "rows", "width", "out_width", "offset"] {
                v.push(scalar(name, U32))
            }
            if !gather {
                v.push(scalar("start", U32))
            }
            (
                if gather { "pack_gather" } else { "pack_range" },
                if gather { "pack.gather" } else { "pack.range" },
                u32v(mul(rows as usize, width as usize)?)?.div_ceil(BLOCK),
                v,
            )
        }
        Geometry::Keys {
            layers,
            heads,
            rows,
            head_dim,
            rot_dim,
            rope_rows,
        } => {
            let shape = vec![
                layers as usize,
                heads as usize,
                rows as usize,
                head_dim as usize,
            ];
            let mut v = vec![
                tensor("input", k.dt, shape.clone(), Read),
                tensor(
                    "weights",
                    k.dt,
                    vec![layers as usize, head_dim as usize],
                    Read,
                ),
                tensor(
                    "cos",
                    k.dt,
                    vec![rope_rows as usize, rot_dim as usize],
                    Read,
                ),
                tensor(
                    "sin",
                    k.dt,
                    vec![rope_rows as usize, rot_dim as usize],
                    Read,
                ),
                tensor("positions", U32, vec![rows as usize], Read),
                tensor("out", k.dt, shape, Write),
            ];
            for name in ["heads", "rows", "head_dim", "rot_dim", "rope_rows"] {
                v.push(scalar(name, U32))
            }
            v.push(scalar("eps", F32));
            (
                "context_keys",
                "keys",
                u32v(mul(mul(layers as usize, heads as usize)?, rows as usize)?)?,
                v,
            )
        }
    };
    let (params, args): (Vec<_>, Vec<_>) = bindings.into_iter().unzip();
    let mut request = LaunchRequest {
        operation: format!("dflash.context.{op}.{}.v1", k.tag),
        cc: 0,
        args,
        grid: [grid, 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = kernel_cache()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    let entry = format!("dkr_dflash_{entry}_{}", k.tag);
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [BLOCK, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("DFlash exact typed ABI mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}
fn cuda_output<T: candle_core::cuda_backend::CudaDType>(
    out: CudaSlice<T>,
    device: &candle_core::CudaDevice,
    shape: Shape,
) -> Tensor {
    Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, device.clone())),
        shape,
    ))
}
pub(crate) fn pack_taps(taps: &[Tensor], row_indices: &[u32]) -> Result<Option<Tensor>> {
    if taps.len() <= 1
        || taps.len() > MAX_TAPS
        || row_indices.is_empty()
        || !taps[0].device().is_cuda()
    {
        return Ok(None);
    }
    let Some((dt, tag)) = dtype(taps[0].dtype()) else {
        return Ok(None);
    };
    let device = taps[0].device();
    if taps.iter().any(|t| {
        t.dtype() != taps[0].dtype() || !t.device().same_device(device) || !t.is_contiguous()
    }) {
        return Ok(None);
    }
    let (batch, source_rows, _) = taps[0].dims3()?;
    let source = mul(batch, source_rows)?;
    if row_indices.iter().any(|&r| r as usize >= source) {
        return Ok(None);
    }
    let mut widths = Vec::with_capacity(taps.len());
    let mut out_width = 0usize;
    for t in taps {
        let (b, r, w) = t.dims3()?;
        if (b, r) != (batch, source_rows) || w == 0 {
            return Ok(None);
        }
        widths.push(w);
        out_width = add(out_width, w)?;
    }
    let rows = row_indices.len();
    let n = mul(rows, out_width)?;
    let (source_u, rows_u, out_width_u) = (u32v(source)?, u32v(rows)?, u32v(out_width)?);
    let start = range(row_indices);
    // Duplicate gathered rows are legal: only the actual index range matters.
    budget(&[
        (mul(source, out_width)?, dt.size_bytes()),
        (n, dt.size_bytes()),
        (if start.is_none() { rows } else { 0 }, 4),
    ])?;
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().map_err(err)?;
    let indices = if start.is_none() {
        Some(Tensor::from_vec(row_indices.to_vec(), rows, device)?)
    } else {
        None
    };
    let index_storage = indices.as_ref().map(Tensor::storage_and_layout);
    let index_binding = if let Some((s, l)) = &index_storage {
        let Storage::Cuda(s) = &**s else {
            candle_core::bail!("DFlash CUDA indices")
        };
        Some(read(
            s.as_cuda_slice::<u32>()?,
            l.start_offset(),
            rows,
            &stream,
        )?)
    } else {
        None
    };
    macro_rules! run {
        ($ty:ty) => {{
            let mut out = unsafe { dev.alloc::<$ty>(n) }?;
            {
                let (op, _og) = out.device_ptr_mut(&stream);
                let mut offset = 0usize;
                for (tap, &width) in taps.iter().zip(&widths) {
                    let (s, l) = tap.storage_and_layout();
                    let Storage::Cuda(s) = &*s else {
                        candle_core::bail!("DFlash CUDA tap")
                    };
                    let (ip, _ig) = read(
                        s.as_cuda_slice::<$ty>()?,
                        l.start_offset(),
                        mul(source, width)?,
                        &stream,
                    )?;
                    let width_u = u32v(width)?;
                    let offset_u = u32v(offset)?;
                    let key = Key {
                        dt,
                        tag,
                        g: Geometry::Pack {
                            source: source_u,
                            rows: rows_u,
                            width: width_u,
                            out_width: out_width_u,
                            gather: start.is_none(),
                        },
                    };
                    PLANS.with(|cache| {
                        cache.borrow_mut().with_plan(
                            key,
                            device,
                            || prepare(device, key),
                            |plan| {
                                unsafe {
                                    plan.with_prevalidated_launch(|func, cfg| {
                                        let mut b = stream.launch_builder(func);
                                        b.arg(&ip);
                                        if let Some((idx, _)) = &index_binding {
                                            b.arg(idx);
                                        }
                                        b.arg(&op)
                                            .arg(&source_u)
                                            .arg(&rows_u)
                                            .arg(&width_u)
                                            .arg(&out_width_u)
                                            .arg(&offset_u);
                                        if let Some(start) = &start {
                                            b.arg(start);
                                        }
                                        b.launch(cfg)?;
                                        Ok(())
                                    })
                                }
                                .map_err(err)
                            },
                        )
                    })?;
                    offset = add(offset, width)?;
                }
                if offset != out_width {
                    candle_core::bail!("DFlash packed width mismatch")
                }
            }
            Ok(Some(cuda_output(
                out,
                dev,
                Shape::from_dims(&[rows, out_width]),
            )))
        }};
    }
    match dt {
        ElementType::F16 => run!(half::f16),
        ElementType::Bf16 => run!(half::bf16),
        ElementType::F32 => run!(f32),
        _ => unreachable!(),
    }
}

pub(crate) fn context_keys(
    input: &Tensor,
    norm_weights: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    eps: f32,
) -> Result<Option<Tensor>> {
    if !input.device().is_cuda() || !input.is_contiguous() {
        return Ok(None);
    }
    let Some((dt, tag)) = dtype(input.dtype()) else {
        return Ok(None);
    };
    let device = input.device();
    if [norm_weights, cos, sin].iter().any(|t| {
        t.dtype() != input.dtype() || !t.device().same_device(device) || !t.is_contiguous()
    }) || positions.dtype() != DType::U32
        || !positions.device().same_device(device)
        || !positions.is_contiguous()
    {
        return Ok(None);
    }
    let (layers, heads, rows, head_dim) = input.dims4()?;
    let (rope_rows, rot_dim) = cos.dims2()?;
    if norm_weights.dims2()? != (layers, head_dim)
        || positions.dims1()? != rows
        || sin.dims2()? != (rope_rows, rot_dim)
        || rot_dim == 0
        || rot_dim > head_dim / 2
        || rope_rows == 0
        || layers == 0
        || heads == 0
        || rows == 0
        || !eps.is_finite()
        || eps <= 0.
    {
        return Ok(None);
    }
    let n = mul(mul(mul(layers, heads)?, rows)?, head_dim)?;
    let nw = mul(layers, head_dim)?;
    let nr = mul(rope_rows, rot_dim)?;
    budget(&[
        (n, dt.size_bytes()),
        (n, dt.size_bytes()),
        (nw, dt.size_bytes()),
        (nr, dt.size_bytes()),
        (nr, dt.size_bytes()),
        (rows, 4),
    ])?;
    let (layers_u, heads_u, rows_u, dim_u, rot_u, rope_u) = (
        u32v(layers)?,
        u32v(heads)?,
        u32v(rows)?,
        u32v(head_dim)?,
        u32v(rot_dim)?,
        u32v(rope_rows)?,
    );
    let key = Key {
        dt,
        tag,
        g: Geometry::Keys {
            layers: layers_u,
            heads: heads_u,
            rows: rows_u,
            head_dim: dim_u,
            rot_dim: rot_u,
            rope_rows: rope_u,
        },
    };
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().map_err(err)?;
    let (ps, pl) = positions.storage_and_layout();
    let Storage::Cuda(ps) = &*ps else {
        candle_core::bail!("DFlash CUDA positions")
    };
    let (pp, _pg) = read(ps.as_cuda_slice::<u32>()?, pl.start_offset(), rows, &stream)?;
    let storage = [input, norm_weights, cos, sin].map(Tensor::storage_and_layout);
    macro_rules! run {
        ($ty:ty) => {{
            let mut ptrs = Vec::with_capacity(4);
            let mut guards = Vec::with_capacity(4);
            for ((s, l), size) in storage.iter().zip([n, nw, nr, nr]) {
                let Storage::Cuda(s) = &**s else {
                    candle_core::bail!("DFlash CUDA keys input")
                };
                let (p, g) = read(s.as_cuda_slice::<$ty>()?, l.start_offset(), size, &stream)?;
                ptrs.push(p);
                guards.push(g);
            }
            let mut out = unsafe { dev.alloc::<$ty>(n) }?;
            {
                let (op, _og) = out.device_ptr_mut(&stream);
                PLANS.with(|cache| {
                    cache.borrow_mut().with_plan(
                        key,
                        device,
                        || prepare(device, key),
                        |plan| {
                            unsafe {
                                plan.with_prevalidated_launch(|func, cfg| {
                                    let mut b = stream.launch_builder(func);
                                    for p in &ptrs {
                                        b.arg(p);
                                    }
                                    b.arg(&pp)
                                        .arg(&op)
                                        .arg(&heads_u)
                                        .arg(&rows_u)
                                        .arg(&dim_u)
                                        .arg(&rot_u)
                                        .arg(&rope_u)
                                        .arg(&eps);
                                    b.launch(cfg)?;
                                    Ok(())
                                })
                            }
                            .map_err(err)
                        },
                    )
                })?;
            }
            Ok(Some(cuda_output(out, dev, input.shape().clone())))
        }};
    }
    match dt {
        ElementType::F16 => run!(half::f16),
        ElementType::Bf16 => run!(half::bf16),
        ElementType::F32 => run!(f32),
        _ => unreachable!(),
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use candle_core::{DType, Device, IndexOp, Result, Tensor};

    use super::{context_keys, pack_taps};

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_taps_match_cuda_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for indices in [vec![2u32, 3, 4], vec![4u32, 1, 5], vec![1u32, 1, 1]] {
            let first = Tensor::arange(0f32, 48f32, &device)?
                .reshape((2, 3, 8))?
                .to_dtype(DType::BF16)?;
            let second = Tensor::arange(48f32, 84f32, &device)?
                .reshape((2, 3, 6))?
                .to_dtype(DType::BF16)?;
            let actual =
                pack_taps(&[first.clone(), second.clone()], &indices)?.expect("CUDA pack path");
            let index = Tensor::from_vec(indices, (3,), &device)?;
            let first = first.reshape((6, 8))?.index_select(&index, 0)?;
            let second = second.reshape((6, 6))?.index_select(&index, 0)?;
            let expected = Tensor::cat(&[first, second], 1)?;
            assert_eq!(
                actual.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                expected.to_dtype(DType::F32)?.to_vec2::<f32>()?
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn context_keys_match_layerwise_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let layers = 3;
        let heads = 2;
        let rows = 4;
        let head_dim = 8;
        let rot_dim = head_dim / 2;
        let eps = 1e-6f32;
        let input = Tensor::arange(1f32, (layers * heads * rows * head_dim + 1) as f32, &device)?
            .affine(0.01, -0.5)?
            .reshape((layers, heads, rows, head_dim))?
            .to_dtype(DType::BF16)?;
        let weights = Tensor::arange(1f32, (layers * head_dim + 1) as f32, &device)?
            .affine(0.02, 0.5)?
            .reshape((layers, head_dim))?
            .to_dtype(DType::BF16)?;
        let positions = Tensor::from_vec(vec![1u32, 4, 2, 7], (rows,), &device)?;
        let angles = Tensor::arange(0f32, 8f32, &device)?
            .reshape((8, 1))?
            .broadcast_mul(&Tensor::from_vec(
                vec![1f32, 0.5, 0.25, 0.125],
                (1, rot_dim),
                &device,
            )?)?;
        let cos = angles.cos()?.to_dtype(DType::BF16)?;
        let sin = angles.sin()?.to_dtype(DType::BF16)?;
        let actual = context_keys(&input, &weights, &cos, &sin, &positions, eps)?
            .expect("CUDA context key path");

        let position_cos = cos.index_select(&positions, 0)?;
        let position_sin = sin.index_select(&positions, 0)?;
        let mut expected = Vec::with_capacity(layers);
        for layer in 0..layers {
            let normalized =
                candle_nn::ops::rms_norm(&input.i(layer)?.contiguous()?, &weights.i(layer)?, eps)?;
            expected.push(
                candle_nn::rotary_emb::rope(
                    &normalized.unsqueeze(0)?,
                    &position_cos,
                    &position_sin,
                )?
                .squeeze(0)?,
            );
        }
        let expected = Tensor::stack(&expected, 0)?;
        let actual = actual
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let expected = expected
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 0.02, "{actual} != {expected}");
        }
        Ok(())
    }
}
