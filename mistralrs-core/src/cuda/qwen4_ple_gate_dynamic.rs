//! PLE gate is stateless: all six inputs are read-only and both outputs
//! are fresh allocations. Stateful PLE/QSA paths are not migrated here.
use super::{
    kernel_runtime::{kernel_cache, LaunchPlanCache},
    qwen4_exp::PleGateWeights,
};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

const BLOCK: u32 = 512;
const MAX_STREAMS: usize = 8;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("PLE gate geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err("PLE gate geometry overflow"))
}
fn signed(n: usize) -> Result<u32> {
    if n > i32::MAX as usize {
        candle_core::bail!("PLE gate signed dimension overflow")
    }
    u32::try_from(n).map_err(err)
}
fn dtype(d: DType) -> Result<(ElementType, &'static str)> {
    match d {
        DType::F16 => Ok((ElementType::F16, "f16")),
        DType::BF16 => Ok((ElementType::Bf16, "bf16")),
        DType::F32 => Ok((ElementType::F32, "f32")),
        _ => candle_core::bail!("PLE gate unsupported dtype {d:?}"),
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Geometry {
    tokens: u32,
    hc: u32,
    hidden: u32,
    width: usize,
    n: usize,
    v: usize,
}
impl Geometry {
    fn new(tokens: usize, hc: usize, hidden: usize, dt: ElementType) -> Result<Self> {
        if !(1..=MAX_STREAMS).contains(&hc) || hidden == 0 {
            candle_core::bail!("PLE gate invalid stream count or hidden width")
        }
        let width = mul(hc, hidden)?;
        let n = mul(tokens, width)?;
        let v = mul(tokens, hidden)?;
        let bytes = add(mul(add(mul(n, 4)?, v)?, dt.size_bytes())?, mul(width, 12)?)?;
        if bytes > MAX_TENSOR_BYTES {
            candle_core::bail!("PLE gate aggregate tensor budget")
        }
        signed(width)?;
        Ok(Self {
            tokens: signed(tokens)?,
            hc: signed(hc)?,
            hidden: signed(hidden)?,
            width,
            n,
            v,
        })
    }
}
fn span(base: u64, len: usize, offset: usize, n: usize, w: usize) -> Result<u64> {
    if base == 0 || base % (w as u64) != 0 || add(offset, n)? > len {
        candle_core::bail!("PLE gate allocation span")
    }
    let p = base
        .checked_add(u64::try_from(mul(offset, w)?).map_err(err)?)
        .ok_or_else(|| err("PLE gate pointer overflow"))?;
    p.checked_add(u64::try_from(mul(n, w)?).map_err(err)?)
        .ok_or_else(|| err("PLE gate end pointer overflow"))?;
    Ok(p)
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    g: Geometry,
    dt: ElementType,
    tag: &'static str,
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
    let g = k.g;
    let shape = vec![g.tokens as usize, g.width];
    let bindings = vec![
        tensor("key", k.dt, shape.clone(), Read),
        tensor("query", k.dt, shape.clone(), Read),
        tensor(
            "value",
            k.dt,
            vec![g.tokens as usize, g.hidden as usize],
            Read,
        ),
        tensor("w_key", F32, vec![g.width], Read),
        tensor("w_query", F32, vec![g.width], Read),
        tensor("w_conv", F32, vec![g.width], Read),
        tensor("gated", k.dt, shape.clone(), Write),
        tensor("normed", k.dt, shape, Write),
        scalar("hc", U32),
        scalar("hidden", U32),
        scalar("eps", F32),
    ];
    let (params, args): (Vec<_>, Vec<_>) = bindings.into_iter().unzip();
    let mut request = LaunchRequest {
        operation: format!("qwen4.ple.gate.{}.v1", k.tag),
        cc: 0,
        args,
        grid: [g.tokens, 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = kernel_cache()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    let entry = format!("dkr_qwen4_ple_gate_{}", k.tag);
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [BLOCK, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("PLE gate exact typed ABI mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}
pub(super) fn run(
    key: &Tensor,
    query: &Tensor,
    value: &Tensor,
    weights: PleGateWeights<'_>,
    hc: usize,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let (dt, tag) = dtype(key.dtype())?;
    let (tokens, hidden) = value.dims2()?;
    let g = Geometry::new(tokens, hc, hidden, dt)?;
    let eps = eps as f32;
    if !eps.is_finite() || eps <= 0. {
        candle_core::bail!("PLE gate invalid epsilon")
    }
    if key.dims2()? != (tokens, g.width)
        || query.dims2()? != (tokens, g.width)
        || [query, value].iter().any(|t| t.dtype() != key.dtype())
    {
        candle_core::bail!("PLE gate shape/dtype mismatch")
    }
    let device = key.device();
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    let inputs = [key, query, value, weights.key, weights.query, weights.conv];
    for (i, t) in inputs.iter().enumerate() {
        if i >= 3 && (t.dtype() != DType::F32 || t.dims1()? != g.width) {
            candle_core::bail!("PLE gate weights require F32 [hc*hidden]")
        }
        let src = t.device().as_cuda_device()?.cuda_stream();
        if src.context().cu_ctx() != stream.context().cu_ctx()
            || (src.cu_stream() != stream.cu_stream()
                && !src.context().is_managing_stream_synchronization())
        {
            candle_core::bail!(
                "PLE gate requires shared CUDA context and tracked cross-stream dependencies"
            )
        }
    }
    stream.context().bind_to_thread().map_err(err)?;
    let key_id = Key { g, dt, tag };
    let shape = Shape::from_dims(&[tokens, g.width]);
    if tokens == 0 {
        return Ok((
            Tensor::zeros(shape.clone(), key.dtype(), device)?,
            Tensor::zeros(shape, key.dtype(), device)?,
        ));
    }
    // Preserve logical row-major layout; offsets in already-contiguous views
    // are handled explicitly rather than assumed zero.
    let inputs = inputs
        .iter()
        .map(|t| t.contiguous())
        .collect::<Result<Vec<_>>>()?;
    let storages = inputs
        .iter()
        .map(Tensor::storage_and_layout)
        .collect::<Vec<_>>();
    macro_rules! run {
        ($ty:ty) => {{
            let mut ptrs = Vec::with_capacity(6);
            let mut guards = Vec::with_capacity(6);
            for (i, (s, l)) in storages.iter().enumerate() {
                let Storage::Cuda(s) = &**s else {
                    candle_core::bail!("PLE gate CUDA storage")
                };
                let n = if i < 2 {
                    g.n
                } else if i == 2 {
                    g.v
                } else {
                    g.width
                };
                macro_rules! read {
                    ($t:ty) => {{
                        let slice = s.as_cuda_slice::<$t>()?;
                        if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                            || (slice.stream().cu_stream() != stream.cu_stream()
                                && !slice
                                    .stream()
                                    .context()
                                    .is_managing_stream_synchronization())
                        {
                            candle_core::bail!("PLE gate allocation context/event mismatch")
                        }
                        let (p, guard) = slice.device_ptr(&stream);
                        let p = span(
                            p,
                            slice.len(),
                            l.start_offset(),
                            n,
                            std::mem::size_of::<$t>(),
                        )?;
                        guards.push(guard);
                        p
                    }};
                }
                ptrs.push(if i < 3 { read!($ty) } else { read!(f32) });
            }
            let mut gated = unsafe { dev.alloc::<$ty>(g.n) }?;
            let mut normed = unsafe { dev.alloc::<$ty>(g.n) }?;
            {
                let (gp, _gg) = gated.device_ptr_mut(&stream);
                let (np, _ng) = normed.device_ptr_mut(&stream);
                PLANS.with(|cache| {
                    cache.borrow_mut().with_plan(
                        key_id,
                        device,
                        || prepare(device, key_id),
                        |plan| {
                            unsafe {
                                plan.with_prevalidated_launch(|func, cfg| {
                                    let mut b = stream.launch_builder(func);
                                    for p in &ptrs {
                                        b.arg(p);
                                    }
                                    b.arg(&gp).arg(&np).arg(&g.hc).arg(&g.hidden).arg(&eps);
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
            Ok((
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(gated, dev.clone())),
                    shape.clone(),
                )),
                Tensor::from((
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(normed, dev.clone())),
                    shape,
                )),
            ))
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
mod tests {
    use super::*;
    #[test]
    fn dkr_qwen4_ple_gate_geometry_contract() -> Result<()> {
        assert_eq!(Geometry::new(3, 8, 7, ElementType::F16)?.n, 168);
        assert!(Geometry::new(3, 9, 7, ElementType::F16).is_err());
        assert!(Geometry::new(3, 0, 7, ElementType::F16).is_err());
        assert!(Geometry::new(usize::MAX, 8, 7, ElementType::F16).is_err());
        assert_eq!(span(256, 20, 3, 7, 2)?, 262);
        assert!(span(256, 9, 3, 7, 2).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and paired qwen4-ple-gate catalogue"]
    fn dkr_qwen4_ple_gate_gpu_numeric_contract() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let key = Tensor::ones((4, 16), dtype, &device)?.narrow(0, 1, 3)?;
            let query = Tensor::ones((3, 16), dtype, &device)?;
            let value = Tensor::ones((3, 4), dtype, &device)?;
            let weight = Tensor::ones(16, DType::F32, &device)?;
            let (g, n) = run(
                &key,
                &query,
                &value,
                PleGateWeights {
                    key: &weight,
                    query: &weight,
                    conv: &weight,
                },
                4,
                1e-6,
            )?;
            let score = 2f32 / (1. + 1e-6);
            let sig = 1. / (1. + (-score.sqrt()).exp());
            for x in g.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
                assert!((x - sig).abs() < 0.005);
            }
            for x in n.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
                assert!((x - 1.).abs() < 0.005);
            }
        }
        Ok(())
    }
}
