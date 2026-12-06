//! Architecture-neutral MoE alignment, single-round activation, sum and capacity.
use super::cuda::GatedAct;
use crate::dkr_cuda::{catalog, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{
        CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DeviceSlice, PushKernelArg,
        SyncOnDrop,
    },
    CudaDevice, CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};
use half::bf16;
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::{cell::RefCell, sync::Arc};

const BLOCK: u32 = 256;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("quant MoE geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err("quant MoE geometry overflow"))
}
fn u32v(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(err)
}
fn signed_bound(v: usize) -> Result<u32> {
    if v > i32::MAX as usize {
        candle_core::bail!("quant MoE signed index bound")
    }
    u32v(v)
}
fn budget(parts: &[(usize, usize)]) -> Result<()> {
    let n = parts
        .iter()
        .try_fold(0usize, |sum, &(n, b)| sum.checked_add(n.checked_mul(b)?));
    if n.is_none_or(|n| n > MAX_TENSOR_BYTES) {
        candle_core::bail!("quant MoE aggregate tensor budget")
    }
    Ok(())
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Align {
    routes: u32,
    experts: u32,
    block: u32,
    em: u32,
    blocks: u32,
}
impl Align {
    fn new(tokens: usize, experts: usize, topk: usize, block: i32) -> Result<Self> {
        if experts == 0 || topk == 0 || block <= 0 {
            candle_core::bail!("invalid MoE alignment dimensions")
        }
        let bs = block as usize;
        let n = mul(tokens, topk)?;
        let upper = add(n, mul(experts, bs - 1)?)?;
        let em = if n < experts {
            mul(n, bs)?.min(upper)
        } else {
            upper
        };
        let blocks = em.div_ceil(bs);
        let g = Self {
            routes: signed_bound(n)?,
            experts: signed_bound(experts)?,
            block: block as u32,
            em: signed_bound(em)?,
            blocks: signed_bound(blocks)?,
        };
        budget(&[(n, 4), (em, 4), (blocks, 4), (add(experts, 1)?, 4), (1, 4)])?;
        Ok(g)
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum Stage {
    Init,
    Count,
    Prefix,
    Scatter,
}
#[derive(Clone, Copy, Eq, PartialEq)]
enum Key {
    Align(Stage, Align),
    Act {
        tokens: u32,
        hidden: u32,
    },
    Sum {
        tokens: u32,
        hidden: u32,
        topk: u32,
    },
    Capacity {
        tokens: u32,
        experts: u32,
        topk: u32,
        capacity: u32,
    },
}
thread_local! {
    static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());
}
type Binding = (Parameter, Argument);
fn tensor(name: &str, dt: ElementType, n: usize, access: Access) -> Binding {
    (
        Parameter::Tensor {
            name: name.into(),
            dtype: dt,
            rank: 1,
            access,
            representation: None,
        },
        Argument::Tensor {
            dtype: dt,
            shape: vec![n],
            contiguous: true,
            start_offset: 0,
            representation: None,
        },
    )
}
fn scalar(name: &str) -> Binding {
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
fn signature(k: Key) -> Result<(&'static str, &'static str, u32, Vec<Binding>)> {
    use Access::{Read, ReadWrite, Write};
    use ElementType::{Bf16, F32, I32, U32};
    Ok(match k {
        Key::Align(stage, g) => {
            let (n, e, em, nb) = (
                g.routes as usize,
                g.experts as usize,
                g.em as usize,
                g.blocks as usize,
            );
            let cursors = |a| tensor("cursors", I32, e + 1, a);
            let sorted = |a| tensor("sorted", I32, em, a);
            let ids = || tensor("ids", U32, n, Read);
            match stage {
                Stage::Init => (
                    "align_init",
                    "align.init",
                    u32v((e + 1).max(em))?.div_ceil(BLOCK),
                    vec![
                        cursors(Write),
                        sorted(Write),
                        scalar("experts"),
                        scalar("routes"),
                        scalar("em"),
                    ],
                ),
                Stage::Count => (
                    "align_count",
                    "align.count",
                    g.routes.div_ceil(BLOCK),
                    vec![
                        ids(),
                        cursors(ReadWrite),
                        scalar("experts"),
                        scalar("routes"),
                    ],
                ),
                Stage::Prefix => (
                    "align_prefix",
                    "align.prefix",
                    1,
                    vec![
                        cursors(ReadWrite),
                        tensor("expert_ids", I32, nb, Write),
                        tensor("total", I32, 1, Write),
                        scalar("experts"),
                        scalar("block"),
                        scalar("em"),
                        scalar("blocks"),
                    ],
                ),
                Stage::Scatter => (
                    "align_scatter",
                    "align.scatter",
                    g.routes.div_ceil(BLOCK),
                    vec![
                        ids(),
                        cursors(ReadWrite),
                        sorted(ReadWrite),
                        scalar("experts"),
                        scalar("routes"),
                        scalar("em"),
                    ],
                ),
            }
        }
        Key::Act { tokens, hidden } => {
            let n = mul(tokens as usize, hidden as usize)?;
            (
                "act_bf16",
                "act.bf16",
                u32v(n)?.div_ceil(BLOCK),
                vec![
                    tensor("input", Bf16, mul(n, 2)?, Read),
                    tensor("out", Bf16, n, Write),
                    scalar("tokens"),
                    scalar("hidden"),
                    scalar("act"),
                ],
            )
        }
        Key::Sum {
            tokens,
            hidden,
            topk,
        } => {
            let n = mul(tokens as usize, hidden as usize)?;
            (
                "sum_bf16",
                "sum.bf16",
                u32v(n)?.div_ceil(BLOCK),
                vec![
                    tensor("input", Bf16, mul(n, topk as usize)?, Read),
                    tensor("out", Bf16, n, Write),
                    scalar("tokens"),
                    scalar("hidden"),
                    scalar("topk"),
                ],
            )
        }
        Key::Capacity {
            tokens,
            experts,
            topk,
            ..
        } => {
            let n = mul(tokens as usize, topk as usize)?;
            (
                "capacity",
                "capacity",
                experts,
                vec![
                    tensor("ids", U32, n, Read),
                    tensor("weights", F32, n, Read),
                    tensor("out", F32, n, ReadWrite),
                    scalar("tokens"),
                    scalar("experts"),
                    scalar("topk"),
                    scalar("capacity"),
                ],
            )
        }
    })
}
fn prepare(device: &Device, k: Key) -> Result<PrevalidatedLaunchPlan> {
    let (tag, op, grid, bindings) = signature(k)?;
    let (params, args): (Vec<_>, Vec<_>) = bindings.into_iter().unzip();
    let mut request = LaunchRequest {
        operation: format!("quant.moe.{op}.v1"),
        cc: 0,
        args,
        grid: [grid, 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    let entry = format!("dkr_quant_moe_{tag}");
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [BLOCK, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("quant MoE exact typed ABI mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}
macro_rules! launch{
    ($dev:expr,$stream:expr,$key:expr,$($arg:expr),+ $(,)?)=>{{
        let device=Device::Cuda($dev.clone());
        let key=$key;
        PLANS.with(|cache|cache.borrow_mut().with_plan(key,&device,||prepare(&device,key),|plan|{
            unsafe{plan.with_prevalidated_launch(|func,cfg|{
                let mut l=$stream.launch_builder(func);
                $(l.arg(&$arg);)+
                l.launch(cfg)?;Ok(())
            })}.map_err(err)
        }))
    }}
}
fn same_stream(a: &CudaStream, b: &CudaStream) -> bool {
    Arc::ptr_eq(a.context(), b.context()) && a.cu_stream() == b.cu_stream()
}
fn bind_device(dev: &CudaDevice) -> Result<()> {
    dev.cuda_stream().context().bind_to_thread().map_err(err)
}
fn tensor_device(t: &Tensor, dev: &CudaDevice) -> Result<()> {
    if !t.device().same_device(&Device::Cuda(dev.clone())) {
        candle_core::bail!("quant MoE device mismatch")
    }
    let stream = t.device().as_cuda_device()?.cuda_stream();
    if !same_stream(&stream, &dev.cuda_stream()) {
        candle_core::bail!("quant MoE stream mismatch")
    }
    Ok(())
}
fn span(base: u64, len: usize, offset: usize, n: usize, width: usize) -> Result<u64> {
    if base == 0 || base % (width as u64) != 0 || add(offset, n)? > len {
        candle_core::bail!("quant MoE invalid span")
    }
    let start = base
        .checked_add(u64::try_from(mul(offset, width)?).map_err(err)?)
        .ok_or_else(|| err("quant MoE pointer overflow"))?;
    start
        .checked_add(u64::try_from(mul(n, width)?).map_err(err)?)
        .ok_or_else(|| err("quant MoE end overflow"))?;
    Ok(start)
}
fn read<'a, T: DeviceRepr>(
    s: &'a impl DevicePtr<T>,
    offset: usize,
    n: usize,
    stream: &'a CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    if !same_stream(s.stream(), stream) || add(offset, n)? > s.len() {
        candle_core::bail!("quant MoE allocation stream or bounds mismatch")
    }
    let (base, guard) = s.device_ptr(stream);
    Ok((
        span(base, s.len(), offset, n, std::mem::size_of::<T>())?,
        guard,
    ))
}

#[allow(clippy::type_complexity)]
pub(super) fn align(
    ids: &impl DevicePtr<u32>,
    tokens: usize,
    experts: usize,
    topk: usize,
    block: i32,
    dev: &CudaDevice,
) -> Result<(CudaSlice<i32>, CudaSlice<i32>, CudaSlice<i32>, usize)> {
    let g = Align::new(tokens, experts, topk, block)?;
    let stream = dev.cuda_stream();
    bind_device(dev)?;
    if !same_stream(ids.stream(), &stream) || ids.len() < g.routes as usize {
        candle_core::bail!("quant MoE alignment input span/stream")
    }
    let em = g.em as usize;
    if g.routes == 0 {
        return Ok((
            dev.alloc_zeros::<i32>(0)?,
            dev.alloc_zeros::<i32>(0)?,
            dev.alloc_zeros::<i32>(1)?,
            0,
        ));
    }
    let (ip, _ig) = read(ids, 0, g.routes as usize, &stream)?;
    let mut sorted = unsafe { dev.alloc::<i32>(em) }?;
    let mut eids = unsafe { dev.alloc::<i32>(g.blocks as usize) }?;
    let mut total = unsafe { dev.alloc::<i32>(1) }?;
    let mut cursors = unsafe { dev.alloc::<i32>(g.experts as usize + 1) }?;
    {
        let (cp, _cg) = cursors.device_ptr_mut(&stream);
        let (sp, _sg) = sorted.device_ptr_mut(&stream);
        launch!(
            dev,
            stream,
            Key::Align(Stage::Init, g),
            cp,
            sp,
            g.experts,
            g.routes,
            g.em
        )?;
    }
    {
        let (cp, _cg) = cursors.device_ptr_mut(&stream);
        launch!(
            dev,
            stream,
            Key::Align(Stage::Count, g),
            ip,
            cp,
            g.experts,
            g.routes
        )?;
    }
    {
        let (cp, _cg) = cursors.device_ptr_mut(&stream);
        let (ep, _eg) = eids.device_ptr_mut(&stream);
        let (tp, _tg) = total.device_ptr_mut(&stream);
        launch!(
            dev,
            stream,
            Key::Align(Stage::Prefix, g),
            cp,
            ep,
            tp,
            g.experts,
            g.block,
            g.em,
            g.blocks
        )?;
    }
    {
        let (cp, _cg) = cursors.device_ptr_mut(&stream);
        let (sp, _sg) = sorted.device_ptr_mut(&stream);
        launch!(
            dev,
            stream,
            Key::Align(Stage::Scatter, g),
            ip,
            cp,
            sp,
            g.experts,
            g.routes,
            g.em
        )?;
    }
    Ok((sorted, eids, total, em))
}
fn output<T: candle_core::cuda_backend::CudaDType>(
    s: CudaSlice<T>,
    dev: &CudaDevice,
    shape: Shape,
) -> Tensor {
    Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(s, dev.clone())),
        shape,
    ))
}
fn bf16_input(input: &Tensor, dev: &CudaDevice) -> Result<Tensor> {
    if input.dtype() != DType::BF16 {
        candle_core::bail!("quant MoE requires BF16")
    }
    tensor_device(input, dev)?;
    bind_device(dev)?;
    input.contiguous()
}
pub(super) fn act(input: &Tensor, d: usize, act: GatedAct, dev: &CudaDevice) -> Result<Tensor> {
    let (tokens, twod) = input.dims2()?;
    if d == 0 || twod != mul(d, 2)? {
        candle_core::bail!("quant MoE activation expects [tokens,2*d]")
    }
    let n = mul(tokens, d)?;
    let nn = mul(n, 2)?;
    budget(&[(nn, 2), (n, 2)])?;
    let key = Key::Act {
        tokens: signed_bound(tokens)?,
        hidden: signed_bound(d)?,
    };
    let (t, h) = (u32v(tokens)?, u32v(d)?);
    let input = bf16_input(input, dev)?;
    let shape = Shape::from_dims(&[tokens, d]);
    if n == 0 {
        return Ok(output(dev.alloc_zeros::<bf16>(0)?, dev, shape));
    }
    let (s, l) = input.storage_and_layout();
    let Storage::Cuda(s) = &*s else {
        candle_core::bail!("quant MoE CUDA storage")
    };
    let stream = dev.cuda_stream();
    let (ip, _ig) = read(s.as_cuda_slice::<bf16>()?, l.start_offset(), nn, &stream)?;
    let mut out = unsafe { dev.alloc::<bf16>(n) }?;
    {
        let (op, _og) = out.device_ptr_mut(&stream);
        let act = match act {
            GatedAct::GeluTanh => 0u32,
            GatedAct::Silu => 1u32,
        };
        launch!(dev, stream, key, ip, op, t, h, act)?;
    }
    Ok(output(out, dev, shape))
}
pub(super) fn sum(input: &Tensor, tokens: usize, topk: usize, dev: &CudaDevice) -> Result<Tensor> {
    let (routes, hidden) = input.dims2()?;
    if topk == 0 || routes != mul(tokens, topk)? {
        candle_core::bail!("quant MoE sum shape mismatch")
    }
    let n = mul(tokens, hidden)?;
    let nn = mul(n, topk)?;
    budget(&[(nn, 2), (n, 2)])?;
    let (t, h, k) = (
        signed_bound(tokens)?,
        signed_bound(hidden)?,
        signed_bound(topk)?,
    );
    let key = Key::Sum {
        tokens: t,
        hidden: h,
        topk: k,
    };
    let input = bf16_input(input, dev)?;
    let shape = Shape::from_dims(&[tokens, hidden]);
    if n == 0 {
        return Ok(output(dev.alloc_zeros::<bf16>(0)?, dev, shape));
    }
    let (s, l) = input.storage_and_layout();
    let Storage::Cuda(s) = &*s else {
        candle_core::bail!("quant MoE CUDA storage")
    };
    let stream = dev.cuda_stream();
    let (ip, _ig) = read(s.as_cuda_slice::<bf16>()?, l.start_offset(), nn, &stream)?;
    let mut out = unsafe { dev.alloc::<bf16>(n) }?;
    {
        let (op, _og) = out.device_ptr_mut(&stream);
        launch!(dev, stream, key, ip, op, t, h, k)?;
    }
    Ok(output(out, dev, shape))
}
pub(super) fn capacity(
    ids: &Tensor,
    weights: &Tensor,
    experts: usize,
    topk: usize,
) -> Result<Tensor> {
    if experts == 0
        || topk == 0
        || ids.dtype() != DType::U32
        || weights.dtype() != DType::F32
        || ids.shape() != weights.shape()
        || ids.dims().last().copied() != Some(topk)
    {
        candle_core::bail!("quant MoE capacity invalid routing geometry")
    }
    let tokens = ids.dims()[..ids.rank() - 1]
        .iter()
        .try_fold(1usize, |n, &d| mul(n, d))?;
    let n = mul(tokens, topk)?;
    let cap = topk.max(n / experts);
    let (t, e, k, c) = (
        signed_bound(tokens)?,
        signed_bound(experts)?,
        signed_bound(topk)?,
        signed_bound(cap)?,
    );
    signed_bound(n)?;
    budget(&[(n, 4), (n, 4), (n, 4)])?;
    let dev = weights.device().as_cuda_device()?;
    tensor_device(ids, dev)?;
    bind_device(dev)?;
    let shape = weights.shape().clone();
    if n == 0 {
        return Ok(output(dev.alloc_zeros::<f32>(0)?, dev, shape));
    }
    let ids = ids.contiguous()?;
    let weights = weights.contiguous()?;
    let (is, il) = ids.storage_and_layout();
    let (ws, wl) = weights.storage_and_layout();
    let (Storage::Cuda(is), Storage::Cuda(ws)) = (&*is, &*ws) else {
        candle_core::bail!("quant MoE CUDA storage")
    };
    let stream = dev.cuda_stream();
    let (ip, _ig) = read(is.as_cuda_slice::<u32>()?, il.start_offset(), n, &stream)?;
    let (wp, _wg) = read(ws.as_cuda_slice::<f32>()?, wl.start_offset(), n, &stream)?;
    // Invalid IDs and rejected assignments remain zero. No host uniqueness
    // assumption and no data-dependent host branch.
    let mut out = dev.alloc_zeros::<f32>(n)?;
    {
        let (op, _og) = out.device_ptr_mut(&stream);
        launch!(
            dev,
            stream,
            Key::Capacity {
                tokens: t,
                experts: e,
                topk: k,
                capacity: c
            },
            ip,
            wp,
            op,
            t,
            e,
            k,
            c
        )?;
    }
    Ok(output(out, dev, shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_quant_moe_geometry_contract() -> Result<()> {
        let g = Align::new(1, 8, 3, 16)?;
        assert_eq!((g.routes, g.em, g.blocks), (3, 48, 3));
        assert_eq!(Align::new(0, 8, 3, 16)?.em, 0);
        assert!(Align::new(2, 0, 3, 16).is_err());
        assert!(Align::new(2, 8, 3, 0).is_err());
        assert!(Align::new(usize::MAX, 8, 3, 16).is_err());
        assert!(Align::new(100_000_000, 8, 3, 16).is_err());
        assert_eq!(span(256, 8, 2, 6, 4)?, 264);
        assert!(span(256, 8, 3, 6, 4).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and paired quant-moe catalogue"]
    fn dkr_quant_moe_gpu_numeric_contract() -> Result<()> {
        let device = Device::new_cuda_with_stream(0)?;
        let dev = device.as_cuda_device()?;
        let input = Tensor::from_vec(vec![99f32, -1., 0.125, 3., 2., -3., 1., 99.], 8, &device)?
            .to_dtype(DType::BF16)?
            .narrow(0, 1, 6)?
            .reshape((1, 6))?;
        let v = input
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for activation in [GatedAct::GeluTanh, GatedAct::Silu] {
            let out = act(&input, 3, activation, dev)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for i in 0..3 {
                let g = v[i];
                let u = v[i + 3];
                let a = match activation {
                    GatedAct::GeluTanh => {
                        0.5 * g * (1. + (0.7978845608 * (g + 0.044715 * g * g * g)).tanh())
                    }
                    GatedAct::Silu => g / (1. + (-g).exp()),
                };
                assert!((out[i] - bf16::from_f32(a * u).to_f32()).abs() <= 0.015625);
            }
        }
        let x = Tensor::from_vec(vec![99f32, 1., 2., 3., 4., 5., 6., 99.], 8, &device)?
            .to_dtype(DType::BF16)?
            .narrow(0, 1, 6)?
            .reshape((3, 2))?;
        assert_eq!(
            sum(&x, 1, 3, dev)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![9., 12.]
        );
        let ids = Tensor::from_vec(vec![999u32, 0, 0, u32::MAX, 2, 1, 2, 999], 8, &device)?;
        let (storage, _) = ids.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            candle_core::bail!("CUDA test storage")
        };
        let view = storage.as_cuda_slice::<u32>()?.slice(1..7);
        let (sorted, eids, total, em) = align(&view, 3, 3, 2, 4, dev)?;
        let sorted = dev.clone_dtoh(&sorted)?;
        let eids = dev.clone_dtoh(&eids)?;
        assert_eq!(dev.clone_dtoh(&total)?[0], 12);
        assert_eq!(em, 15);
        for (start, mut expected) in [(0, vec![0, 1]), (4, vec![4]), (8, vec![3, 5])] {
            let mut actual = sorted[start..start + expected.len()].to_vec();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
            assert!(sorted[start + expected.len()..start + 4]
                .iter()
                .all(|&x| x == 6));
        }
        assert_eq!(eids, vec![0, 1, 2, -1]);
        assert!(sorted[12..].iter().all(|&x| x == 6));
        // Duplicate and invalid IDs; rank-slot priority precedes token order.
        let ids = Tensor::from_vec(vec![0u32, 0, 0, 1, 99, 1, 1, 0], (4, 2), &device)?;
        let weights = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6., 7., 8.], (4, 2), &device)?;
        assert_eq!(
            capacity(&ids, &weights, 4, 2)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![1., 0., 3., 4., 0., 0., 7., 0.]
        );
        Ok(())
    }
}
