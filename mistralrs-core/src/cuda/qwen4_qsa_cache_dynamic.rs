//! Typed QSA auxiliary cache and block finalization.
//! The model scheduler owns the complete aux-write/finalize transaction.
//! Both cache mutations acquire Candle's exclusive destination storage lock.
//! Scratch and weights are independent immutable sources of distinct dtypes.
use super::{
    kernel_runtime::{kernel_cache, LaunchPlanCache},
    qwen4_exp::{QsaFinalizeArgs, TokenLayout},
};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CpuStorage, CudaStorage, DType, Device, InplaceOp3, Layout, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

const HEAD: usize = 128;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("QSA cache geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err("QSA cache geometry overflow"))
}
fn signed(n: usize) -> Result<u32> {
    if n > i32::MAX as usize {
        candle_core::bail!("QSA signed dimension overflow")
    }
    u32::try_from(n).map_err(err)
}
fn count(d: &[usize]) -> Result<usize> {
    d.iter().try_fold(1, |a, &b| mul(a, b))
}
fn dtype(d: DType) -> Result<ElementType> {
    match d {
        DType::F16 => Ok(ElementType::F16),
        DType::BF16 => Ok(ElementType::Bf16),
        DType::F32 => Ok(ElementType::F32),
        DType::U32 => Ok(ElementType::U32),
        DType::I32 => Ok(ElementType::I32),
        DType::I64 => Ok(ElementType::I64),
        _ => candle_core::bail!("QSA cache unsupported dtype {d:?}"),
    }
}
fn activation_tag(d: ElementType) -> Result<&'static str> {
    match d {
        ElementType::F16 => Ok("f16"),
        ElementType::Bf16 => Ok("bf16"),
        ElementType::F32 => Ok("f32"),
        _ => candle_core::bail!("QSA convolution requires float activation"),
    }
}
fn budget(parts: impl IntoIterator<Item = (usize, ElementType)>) -> Result<()> {
    let mut total = 0usize;
    for (n, d) in parts {
        total = add(total, mul(n, d.size_bytes())?)?;
    }
    if total > MAX_TENSOR_BYTES {
        candle_core::bail!("QSA cache aggregate tensor budget")
    }
    Ok(())
}
fn span(base: u64, len: usize, offset: usize, n: usize, w: usize) -> Result<u64> {
    if base == 0 || base % (w as u64) != 0 || add(offset, n)? > len {
        candle_core::bail!("QSA invalid allocation span")
    }
    let p = base
        .checked_add(u64::try_from(mul(offset, w)?).map_err(err)?)
        .ok_or_else(|| err("QSA pointer overflow"))?;
    p.checked_add(u64::try_from(mul(n, w)?).map_err(err)?)
        .ok_or_else(|| err("QSA end pointer overflow"))?;
    Ok(p)
}
fn same_device(t: &Tensor, device: &Device) -> Result<()> {
    if !t.device().same_device(device) {
        candle_core::bail!("QSA cache requires one CUDA device/stream")
    }
    let a = t.device().as_cuda_device()?.cuda_stream();
    let b = device.as_cuda_device()?.cuda_stream();
    if a.context().cu_ctx() != b.context().cu_ctx() || a.cu_stream() != b.cu_stream() {
        candle_core::bail!("QSA cache requires one CUDA context/stream")
    }
    Ok(())
}
fn check(t: &Tensor, device: &Device, dt: DType, shape: &[usize]) -> Result<()> {
    same_device(t, device)?;
    if t.dtype() != dt || t.dims() != shape || !t.is_contiguous() {
        candle_core::bail!("QSA cache tensor shape/dtype/layout mismatch")
    }
    Ok(())
}

fn activation(d: DType) -> Result<ElementType> {
    match d {
        DType::F16 => Ok(ElementType::F16),
        DType::BF16 => Ok(ElementType::Bf16),
        _ => candle_core::bail!("QSA cache requires F16/BF16"),
    }
}
fn rotation(half: usize) -> Result<usize> {
    if half > HEAD / 2 || half % 4 != 0 {
        candle_core::bail!("QSA cache rotary half width must be a multiple of four <=64")
    }
    add(HEAD, mul(half, 2)?)
}
fn claim_capacity(tokens: usize) -> Result<usize> {
    let n = mul(tokens, 2)?
        .max(2)
        .checked_next_power_of_two()
        .ok_or_else(|| err("QSA claim capacity overflow"))?;
    signed(n)?;
    Ok(n)
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Op {
    Claim,
    ResolveRect,
    ResolveRagged,
    Aux,
    Finalize,
}
impl Op {
    fn tag(self) -> &'static str {
        match self {
            Self::Claim => "claim",
            Self::ResolveRect => "resolve.rect",
            Self::ResolveRagged => "resolve.ragged",
            Self::Aux => "aux.write",
            Self::Finalize => "finalize",
        }
    }
    fn block(self) -> u32 {
        if self == Self::Finalize {
            256
        } else {
            128
        }
    }
    fn mutates(self) -> bool {
        matches!(self, Self::Claim | Self::Aux | Self::Finalize)
    }
}
enum Scalar {
    U(u32),
    F(f32),
}
struct Spec {
    op: Op,
    dt: ElementType,
    grid: u32,
    scalars: Vec<(&'static str, Scalar)>,
}
impl Spec {
    fn new(op: Op, dt: ElementType, grid: u32, values: &[(&'static str, u32)]) -> Self {
        Self {
            op,
            dt,
            grid,
            scalars: values.iter().map(|&(n, v)| (n, Scalar::U(v))).collect(),
        }
    }
    fn names(&self) -> (Vec<&'static str>, &'static str) {
        match self.op {
            Op::Claim => (vec!["routes"], "claims"),
            Op::ResolveRect => (vec!["tables", "kv"], "routes"),
            Op::ResolveRagged => (
                vec!["tables", "kv", "seq", "local", "starts", "lengths"],
                "routes",
            ),
            Op::Aux => (vec!["packed", "slots", "claims"], "aux"),
            Op::Finalize => (vec!["aux", "routes", "weight", "claims"], "keys"),
        }
    }
    fn ids(&self) -> Result<(String, String)> {
        let name = if matches!(self.op, Op::Aux | Op::Finalize) {
            format!("{}.{}", self.op.tag(), activation_tag(self.dt)?)
        } else {
            self.op.tag().to_owned()
        };
        Ok((
            format!("qwen4.qsa.cache.{name}.v1"),
            format!("dkr_qsa_{}", name.replace('.', "_")),
        ))
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    op: Op,
    dt: ElementType,
    grid: u32,
    spans: [usize; 9],
    types: [Option<ElementType>; 9],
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
fn prepare(device: &Device, s: &Spec, bindings: Vec<Binding>) -> Result<PrevalidatedLaunchPlan> {
    let (params, args): (Vec<_>, Vec<_>) = bindings.into_iter().unzip();
    let (operation, entry) = s.ids()?;
    let mut request = LaunchRequest {
        operation,
        cc: 0,
        args,
        grid: [s.grid, 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = kernel_cache()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != [s.op.block(), 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("QSA cache exact typed ABI mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}

fn execute(
    dst: &mut CudaStorage,
    dl: &Layout,
    srcs: &[(&CudaStorage, &Layout)],
    s: &Spec,
) -> Result<()> {
    let dev = dst.device().clone();
    let device = Device::Cuda(dev.clone());
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().map_err(err)?;
    let (names, out_name) = s.names();
    if names.len() != srcs.len() || srcs.len() + 1 > 9 || s.grid == 0 || !dl.is_contiguous() {
        candle_core::bail!("QSA cache invalid launch binding geometry")
    }
    let dn = count(dl.dims())?;
    let mut key = Key {
        op: s.op,
        dt: s.dt,
        grid: s.grid,
        spans: [0; 9],
        types: [None; 9],
    };
    let mut args = Vec::new();
    let mut ptrs = Vec::new();
    let mut guards = Vec::new();
    for (i, (storage, l)) in srcs.iter().enumerate() {
        if !l.is_contiguous() {
            candle_core::bail!("QSA cache noncontiguous source")
        }
        let n = count(l.dims())?;
        let dt = dtype(storage.dtype())?;
        if n == 0 {
            candle_core::bail!("QSA cache zero source span")
        }
        key.spans[i] = n;
        key.types[i] = Some(dt);
        args.push(tensor(names[i], dt, n, Access::Read));
    }
    let i = srcs.len();
    let dd = dtype(dst.dtype())?;
    key.spans[i] = dn;
    key.types[i] = Some(dd);
    args.push(tensor(
        out_name,
        dd,
        dn,
        if s.op.mutates() {
            Access::ReadWrite
        } else {
            Access::Write
        },
    ));
    budget(
        key.spans
            .iter()
            .copied()
            .zip(key.types)
            .filter_map(|(n, d)| d.map(|d| (n, d))),
    )?;
    for (name, v) in &s.scalars {
        let d = match v {
            Scalar::U(_) => ElementType::U32,
            Scalar::F(_) => ElementType::F32,
        };
        args.push((
            Parameter::Scalar {
                name: (*name).into(),
                dtype: d,
            },
            Argument::Scalar { dtype: d },
        ));
    }
    for (storage, l) in srcs {
        let n = count(l.dims())?;
        macro_rules! read {
            ($ty:ty) => {{
                let slice = storage.as_cuda_slice::<$ty>()?;
                if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                    || slice.stream().cu_stream() != stream.cu_stream()
                {
                    candle_core::bail!("QSA cache allocation stream mismatch")
                }
                let (base, g) = slice.device_ptr(&stream);
                let p = span(
                    base,
                    slice.len(),
                    l.start_offset(),
                    n,
                    std::mem::size_of::<$ty>(),
                )?;
                guards.push(g);
                p
            }};
        }
        ptrs.push(match storage.dtype() {
            DType::F16 => read!(half::f16),
            DType::BF16 => read!(half::bf16),
            DType::F32 => read!(f32),
            DType::U32 => read!(u32),
            DType::I32 => read!(i32),
            DType::I64 => read!(i64),
            _ => unreachable!(),
        });
    }
    macro_rules! write {
        ($ty:ty) => {{
            let slice = dst.as_cuda_slice_mut::<$ty>()?;
            if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                || slice.stream().cu_stream() != stream.cu_stream()
            {
                candle_core::bail!("QSA cache destination stream mismatch")
            }
            let len = slice.len();
            let (base, _guard) = slice.device_ptr_mut(&stream);
            let dp = span(base, len, dl.start_offset(), dn, std::mem::size_of::<$ty>())?;
            PLANS.with(|cache| {
                cache.borrow_mut().with_plan(
                    key,
                    &device,
                    || prepare(&device, s, args),
                    |plan| {
                        unsafe {
                            plan.with_prevalidated_launch(|func, cfg| {
                                let mut b = stream.launch_builder(func);
                                for p in &ptrs {
                                    b.arg(p);
                                }
                                b.arg(&dp);
                                for (_, v) in &s.scalars {
                                    match v {
                                        Scalar::U(n) => {
                                            b.arg(n);
                                        }
                                        Scalar::F(n) => {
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
            })
        }};
    }
    match dst.dtype() {
        DType::F16 => write!(half::f16),
        DType::BF16 => write!(half::bf16),
        DType::F32 => write!(f32),
        DType::I64 => write!(i64),
        _ => candle_core::bail!("QSA unsupported destination"),
    }
}
fn fresh(device: &Device, dt: DType, shape: Shape, inputs: &[&Tensor], s: &Spec) -> Result<Tensor> {
    let n = count(shape.dims())?;
    let mut parts = vec![(n, dtype(dt)?)];
    for t in inputs {
        same_device(t, device)?;
        parts.push((count(t.dims())?, dtype(t.dtype())?));
    }
    budget(parts)?;
    if n == 0 {
        return Tensor::zeros(shape, dt, device);
    }
    let dev = device.as_cuda_device()?;
    let mut dst = match dt {
        DType::F16 => {
            CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<half::f16>(n) }?, dev.clone())
        }
        DType::BF16 => {
            CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<half::bf16>(n) }?, dev.clone())
        }
        DType::F32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f32>(n) }?, dev.clone()),
        DType::I64 => CudaStorage::wrap_cuda_slice(
            if s.op == Op::Claim {
                dev.alloc_zeros::<i64>(n)?
            } else {
                unsafe { dev.alloc::<i64>(n) }?
            },
            dev.clone(),
        ),
        _ => candle_core::bail!("QSA invalid fresh output type"),
    };
    let storages = inputs
        .iter()
        .map(|t| t.storage_and_layout())
        .collect::<Vec<_>>();
    let srcs = storages
        .iter()
        .map(|(s, l)| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("QSA source is not CUDA storage")
            };
            Ok((s, *l))
        })
        .collect::<Result<Vec<_>>>()?;
    let layout = Layout::contiguous(shape.clone());
    execute(&mut dst, &layout, &srcs, s)?;
    Ok(Tensor::from((Storage::Cuda(dst), shape)))
}

// Extra inputs are read-locked before the destination lock. They are either
// fresh per-call I64 scratch or immutable F32 normalization weights, never
// the F16/BF16 cache allocation. The two potentially aliased tensor operands
// go through Candle InplaceOp3's own lock ordering and alias rejection.
struct Update<'a> {
    spec: &'a Spec,
    extra: &'a [(&'a CudaStorage, &'a Layout)],
}
impl InplaceOp3 for Update<'_> {
    fn name(&self) -> &'static str {
        "dkr_qwen4_qsa_cache_update"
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
        candle_core::bail!("QSA cache update has no CPU fallback")
    }
    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dl: &Layout,
        a: &CudaStorage,
        al: &Layout,
        b: &CudaStorage,
        bl: &Layout,
    ) -> Result<()> {
        if !matches!(dst.dtype(), DType::F16 | DType::BF16)
            || self
                .extra
                .iter()
                .any(|(s, _)| !matches!(s.dtype(), DType::I64 | DType::F32))
        {
            candle_core::bail!("QSA cache extra source dtype/alias contract")
        }
        let mut sources = vec![(a, al), (b, bl)];
        sources.extend_from_slice(self.extra);
        execute(dst, dl, &sources, self.spec)
    }
}
fn update(dst: &Tensor, a: &Tensor, b: &Tensor, extra: &[&Tensor], s: &Spec) -> Result<()> {
    let device = dst.device();
    let mut parts = vec![(count(dst.dims())?, dtype(dst.dtype())?)];
    for t in [a, b].into_iter().chain(extra.iter().copied()) {
        same_device(t, device)?;
        if !t.is_contiguous() {
            candle_core::bail!("QSA noncontiguous update source")
        }
        parts.push((count(t.dims())?, dtype(t.dtype())?));
    }
    budget(parts)?;
    if extra
        .iter()
        .any(|t| !matches!(t.dtype(), DType::I64 | DType::F32))
    {
        candle_core::bail!("QSA cache immutable extra source contract")
    }
    let storage = extra
        .iter()
        .map(|t| t.storage_and_layout())
        .collect::<Vec<_>>();
    let refs = storage
        .iter()
        .map(|(s, l)| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("QSA extra source storage")
            };
            Ok((s, *l))
        })
        .collect::<Result<Vec<_>>>()?;
    dst.inplace_op3(
        a,
        b,
        &Update {
            spec: s,
            extra: &refs,
        },
    )
}
fn claims(routes: &Tensor, tokens: usize, limit: usize) -> Result<(Tensor, u32)> {
    let device = routes.device();
    check(routes, device, DType::I64, &[tokens])?;
    let capacity = claim_capacity(tokens)?;
    let c = signed(capacity)?;
    let n = signed(tokens)?;
    let spec = Spec::new(
        Op::Claim,
        ElementType::I64,
        n.div_ceil(128),
        &[("tokens", n), ("limit", signed(limit)?), ("capacity", c)],
    );
    let claims = fresh(
        device,
        DType::I64,
        Shape::from_dims(&[capacity]),
        &[routes],
        &spec,
    )?;
    Ok((claims, c))
}
pub(super) fn aux_write(
    raw: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    slots: &Tensor,
    aux: &Tensor,
) -> Result<()> {
    let device = aux.device();
    let dt = activation(aux.dtype())?;
    let (aux_rows, width) = aux.dims2()?;
    if aux_rows == 0 || !aux.is_contiguous() {
        candle_core::bail!("QSA invalid aux cache")
    }
    signed(aux_rows)?;
    let n = count(slots.dims())?;
    let nu = signed(n)?;
    let (tokens, dim) = raw.dims2()?;
    let (ct, half) = cos.dims2()?;
    if tokens != n
        || ct != n
        || dim != HEAD
        || sin.dims2()? != (n, half)
        || width != rotation(half)?
        || slots.dtype() != DType::I64
    {
        candle_core::bail!("QSA aux input geometry mismatch")
    }
    for t in [raw, cos, sin, slots] {
        same_device(t, device)?;
    }
    if [raw, cos, sin].iter().any(|t| t.dtype() != aux.dtype()) {
        candle_core::bail!("QSA aux dtype mismatch")
    }
    if n == 0 {
        return Ok(());
    }
    let cap = claim_capacity(n)?;
    // Includes staging and both scratch buffers, not just launch arguments.
    budget([
        (mul(aux_rows, width)?, dt),
        (mul(mul(n, width)?, 2)?, dt),
        (n, ElementType::I64),
        (cap, ElementType::I64),
    ])?;
    let slots = slots.flatten_all()?.contiguous()?;
    let packed = if half == 0 {
        raw.contiguous()?
    } else {
        Tensor::cat(&[raw, cos, sin], 1)?.contiguous()?
    };
    let (claim, c) = claims(&slots, n, aux_rows)?;
    let spec = Spec::new(
        Op::Aux,
        dt,
        nu,
        &[
            ("tokens", nu),
            ("aux_rows", signed(aux_rows)?),
            ("width", signed(width)?),
            ("capacity", c),
        ],
    );
    update(aux, &packed, &slots, &[&claim], &spec)
}
fn ragged(layout: &TokenLayout) -> Result<bool> {
    match (
        &layout.tok_seq,
        &layout.tok_local,
        &layout.seq_start,
        &layout.seq_len,
    ) {
        (None, None, None, None) => Ok(false),
        (Some(_), Some(_), Some(_), Some(_)) => Ok(true),
        _ => candle_core::bail!("QSA mixed rectangular/ragged metadata"),
    }
}
fn u32_meta(t: &Tensor, device: &Device, shape: &[usize]) -> Result<Tensor> {
    same_device(t, device)?;
    if !matches!(t.dtype(), DType::U32 | DType::I32) || t.dims() != shape {
        candle_core::bail!("QSA invalid 32-bit paged metadata")
    }
    // Same physical bits for valid nonnegative values. Negative I32 values
    // become out-of-range U32 values and are rejected by the resolver.
    t.to_dtype(DType::U32)?.contiguous()
}
pub(super) fn finalize(a: QsaFinalizeArgs<'_>) -> Result<()> {
    let device = a.block_keys.device();
    let dt = activation(a.block_keys.dtype())?;
    let (aux_rows, width) = a.aux.dims2()?;
    let (key_rows, key_dim) = a.block_keys.dims2()?;
    let ratio = a.shape.ratio;
    let half = a.shape.half_rot;
    let page = a.paged.block_size;
    let (seqs, table_width) = a.paged.block_tables.dims2()?;
    let n = a.layout.n_tokens;
    let q = a.layout.q_len;
    let eps = a.eps as f32;
    let ragged = ragged(a.layout)?;
    if ratio == 0
        || page == 0
        || page % ratio != 0
        || aux_rows == 0
        || aux_rows % page != 0
        || key_rows != aux_rows / ratio
        || key_dim != HEAD
        || width != rotation(half)?
        || seqs != a.layout.n_seqs
        || q == 0
        || table_width == 0
        || (!ragged && mul(seqs, q)? != n)
        || (n > 0 && seqs == 0)
        || !eps.is_finite()
        || eps <= 0.
    {
        candle_core::bail!("QSA finalization geometry mismatch")
    }
    check(a.aux, device, a.block_keys.dtype(), &[aux_rows, width])?;
    check(
        a.block_keys,
        device,
        a.block_keys.dtype(),
        &[key_rows, HEAD],
    )?;
    check(a.norm_weight, device, DType::F32, &[HEAD])?;
    let (nu, su, qu, tw, pu, ru, au, ku) = (
        signed(n)?,
        signed(seqs)?,
        signed(q)?,
        signed(table_width)?,
        signed(page)?,
        signed(ratio)?,
        signed(aux_rows)?,
        signed(key_rows)?,
    );
    if n == 0 {
        return Ok(());
    }
    let cap = claim_capacity(n)?;
    budget([
        (mul(aux_rows, width)?, dt),
        (mul(key_rows, HEAD)?, dt),
        (HEAD, ElementType::F32),
        (mul(mul(seqs, table_width)?, 2)?, ElementType::U32),
        (mul(seqs, 2)?, ElementType::U32),
        (
            if ragged {
                add(mul(n, 2)?, mul(seqs, 2)?)?
            } else {
                0
            },
            ElementType::I32,
        ),
        (n, ElementType::I64),
        (cap, ElementType::I64),
    ])?;
    let tables = u32_meta(a.paged.block_tables, device, &[seqs, table_width])?;
    let kv = u32_meta(a.paged.kv_lens, device, &[seqs])?;
    let mut sources = vec![&tables, &kv];
    if ragged {
        let seq = a.layout.tok_seq.as_ref().unwrap();
        let local = a.layout.tok_local.as_ref().unwrap();
        let starts = a.layout.seq_start.as_ref().unwrap();
        let lengths = a.layout.seq_len.as_ref().unwrap();
        check(seq, device, DType::I32, &[n])?;
        check(local, device, DType::I32, &[n])?;
        check(starts, device, DType::I32, &[seqs])?;
        check(lengths, device, DType::I32, &[seqs])?;
        sources.extend([seq, local, starts, lengths]);
    }
    let resolve = Spec::new(
        if ragged {
            Op::ResolveRagged
        } else {
            Op::ResolveRect
        },
        ElementType::I64,
        nu.div_ceil(128),
        &[
            ("tokens", nu),
            ("seqs", su),
            ("qlen", qu),
            ("table_width", tw),
            ("page_size", pu),
            ("ratio", ru),
            ("aux_rows", au),
            ("key_rows", ku),
        ],
    );
    let routes = fresh(
        device,
        DType::I64,
        Shape::from_dims(&[n]),
        &sources,
        &resolve,
    )?;
    let (claim, c) = claims(&routes, n, aux_rows)?;
    let mut spec = Spec::new(
        Op::Finalize,
        dt,
        nu.div_ceil(8),
        &[
            ("tokens", nu),
            ("aux_rows", au),
            ("key_rows", ku),
            ("ratio", ru),
            ("half_rot", signed(half)?),
            ("width", signed(width)?),
            ("capacity", c),
        ],
    );
    spec.scalars.push(("eps", Scalar::F(eps)));
    update(
        a.block_keys,
        a.aux,
        &routes,
        &[a.norm_weight, &claim],
        &spec,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_qwen4_qsa_cache_geometry_contract() -> Result<()> {
        assert_eq!(claim_capacity(1)?, 2);
        assert_eq!(claim_capacity(3)?, 8);
        assert!(claim_capacity(usize::MAX).is_err());
        assert_eq!(rotation(32)?, 192);
        assert_eq!(rotation(0)?, 128);
        assert!(rotation(65).is_err());
        assert!(rotation(3).is_err());
        assert_eq!(span(256, 20, 3, 7, 8)?, 280);
        assert!(span(256, 9, 3, 7, 8).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and paired qwen4-qsa-cache catalogue"]
    fn dkr_qwen4_qsa_cache_gpu_conflicting_slots() -> Result<()> {
        let d = Device::new_cuda(0)?;
        for dtype in [DType::F16, DType::BF16] {
            let raw = Tensor::ones((4, 128), dtype, &d)?;
            let cos = Tensor::ones((4, 32), dtype, &d)?;
            let sin = Tensor::zeros((4, 32), dtype, &d)?;
            let aux = Tensor::zeros((8, 192), dtype, &d)?;
            let slots = Tensor::new(&[2i64, 2, 7, -1], &d)?;
            aux_write(&raw, &cos, &sin, &slots, &aux)?;
            let v = aux.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            assert!(v[2].iter().all(|&x| x == 0.));
            assert!(v[7][..160].iter().all(|&x| x == 1.));
            assert!(v[7][160..].iter().all(|&x| x == 0.));
        }
        Ok(())
    }
}
