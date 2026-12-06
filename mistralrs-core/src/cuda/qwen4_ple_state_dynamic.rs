//! PLE hash and convolution state. Read phases write fresh outputs;
//! update phases use Candle's non-aliased InplaceOp3 write lock.
//! The caller owns the hybrid-cache transaction across both launches.
use super::{
    kernel_runtime::{kernel_cache, LaunchPlanCache},
    qwen4_exp::{PleConvArgs, Q4PleHashParams, TokenLayout},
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

const PARAMS: usize = 8 + 64 + 64;
const MAX_STATE: usize = 16;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("PLE state geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err("PLE state geometry overflow"))
}
fn signed(n: usize) -> Result<u32> {
    if n > i32::MAX as usize {
        candle_core::bail!("PLE signed dimension overflow")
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
        _ => candle_core::bail!("PLE state unsupported dtype {d:?}"),
    }
}
fn activation_tag(d: ElementType) -> Result<&'static str> {
    match d {
        ElementType::F16 => Ok("f16"),
        ElementType::Bf16 => Ok("bf16"),
        ElementType::F32 => Ok("f32"),
        _ => candle_core::bail!("PLE convolution requires float activation"),
    }
}
fn budget(parts: impl IntoIterator<Item = (usize, ElementType)>) -> Result<()> {
    let mut total = 0usize;
    for (n, d) in parts {
        total = add(total, mul(n, d.size_bytes())?)?;
    }
    if total > MAX_TENSOR_BYTES {
        candle_core::bail!("PLE state aggregate tensor budget")
    }
    Ok(())
}
fn span(base: u64, len: usize, offset: usize, n: usize, w: usize) -> Result<u64> {
    if base == 0 || base % (w as u64) != 0 || add(offset, n)? > len {
        candle_core::bail!("PLE invalid allocation span")
    }
    let p = base
        .checked_add(u64::try_from(mul(offset, w)?).map_err(err)?)
        .ok_or_else(|| err("PLE pointer overflow"))?;
    p.checked_add(u64::try_from(mul(n, w)?).map_err(err)?)
        .ok_or_else(|| err("PLE end pointer overflow"))?;
    Ok(p)
}
fn same_device(t: &Tensor, device: &Device) -> Result<()> {
    if !t.device().same_device(device) {
        candle_core::bail!("PLE state requires one CUDA device/stream")
    }
    let a = t.device().as_cuda_device()?.cuda_stream();
    let b = device.as_cuda_device()?.cuda_stream();
    if a.context().cu_ctx() != b.context().cu_ctx() || a.cu_stream() != b.cu_stream() {
        candle_core::bail!("PLE state requires one CUDA context/stream")
    }
    Ok(())
}
fn check(t: &Tensor, device: &Device, dt: DType, shape: &[usize]) -> Result<()> {
    same_device(t, device)?;
    if t.dtype() != dt || t.dims() != shape || !t.is_contiguous() {
        candle_core::bail!("PLE state tensor shape/dtype/layout mismatch")
    }
    Ok(())
}

// The model owns immutable, device-resident parameters, not a pointer to a
// host C structure. I64 storage transports the exact U64 multiplier bits.
pub(crate) struct PleHashDeviceParams {
    data: Tensor,
    ngram: u32,
    hpn: u32,
    heads: u32,
    eos: u32,
}
impl PleHashDeviceParams {
    pub(crate) fn new(p: &Q4PleHashParams, device: &Device) -> Result<Self> {
        let n = usize::try_from(p.ngram_size).map_err(err)?;
        let hpn = usize::try_from(p.heads_per_ngram).map_err(err)?;
        let heads = usize::try_from(p.num_heads).map_err(err)?;
        if !(2..=8).contains(&n)
            || hpn == 0
            || heads == 0
            || heads > 64
            || mul(n - 1, hpn)? != heads
        {
            candle_core::bail!("PLE invalid hash dimensions")
        }
        for (&v, &o) in p.vocab_sizes[..heads].iter().zip(&p.offsets[..heads]) {
            if v == 0 || o.checked_add(v - 1).is_none_or(|end| end > i64::MAX as u64) {
                candle_core::bail!("PLE hash vocabulary/offset exceeds signed index range")
            }
        }
        let bits = p
            .multipliers
            .iter()
            .chain(&p.vocab_sizes)
            .chain(&p.offsets)
            .map(|&x| x as i64)
            .collect::<Vec<_>>();
        let data = Tensor::from_vec(bits, PARAMS, device)?;
        Ok(Self {
            data,
            ngram: signed(n)?,
            hpn: signed(hpn)?,
            heads: signed(heads)?,
            eos: p.eos,
        })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Geometry {
    tokens: u32,
    seqs: u32,
    qlen: u32,
    pool: u32,
    ragged: bool,
}
impl Geometry {
    fn new(l: &TokenLayout, pool: usize) -> Result<Self> {
        let ragged = match (&l.tok_seq, &l.tok_local, &l.seq_start, &l.seq_len) {
            (None, None, None, None) => false,
            (Some(_), Some(_), Some(_), Some(_)) => true,
            _ => candle_core::bail!("PLE mixed rectangular/ragged metadata"),
        };
        if pool == 0
            || l.q_len == 0
            || (l.n_tokens > 0 && l.n_seqs == 0)
            || (!ragged && mul(l.n_seqs, l.q_len)? != l.n_tokens)
        {
            candle_core::bail!("PLE invalid token layout")
        }
        Ok(Self {
            tokens: signed(l.n_tokens)?,
            seqs: signed(l.n_seqs)?,
            qlen: signed(l.q_len)?,
            pool: signed(pool)?,
            ragged,
        })
    }
    fn scalars(self) -> Vec<(&'static str, u32)> {
        vec![
            ("tokens_n", self.tokens),
            ("seqs", self.seqs),
            ("qlen", self.qlen),
            ("pool", self.pool),
        ]
    }
}
struct Metadata<'a> {
    g: Geometry,
    packed: Tensor,
    seq: Option<&'a Tensor>,
    local: Option<&'a Tensor>,
}
impl<'a> Metadata<'a> {
    fn new(l: &'a TokenLayout, slots: &Tensor, pool: usize, device: &Device) -> Result<Self> {
        let g = Geometry::new(l, pool)?;
        check(slots, device, DType::U32, &[l.n_seqs])?;
        let packed = if g.ragged {
            let seq = l.tok_seq.as_ref().unwrap();
            let local = l.tok_local.as_ref().unwrap();
            let start = l.seq_start.as_ref().unwrap();
            let len = l.seq_len.as_ref().unwrap();
            check(seq, device, DType::I32, &[l.n_tokens])?;
            check(local, device, DType::I32, &[l.n_tokens])?;
            check(start, device, DType::I32, &[l.n_seqs])?;
            check(len, device, DType::I32, &[l.n_seqs])?;
            budget([
                (mul(l.n_seqs, 5)?, ElementType::U32),
                (mul(l.n_tokens, 2)?, ElementType::I32),
            ])?;
            // No host readback. The rectangular graph path does not pack or upload metadata.
            let start = start.to_dtype(DType::U32)?;
            let len = len.to_dtype(DType::U32)?;
            Tensor::cat(&[slots, &start, &len], 0)?
        } else {
            slots.clone()
        };
        Ok(Self {
            g,
            packed,
            seq: l.tok_seq.as_ref(),
            local: l.tok_local.as_ref(),
        })
    }
    fn read_inputs(&self) -> Vec<&Tensor> {
        let mut v = vec![&self.packed];
        if let (Some(s), Some(l)) = (self.seq, self.local) {
            v.extend([s, l]);
        }
        v
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Op {
    Hash,
    History,
    Conv,
    ConvStateless,
    ConvUpdate,
}
impl Op {
    fn tag(self) -> &'static str {
        match self {
            Self::Hash => "hash",
            Self::History => "history",
            Self::Conv => "conv",
            Self::ConvStateless => "conv.stateless",
            Self::ConvUpdate => "conv.update",
        }
    }
    fn block(self) -> u32 {
        match self {
            Self::Hash => 128,
            Self::History => 64,
            _ => 256,
        }
    }
    fn update(self) -> bool {
        matches!(self, Self::History | Self::ConvUpdate)
    }
}
struct Spec {
    op: Op,
    g: Geometry,
    dt: ElementType,
    grid: u32,
    scalars: Vec<(&'static str, u32)>,
}
impl Spec {
    fn new(op: Op, g: Geometry, dt: ElementType, grid: u32, extra: &[(&'static str, u32)]) -> Self {
        let mut scalars = g.scalars();
        scalars.extend_from_slice(extra);
        Self {
            op,
            g,
            dt,
            grid,
            scalars,
        }
    }
    fn names(&self) -> (Vec<&'static str>, &'static str) {
        let mut names = match self.op {
            Op::Hash => vec!["tokens", "history", "params"],
            Op::History => vec!["tokens"],
            Op::Conv => vec!["normed", "gated", "residual", "weight", "state"],
            Op::ConvStateless => vec!["normed", "gated", "residual", "weight"],
            Op::ConvUpdate => vec!["normed"],
        };
        names.push("meta");
        if self.g.ragged && !self.op.update() {
            names.extend(["seq", "local"])
        }
        let dst = match self.op {
            Op::History => "history",
            Op::ConvUpdate => "state",
            _ => "out",
        };
        (names, dst)
    }
    fn ids(&self) -> Result<(String, String)> {
        let mode = if self.g.ragged { "ragged" } else { "rect" };
        let suffix = if matches!(self.op, Op::Hash | Op::History) {
            mode.to_owned()
        } else {
            format!("{mode}.{}", activation_tag(self.dt)?)
        };
        let name = format!("{}.{}", self.op.tag(), suffix);
        Ok((
            format!("qwen4.ple.{name}.v1"),
            format!("dkr_qwen4_ple_{}", name.replace('.', "_")),
        ))
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    op: Op,
    ragged: bool,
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
        candle_core::bail!("PLE state exact typed ABI mismatch")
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
        candle_core::bail!("PLE state invalid launch binding geometry")
    }
    let dn = count(dl.dims())?;
    let mut key = Key {
        op: s.op,
        ragged: s.g.ragged,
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
            candle_core::bail!("PLE state noncontiguous source")
        }
        let n = count(l.dims())?;
        let dt = dtype(storage.dtype())?;
        if n == 0 {
            candle_core::bail!("PLE state zero source span")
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
        if s.op.update() {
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
    for (name, _) in &s.scalars {
        args.push((
            Parameter::Scalar {
                name: (*name).into(),
                dtype: ElementType::U32,
            },
            Argument::Scalar {
                dtype: ElementType::U32,
            },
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
                    candle_core::bail!("PLE state allocation stream mismatch")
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
                candle_core::bail!("PLE state destination stream mismatch")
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
                                    b.arg(v);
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
        _ => candle_core::bail!("PLE unsupported destination"),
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
        DType::I64 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<i64>(n) }?, dev.clone()),
        _ => candle_core::bail!("PLE invalid fresh output type"),
    };
    let storages = inputs
        .iter()
        .map(|t| t.storage_and_layout())
        .collect::<Vec<_>>();
    let srcs = storages
        .iter()
        .map(|(s, l)| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("PLE source is not CUDA storage")
            };
            Ok((s, *l))
        })
        .collect::<Result<Vec<_>>>()?;
    let layout = Layout::contiguous(shape.clone());
    execute(&mut dst, &layout, &srcs, s)?;
    Ok(Tensor::from((Storage::Cuda(dst), shape)))
}
struct Update<'a>(&'a Spec);
impl InplaceOp3 for Update<'_> {
    fn name(&self) -> &'static str {
        "dkr_qwen4_ple_state_update"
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
        candle_core::bail!("PLE state update has no CPU fallback")
    }
    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dl: &Layout,
        input: &CudaStorage,
        il: &Layout,
        meta: &CudaStorage,
        ml: &Layout,
    ) -> Result<()> {
        execute(dst, dl, &[(input, il), (meta, ml)], self.0)
    }
}
pub(super) fn hash(
    tokens: &Tensor,
    layout: &TokenLayout,
    hist: &Tensor,
    slots: &Tensor,
    p: &PleHashDeviceParams,
) -> Result<Tensor> {
    let device = tokens.device();
    let (pool, hist_len) = hist.dims2()?;
    if !(1..=8).contains(&hist_len) {
        candle_core::bail!("PLE history length outside kernel capacity")
    }
    check(hist, device, DType::F32, &[pool, hist_len])?;
    check(&p.data, device, DType::I64, &[PARAMS])?;
    if tokens.dtype() != DType::U32 || count(tokens.dims())? != layout.n_tokens {
        candle_core::bail!("PLE token count/dtype mismatch")
    }
    let tokens = tokens.flatten_all()?.contiguous()?;
    let m = Metadata::new(layout, slots, pool, device)?;
    let g = m.g;
    let shape = Shape::from_dims(&[layout.n_tokens, p.heads as usize]);
    if g.tokens == 0 {
        return Tensor::zeros(shape, DType::I64, device);
    }
    let h = signed(hist_len)?;
    let mut inputs = vec![&tokens, hist, &p.data];
    inputs.extend(m.read_inputs());
    let read = Spec::new(
        Op::Hash,
        g,
        ElementType::I64,
        g.tokens.div_ceil(128),
        &[
            ("hist_len", h),
            ("ngram", p.ngram),
            ("hpn", p.hpn),
            ("heads", p.heads),
            ("eos", p.eos),
        ],
    );
    let out = fresh(device, DType::I64, shape, &inputs, &read)?;
    let update = Spec::new(
        Op::History,
        g,
        ElementType::F32,
        g.seqs.div_ceil(64),
        &[("hist_len", h)],
    );
    // Candle obtains exclusive destination storage access and rejects source
    // aliases before invoking the typed ReadWrite kernel.
    hist.inplace_op3(&tokens, &m.packed, &Update(&update))?;
    Ok(out)
}
pub(super) fn conv(a: PleConvArgs<'_>) -> Result<Tensor> {
    let device = a.residual.device();
    let dt = dtype(a.residual.dtype())?;
    activation_tag(dt)?;
    let (channels, kernel) = a.weight.dims2()?;
    let (pool, state_channels, state_len) = a.state_pool.dims3()?;
    let required = mul(kernel.saturating_sub(1), a.dilation)?;
    if channels == 0
        || kernel == 0
        || a.dilation == 0
        || state_channels != channels
        || required > state_len
        || state_len > MAX_STATE
    {
        candle_core::bail!("PLE convolution geometry outside state capacity")
    }
    let tokens = a.layout.n_tokens;
    let n = mul(tokens, channels)?;
    let dtc = a.residual.dtype();
    for t in [a.normed, a.gated, a.residual] {
        same_device(t, device)?;
        if t.dtype() != dtc || t.dims2()? != (tokens, channels) {
            candle_core::bail!("PLE convolution activation shape/dtype mismatch")
        }
    }
    check(a.weight, device, dtc, &[channels, kernel])?;
    check(a.state_pool, device, dtc, &[pool, channels, state_len])?;
    let m = Metadata::new(a.layout, a.slots, pool, device)?;
    let g = m.g;
    if n == 0 {
        return Tensor::zeros(a.residual.shape().clone(), dtc, device);
    }
    let normed = a.normed.contiguous()?;
    let gated = a.gated.contiguous()?;
    let residual = a.residual.contiguous()?;
    let mut inputs = vec![&normed, &gated, &residual, a.weight];
    let op = if state_len == 0 {
        Op::ConvStateless
    } else {
        inputs.push(a.state_pool);
        Op::Conv
    };
    inputs.extend(m.read_inputs());
    let c = signed(channels)?;
    let sl = signed(state_len)?;
    let read = Spec::new(
        op,
        g,
        dt,
        signed(n)?.div_ceil(256),
        &[
            ("channels", c),
            ("kernel", signed(kernel)?),
            ("dilation", signed(a.dilation)?),
            ("state_len", sl),
        ],
    );
    let out = fresh(device, dtc, residual.shape().clone(), &inputs, &read)?;
    if state_len != 0 {
        let update = Spec::new(
            Op::ConvUpdate,
            g,
            dt,
            g.seqs,
            &[("channels", c), ("state_len", sl)],
        );
        a.state_pool
            .inplace_op3(&normed, &m.packed, &Update(&update))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_qwen4_ple_state_geometry_contract() -> Result<()> {
        let l = TokenLayout::rectangular(3, 2);
        let g = Geometry::new(&l, 4)?;
        assert_eq!(
            (g.tokens, g.seqs, g.qlen, g.pool, g.ragged),
            (6, 3, 2, 4, false)
        );
        assert!(Geometry::new(&l, 0).is_err());
        assert_eq!(span(256, 20, 3, 7, 8)?, 280);
        assert!(span(256, 9, 3, 7, 8).is_err());
        assert!(signed(i32::MAX as usize + 1).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and paired qwen4-ple-state catalogue"]
    fn dkr_qwen4_ple_state_gpu_history_and_conv() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let mut p = Q4PleHashParams {
            multipliers: [0; 8],
            vocab_sizes: [1; 64],
            offsets: [0; 64],
            ngram_size: 3,
            heads_per_ngram: 1,
            num_heads: 2,
            eos: 9,
        };
        p.multipliers[..3].copy_from_slice(&[0x8000000000000001, 5, 7]);
        p.vocab_sizes[..2].copy_from_slice(&[11, 13]);
        p.offsets[..2].copy_from_slice(&[0, 11]);
        let p = PleHashDeviceParams::new(&p, &device)?;
        let hist = Tensor::zeros((2, 2), DType::F32, &device)?;
        let slots = Tensor::from_vec(vec![1u32], 1, &device)?;
        let tokens = Tensor::from_vec(vec![99u32, 2, 3, 4, 99], 5, &device)?.narrow(0, 1, 3)?;
        let l = TokenLayout::rectangular(1, 3);
        let rows = hash(&tokens, &l, &hist, &slots, &p)?.to_vec2::<i64>()?;
        let contexts = [[2u64, 9, 9], [3, 2, 9], [4, 3, 2]];
        let expected = contexts
            .map(|c| {
                let x = c[0].wrapping_mul(0x8000000000000001) ^ (c[1] * 5);
                vec![(x % 11) as i64, ((x ^ (c[2] * 7)) % 13 + 11) as i64]
            })
            .to_vec();
        assert_eq!(rows, expected);
        assert_eq!(hist.to_vec2::<f32>()?, vec![vec![0., 0.], vec![4., 5.]]);
        let l = TokenLayout::from_host(&[(1, 2)], &[5], 4, &device)?;
        let tokens = Tensor::from_vec(vec![0u32, 9, 7, 0], 4, &device)?;
        let rows = hash(&tokens, &l, &hist, &slots, &p)?.to_vec2::<i64>()?;
        assert_eq!(rows[0], vec![0, 11]);
        assert_eq!(rows[3], vec![0, 11]);
        assert_eq!(hist.to_vec2::<f32>()?[1], vec![10., 8.]);
        let state = Tensor::zeros((2, 1, 2), DType::F32, &device)?;
        let normed = Tensor::from_vec(vec![1f32, 2., 3.], (3, 1), &device)?;
        let gated = Tensor::zeros_like(&normed)?;
        let res = Tensor::zeros_like(&normed)?;
        let weight = Tensor::from_vec(vec![1f32, 1.], (1, 2), &device)?;
        let l = TokenLayout::rectangular(1, 3);
        let out = conv(PleConvArgs {
            normed: &normed,
            gated: &gated,
            residual: &res,
            weight: &weight,
            state_pool: &state,
            slots: &slots,
            layout: &l,
            dilation: 2,
        })?;
        for (x, a) in out
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip([1f32, 2., 4.])
        {
            assert!((x - a / (1. + (-a).exp())).abs() < 1e-5);
        }
        assert_eq!(state.to_vec3::<f32>()?[1][0], vec![2., 3.]);
        Ok(())
    }
}
