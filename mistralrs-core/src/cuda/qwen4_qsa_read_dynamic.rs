//! Typed QSA read paths. All destinations are fresh, caches read-only.
use super::{
    kernel_runtime::{kernel_cache, LaunchPlanCache},
    qwen4_exp::{PagedView, QsaAttentionArgs, QsaShape, TokenLayout},
};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Layout, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

const HEAD: usize = 128;
const ATTN: usize = 256;
fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("QSA read geometry overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| err("QSA read geometry overflow"))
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
        _ => candle_core::bail!("QSA read unsupported dtype {d:?}"),
    }
}
fn activation_tag(d: ElementType) -> Result<&'static str> {
    match d {
        ElementType::F16 => Ok("f16"),
        ElementType::Bf16 => Ok("bf16"),
        ElementType::F32 => Ok("f32"),
        _ => candle_core::bail!("QSA read requires float activation"),
    }
}
fn budget(parts: impl IntoIterator<Item = (usize, ElementType)>) -> Result<()> {
    let mut total = 0usize;
    for (n, d) in parts {
        total = add(total, mul(n, d.size_bytes())?)?;
    }
    if total > MAX_TENSOR_BYTES {
        candle_core::bail!("QSA read aggregate tensor budget")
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
        candle_core::bail!("QSA read requires one CUDA device/stream")
    }
    let a = t.device().as_cuda_device()?.cuda_stream();
    let b = device.as_cuda_device()?.cuda_stream();
    if a.context().cu_ctx() != b.context().cu_ctx() || a.cu_stream() != b.cu_stream() {
        candle_core::bail!("QSA read requires one CUDA context/stream")
    }
    Ok(())
}
fn check(t: &Tensor, device: &Device, dt: DType, shape: &[usize]) -> Result<()> {
    same_device(t, device)?;
    if t.dtype() != dt || t.dims() != shape || !t.is_contiguous() {
        candle_core::bail!("QSA read tensor shape/dtype/layout mismatch")
    }
    Ok(())
}

fn activation(d: DType) -> Result<ElementType> {
    match d {
        DType::F16 => Ok(ElementType::F16),
        DType::BF16 => Ok(ElementType::Bf16),
        _ => candle_core::bail!("QSA read requires F16/BF16"),
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Op {
    ResolveRect,
    ResolveRagged,
    ScoreDirect,
    ScoreStaged,
    Topk,
    DenseDirect,
    DenseSplit,
    SparseDirect,
    SparseSplit,
    Reduce,
}
impl Op {
    fn tag(self) -> &'static str {
        match self {
            Self::ResolveRect => "resolve.rect",
            Self::ResolveRagged => "resolve.ragged",
            Self::ScoreDirect => "score.direct",
            Self::ScoreStaged => "score.staged",
            Self::Topk => "topk",
            Self::DenseDirect => "attention.dense.direct",
            Self::DenseSplit => "attention.dense.split",
            Self::SparseDirect => "attention.sparse.direct",
            Self::SparseSplit => "attention.sparse.split",
            Self::Reduce => "reduce",
        }
    }
    fn block(self) -> u32 {
        match self {
            Self::Topk => 1024,
            Self::Reduce => 256,
            _ => 128,
        }
    }
}
enum Scalar {
    U(u32),
    F(f32),
}
struct Spec {
    op: Op,
    dt: ElementType,
    grid: [u32; 3],
    scalars: Vec<(&'static str, Scalar)>,
}
impl Spec {
    fn new(op: Op, dt: ElementType, grid: [u32; 3], values: &[(&'static str, u32)]) -> Self {
        Self {
            op,
            dt,
            grid,
            scalars: values.iter().map(|&(n, v)| (n, Scalar::U(v))).collect(),
        }
    }
    fn names(&self) -> (Vec<&'static str>, &'static str) {
        match self.op {
            Op::ResolveRect => (vec!["tables", "kv"], "routes"),
            Op::ResolveRagged => (
                vec!["tables", "kv", "seq", "local", "starts", "lengths"],
                "routes",
            ),
            Op::ScoreDirect | Op::ScoreStaged => (vec!["q", "keys", "routes", "tables"], "scores"),
            Op::Topk => (vec!["scores", "routes", "tables"], "packed"),
            Op::DenseDirect => (vec!["q", "k", "v", "routes", "tables"], "out"),
            Op::DenseSplit => (vec!["q", "k", "v", "routes", "tables"], "partial"),
            Op::SparseDirect => (
                vec!["q", "k", "v", "routes", "tables", "selected", "n_selected"],
                "out",
            ),
            Op::SparseSplit => (
                vec!["q", "k", "v", "routes", "tables", "selected", "n_selected"],
                "partial",
            ),
            Op::Reduce => (vec!["partial"], "out"),
        }
    }
    fn ids(&self) -> Result<(String, String)> {
        let name = if matches!(self.op, Op::ResolveRect | Op::ResolveRagged | Op::Topk) {
            self.op.tag().to_owned()
        } else {
            format!("{}.{}", self.op.tag(), activation_tag(self.dt)?)
        };
        Ok((
            format!("qwen4.qsa.read.{name}.v1"),
            format!("dkr_qsa_read_{}", name.replace('.', "_")),
        ))
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    op: Op,
    dt: ElementType,
    grid: [u32; 3],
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
        grid: s.grid,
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
        candle_core::bail!("QSA read exact typed ABI mismatch")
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
    if names.len() != srcs.len()
        || srcs.len() + 1 > 9
        || s.grid.contains(&0)
        || s.grid[0] > i32::MAX as u32
        || s.grid[1] > 65535
        || s.grid[2] > 65535
        || !dl.is_contiguous()
    {
        candle_core::bail!("QSA read invalid launch binding geometry")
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
            candle_core::bail!("QSA read noncontiguous source")
        }
        let n = count(l.dims())?;
        let dt = dtype(storage.dtype())?;
        if n == 0 {
            candle_core::bail!("QSA read zero source span")
        }
        key.spans[i] = n;
        key.types[i] = Some(dt);
        args.push(tensor(names[i], dt, n, Access::Read));
    }
    let i = srcs.len();
    let dd = dtype(dst.dtype())?;
    key.spans[i] = dn;
    key.types[i] = Some(dd);
    args.push(tensor(out_name, dd, dn, Access::Write));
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
                    candle_core::bail!("QSA read allocation stream mismatch")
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
                candle_core::bail!("QSA read destination stream mismatch")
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
        DType::I32 => write!(i32),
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
        DType::F32 => CudaStorage::wrap_cuda_slice(
            if matches!(s.op, Op::ScoreDirect | Op::ScoreStaged) {
                dev.alloc_zeros::<f32>(n)?
            } else {
                unsafe { dev.alloc::<f32>(n) }?
            },
            dev.clone(),
        ),
        DType::I64 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<i64>(n) }?, dev.clone()),
        DType::I32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<i32>(n) }?, dev.clone()),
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
    // become out-of-range U32 values and are rejected by the resolver or consumer.
    t.to_dtype(DType::U32)?.contiguous()
}

struct Geometry {
    tokens: usize,
    seqs: usize,
    qlen: usize,
    table_width: usize,
    page: usize,
    ragged: bool,
}
impl Geometry {
    fn new(
        layout: &TokenLayout,
        paged: &PagedView<'_>,
        device: &Device,
        ratio: usize,
    ) -> Result<Self> {
        let (seqs, table_width) = paged.block_tables.dims2()?;
        let tokens = layout.n_tokens;
        let qlen = layout.q_len;
        let page = paged.block_size;
        let ragged = ragged(layout)?;
        if ratio == 0
            || page == 0
            || page % ratio != 0
            || table_width == 0
            || qlen == 0
            || seqs != layout.n_seqs
            || (!ragged && mul(seqs, qlen)? != tokens)
            || (tokens > 0 && seqs == 0)
        {
            candle_core::bail!("QSA read invalid paged geometry")
        }
        for n in [
            tokens,
            seqs,
            qlen,
            table_width,
            page,
            ratio,
            mul(table_width, page)?,
        ] {
            signed(n)?;
        }
        for (t, shape) in [
            (paged.block_tables, vec![seqs, table_width]),
            (paged.kv_lens, vec![seqs]),
        ] {
            same_device(t, device)?;
            if !matches!(t.dtype(), DType::U32 | DType::I32) || t.dims() != shape.as_slice() {
                candle_core::bail!("QSA read invalid paged metadata")
            }
        }
        if ragged {
            check(
                layout.tok_seq.as_ref().unwrap(),
                device,
                DType::I32,
                &[tokens],
            )?;
            check(
                layout.tok_local.as_ref().unwrap(),
                device,
                DType::I32,
                &[tokens],
            )?;
            check(
                layout.seq_start.as_ref().unwrap(),
                device,
                DType::I32,
                &[seqs],
            )?;
            check(
                layout.seq_len.as_ref().unwrap(),
                device,
                DType::I32,
                &[seqs],
            )?;
        }
        Ok(Self {
            tokens,
            seqs,
            qlen,
            table_width,
            page,
            ragged,
        })
    }
    fn overhead(&self) -> Result<Vec<(usize, ElementType)>> {
        Ok(vec![
            (mul(mul(self.seqs, self.table_width)?, 2)?, ElementType::U32),
            (mul(self.seqs, 2)?, ElementType::U32),
            (
                if self.ragged {
                    add(mul(self.tokens, 2)?, mul(self.seqs, 2)?)?
                } else {
                    0
                },
                ElementType::I32,
            ),
            (self.tokens, ElementType::I64),
        ])
    }
    fn routes(
        &self,
        layout: &TokenLayout,
        paged: &PagedView<'_>,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let tables = u32_meta(paged.block_tables, device, &[self.seqs, self.table_width])?;
        let kv = u32_meta(paged.kv_lens, device, &[self.seqs])?;
        let mut sources = vec![&tables, &kv];
        if self.ragged {
            sources.extend([
                layout.tok_seq.as_ref().unwrap(),
                layout.tok_local.as_ref().unwrap(),
                layout.seq_start.as_ref().unwrap(),
                layout.seq_len.as_ref().unwrap(),
            ]);
        }
        let n = signed(self.tokens)?;
        let spec = Spec::new(
            if self.ragged {
                Op::ResolveRagged
            } else {
                Op::ResolveRect
            },
            ElementType::I64,
            [n.div_ceil(128), 1, 1],
            &[
                ("tokens", n),
                ("seqs", signed(self.seqs)?),
                ("qlen", signed(self.qlen)?),
                ("table_width", signed(self.table_width)?),
                ("page_size", signed(self.page)?),
            ],
        );
        let routes = fresh(
            device,
            DType::I64,
            Shape::from_dims(&[self.tokens]),
            &sources,
            &spec,
        )?;
        Ok((routes, tables))
    }
}
pub(super) fn select(
    q: &Tensor,
    keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
) -> Result<(Tensor, Tensor)> {
    let device = q.device();
    let dt = activation(q.dtype())?;
    let g = Geometry::new(layout, paged, device, shape.ratio)?;
    let (n, heads, dim) = q.dims3()?;
    let (key_rows, key_dim) = keys.dims2()?;
    if n != g.tokens
        || heads != shape.n_index_heads
        || !(1..=8).contains(&heads)
        || dim != HEAD
        || key_dim != HEAD
        || key_rows == 0
        || shape.topk == 0
        || max_blocks > mul(g.table_width, g.page)? / shape.ratio
    {
        candle_core::bail!("QSA selection geometry mismatch")
    }
    check(keys, device, q.dtype(), &[key_rows, HEAD])?;
    if key_rows % (g.page / shape.ratio) != 0 {
        candle_core::bail!("QSA partial physical key page")
    }
    let stride = max_blocks.max(add(shape.topk, 1)?);
    let (nu, hu, ru, tu, su, ku) = (
        signed(n)?,
        signed(heads)?,
        signed(shape.ratio)?,
        signed(shape.topk)?,
        signed(stride)?,
        signed(key_rows)?,
    );
    // The CUDA score launch uses grid.y for the token axis. Keep the final
    // CTA's signed index arithmetic bounded, including rounded-up lanes.
    if n > 65535 || stride > (i32::MAX as usize) - 1024 {
        candle_core::bail!("QSA score grid exceeds bounds")
    }
    if n == 0 {
        return Ok((
            Tensor::zeros((0, shape.topk), DType::I32, device)?,
            Tensor::zeros(0, DType::I32, device)?,
        ));
    }
    let selected_count = mul(n, shape.topk)?;
    let packed_count = add(selected_count, n)?;
    let mut parts = g.overhead()?;
    parts.extend([
        (mul(mul(mul(n, heads)?, HEAD)?, 2)?, dt),
        (mul(key_rows, HEAD)?, dt),
        (mul(n, stride)?, ElementType::F32),
        (add(packed_count, n)?, ElementType::I32),
    ]);
    budget(parts)?;
    let q = q.contiguous()?;
    let (routes, tables) = g.routes(layout, paged, device)?;
    let (tw, pu) = (signed(g.table_width)?, signed(g.page)?);
    let mode = if n == 1 {
        Op::ScoreStaged
    } else {
        Op::ScoreDirect
    };
    let width = if n == 1 { 16 } else { 128 };
    let score = Spec::new(
        mode,
        dt,
        [su.div_ceil(width), nu, 1],
        &[
            ("score_stride", su),
            ("n_heads", hu),
            ("ratio", ru),
            ("topk", tu),
            ("table_width", tw),
            ("page_size", pu),
            ("key_rows", ku),
        ],
    );
    let scores = fresh(
        device,
        DType::F32,
        Shape::from_dims(&[n, stride]),
        &[&q, keys, &routes, &tables],
        &score,
    )?;
    let topk = Spec::new(
        Op::Topk,
        ElementType::F32,
        [nu, 1, 1],
        &[
            ("tokens", nu),
            ("score_stride", su),
            ("ratio", ru),
            ("topk", tu),
            ("table_width", tw),
            ("page_size", pu),
            ("key_rows", ku),
        ],
    );
    let packed = fresh(
        device,
        DType::I32,
        Shape::from_dims(&[packed_count]),
        &[&scores, &routes, &tables],
        &topk,
    )?;
    let selected = packed
        .narrow(0, 0, selected_count)?
        .reshape((n, shape.topk))?;
    // Separate allocations for the two returned operands: avoid reentrant
    // storage read locks in the subsequent sparse attention launch.
    let counts = packed.narrow(0, selected_count, n)?.force_contiguous()?;
    Ok((selected, counts))
}

pub(super) fn attend(a: QsaAttentionArgs<'_>) -> Result<Tensor> {
    let device = a.q.device();
    let dt = activation(a.q.dtype())?;
    let g = Geometry::new(a.layout, a.paged, device, a.shape.ratio)?;
    let (n, heads, dim) = a.q.dims3()?;
    let kv_heads = a.n_kv_heads;
    if n != g.tokens
        || dim != ATTN
        || kv_heads == 0
        || heads == 0
        || heads % kv_heads != 0
        || heads / kv_heads > 16
        || kv_heads > 65535
        || a.shape.topk == 0
        || !a.scale.is_finite()
    {
        candle_core::bail!("QSA attention geometry mismatch")
    }
    let hnd = a.key_cache.rank() == 4;
    let pages = a.key_cache.dim(0)?;
    if pages == 0 {
        candle_core::bail!("QSA empty KV pool")
    }
    let (kshape, vshape) = if hnd {
        let s = vec![pages, kv_heads, g.page, ATTN];
        (s.clone(), s)
    } else {
        (
            vec![pages, kv_heads, ATTN / 8, g.page, 8],
            vec![pages, kv_heads, ATTN, g.page],
        )
    };
    check(a.key_cache, device, a.q.dtype(), &kshape)?;
    check(a.value_cache, device, a.q.dtype(), &vshape)?;
    if let Some((selected, counts)) = a.selection {
        check(selected, device, DType::I32, &[n, a.shape.topk])?;
        check(counts, device, DType::I32, &[n])?;
    }
    let rows = mul(n, heads)?;
    let max_items = if a.selection.is_some() {
        add(mul(a.shape.topk, a.shape.ratio)?, a.shape.ratio - 1)?
    } else {
        mul(g.table_width, g.page)?
    };
    let ctas = mul(n, kv_heads)?;
    let splits = 256usize
        .div_ceil(ctas.max(1))
        .min(max_items.div_ceil(64))
        .clamp(1, 32);
    let items = max_items.div_ceil(splits);
    for value in [
        n,
        heads,
        kv_heads,
        rows,
        max_items,
        items,
        pages,
        a.shape.topk,
        a.shape.ratio,
    ] {
        signed(value)?;
    }
    if n == 0 {
        return Tensor::zeros(a.q.shape(), a.q.dtype(), device);
    }
    let partial_count = if splits > 1 {
        mul(mul(rows, splits)?, ATTN + 2)?
    } else {
        0
    };
    let out_count = mul(rows, ATTN)?;
    let mut parts = g.overhead()?;
    parts.extend([
        (mul(out_count, 3)?, dt),
        (count(&kshape)?, dt),
        (count(&vshape)?, dt),
        (partial_count, ElementType::F32),
        (
            if a.selection.is_some() {
                add(mul(n, a.shape.topk)?, n)?
            } else {
                0
            },
            ElementType::I32,
        ),
    ]);
    budget(parts)?;
    let q = a.q.contiguous()?;
    let (routes, tables) = g.routes(a.layout, a.paged, device)?;
    let mut sources = vec![&q, a.key_cache, a.value_cache, &routes, &tables];
    if let Some((selected, counts)) = a.selection {
        sources.extend([selected, counts]);
    }
    let op = match (a.selection.is_some(), splits > 1) {
        (false, false) => Op::DenseDirect,
        (false, true) => Op::DenseSplit,
        (true, false) => Op::SparseDirect,
        (true, true) => Op::SparseSplit,
    };
    let mut spec = Spec::new(
        op,
        dt,
        [signed(n)?, signed(kv_heads)?, signed(splits)?],
        &[
            ("tokens", signed(n)?),
            ("topk", signed(a.shape.topk)?),
            ("ratio", signed(a.shape.ratio)?),
            ("n_q_heads", signed(heads)?),
            ("n_kv_heads", signed(kv_heads)?),
            ("items_per_split", signed(items)?),
        ],
    );
    spec.scalars.push(("scale", Scalar::F(a.scale)));
    spec.scalars.extend([
        ("flashinfer_layout", Scalar::U(u32::from(hnd))),
        ("table_width", Scalar::U(signed(g.table_width)?)),
        ("page_size", Scalar::U(signed(g.page)?)),
        ("pages", Scalar::U(signed(pages)?)),
    ]);
    if splits == 1 {
        return fresh(device, q.dtype(), q.shape().clone(), &sources, &spec);
    }
    let partial = fresh(
        device,
        DType::F32,
        Shape::from_dims(&[partial_count]),
        &sources,
        &spec,
    )?;
    let reduce = Spec::new(
        Op::Reduce,
        dt,
        [signed(rows)?, 1, 1],
        &[("rows", signed(rows)?), ("splits", signed(splits)?)],
    );
    fresh(device, q.dtype(), q.shape().clone(), &[&partial], &reduce)
}
