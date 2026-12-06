//! Strict typed embedding gather: byte-view contracts with exact named ABI.
//! Device ownership, mapped lifetime and CUDA stream guards never enter scalar args.
use super::{
    EmbeddingOutput, EmbeddingTable, RowCodec, RowScale, ScaleType, TableBytes, TableStorage, UNIT,
};
use crate::{
    dkr_cuda::{catalog, LaunchPlanCache},
    typed_quant_launch as q,
    utils::CudaReadView,
};
use candle_core::{
    cuda::cudarc::driver::{DevicePtrMut, PushKernelArg, SyncOnDrop},
    CudaStorage, DType, Device, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

const SCALARS: [&str; 16] = [
    "lookups",
    "rows",
    "columns",
    "data_stride",
    "scale_stride",
    "scale_row_div",
    "group",
    "out_scale_bits",
    "shard_count",
    "codec",
    "scale_type",
    "row_scale_mode",
    "row_scale_type",
    "bits",
    "scalar",
    "tpr",
];
const DATA: &str = "embedding_encoded_row_bytes.v1";
const SCALES: &str = "embedding_scale_bytes.v1";
const AUX: &str = "embedding_affine_bias_bytes.v1";
const ROW: &str = "embedding_row_multiplier_bytes.v1";
const SHARDS: &str = "embedding_mapped_shards_i64.v1";
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Plain,
    Scaled,
    Affine,
    Mapped,
}
impl Mode {
    fn tag(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Scaled => "scaled",
            Self::Affine => "affine",
            Self::Mapped => "mapped",
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Bind {
    name: &'static str,
    dtype: ElementType,
    n: usize,
    repr: Option<&'static str>,
    access: Access,
}
impl Bind {
    fn new(
        name: &'static str,
        dtype: ElementType,
        n: usize,
        repr: Option<&'static str>,
        access: Access,
    ) -> Result<Self> {
        if n == 0 || q::mul(n, dtype.size_bytes())? > MAX_TENSOR_BYTES {
            candle_core::bail!("embedding typed tensor budget")
        }
        Ok(Self {
            name,
            dtype,
            n,
            repr,
            access,
        })
    }
    fn param(self) -> Parameter {
        Parameter::Tensor {
            name: self.name.into(),
            dtype: self.dtype,
            rank: 1,
            access: self.access,
            representation: self.repr.map(str::to_owned),
        }
    }
    fn arg(self) -> Argument {
        Argument::Tensor {
            dtype: self.dtype,
            shape: vec![self.n],
            contiguous: true,
            start_offset: 0,
            representation: self.repr.map(str::to_owned),
        }
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    mode: Mode,
    row: bool,
    id64: bool,
    dtype: DType,
    grid: [u32; 3],
    bindings: [Option<Bind>; 6],
}
thread_local! {static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());}
fn prepare(key: Key, device: &Device) -> Result<PrevalidatedLaunchPlan> {
    let tag = format!(
        "{}_{}_{}.{}",
        key.mode.tag(),
        if key.row { "row" } else { "none" },
        if key.id64 { "i64" } else { "u32" },
        q::activation(key.dtype)?
    );
    let entry = format!("dkr_embedding_{}", tag.replace('.', "_"));
    let mut params = Vec::new();
    let mut args = Vec::new();
    for b in key.bindings.into_iter().flatten() {
        params.push(b.param());
        args.push(b.arg());
    }
    for name in SCALARS {
        params.push(Parameter::Scalar {
            name: name.into(),
            dtype: ElementType::U32,
        });
        args.push(Argument::Scalar {
            dtype: ElementType::U32,
        });
    }
    let mut req = LaunchRequest {
        operation: format!("quant.embedding.{tag}.v1"),
        cc: 0,
        args,
        grid: key.grid,
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog()?
        .prepare_for_device(&mut req, device)
        .map_err(q::err)?;
    if p.manifest.arguments != params
        || p.manifest.entry != entry
        || p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.block != [256, 1, 1]
        || p.manifest.shared_mem_bytes != 0
    {
        candle_core::bail!("embedding exact typed manifest mismatch")
    }
    unsafe { p.prevalidate_launch_with_default_shared(&req, device, 0) }.map_err(q::err)
}
fn extent(t: &Tensor, device: &Device, need: usize) -> Result<()> {
    if !t.device().same_device(device)
        || !t.is_contiguous()
        || q::mul(q::count(t.dims())?, t.dtype().size_in_bytes())? < need
    {
        candle_core::bail!("embedding tensor view too small or wrong device/layout")
    }
    Ok(())
}
fn align(ptr: u64, width: usize) -> Result<()> {
    if ptr == 0 || ptr % width as u64 != 0 {
        candle_core::bail!("embedding pointer alignment")
    }
    Ok(())
}
fn span(ptr: u64, bytes: usize) -> Result<()> {
    if ptr == 0
        || ptr
            .checked_add(u64::try_from(bytes).map_err(q::err)?)
            .is_none()
    {
        candle_core::bail!("embedding raw pointer overflow")
    }
    Ok(())
}
fn scale_dtype_ok(dtype: DType, ty: ScaleType) -> bool {
    dtype == DType::U8
        || match ty {
            ScaleType::F32 => dtype == DType::F32,
            ScaleType::F16 => dtype == DType::F16,
            ScaleType::Bf16 => dtype == DType::BF16,
            ScaleType::E4m3 => dtype == DType::F8E4M3,
            ScaleType::E8m0 | ScaleType::E8m0Raw => false,
        }
}
fn checked_view<'a>(
    t: Option<&'a Tensor>,
    device: &Device,
    bytes: usize,
) -> Result<Option<CudaReadView<'a>>> {
    t.map(|t| {
        extent(t, device, bytes)?;
        CudaReadView::new(t)
    })
    .transpose()
}
pub(super) fn gather(
    table: &EmbeddingTable<'_>,
    ids: &Tensor,
    out: EmbeddingOutput,
) -> Result<Tensor> {
    let dt = out.dtype;
    q::activation(dt)?;
    let device = ids.device();
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().map_err(q::err)?;
    let (rows, columns, codec) = (table.rows, table.columns, table.codec);
    // Bound scalar arithmetic before invoking codec helpers; row_bytes uses usize.
    q::dim(rows)?;
    q::dim(columns)?;
    codec.validate(columns)?;
    let grid = codec.grid();
    if let Some(g) = grid {
        if g.group == 0 || g.rows_per_scale == 0 {
            candle_core::bail!("embedding invalid scale grid")
        }
        q::dim(g.group)?;
        q::dim(g.rows_per_scale)?;
        if !matches!(codec, RowCodec::Fp8(_)) && g.group % UNIT != 0 {
            candle_core::bail!("embedding vector group must be multiple of eight")
        }
        if matches!(codec, RowCodec::Afq { .. }) && g.rows_per_scale != 1 {
            candle_core::bail!("embedding AFQ requires per-row bias/scale grid")
        }
    }
    let ids = ids.flatten_all()?;
    let ids = match ids.dtype() {
        DType::U32 | DType::I64 => ids.contiguous()?,
        _ => ids.to_dtype(DType::U32)?.contiguous()?,
    };
    let lookups = q::count(ids.dims())?;
    q::dim(lookups)?;
    let elements = q::mul(lookups, columns)?;
    if elements == 0 || rows == 0 {
        return Tensor::zeros((lookups, columns), dt, device);
    }
    if q::mul(elements, dt.size_in_bytes())? > MAX_TENSOR_BYTES {
        candle_core::bail!("embedding output budget")
    }
    let data_stride = codec.row_bytes(columns);
    let data_bytes = q::mul(rows, data_stride)?;
    let (scale_type, group, scale_stride, scale_row_div) = grid
        .map_or((ScaleType::F32, 1, 0, 1), |g| {
            (g.ty, g.group, g.row_bytes(columns), g.rows_per_scale)
        });
    let scale_bytes = q::mul(rows.div_ceil(scale_row_div), scale_stride)?;
    let aux_bytes = q::mul(rows, scale_stride)?;
    let affine = matches!(codec, RowCodec::Afq { .. });
    let bits = match codec {
        RowCodec::Afq { bits, .. } | RowCodec::SymInt { bits, .. } => bits,
        _ => 0,
    };
    let (data_tensor, qtensor, scale_tensor, aux_tensor, mapped, index, shard_count, mode) =
        match table.storage {
            TableStorage::Device { data, scales, aux } => {
                if scales.is_some() != grid.is_some() || aux.is_some() != affine {
                    candle_core::bail!("embedding required/optional metadata mismatch")
                }
                if let Some(s) = scales {
                    if !scale_dtype_ok(s.dtype(), scale_type) {
                        candle_core::bail!("embedding scale encoding dtype")
                    }
                }
                if let Some(a) = aux {
                    if !scale_dtype_ok(a.dtype(), scale_type) {
                        candle_core::bail!("embedding aux encoding dtype")
                    }
                }
                let (t, q) = match data {
                    TableBytes::Tensor(t) => (Some(t), None),
                    TableBytes::QTensor(q) => (None, Some(q)),
                };
                if let Some(t) = t {
                    let dtype_ok = match codec {
                        RowCodec::Dense(d) => t.dtype() == d,
                        RowCodec::Fp8(_) => matches!(t.dtype(), DType::U8 | DType::F8E4M3),
                        RowCodec::Afq { .. } => matches!(t.dtype(), DType::U8 | DType::U32),
                        _ => t.dtype() == DType::U8,
                    };
                    if !dtype_ok {
                        candle_core::bail!("embedding encoded data dtype mismatch")
                    }
                }
                if let Some(q) = q {
                    if !q.device().same_device(device)
                        || q.shape().dims2()? != (rows, columns)
                        || RowCodec::from_ggml(q.dtype()) != codec
                        || q.storage_size_in_bytes() < data_bytes
                    {
                        candle_core::bail!("embedding QTensor shape/codec/device/span mismatch")
                    }
                }
                (
                    t,
                    q,
                    scales,
                    aux,
                    None,
                    None,
                    0,
                    if affine {
                        Mode::Affine
                    } else if grid.is_some() {
                        Mode::Scaled
                    } else {
                        Mode::Plain
                    },
                )
            }
            TableStorage::Mapped(m) => {
                if affine {
                    candle_core::bail!("mapped AFQ has no auxiliary bias storage")
                }
                let index = m
                    .index
                    .as_ref()
                    .ok_or_else(|| q::err("mapped embedding rows have no device index"))?;
                let mut first = 0usize;
                for shard in &m.shards {
                    if shard.first_row != first || shard.rows == 0 {
                        candle_core::bail!("mapped embedding shard coverage")
                    }
                    let ptr = shard.data as u64;
                    span(ptr, q::mul(shard.rows, data_stride)?)?;
                    if let RowCodec::Dense(d) = codec {
                        align(ptr, d.size_in_bytes())?;
                    }
                    if grid.is_some() {
                        let ptr = shard.scales as u64;
                        align(ptr, scale_type.bytes())?;
                        span(
                            ptr,
                            q::mul(shard.rows.div_ceil(scale_row_div), scale_stride)?,
                        )?;
                    } else if !shard.scales.is_null() {
                        candle_core::bail!("unexpected mapped scale pointer")
                    }
                    first = first
                        .checked_add(shard.rows)
                        .ok_or_else(|| q::err("mapped rows overflow"))?;
                }
                if first != rows
                    || m.shards.is_empty()
                    || index.dtype() != DType::I64
                    || q::count(index.dims())? != q::mul(m.shards.len(), 3)?
                {
                    candle_core::bail!("mapped embedding index coverage")
                }
                (
                    None,
                    None,
                    None,
                    None,
                    Some(m),
                    Some(index),
                    m.shards.len(),
                    Mode::Mapped,
                )
            }
        };
    let (row_mode, row_tensor, row_type, row_bytes) = match table.row_scale {
        RowScale::None | RowScale::Value(_) => (0, None, ScaleType::F32, 0),
        RowScale::Scalar(t) => {
            let ty = ScaleType::from_dtype(t.dtype())?;
            (1, Some(t), ty, ty.bytes())
        }
        RowScale::PerRow(t) => {
            let ty = ScaleType::from_dtype(t.dtype())?;
            (2, Some(t), ty, q::mul(rows, ty.bytes())?)
        }
    };
    let ids_bytes = q::mul(lookups, ids.dtype().size_in_bytes())?;
    let index_elements = q::mul(shard_count, 3)?;
    q::dim(index_elements)?;
    let index_bytes = q::mul(index_elements, 8)?;
    let data_view = checked_view(data_tensor, device, data_bytes)?;
    let scale_view = checked_view(scale_tensor, device, scale_bytes)?;
    let aux_view = checked_view(aux_tensor, device, aux_bytes)?;
    let row_view = checked_view(row_tensor, device, row_bytes)?;
    let index_view = checked_view(index, device, index_bytes)?;
    let ids_view = CudaReadView::new(&ids)?;
    // Must stay alive until all launches/guards are finished, including graph capture.
    let _mapped_use = mapped.map(|m| m.cuda_read(&stream)).transpose()?;
    let (ids_ptr, _ids_guard) = ids_view.read_checked_bytes(&stream, ids_bytes)?;
    align(ids_ptr, ids.dtype().size_in_bytes())?;
    let (data_ptr, _data_guard) = if let Some(q) = qtensor {
        let (p, g) = q.device_ptr_with_guard(&stream)?;
        span(p as u64, data_bytes)?;
        (p as u64, g)
    } else if let Some(v) = data_view.as_ref() {
        v.read_checked_bytes(&stream, data_bytes)?
    } else {
        (0, SyncOnDrop::Record(None))
    };
    let (scales_ptr, _scale_guard) = if let Some(v) = scale_view.as_ref() {
        v.read_checked_bytes(&stream, scale_bytes)?
    } else {
        (0, SyncOnDrop::Record(None))
    };
    let (aux_ptr, _aux_guard) = if let Some(v) = aux_view.as_ref() {
        v.read_checked_bytes(&stream, aux_bytes)?
    } else {
        (0, SyncOnDrop::Record(None))
    };
    let (row_ptr, _row_guard) = if let Some(v) = row_view.as_ref() {
        v.read_checked_bytes(&stream, row_bytes)?
    } else {
        (0, SyncOnDrop::Record(None))
    };
    let (index_ptr, _index_guard) = if let Some(v) = index_view.as_ref() {
        v.read_checked_bytes(&stream, index_bytes)?
    } else {
        (0, SyncOnDrop::Record(None))
    };
    if scales_ptr != 0 {
        align(scales_ptr, scale_type.bytes())?;
    }
    if aux_ptr != 0 {
        align(aux_ptr, scale_type.bytes())?;
    }
    if row_ptr != 0 {
        align(row_ptr, row_type.bytes())?;
    }
    if index_ptr != 0 {
        align(index_ptr, 8)?;
    }
    if let RowCodec::Dense(d) = codec {
        if data_ptr != 0 {
            align(data_ptr, d.size_in_bytes())?;
        }
    }
    let scalar = match codec {
        RowCodec::Dense(_) => {
            columns % UNIT != 0
                || ((data_ptr | data_stride as u64) % 16 != 0)
                || mode == Mode::Mapped
        }
        RowCodec::Fp8(g) => columns % UNIT != 0 || g.is_some_and(|g| g.group % UNIT != 0),
        _ => false,
    };
    let work = if scalar { columns } else { columns / UNIT };
    let mut tpr = 32usize;
    while tpr < 256 && tpr < work {
        tpr *= 2;
    }
    let launch_grid = [q::dim(lookups.div_ceil(256 / tpr))?, 1, 1];
    let id64 = ids.dtype() == DType::I64;
    let mut bindings = [None; 6];
    let mut ptrs = Vec::with_capacity(6);
    let mut n = 0usize;
    let mut push = |b: Bind, p: u64| {
        bindings[n] = Some(b);
        ptrs.push(p);
        n += 1;
    };
    push(
        Bind::new(
            "ids",
            if id64 {
                ElementType::I64
            } else {
                ElementType::U32
            },
            lookups,
            None,
            Access::Read,
        )?,
        ids_ptr,
    );
    if mode == Mode::Mapped {
        push(
            Bind::new(
                "shards",
                ElementType::I64,
                index_elements,
                Some(SHARDS),
                Access::Read,
            )?,
            index_ptr,
        );
    } else {
        push(
            Bind::new(
                "data",
                ElementType::U8,
                data_bytes,
                Some(DATA),
                Access::Read,
            )?,
            data_ptr,
        );
    }
    if matches!(mode, Mode::Scaled | Mode::Affine) {
        push(
            Bind::new(
                "scales",
                ElementType::U8,
                scale_bytes,
                Some(SCALES),
                Access::Read,
            )?,
            scales_ptr,
        );
    }
    if mode == Mode::Affine {
        push(
            Bind::new("aux", ElementType::U8, aux_bytes, Some(AUX), Access::Read)?,
            aux_ptr,
        );
    }
    if row_mode != 0 {
        push(
            Bind::new(
                "row_scales",
                ElementType::U8,
                row_bytes,
                Some(ROW),
                Access::Read,
            )?,
            row_ptr,
        );
    }
    push(
        Bind::new(
            "output",
            crate::dkr_cuda::dtype(dt)?,
            elements,
            None,
            Access::Write,
        )?,
        0,
    );
    drop(push);
    let key = Key {
        mode,
        row: row_mode != 0,
        id64,
        dtype: dt,
        grid: launch_grid,
        bindings,
    };
    let scalars = [
        q::dim(lookups)?,
        q::dim(rows)?,
        q::dim(columns)?,
        q::dim(data_stride)?,
        q::dim(scale_stride)?,
        q::dim(scale_row_div)?,
        q::dim(group)?,
        table.host_multiplier(out).to_bits(),
        q::dim(shard_count)?,
        codec.id() as u32,
        scale_type as u32,
        row_mode,
        row_type as u32,
        q::dim(bits)?,
        u32::from(scalar),
        q::dim(tpr)?,
    ];
    macro_rules! launch {
        ($ty:ty) => {{
            let mut output = unsafe { dev.alloc::<$ty>(elements) }?;
            let (p, guard) = output.device_ptr_mut(&stream);
            *ptrs.last_mut().unwrap() = p;
            if !scalar {
                align(p, 16)?;
            }
            PLANS.with(|cache| {
                cache.borrow_mut().with_plan(
                    key,
                    device,
                    || prepare(key, device),
                    |plan| {
                        unsafe {
                            plan.with_prevalidated_launch(|func, cfg| {
                                let mut launch = stream.launch_builder(func);
                                for p in &ptrs {
                                    launch.arg(p);
                                }
                                for s in &scalars {
                                    launch.arg(s);
                                }
                                launch.launch(cfg)?;
                                Ok(())
                            })
                        }
                        .map_err(q::err)
                    },
                )
            })?;
            drop(guard);
            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
                Shape::from((lookups, columns)),
            )))
        }};
    }
    match dt {
        DType::F32 => launch!(f32),
        DType::F16 => launch!(half::f16),
        DType::BF16 => launch!(half::bf16),
        _ => unreachable!(),
    }
}
