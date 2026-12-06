//! Strict typed quantization launches with fresh outputs and exact flat ABI.
//! No host pointer arrays, default-stream launchers, or unlocked cache writes.
use crate::dkr_cuda::{catalog, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda::cudarc::driver::{DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Layout, Result, Shape, Storage, Tensor,
};
use mistralrs_kernel_runtime::{
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::cell::RefCell;

pub(super) fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}
pub(super) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| err("typed quant geometry overflow"))
}
pub(super) fn count(d: &[usize]) -> Result<usize> {
    d.iter().try_fold(1, |a, &b| mul(a, b))
}
pub(super) fn dim(n: usize) -> Result<u32> {
    if n > i32::MAX as usize {
        candle_core::bail!("typed quant signed dimension overflow")
    }
    u32::try_from(n).map_err(err)
}
pub(super) fn activation(d: DType) -> Result<&'static str> {
    match d {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::BF16 => Ok("bf16"),
        _ => candle_core::bail!("typed quant activation dtype {d:?}"),
    }
}
fn element(d: DType) -> Result<ElementType> {
    match d {
        DType::F32 => Ok(ElementType::F32),
        DType::F16 => Ok(ElementType::F16),
        DType::BF16 => Ok(ElementType::Bf16),
        DType::I32 => Ok(ElementType::I32),
        DType::U32 => Ok(ElementType::U32),
        DType::U8 => Ok(ElementType::U8),
        DType::F8E4M3 => Ok(ElementType::Fp8E4m3),
        _ => candle_core::bail!("typed quant storage dtype {d:?}"),
    }
}
pub(super) fn check(t: &Tensor, device: &Device, dt: DType, shape: &[usize]) -> Result<()> {
    if !t.device().same_device(device) || t.dtype() != dt || t.dims() != shape || !t.is_contiguous()
    {
        candle_core::bail!("typed quant tensor shape/dtype/device/layout mismatch")
    }
    let a = t.device().as_cuda_device()?.cuda_stream();
    let b = device.as_cuda_device()?.cuda_stream();
    if a.context().cu_ctx() != b.context().cu_ctx() || a.cu_stream() != b.cu_stream() {
        candle_core::bail!("typed quant tensor context/stream mismatch")
    }
    Ok(())
}
pub(super) type Input<'a> = (
    &'a CudaStorage,
    &'a Layout,
    &'static str,
    Option<&'static str>,
);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Binding {
    n: usize,
    d: ElementType,
    name: &'static str,
    repr: Option<&'static str>,
    access: Access,
}
impl Binding {
    fn parameter(self) -> Parameter {
        Parameter::Tensor {
            name: self.name.into(),
            dtype: self.d,
            rank: 1,
            access: self.access,
            representation: self.repr.map(str::to_owned),
        }
    }
    fn argument(self) -> Argument {
        Argument::Tensor {
            dtype: self.d,
            shape: vec![self.n],
            contiguous: true,
            start_offset: 0,
            representation: self.repr.map(str::to_owned),
        }
    }
}
pub(super) struct Output {
    pub name: &'static str,
    pub dtype: DType,
    pub n: usize,
    pub repr: Option<&'static str>,
    pub zero: bool,
}
impl Output {
    pub fn new(name: &'static str, dtype: DType, n: usize, repr: Option<&'static str>) -> Self {
        Self {
            name,
            dtype,
            n,
            repr,
            zero: false,
        }
    }
    pub fn zero_u32(name: &'static str, n: usize, repr: Option<&'static str>) -> Self {
        Self {
            name,
            dtype: DType::U32,
            n,
            repr,
            zero: true,
        }
    }
    pub fn zero_f16(name: &'static str, n: usize, repr: Option<&'static str>) -> Self {
        Self {
            name,
            dtype: DType::F16,
            n,
            repr,
            zero: true,
        }
    }
    pub fn zero_activation(
        name: &'static str,
        dtype: DType,
        n: usize,
        repr: Option<&'static str>,
    ) -> Self {
        Self {
            name,
            dtype,
            n,
            repr,
            zero: true,
        }
    }
    fn binding(&self) -> Result<Binding> {
        Ok(Binding {
            n: self.n,
            d: element(self.dtype)?,
            name: self.name,
            repr: self.repr,
            access: if self.zero {
                Access::ReadWrite
            } else {
                Access::Write
            },
        })
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    family: &'static str,
    op: &'static str,
    dt: DType,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    bindings: [Option<Binding>; 8],
    scalars: [Option<&'static str>; 8],
}
thread_local! {static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());}
fn profile_tag(family: &str, op: &str, dt: DType) -> Result<&'static str> {
    if family == "marlin_repack" {
        return match dt {
            DType::I32 => Ok("i32"),
            DType::U32 => Ok("u32"),
            _ => candle_core::bail!("Marlin repack storage dtype"),
        };
    }
    if family == "hqq" && op == "pack" {
        return match dt {
            DType::U8 => Ok("u8"),
            DType::U32 => Ok("u32"),
            _ => candle_core::bail!("HQQ pack input dtype"),
        };
    }
    activation(dt)
}
fn prepare(key: Key, device: &Device) -> Result<PrevalidatedLaunchPlan> {
    let tag = profile_tag(key.family, key.op, key.dt)?;
    let entry = format!("dkr_{}_{}_{}", key.family, key.op, tag);
    let mut params = Vec::new();
    let mut args = Vec::new();
    for b in key.bindings.into_iter().flatten() {
        params.push(b.parameter());
        args.push(b.argument());
    }
    for name in key.scalars.into_iter().flatten() {
        params.push(Parameter::Scalar {
            name: name.into(),
            dtype: ElementType::U32,
        });
        args.push(Argument::Scalar {
            dtype: ElementType::U32,
        });
    }
    let mut request = LaunchRequest {
        operation: format!("quant.{}.{}.{}.v1", key.family, key.op, tag),
        cc: 0,
        args,
        grid: key.grid,
        max_dynamic_shared_mem_bytes: key.shared,
    };
    let p = catalog()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    if p.manifest.implementation_id != format!("cuda.{entry}.v1")
        || p.manifest.entry != entry
        || p.manifest.arguments != params
        || p.manifest.block != key.block
        || p.manifest.shared_mem_bytes != key.shared
    {
        candle_core::bail!("typed quant exact manifest mismatch")
    }
    if key.family == "marlin" {
        // Only independent full-K stripes are admitted by the Marlin adapter.
        // Set opt-in dynamic shared before querying actual function occupancy.
        let plan = p
            .prevalidate_launch_with_optin(&request, device)
            .map_err(err)?;
        let _resident = p.persistent_grid_x(key.grid[0], device).map_err(err)?;
        return Ok(plan);
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, key.shared) }.map_err(err)
}
fn span(base: u64, len: usize, offset: usize, n: usize, w: usize) -> Result<u64> {
    if base == 0 || base % (w as u64) != 0 || offset.checked_add(n).is_none_or(|end| end > len) {
        candle_core::bail!("typed quant invalid allocation span")
    }
    let p = base
        .checked_add(u64::try_from(mul(offset, w)?).map_err(err)?)
        .ok_or_else(|| err("typed quant pointer overflow"))?;
    p.checked_add(u64::try_from(mul(n, w)?).map_err(err)?)
        .ok_or_else(|| err("typed quant end pointer overflow"))?;
    Ok(p)
}
fn budget(bindings: &[Option<Binding>]) -> Result<()> {
    let mut total = 0usize;
    for b in bindings.iter().flatten() {
        if b.n == 0 {
            candle_core::bail!("typed quant zero span")
        }
        total = total
            .checked_add(mul(b.n, b.d.size_bytes())?)
            .ok_or_else(|| err("typed quant bytes overflow"))?;
    }
    if total > MAX_TENSOR_BYTES {
        candle_core::bail!("typed quant aggregate tensor budget")
    }
    Ok(())
}
pub(super) fn launch(
    family: &'static str,
    op: &'static str,
    dt: DType,
    device: &Device,
    inputs: &[Input<'_>],
    outputs: &[Output],
    scalars: &[(&'static str, u32)],
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<Vec<CudaStorage>> {
    launch_with_shared(
        family, op, dt, device, inputs, outputs, scalars, grid, block, 0,
    )
}
fn launch_with_shared(
    family: &'static str,
    op: &'static str,
    dt: DType,
    device: &Device,
    inputs: &[Input<'_>],
    outputs: &[Output],
    scalars: &[(&'static str, u32)],
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
) -> Result<Vec<CudaStorage>> {
    launch_inner(
        family, op, dt, device, inputs, outputs, scalars, grid, block, shared, None,
    )
}
fn launch_inner(
    family: &'static str,
    op: &'static str,
    dt: DType,
    device: &Device,
    inputs: &[Input<'_>],
    outputs: &[Output],
    scalars: &[(&'static str, u32)],
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    existing: Option<CudaStorage>,
) -> Result<Vec<CudaStorage>> {
    if existing.is_some()
        && (family != "dense_lora"
            || op != "expand_add"
            || outputs.len() != 1
            || !outputs[0].zero
            || outputs[0].dtype != dt
            || outputs[0].name != "output")
    {
        candle_core::bail!("typed quant existing output requires private dense LoRA expand")
    }
    if inputs.len() + outputs.len() > 8
        || scalars.len() > 8
        || grid.contains(&0)
        || grid[0] > i32::MAX as u32
        || grid[1] > 65535
        || grid[2] > 65535
    {
        candle_core::bail!("typed quant launch geometry")
    }
    profile_tag(family, op, dt)?;
    let dev = device.as_cuda_device()?;
    let stream = dev.cuda_stream();
    stream.context().bind_to_thread().map_err(err)?;
    let mut key = Key {
        family,
        op,
        dt,
        grid,
        block,
        shared,
        bindings: [None; 8],
        scalars: [None; 8],
    };
    for (i, (storage, l, name, repr)) in inputs.iter().enumerate() {
        if !l.is_contiguous() {
            candle_core::bail!("typed quant noncontiguous storage")
        }
        key.bindings[i] = Some(Binding {
            n: count(l.dims())?,
            d: element(storage.dtype())?,
            name: *name,
            repr: *repr,
            access: Access::Read,
        });
    }
    for (i, o) in outputs.iter().enumerate() {
        key.bindings[inputs.len() + i] = Some(o.binding()?);
    }
    for (i, (name, _)) in scalars.iter().enumerate() {
        key.scalars[i] = Some(*name);
    }
    budget(&key.bindings)?;
    let mut ptrs = Vec::new();
    let mut guards = Vec::new();
    for (storage, l, name, _) in inputs {
        let n = count(l.dims())?;
        macro_rules! read {
            ($ty:ty) => {{
                let slice = storage.as_cuda_slice::<$ty>()?;
                if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                    || slice.stream().cu_stream() != stream.cu_stream()
                {
                    candle_core::bail!("typed quant allocation context/stream mismatch")
                }
                let (base, g) = slice.device_ptr(&stream);
                let p = span(
                    base,
                    slice.len(),
                    l.start_offset(),
                    n,
                    std::mem::size_of::<$ty>(),
                )?;
                if family == "mxfp8"
                    && matches!(op, "vector4" | "vector8")
                    && *name == "weight"
                    && p % 4 != 0
                {
                    candle_core::bail!("MXFP8 vector weight pointer alignment")
                }
                // Direct GPTQ GEMM retains the vectorized legacy loads. Validate
                // the effective address, not just the allocation base.
                if family == "gptq_gemm" {
                    let alignment = if op.starts_with("exllama") && *name == "weight" {
                        16
                    } else if op.starts_with("exllama") && *name == "scales" {
                        4
                    } else if op.starts_with("gptq") && *name == "activation" {
                        4
                    } else {
                        1
                    };
                    if p % alignment != 0 {
                        candle_core::bail!("GPTQ GEMM vector pointer alignment")
                    }
                }
                if family == "dense_lora"
                    && op == "shrink"
                    && matches!(*name, "input" | "a")
                    && p % 4 != 0
                {
                    candle_core::bail!("dense LoRA pair pointer alignment")
                }
                if family == "marlin" && p % 16 != 0 {
                    candle_core::bail!("Marlin GEMM effective pointer alignment")
                }
                if family == "marlin_repack" && p % 16 != 0 {
                    candle_core::bail!("Marlin repack int4 effective pointer alignment")
                }
                guards.push(g);
                p
            }};
        }
        ptrs.push(match storage.dtype() {
            DType::F32 => read!(f32),
            DType::F16 => read!(half::f16),
            DType::BF16 => read!(half::bf16),
            DType::I32 => read!(i32),
            DType::U32 => read!(u32),
            DType::U8 => read!(u8),
            DType::F8E4M3 => read!(float8::F8E4M3),
            _ => candle_core::bail!("typed quant unsupported input"),
        });
    }
    let mut result = Vec::with_capacity(outputs.len());
    let mut existing = existing;
    for o in outputs {
        if let Some(storage) = existing.take() {
            if storage.dtype() != o.dtype {
                candle_core::bail!("dense LoRA private output dtype")
            }
            result.push(storage);
            continue;
        }
        let n = o.n;
        macro_rules! alloc {
            ($ty:ty) => {
                CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<$ty>(n) }?, dev.clone())
            };
        }
        if o.zero && !matches!(o.dtype, DType::U32 | DType::F16 | DType::BF16) {
            candle_core::bail!("typed quant unsupported zero output dtype")
        }
        result.push(match o.dtype {
            DType::U32 if o.zero => {
                CudaStorage::wrap_cuda_slice(dev.alloc_zeros::<u32>(n)?, dev.clone())
            }
            DType::F16 if o.zero => {
                CudaStorage::wrap_cuda_slice(dev.alloc_zeros::<half::f16>(n)?, dev.clone())
            }
            DType::BF16 if o.zero => {
                CudaStorage::wrap_cuda_slice(dev.alloc_zeros::<half::bf16>(n)?, dev.clone())
            }
            DType::I32 => alloc!(i32),
            DType::U32 => alloc!(u32),
            DType::U8 => alloc!(u8),
            DType::F8E4M3 => alloc!(float8::F8E4M3),
            DType::F32 => alloc!(f32),
            DType::F16 => alloc!(half::f16),
            DType::BF16 => alloc!(half::bf16),
            _ => candle_core::bail!("typed quant unsupported output"),
        });
    }
    {
        let mut out_guards = Vec::new();
        for (storage, o) in result.iter_mut().zip(outputs) {
            macro_rules! write {
                ($ty:ty) => {{
                    let slice = storage.as_cuda_slice_mut::<$ty>()?;
                    let len = slice.len();
                    if slice.stream().context().cu_ctx() != stream.context().cu_ctx()
                        || slice.stream().cu_stream() != stream.cu_stream()
                    {
                        candle_core::bail!("typed quant output allocation context/stream mismatch")
                    }
                    if family == "dense_lora" && op == "expand_add" && len != o.n {
                        candle_core::bail!("dense LoRA private output length")
                    }
                    let (base, g) = slice.device_ptr_mut(&stream);
                    let p = span(base, len, 0, o.n, std::mem::size_of::<$ty>())?;
                    if family == "marlin" && p % 16 != 0 {
                        candle_core::bail!("Marlin GEMM output pointer alignment")
                    }
                    if family == "marlin_repack" && p % 16 != 0 {
                        candle_core::bail!("Marlin repack output int4 pointer alignment")
                    }
                    out_guards.push(g);
                    p
                }};
            }
            ptrs.push(match o.dtype {
                DType::I32 => write!(i32),
                DType::U32 => write!(u32),
                DType::U8 => write!(u8),
                DType::F8E4M3 => write!(float8::F8E4M3),
                DType::F32 => write!(f32),
                DType::F16 => write!(half::f16),
                DType::BF16 => write!(half::bf16),
                _ => unreachable!(),
            });
        }
        PLANS.with(|cache| {
            cache.borrow_mut().with_plan(
                key,
                device,
                || prepare(key, device),
                |plan| {
                    unsafe {
                        plan.with_prevalidated_launch(|func, cfg| {
                            let mut b = stream.launch_builder(func);
                            for p in &ptrs {
                                b.arg(p);
                            }
                            for (_, v) in scalars {
                                b.arg(v);
                            }
                            b.launch(cfg)?;
                            Ok(())
                        })
                    }
                    .map_err(err)
                },
            )
        })?;
        drop(out_guards);
    }
    drop(guards);
    Ok(result)
}
// Tensor adapters retain all input storage guards across the launch.
pub(super) fn from_tensors(
    family: &'static str,
    op: &'static str,
    dt: DType,
    device: &Device,
    inputs: &[(&Tensor, &'static str, Option<&'static str>)],
    outputs: &[Output],
    scalars: &[(&'static str, u32)],
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<Vec<CudaStorage>> {
    from_tensors_with_shared(
        family, op, dt, device, inputs, outputs, scalars, grid, block, 0,
    )
}
pub(super) fn from_tensors_with_shared(
    family: &'static str,
    op: &'static str,
    dt: DType,
    device: &Device,
    inputs: &[(&Tensor, &'static str, Option<&'static str>)],
    outputs: &[Output],
    scalars: &[(&'static str, u32)],
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
) -> Result<Vec<CudaStorage>> {
    for (t, _, _) in inputs {
        check(t, device, t.dtype(), t.dims())?;
    }
    let held = inputs
        .iter()
        .map(|(t, _, _)| t.storage_and_layout())
        .collect::<Vec<_>>();
    let views = held
        .iter()
        .zip(inputs)
        .map(|((s, l), (_, name, repr))| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("typed quant expected CUDA")
            };
            Ok((s, *l, *name, *repr))
        })
        .collect::<Result<Vec<_>>>()?;
    launch_with_shared(
        family, op, dt, device, &views, outputs, scalars, grid, block, shared,
    )
}
/// Consume and return a private, already initialized CUDA allocation.
/// This is not a mutable Tensor view: no aliased storage or re-zeroing.
pub(super) fn dense_lora_expand_private(
    dt: DType,
    device: &Device,
    inputs: &[(&Tensor, &'static str, Option<&'static str>)],
    output: CudaStorage,
    n: usize,
    scalars: &[(&'static str, u32)],
    grid: [u32; 3],
) -> Result<CudaStorage> {
    for (t, _, _) in inputs {
        check(t, device, t.dtype(), t.dims())?;
    }
    let held = inputs
        .iter()
        .map(|(t, _, _)| t.storage_and_layout())
        .collect::<Vec<_>>();
    let views = held
        .iter()
        .zip(inputs)
        .map(|((s, l), (_, name, repr))| {
            let Storage::Cuda(s) = &**s else {
                candle_core::bail!("typed quant expected CUDA")
            };
            Ok((s, *l, *name, *repr))
        })
        .collect::<Result<Vec<_>>>()?;
    // zero=true denotes the existing ReadWrite binding contract. The private
    // output is supplied, so the allocator/zero branch is never executed.
    let outputs = [Output::zero_activation("output", dt, n, None)];
    let mut result = launch_inner(
        "dense_lora",
        "expand_add",
        dt,
        device,
        &views,
        &outputs,
        scalars,
        grid,
        [256, 1, 1],
        0,
        Some(output),
    )?;
    Ok(result.remove(0))
}
pub(super) fn tensor(s: CudaStorage, shape: impl Into<Shape>) -> Tensor {
    Tensor::from((Storage::Cuda(s), shape.into()))
}
