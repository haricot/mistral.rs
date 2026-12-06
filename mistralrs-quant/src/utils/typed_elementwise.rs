//! Exact elementwise typed CUDA routes, independent of GPU architecture.
use crate::dkr_cuda::{catalog, LaunchPlanCache};
use candle_core::{
    backend::BackendStorage,
    cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut, DeviceSlice, PushKernelArg},
    CudaStorage, DType, Device, Layout, Result, Shape,
};
use mistralrs_kernel_runtime::{
    model_scope::OperationRequirement,
    universal::{Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES},
    universal_cuda::PrevalidatedLaunchPlan,
};
use std::{cell::RefCell, sync::Arc};

const BLOCK: u32 = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Op {
    And,
    Or,
    Xor,
    Leftshift,
    Softcap,
}

impl Op {
    fn tag(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Leftshift => "leftshift",
            Self::Softcap => "softcap",
        }
    }
    fn binary(self) -> bool {
        matches!(self, Self::And | Self::Or | Self::Xor)
    }
}

#[derive(Clone, Copy)]
enum Extra {
    None,
    Shift(u32),
    Cap(f32),
}

fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}

fn typed_dtype(dt: DType, op: Op) -> Result<(ElementType, &'static str)> {
    match (op, dt) {
        (Op::Softcap, DType::F32) => Ok((ElementType::F32, "f32")),
        (Op::Softcap, DType::F16) => Ok((ElementType::F16, "f16")),
        (Op::Softcap, DType::BF16) => Ok((ElementType::Bf16, "bf16")),
        (Op::Softcap, _) => candle_core::bail!("DKR softcap unsupported input dtype {dt:?}"),
        (_, DType::U8) => Ok((ElementType::U8, "u8")),
        (_, DType::U32) => Ok((ElementType::U32, "u32")),
        (_, DType::I32) => Ok((ElementType::I32, "i32")),
        (_, DType::I64) => Ok((ElementType::I64, "i64")),
        _ => candle_core::bail!("DKR integer utility unsupported dtype {dt:?}"),
    }
}

fn shift_value(dt: ElementType, shift: usize) -> Result<u32> {
    if !matches!(
        dt,
        ElementType::U8 | ElementType::U32 | ElementType::I32 | ElementType::I64
    ) || shift >= dt.size_bytes() * 8
    {
        candle_core::bail!("DKR leftshift requires shift smaller than integer bit width");
    }
    u32::try_from(shift).map_err(err)
}

fn count(shape: &Shape, dt: ElementType, output: ElementType, binary: bool) -> Result<u32> {
    let n = shape
        .dims()
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| err("quant-utils shape overflow"))?;
    let bytes_per_element = dt.size_bytes() * (if binary { 2 } else { 1 }) + output.size_bytes();
    if n.checked_mul(bytes_per_element)
        .is_none_or(|b| b > MAX_TENSOR_BYTES)
    {
        candle_core::bail!("quant-utils aggregate tensor exceeds typed ABI budget");
    }
    u32::try_from(n).map_err(err)
}

fn span(base: u64, offset: usize, elements: usize, len: usize, bytes: usize) -> Result<u64> {
    if bytes == 0
        || base == 0
        || base % (bytes as u64) != 0
        || offset.checked_add(elements).is_none_or(|end| end > len)
    {
        candle_core::bail!("quant-utils invalid storage span");
    }
    let start = offset
        .checked_mul(bytes)
        .and_then(|n| u64::try_from(n).ok())
        .and_then(|n| base.checked_add(n))
        .ok_or_else(|| err("quant-utils pointer overflow"))?;
    let size = elements
        .checked_mul(bytes)
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| err("quant-utils byte span overflow"))?;
    start
        .checked_add(size)
        .ok_or_else(|| err("quant-utils end address overflow"))?;
    Ok(start)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Key {
    op: Op,
    dt: ElementType,
    tag: &'static str,
    n: u32,
}
thread_local! {
    static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=
        RefCell::new(LaunchPlanCache::new());
}

fn requirement(op: Op, tag: &str) -> OperationRequirement {
    OperationRequirement {
        operation: format!("quant.utils.{}.{tag}.v1", op.tag()),
        implementations: Some(vec![format!("cuda.dkr_quant_utils_{}_{tag}.v1", op.tag())]),
    }
}

fn tensor(name: &str, dt: ElementType, n: usize, access: Access) -> (Parameter, Argument) {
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

fn scalar(name: &str, dt: ElementType) -> (Parameter, Argument) {
    (
        Parameter::Scalar {
            name: name.into(),
            dtype: dt,
        },
        Argument::Scalar { dtype: dt },
    )
}

fn prepare(device: &Device, key: Key) -> Result<PrevalidatedLaunchPlan> {
    let n = key.n as usize;
    let out = if key.op == Op::Softcap {
        ElementType::F32
    } else {
        key.dt
    };
    let mut bindings = if key.op.binary() {
        vec![
            tensor("lhs", key.dt, n, Access::Read),
            tensor("rhs", key.dt, n, Access::Read),
        ]
    } else {
        vec![tensor("input", key.dt, n, Access::Read)]
    };
    bindings.push(tensor("output", out, n, Access::Write));
    bindings.push(scalar("elements", ElementType::U32));
    match key.op {
        Op::Leftshift => bindings.push(scalar("shift", ElementType::U32)),
        Op::Softcap => bindings.push(scalar("cap", ElementType::F32)),
        _ => (),
    }
    let (params, args): (Vec<_>, Vec<_>) = bindings.into_iter().unzip();
    let r = requirement(key.op, key.tag);
    let mut request = LaunchRequest {
        operation: r.operation,
        cc: 0,
        args,
        grid: [key.n.div_ceil(BLOCK), 1, 1],
        max_dynamic_shared_mem_bytes: 0,
    };
    let p = catalog()?
        .prepare_for_device(&mut request, device)
        .map_err(err)?;
    let id = r
        .implementations
        .ok_or_else(|| err("quant-utils exact implementation required"))?;
    let entry = format!("dkr_quant_utils_{}_{}", key.op.tag(), key.tag);
    if id.len() != 1
        || p.manifest.implementation_id != id[0]
        || p.manifest.entry != entry
        || p.manifest.block != [BLOCK, 1, 1]
        || p.manifest.shared_mem_bytes != 0
        || p.manifest.arguments != params
    {
        candle_core::bail!("quant-utils exact profile/ABI mismatch");
    }
    unsafe { p.prevalidate_launch_with_default_shared(&request, device, 0) }.map_err(err)
}

fn execute(
    input: &CudaStorage,
    layout: &Layout,
    rhs: Option<(&CudaStorage, &Layout)>,
    op: Op,
    extra: Extra,
) -> Result<(CudaStorage, Shape)> {
    let (dt, tag) = typed_dtype(input.dtype(), op)?;
    let out_dt = if op == Op::Softcap {
        ElementType::F32
    } else {
        dt
    };
    if !layout.is_contiguous() || op.binary() != rhs.is_some() {
        candle_core::bail!("quant-utils requires contiguous layouts and matching arity");
    }
    let dev = input.device();
    let device = Device::Cuda(dev.clone());
    let stream = dev.cuda_stream();
    if let Some((rhs, rhs_layout)) = rhs {
        let rhs_dev = Device::Cuda(rhs.device().clone());
        let other_stream = rhs.device().cuda_stream();
        if rhs.dtype() != input.dtype()
            || layout.shape() != rhs_layout.shape()
            || !rhs_layout.is_contiguous()
            || !device.same_device(&rhs_dev)
            || !Arc::ptr_eq(stream.context(), other_stream.context())
            || stream.cu_stream() != other_stream.cu_stream()
        {
            candle_core::bail!(
                "quant-utils binary operands must match shape, dtype, context and stream"
            );
        }
    }
    let n = count(layout.shape(), dt, out_dt, op.binary())?;
    let shape = layout.shape().clone();
    let key = Key { op, dt, tag, n };
    stream.context().bind_to_thread().map_err(err)?;

    macro_rules! launch {
        ($ty:ty,$out:ty) => {{
            let src = input.as_cuda_slice::<$ty>()?;
            if !Arc::ptr_eq(src.stream().context(), stream.context())
                || src.stream().cu_stream() != stream.cu_stream()
                || layout
                    .start_offset()
                    .checked_add(n as usize)
                    .is_none_or(|end| end > src.len())
            {
                candle_core::bail!("quant-utils invalid input storage/stream");
            }
            let other = if let Some((rhs, rl)) = rhs {
                let s = rhs.as_cuda_slice::<$ty>()?;
                if !Arc::ptr_eq(s.stream().context(), stream.context())
                    || s.stream().cu_stream() != stream.cu_stream()
                    || rl
                        .start_offset()
                        .checked_add(n as usize)
                        .is_none_or(|end| end > s.len())
                {
                    candle_core::bail!("quant-utils invalid rhs storage/stream");
                }
                Some((s, rl))
            } else {
                None
            };
            // No grid with zero blocks, no dereference of empty allocations.
            if n == 0 {
                let output = dev.alloc_zeros::<$out>(0)?;
                return Ok((CudaStorage::wrap_cuda_slice(output, dev.clone()), shape));
            }
            let (base, _src_guard) = src.device_ptr(&stream);
            let input_ptr = span(
                base,
                layout.start_offset(),
                n as usize,
                src.len(),
                dt.size_bytes(),
            )?;
            let other_binding = if let Some((s, rl)) = other {
                let (base, guard) = s.device_ptr(&stream);
                Some((
                    span(
                        base,
                        rl.start_offset(),
                        n as usize,
                        s.len(),
                        dt.size_bytes(),
                    )?,
                    guard,
                ))
            } else {
                None
            };
            let mut output = unsafe { dev.alloc::<$out>(n as usize) }?;
            {
                let (base, _out_guard) = output.device_ptr_mut(&stream);
                let out_ptr = span(base, 0, n as usize, n as usize, out_dt.size_bytes())?;
                PLANS.with(|cache| {
                    cache.borrow_mut().with_plan(
                        key,
                        &device,
                        || prepare(&device, key),
                        |plan| {
                            unsafe {
                                plan.with_prevalidated_launch(|func, cfg| {
                                    let mut b = stream.launch_builder(func);
                                    b.arg(&input_ptr);
                                    if let Some((ptr, _)) = &other_binding {
                                        b.arg(ptr);
                                    }
                                    b.arg(&out_ptr).arg(&n);
                                    match &extra {
                                        Extra::None => (),
                                        Extra::Shift(v) => {
                                            b.arg(v);
                                        }
                                        Extra::Cap(v) => {
                                            b.arg(v);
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
            drop(other_binding);
            drop(_src_guard);
            Ok((CudaStorage::wrap_cuda_slice(output, dev.clone()), shape))
        }};
    }
    match input.dtype() {
        DType::U8 => launch!(u8, u8),
        DType::U32 => launch!(u32, u32),
        DType::I32 => launch!(i32, i32),
        DType::I64 => launch!(i64, i64),
        DType::F32 => launch!(f32, f32),
        DType::F16 => launch!(half::f16, f32),
        DType::BF16 => launch!(half::bf16, f32),
        _ => candle_core::bail!("quant-utils unsupported storage dtype"),
    }
}

pub(super) fn binary(
    lhs: &CudaStorage,
    ll: &Layout,
    rhs: &CudaStorage,
    rl: &Layout,
    op: Op,
) -> Result<(CudaStorage, Shape)> {
    if !op.binary() {
        candle_core::bail!("quant-utils expected binary op")
    }
    execute(lhs, ll, Some((rhs, rl)), op, Extra::None)
}
pub(super) fn leftshift(
    input: &CudaStorage,
    layout: &Layout,
    shift: usize,
) -> Result<(CudaStorage, Shape)> {
    let (dt, _) = typed_dtype(input.dtype(), Op::Leftshift)?;
    execute(
        input,
        layout,
        None,
        Op::Leftshift,
        Extra::Shift(shift_value(dt, shift)?),
    )
}
pub(super) fn softcap(
    input: &CudaStorage,
    layout: &Layout,
    cap: f32,
) -> Result<(CudaStorage, Shape)> {
    if !cap.is_finite() || cap <= 0.0 {
        candle_core::bail!("quant-utils invalid softcap")
    }
    execute(input, layout, None, Op::Softcap, Extra::Cap(cap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::{BitWiseOp, LeftshiftOp};
    use candle_core::Tensor;

    #[test]
    fn dkr_quant_utils_contract() {
        for (dt, width) in [
            (ElementType::U8, 8),
            (ElementType::U32, 32),
            (ElementType::I32, 32),
            (ElementType::I64, 64),
        ] {
            assert_eq!(shift_value(dt, width - 1).unwrap(), (width - 1) as u32);
            assert!(shift_value(dt, width).is_err());
            assert!(shift_value(dt, usize::MAX).is_err());
        }
        assert!(shift_value(ElementType::F32, 1).is_err());
        assert_eq!(span(256, 2, 4, 6, 4).unwrap(), 264);
        assert!(span(256, 3, 4, 6, 4).is_err());
        assert!(span(u64::MAX - 3, 1, 1, 2, 4).is_err());
        assert!(span(257, 0, 1, 1, 4).is_err());
        assert_eq!(
            count(
                &Shape::from_dims(&[0, 3]),
                ElementType::I64,
                ElementType::I64,
                false
            )
            .unwrap(),
            0
        );
        assert!(count(
            &Shape::from_dims(&[MAX_TENSOR_BYTES]),
            ElementType::I32,
            ElementType::I32,
            false
        )
        .is_err());
        let boundary = MAX_TENSOR_BYTES / 12;
        assert!(count(
            &Shape::from_dims(&[boundary]),
            ElementType::I32,
            ElementType::I32,
            true
        )
        .is_ok());
        assert!(count(
            &Shape::from_dims(&[boundary + 1]),
            ElementType::I32,
            ElementType::I32,
            true
        )
        .is_err());
        assert_eq!(
            requirement(Op::And, "i32").operation,
            "quant.utils.and.i32.v1"
        );
    }

    #[test]
    #[ignore = "requires CUDA and paired typed quant-utils catalogue"]
    fn dkr_quant_utils_gpu_offset_parity() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        macro_rules! ints {
            ($ty:ty,$values:expr,$other:expr,$shift:expr) => {{
                let a: Vec<$ty> = $values;
                let b: Vec<$ty> = $other;
                let n = a.len() - 2;
                let ta = Tensor::from_vec(a.clone(), a.len(), &dev)?.narrow(0, 1, n)?;
                let tb = Tensor::from_vec(b.clone(), b.len(), &dev)?.narrow(0, 2, n)?;
                let av = &a[1..1 + n];
                let bv = &b[2..2 + n];
                for (out, expected) in [
                    (
                        ta.bitwise_and(&tb)?,
                        av.iter().zip(bv).map(|(&x, &y)| x & y).collect::<Vec<_>>(),
                    ),
                    (
                        ta.bitwise_or(&tb)?,
                        av.iter().zip(bv).map(|(&x, &y)| x | y).collect::<Vec<_>>(),
                    ),
                    (
                        ta.bitwise_xor(&tb)?,
                        av.iter().zip(bv).map(|(&x, &y)| x ^ y).collect::<Vec<_>>(),
                    ),
                    (
                        ta.leftshift($shift)?,
                        av.iter()
                            .map(|&x| x.wrapping_shl($shift as u32))
                            .collect::<Vec<_>>(),
                    ),
                ] {
                    assert_eq!(out.dtype(), ta.dtype());
                    assert_eq!(out.to_vec1::<$ty>()?, expected);
                }
                assert!(ta.leftshift(<$ty>::BITS as usize).is_err());
            }};
        }
        ints!(
            u8,
            vec![0, 255, 1, 128, 2, 7],
            vec![0, 0, 1, 255, 3, 128],
            7
        );
        ints!(
            u32,
            vec![0, u32::MAX, 1, 0x80000000, 3, 7],
            vec![0, 0, 1, u32::MAX, 3, 8],
            31
        );
        ints!(
            i32,
            vec![0, -1, i32::MIN, 3, i32::MAX, 7],
            vec![0, 0, 1, -1, 3, i32::MIN],
            31
        );
        ints!(
            i64,
            vec![0, -1, i64::MIN, 3, i64::MAX, 7],
            vec![0, 0, 1, -1, 3, i64::MIN],
            63
        );
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let x = Tensor::from_vec(vec![99f32, -30., -0.25, 0., 0.25, 30., 99.], 7, &dev)?
                .to_dtype(dt)?
                .narrow(0, 1, 5)?;
            let expected = x
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|v| (v / 3.).tanh() * 3.)
                .collect::<Vec<_>>();
            let out = crate::utils::softcap(&x, 3.)?;
            assert_eq!(out.dtype(), DType::F32);
            for (a, b) in out.to_vec1::<f32>()?.iter().zip(expected) {
                assert!((*a - b).abs() < 2e-6);
            }
        }
        Ok(())
    }
}
