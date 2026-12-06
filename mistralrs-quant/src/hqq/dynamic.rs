//! Strict HQQ packing/dequantization. Plane-major layout, not AFQ bitstream.
use crate::typed_quant_launch::{self as q, Output};
use candle_core::{DType, Result, Tensor};
const BYTE: Option<&str> = Some("hqq_plane_msb_u8.v1");
const WORD: Option<&str> = Some("hqq_plane_msb_i32_3bit.v1");
const SCALE: Option<&str> = Some("hqq_column_scale.v1");
const ZERO: Option<&str> = Some("hqq_column_zero.v1");
fn factor(bits: usize) -> Result<usize> {
    match bits {
        1 => Ok(8),
        2 => Ok(4),
        3 => Ok(10),
        4 => Ok(2),
        8 => Ok(1),
        _ => candle_core::bail!("HQQ invalid bit width"),
    }
}
pub(super) fn pack(input: &Tensor, bits: usize) -> Result<Tensor> {
    let f = factor(bits)?;
    if bits == 8 {
        let input = input.to_dtype(DType::U8)?.contiguous()?;
        let n = q::count(input.dims())?;
        if n == 0 {
            return Ok(input);
        }
        let mut out = q::from_tensors(
            "hqq",
            "pack",
            DType::U8,
            input.device(),
            &[(&input, "input", None)],
            &[Output::new("output", DType::U8, n, BYTE)],
            &[("packed", q::dim(n)?), ("bits", 8)],
            [q::dim(n.div_ceil(256))?, 1, 1],
            [256, 1, 1],
        )?;
        return Ok(q::tensor(out.pop().unwrap(), input.shape().clone()));
    }
    let (h, w) = input.dims2()?;
    // The historical 3-bit caller pads to a multiple of ten before dispatch.
    if h % f != 0 || w == 0 {
        candle_core::bail!("HQQ pack geometry: complete nonzero-width planes required")
    }
    let word = bits == 3;
    let input = input
        .to_dtype(if word { DType::U32 } else { DType::U8 })?
        .contiguous()?;
    let dtype = if word { DType::I32 } else { DType::U8 };
    let repr = if word { WORD } else { BYTE };
    let shape = (h / f, w);
    let n = q::mul(shape.0, w)?;
    if n == 0 {
        return Tensor::zeros(shape, dtype, input.device());
    }
    q::dim(q::mul(n, f)?)?;
    let mut scalars = vec![("packed", q::dim(n)?)];
    if !word {
        scalars.push(("bits", q::dim(bits)?));
    }
    let mut out = q::from_tensors(
        "hqq",
        "pack",
        input.dtype(),
        input.device(),
        &[(&input, "input", None)],
        &[Output::new("output", dtype, n, repr)],
        &scalars,
        [q::dim(n.div_ceil(256))?, 1, 1],
        [256, 1, 1],
    )?;
    Ok(q::tensor(out.pop().unwrap(), shape))
}
pub(super) fn dequantize(
    weight: &Tensor,
    scales: &Tensor,
    zeros: &Tensor,
    bits: usize,
) -> Result<Tensor> {
    let f = factor(bits)?;
    let (h, w) = weight.dims2()?;
    let device = weight.device();
    let dtype = scales.dtype();
    q::activation(dtype)?;
    let word = bits == 3;
    let wd = if word { DType::I32 } else { DType::U8 };
    if w == 0 || q::count(scales.dims())? != w || q::count(zeros.dims())? != w {
        candle_core::bail!("HQQ one scale and zero per packed column required")
    }
    q::check(weight, device, wd, &[h, w])?;
    q::check(scales, device, dtype, scales.dims())?;
    q::check(zeros, device, dtype, zeros.dims())?;
    let packed = q::mul(h, w)?;
    let n = q::mul(packed, f)?;
    q::dim(n)?;
    let shape = (q::mul(h, f)?, w);
    if n == 0 {
        return Tensor::zeros(shape, dtype, device);
    }
    let mut scalars = vec![("packed", q::dim(packed)?), ("width", q::dim(w)?)];
    if !word {
        scalars.push(("bits", q::dim(bits)?));
    }
    let mut out = q::from_tensors(
        "hqq",
        if word { "dequant_i32" } else { "dequant_u8" },
        dtype,
        device,
        &[
            (weight, "weight", if word { WORD } else { BYTE }),
            (scales, "scales", SCALE),
            (zeros, "zeros", ZERO),
        ],
        &[Output::new("output", dtype, n, None)],
        &scalars,
        [q::dim(packed.div_ceil(256))?, 1, 1],
        [256, 1, 1],
    )?;
    Ok(q::tensor(out.pop().unwrap(), shape))
}
