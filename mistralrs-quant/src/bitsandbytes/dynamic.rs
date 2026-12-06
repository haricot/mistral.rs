//! Strict BNB codebook dequantization, scale indexed by output element.
use super::BnbQuantType;
use crate::typed_quant_launch::{self as q, Input, Output};
use candle_core::{backend::BackendStorage, CudaStorage, DType, Device, Layout, Result, Shape};
pub(super) fn dequantize(
    input: &CudaStorage,
    il: &Layout,
    absmax: &CudaStorage,
    al: &Layout,
    code: &CudaStorage,
    cl: &Layout,
    shape: &Shape,
    blocksize: usize,
    kind: BnbQuantType,
    dtype: DType,
) -> Result<(CudaStorage, Shape)> {
    q::activation(dtype)?;
    if !super::SUPPORTED_BLOCKSIZE.contains(&blocksize)
        || input.dtype() != DType::U8
        || absmax.dtype() != DType::F32
        || code.dtype() != DType::F32
        || !il.is_contiguous()
        || !al.is_contiguous()
        || !cl.is_contiguous()
    {
        candle_core::bail!("BNB unsupported block/dtype/layout")
    }
    let n = q::count(shape.dims())?;
    if n == 0 {
        candle_core::bail!("DKR_STATIC_CLOSURE: empty BNB output not admitted")
    }
    q::dim(n)?;
    let int8 = matches!(kind, BnbQuantType::Int8);
    let bytes = if int8 { n } else { n.div_ceil(2) };
    // Packed bytes may have trailing allocation padding, but no read outside
    // the logical view. Extra absmax/code entries are harmless.
    if q::count(il.dims())? < bytes
        || q::count(al.dims())? < n.div_ceil(blocksize)
        || (int8 && q::count(cl.dims())? < 256)
    {
        candle_core::bail!("BNB insufficient input/absmax/codebook span")
    }
    let dev = input.device();
    let device = Device::Cuda(dev.clone());
    let (op, repr) = match kind {
        BnbQuantType::Int8 => ("int8", "bnb_int8_code_index.v1"),
        BnbQuantType::Fp4 => ("fp4", "bnb_fp4_msb_nibble.v1"),
        BnbQuantType::Nf4 => ("nf4", "bnb_nf4_msb_nibble.v1"),
    };
    let mut inputs: Vec<Input<'_>> = vec![
        (input, il, "input", Some(repr)),
        (absmax, al, "absmax", Some("bnb_block_absmax.v1")),
    ];
    if int8 {
        inputs.push((code, cl, "code", Some("bnb_int8_codebook.v1")));
    }
    let mut out = q::launch(
        "bnb",
        op,
        dtype,
        &device,
        &inputs,
        &[Output::new("output", dtype, n, None)],
        &[("elements", q::dim(n)?), ("blocksize", q::dim(blocksize)?)],
        [q::dim(bytes.div_ceil(256))?, 1, 1],
        [256, 1, 1],
    )?;
    Ok((out.pop().unwrap(), shape.clone()))
}
