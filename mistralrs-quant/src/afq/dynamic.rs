//! Strict AFQ: same U32 bitstream for all supported widths, no host readback.
use crate::typed_quant_launch::{self as q, Output};
use candle_core::{DType, Result, Tensor, D};
const W: Option<&str> = Some("afq_u32_le_bitstream.v1");
const S: Option<&str> = Some("afq_group_scale.v1");
const B: Option<&str> = Some("afq_group_bias.v1");
fn geometry(k: usize, bits: usize, group: usize) -> Result<(usize, usize)> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8)
        || !matches!(group, 32 | 64 | 128)
        || k == 0
        || k % group != 0
    {
        candle_core::bail!("AFQ invalid bit/group geometry")
    }
    // Old device bodies use signed k*bits and indexing.
    q::dim(q::mul(k, bits)?)?;
    Ok((q::mul(k, bits)? / 32, k / group))
}
fn tail_shape(t: &Tensor, last: usize) -> Vec<usize> {
    let mut s = t.dims().to_vec();
    *s.last_mut().unwrap() = last;
    s
}
fn checked_rows(t: &Tensor) -> Result<usize> {
    if t.rank() < 2 {
        candle_core::bail!("AFQ expected rank >=2")
    }
    q::count(&t.dims()[..t.rank() - 1])
}
pub(crate) fn afq_quantize_op(
    w: &Tensor,
    group: usize,
    bits: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let device = w.device();
    let dt = w.dtype();
    q::activation(dt)?;
    let rows = checked_rows(w)?;
    let cols = w.dim(D::Minus1)?;
    let (packed, groups) = geometry(cols, bits, group)?;
    let wn = q::mul(rows, packed)?;
    let sn = q::mul(rows, groups)?;
    q::dim(q::mul(rows, cols)?)?;
    let wshape = tail_shape(w, packed);
    let sshape = tail_shape(w, groups);
    if rows == 0 {
        return Ok((
            Tensor::zeros(wshape, DType::U32, device)?,
            Tensor::zeros(sshape.clone(), dt, device)?,
            Tensor::zeros(sshape, dt, device)?,
        ));
    }
    let w = w.contiguous()?;
    let mut out = q::from_tensors(
        "afq",
        "quant",
        dt,
        device,
        &[(&w, "input", None)],
        &[
            Output::zero_u32("weight", wn, W),
            Output::new("scales", dt, sn, S),
            Output::new("biases", dt, sn, B),
        ],
        &[
            ("rows", q::dim(rows)?),
            ("cols", q::dim(cols)?),
            ("bits", q::dim(bits)?),
            ("group", q::dim(group)?),
        ],
        [q::dim(sn.div_ceil(8))?, 1, 1],
        [256, 1, 1],
    )?;
    let biases = q::tensor(out.pop().unwrap(), sshape.clone());
    let scales = q::tensor(out.pop().unwrap(), sshape);
    Ok((q::tensor(out.pop().unwrap(), wshape), scales, biases))
}
fn weight_geometry(
    w: &Tensor,
    s: &Tensor,
    b: &Tensor,
    group: usize,
    bits: usize,
) -> Result<(usize, usize)> {
    let rows = checked_rows(w)?;
    if s.rank() != w.rank() || s.dims() != b.dims() {
        candle_core::bail!("AFQ scale/bias shape mismatch")
    }
    let k = q::mul(s.dim(D::Minus1)?, group)?;
    let (packed, groups) = geometry(k, bits, group)?;
    let device = w.device();
    q::activation(s.dtype())?;
    q::check(w, device, DType::U32, &tail_shape(w, packed))?;
    q::check(s, device, s.dtype(), &tail_shape(w, groups))?;
    q::check(b, device, s.dtype(), s.dims())?;
    q::dim(q::mul(rows, k)?)?;
    Ok((rows, k))
}
pub(crate) fn afq_dequantize_op(
    w: &Tensor,
    s: &Tensor,
    b: &Tensor,
    group: usize,
    bits: usize,
) -> Result<Tensor> {
    let (rows, k) = weight_geometry(w, s, b, group, bits)?;
    let n = q::mul(rows, k)?;
    let dt = s.dtype();
    let device = w.device();
    let shape = tail_shape(w, k);
    if n == 0 {
        return Tensor::zeros(shape, dt, device);
    }
    let mut out = q::from_tensors(
        "afq",
        "dequant",
        dt,
        device,
        &[(w, "weight", W), (s, "scales", S), (b, "biases", B)],
        &[Output::new("output", dt, n, None)],
        &[
            ("rows", q::dim(rows)?),
            ("cols", q::dim(k)?),
            ("bits", q::dim(bits)?),
            ("group", q::dim(group)?),
        ],
        [q::dim(n.div_ceil(256))?, 1, 1],
        [256, 1, 1],
    )?;
    Ok(q::tensor(out.pop().unwrap(), shape))
}
pub(crate) fn afq_mm_op(
    x: &Tensor,
    w: &Tensor,
    s: &Tensor,
    b: &Tensor,
    group: usize,
    bits: usize,
    transpose: bool,
) -> Result<Tensor> {
    if !transpose {
        candle_core::bail!(
            "DKR_STATIC_CLOSURE: AFQ non-transposed matmul requires separate typed signature"
        )
    }
    if w.rank() != 2 {
        candle_core::bail!("AFQ dense matmul expects rank-2 weight")
    }
    let (n, k) = weight_geometry(w, s, b, group, bits)?;
    let m = checked_rows(x)?;
    let dt = x.dtype();
    let device = x.device();
    if x.dim(D::Minus1)? != k || dt != s.dtype() || !device.same_device(w.device()) {
        candle_core::bail!("AFQ matmul dtype/device/K mismatch")
    }
    q::dim(q::mul(m, k)?)?;
    let elements = q::mul(m, n)?;
    q::dim(q::mul(elements, 32)?)?;
    let shape = tail_shape(x, n);
    if elements == 0 {
        return Tensor::zeros(shape, dt, device);
    }
    let x = x.contiguous()?;
    // Preserve the currently live historical QMV dispatch. QMM remains a
    // producer candidate until its numerical/performance qualification.
    let mut out = q::from_tensors(
        "afq",
        "qmv",
        dt,
        device,
        &[
            (&x, "input", None),
            (w, "weight", W),
            (s, "scales", S),
            (b, "biases", B),
        ],
        &[Output::new("output", dt, elements, None)],
        &[
            ("m", q::dim(m)?),
            ("n", q::dim(n)?),
            ("k", q::dim(k)?),
            ("bits", q::dim(bits)?),
            ("group", q::dim(group)?),
        ],
        [q::dim(elements.div_ceil(8))?, 1, 1],
        [256, 1, 1],
    )?;
    Ok(q::tensor(out.pop().unwrap(), shape))
}
pub(crate) fn routed(
    x: &Tensor,
    ids: &Tensor,
    weights: &crate::RoutedWeights,
    bits: usize,
    group: usize,
) -> Result<Tensor> {
    let device = x.device();
    let dt = x.dtype();
    q::activation(dt)?;
    let (tokens, topk) = ids.dims2()?;
    let (it, ir, ik) = match x.dims() {
        [t, k] => (*t, 1, *k),
        [t, r, k] => (*t, *r, *k),
        _ => candle_core::bail!("AFQ routed input rank"),
    };
    let (e, n, k) = (weights.experts, weights.n, weights.k);
    let (packed, groups) = geometry(k, bits, group)?;
    if it != tokens
        || ik != k
        || !(ir == 1 || ir == topk)
        || topk == 0
        || e == 0
        || n == 0
        || weights.bias.is_some()
    {
        candle_core::bail!("AFQ routed geometry")
    }
    let b = weights
        .extra
        .as_ref()
        .ok_or_else(|| q::err("AFQ missing group biases"))?;
    q::check(ids, device, DType::U32, &[tokens, topk])?;
    q::check(&weights.data, device, DType::U32, &[e, n, packed])?;
    q::check(&weights.scales, device, dt, &[e, n, groups])?;
    q::check(b, device, dt, &[e, n, groups])?;
    let elements = q::mul(q::mul(tokens, topk)?, n)?;
    q::dim(q::mul(elements, 32)?)?;
    q::dim(q::mul(q::mul(e, n)?, k)?)?;
    q::dim(q::mul(q::mul(tokens, ir)?, k)?)?;
    if tokens == 0 {
        return Tensor::zeros((tokens, topk, n), dt, device);
    }
    let x = x.contiguous()?;
    let mut out = q::from_tensors(
        "afq",
        "routed",
        dt,
        device,
        &[
            (&x, "input", None),
            (&weights.data, "weight", W),
            (&weights.scales, "scales", S),
            (b, "biases", B),
            (ids, "ids", None),
        ],
        &[Output::new("output", dt, elements, None)],
        &[
            ("tokens", q::dim(tokens)?),
            ("topk", q::dim(topk)?),
            ("input_routes", q::dim(ir)?),
            ("experts", q::dim(e)?),
            ("n", q::dim(n)?),
            ("k", q::dim(k)?),
            ("bits", q::dim(bits)?),
            ("group", q::dim(group)?),
        ],
        [q::dim(elements.div_ceil(8))?, 1, 1],
        [256, 1, 1],
    )?;
    Ok(q::tensor(out.pop().unwrap(), (tokens, topk, n)))
}
