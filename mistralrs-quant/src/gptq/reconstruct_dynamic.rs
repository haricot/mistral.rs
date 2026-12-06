//! Typed GPTQ reconstruction. The index snapshot is validated once at layer
//! admission; it is private and never handed out as a mutable Tensor.
use crate::typed_quant_launch as q;
use candle_core::{DType, Device, Result, Tensor};
use mistralrs_kernel_runtime::universal::MAX_TENSOR_BYTES;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Gptq,
    Exllama,
}
#[derive(Debug)]
pub(super) struct ReconstructionIndex {
    tensor: Tensor,
    mode: Mode,
    k: usize,
    n: usize,
    groups: usize,
    bits: usize,
}
pub(super) fn packed_words(dim: usize, bits: usize) -> Result<usize> {
    if !matches!(bits, 2 | 3 | 4 | 8) || dim == 0 {
        candle_core::bail!("GPTQ invalid packed dimension/bit width")
    }
    let block = if bits == 3 { 32 } else { 32 / bits };
    if dim % block != 0 {
        candle_core::bail!("GPTQ incomplete packed block")
    }
    Ok(q::mul(dim, bits)? / 32)
}
fn geometry(
    weight: &Tensor,
    zeros: &Tensor,
    scales: &Tensor,
    index: &Tensor,
    bits: usize,
    mode: Mode,
) -> Result<(usize, usize, usize)> {
    let (groups, n) = scales.dims2()?;
    let k = index.dims1()?;
    if k == 0 || n == 0 || groups == 0 || groups > k {
        candle_core::bail!("GPTQ invalid reconstruction geometry")
    }
    q::dim(k)?;
    q::dim(n)?;
    q::dim(groups)?;
    let pw = packed_words(k, bits)?;
    let pz = packed_words(n, bits)?;
    if mode == Mode::Exllama {
        // Legacy ExLlama decodes whole 32-row groups; its 128-row tile
        // group transitions are exact only for aligned group sizes.
        if k % groups != 0
            || k % 32 != 0
            || (k / groups) % 32 != 0
            || (128 % (k / groups) != 0 && (k / groups) % 128 != 0)
        {
            candle_core::bail!("ExLlama unsupported unaligned reconstruction group geometry")
        }
    }
    let device = weight.device();
    q::check(weight, device, DType::I32, &[pw, n])?;
    q::check(zeros, device, DType::I32, &[groups, pz])?;
    q::check(scales, device, DType::F16, &[groups, n])?;
    q::check(index, device, DType::I32, &[k])?;
    Ok((k, n, groups))
}
fn validate_index(values: &[i32], groups: usize, mode: Mode) -> Result<()> {
    if mode == Mode::Gptq {
        if values.iter().any(|&v| v < 0 || v as usize >= groups) {
            candle_core::bail!("GPTQ group index outside scales")
        }
    } else {
        let mut seen = vec![false; values.len()];
        for &v in values {
            let i = usize::try_from(v).map_err(q::err)?;
            if i >= seen.len() || seen[i] {
                candle_core::bail!("ExLlama permutation is not a bijection")
            }
            seen[i] = true;
        }
    }
    Ok(())
}
impl ReconstructionIndex {
    pub(super) fn admit(
        weight: &Tensor,
        zeros: &Tensor,
        scales: &Tensor,
        index: &Tensor,
        bits: i32,
        exllama: bool,
    ) -> Result<Self> {
        let bits = usize::try_from(bits).map_err(q::err)?;
        let mode = if exllama { Mode::Exllama } else { Mode::Gptq };
        let (k, n, groups) = geometry(weight, zeros, scales, index, bits, mode)?;
        if q::mul(k, 4)? > MAX_TENSOR_BYTES {
            candle_core::bail!("GPTQ index admission budget")
        }
        // One-time model preparation readback, not in the inference path.
        let values = index.to_device(&Device::Cpu)?.to_vec1::<i32>()?;
        validate_index(&values, groups, mode)?;
        let tensor = Tensor::from_vec(values, k, weight.device())?;
        Ok(Self {
            tensor,
            mode,
            k,
            n,
            groups,
            bits,
        })
    }
}
pub(super) fn reconstruct(
    weight: &Tensor,
    zeros: &Tensor,
    scales: &Tensor,
    index: &ReconstructionIndex,
    bits: i32,
) -> Result<Tensor> {
    let bits = usize::try_from(bits).map_err(q::err)?;
    let (k, n, groups) = geometry(weight, zeros, scales, &index.tensor, bits, index.mode)?;
    if (k, n, groups, bits) != (index.k, index.n, index.groups, index.bits) {
        candle_core::bail!("GPTQ reconstruction admission changed")
    }
    let (op, wr, zr, ir) = match (index.mode, bits) {
        (Mode::Gptq, 2) => (
            "gptq2",
            "gptq_weight_2bit_i32.v1",
            "gptq_zero_2bit_minus_one_i32.v1",
            "gptq_group_index_i32.v1",
        ),
        (Mode::Gptq, 3) => (
            "gptq3",
            "gptq_weight_3bit_i32.v1",
            "gptq_zero_3bit_minus_one_i32.v1",
            "gptq_group_index_i32.v1",
        ),
        (Mode::Gptq, 4) => (
            "gptq4",
            "gptq_weight_4bit_i32.v1",
            "gptq_zero_4bit_minus_one_i32.v1",
            "gptq_group_index_i32.v1",
        ),
        (Mode::Gptq, 8) => (
            "gptq8",
            "gptq_weight_8bit_i32.v1",
            "gptq_zero_8bit_minus_one_i32.v1",
            "gptq_group_index_i32.v1",
        ),
        (Mode::Exllama, 2) => (
            "exllama2",
            "exllama_weight_2bit_i32.v1",
            "gptq_zero_2bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        (Mode::Exllama, 3) => (
            "exllama3",
            "exllama_weight_3bit_i32.v1",
            "gptq_zero_3bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        (Mode::Exllama, 4) => (
            "exllama4",
            "exllama_weight_4bit_i32.v1",
            "gptq_zero_4bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        (Mode::Exllama, 8) => (
            "exllama8",
            "exllama_weight_8bit_i32.v1",
            "gptq_zero_8bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        _ => candle_core::bail!("GPTQ unsupported reconstruction profile"),
    };
    let tile = if index.mode == Mode::Exllama || bits == 3 {
        32
    } else {
        32 / bits
    };
    let grid = [q::dim(n.div_ceil(128))?, q::dim(k / tile)?, 1];
    let outputs = [q::Output::new("output", DType::F16, q::mul(k, n)?, None)];
    let inputs = [
        (weight, "weight", Some(wr)),
        (zeros, "zeros", Some(zr)),
        (scales, "scales", None),
        (&index.tensor, "index", Some(ir)),
    ];
    let scalars = [
        ("k", q::dim(k)?),
        ("n", q::dim(n)?),
        ("groups", q::dim(groups)?),
    ];
    let mut out = q::from_tensors(
        "gptq_reconstruct",
        op,
        DType::F16,
        weight.device(),
        &inputs,
        &outputs,
        &scalars,
        grid,
        [128, 1, 1],
    )?;
    Ok(q::tensor(out.remove(0), (k, n)))
}

// One direct split-K launch for the full M dimension. The private index
// snapshot admitted by reconstruction is also the only index bound here.
pub(super) fn direct_gemm(
    a: &Tensor,
    weight: &Tensor,
    zeros: &Tensor,
    scales: &Tensor,
    index: &ReconstructionIndex,
    bits: i32,
    exllama: bool,
) -> Result<Tensor> {
    let bits = usize::try_from(bits).map_err(q::err)?;
    let (k, n, groups) = geometry(weight, zeros, scales, &index.tensor, bits, index.mode)?;
    if (k, n, groups, bits) != (index.k, index.n, index.groups, index.bits)
        || (index.mode == Mode::Exllama) != exllama
    {
        candle_core::bail!("GPTQ direct GEMM admission changed")
    }
    let (m, ak) = a.dims2()?;
    if ak != k {
        candle_core::bail!("GPTQ direct activation K mismatch")
    }
    q::check(a, weight.device(), DType::F16, &[m, k])?;
    if m == 0 {
        return Tensor::zeros((0, n), DType::F16, weight.device());
    }
    q::dim(m)?;
    let (op, wr, zr, ir) = match (index.mode, bits) {
        (Mode::Gptq, 4) => (
            "gptq4",
            "gptq_weight_4bit_i32.v1",
            "gptq_zero_4bit_minus_one_i32.v1",
            "gptq_group_index_i32.v1",
        ),
        (Mode::Gptq, 8) => (
            "gptq8",
            "gptq_weight_8bit_i32.v1",
            "gptq_zero_8bit_minus_one_i32.v1",
            "gptq_group_index_i32.v1",
        ),
        (Mode::Exllama, 2) => (
            "exllama2",
            "exllama_weight_2bit_i32.v1",
            "gptq_zero_2bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        (Mode::Exllama, 3) => (
            "exllama3",
            "exllama_weight_3bit_i32.v1",
            "gptq_zero_3bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        (Mode::Exllama, 4) => (
            "exllama4",
            "exllama_weight_4bit_i32.v1",
            "gptq_zero_4bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        (Mode::Exllama, 8) => (
            "exllama8",
            "exllama_weight_8bit_i32.v1",
            "gptq_zero_8bit_minus_one_i32.v1",
            "exllama_row_permutation_i32.v1",
        ),
        _ => candle_core::bail!("GPTQ direct GEMM unsupported profile"),
    };
    // Full packed words, half2 output alignment and exact 32-row ExLlama tiles.
    if n % 4 != 0 || (index.mode == Mode::Exllama && k % 32 != 0) {
        candle_core::bail!("GPTQ direct GEMM vector/tile geometry")
    }
    // Historical body uses signed matrix indices. Bound all row-major products.
    for count in [
        q::mul(m, k)?,
        q::mul(m, n)?,
        q::mul(groups, n)?,
        q::mul(packed_words(k, bits)?, n)?,
        q::mul(groups, packed_words(n, bits)?)?,
    ] {
        q::dim(count)?;
    }
    // MatrixView_q3_row multiplies its logical row offset by three before division.
    if index.mode == Mode::Exllama && bits == 3 {
        q::dim(q::mul(q::mul(groups, n)?, 3)?)?;
    }
    let grid = [
        q::dim(n.div_ceil(if exllama { 512 } else { 128 }))?,
        q::dim(m.div_ceil(8))?,
        q::dim(k.div_ceil(128))?,
    ];
    let outputs = [q::Output::zero_f16("output", q::mul(m, n)?, None)];
    let inputs = [
        (a, "activation", None),
        (weight, "weight", Some(wr)),
        (zeros, "zeros", Some(zr)),
        (scales, "scales", None),
        (&index.tensor, "index", Some(ir)),
    ];
    let scalars = [
        ("m", q::dim(m)?),
        ("n", q::dim(n)?),
        ("k", q::dim(k)?),
        ("groups", q::dim(groups)?),
    ];
    let mut out = q::from_tensors(
        "gptq_gemm",
        op,
        DType::F16,
        weight.device(),
        &inputs,
        &outputs,
        &scalars,
        grid,
        [128, 1, 1],
    )?;
    Ok(q::tensor(out.remove(0), (m, n)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_index_kind_and_crossword_shape() -> Result<()> {
        assert_eq!(packed_words(96, 3)?, 9);
        assert!(packed_words(30, 3).is_err());
        assert!(validate_index(&[0, 0, 1, 1], 2, Mode::Gptq).is_ok());
        assert!(validate_index(&[0, 0, 1, 1], 2, Mode::Exllama).is_err());
        assert!(validate_index(&[3, 1, 0, 2], 2, Mode::Exllama).is_ok());
        assert!(validate_index(&[0, -1], 2, Mode::Gptq).is_err());
        Ok(())
    }
    #[test]
    fn typed_gptq_reconstruction_all_widths() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let (k, n, groups) = (64usize, 32usize, 2usize);
        for bits in [2usize, 3, 4, 8] {
            let mask = (1u32 << bits) - 1;
            let (pw, pz) = (packed_words(k, bits)?, packed_words(n, bits)?);
            let mut w = vec![0u32; pw * n];
            let mut z = vec![0u32; groups * pz];
            let mut expected = vec![0f32; k * n];
            let ids = (0..k).map(|i| (i % 2) as i32).collect::<Vec<_>>();
            for r in 0..k {
                for c in 0..n {
                    let code = ((r * 7 + c * 13 + r * c) as u32) & mask;
                    let bit = r * bits;
                    let shift = bit % 32;
                    w[(bit / 32) * n + c] |= code << shift;
                    if shift + bits > 32 {
                        w[(bit / 32 + 1) * n + c] |= code >> (32 - shift);
                    }
                    expected[r * n + c] = (code as i32 - 1 - ids[r]) as f32;
                }
            }
            for g in 0..groups {
                for c in 0..n {
                    let bit = c * bits;
                    let shift = bit % 32;
                    let code = g as u32;
                    z[g * pz + bit / 32] |= code << shift;
                    if shift + bits > 32 {
                        z[g * pz + bit / 32 + 1] |= code >> (32 - shift);
                    }
                }
            }
            let w = Tensor::from_vec(
                w.into_iter().map(|x| x as i32).collect::<Vec<_>>(),
                (pw, n),
                &dev,
            )?;
            let z = Tensor::from_vec(
                z.into_iter().map(|x| x as i32).collect::<Vec<_>>(),
                (groups, pz),
                &dev,
            )?;
            let scale = Tensor::ones((groups, n), DType::F16, &dev)?;
            let idx = Tensor::from_vec(ids, k, &dev)?;
            let admitted = ReconstructionIndex::admit(&w, &z, &scale, &idx, bits as i32, false)?;
            let out = reconstruct(&w, &z, &scale, &admitted, bits as i32)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(out, expected);
        }
        Ok(())
    }
    #[test]
    fn typed_exllama_shuffled_permutation_all_widths() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let (k, n, groups) = (64usize, 32usize, 2usize);
        let perm = (0..k).rev().map(|r| r as i32).collect::<Vec<_>>();
        for bits in [2usize, 3, 4, 8] {
            let mask = (1u32 << bits) - 1;
            let (pw, pz) = (packed_words(k, bits)?, packed_words(n, bits)?);
            let mut w = vec![0u32; pw * n];
            let mut z = vec![0u32; groups * pz];
            let mut expected = vec![0f32; k * n];
            for r in 0..k {
                for c in 0..n {
                    let code = ((r * 7 + c * 13 + r * c) as u32) & mask;
                    let local = r % 32;
                    let base = (r / 32) * bits;
                    if bits == 3 && local >= 30 {
                        for b in 0..3 {
                            w[(base + b) * n + c] |= ((code >> b) & 1) << (15 + (local - 30) * 16);
                        }
                    } else {
                        let (word, shift) = if bits == 3 {
                            (local / 10, ((local % 10) / 2) * 3 + (local % 2) * 16)
                        } else if bits == 8 {
                            (local / 4, (local % 4) * 8)
                        } else {
                            let width = 32 / bits;
                            (
                                local / width,
                                ((local % width) / 2) * bits + (local % 2) * 16,
                            )
                        };
                        w[(base + word) * n + c] |= code << shift;
                    }
                    let g = r / 32;
                    let scale = if g == 0 { 0.5 } else { 2.0 };
                    expected[perm[r] as usize * n + c] =
                        (code as i32 - 1 - g as i32) as f32 * scale;
                }
            }
            for g in 0..groups {
                for c in 0..n {
                    let bit = c * bits;
                    let shift = bit % 32;
                    let code = g as u32;
                    z[g * pz + bit / 32] |= code << shift;
                    if shift + bits > 32 {
                        z[g * pz + bit / 32 + 1] |= code >> (32 - shift);
                    }
                }
            }
            let w = Tensor::from_vec(
                w.into_iter().map(|x| x as i32).collect::<Vec<_>>(),
                (pw, n),
                &dev,
            )?;
            let z = Tensor::from_vec(
                z.into_iter().map(|x| x as i32).collect::<Vec<_>>(),
                (groups, pz),
                &dev,
            )?;
            let scale = Tensor::from_vec(
                (0..groups * n)
                    .map(|i| if i < n { 0.5f32 } else { 2.0 })
                    .collect::<Vec<_>>(),
                (groups, n),
                &dev,
            )?
            .to_dtype(DType::F16)?;
            let idx = Tensor::from_vec(perm.clone(), k, &dev)?;
            let admitted = ReconstructionIndex::admit(&w, &z, &scale, &idx, bits as i32, true)?;
            let out = reconstruct(&w, &z, &scale, &admitted, bits as i32)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(out, expected);
        }
        Ok(())
    }
    #[test]
    fn typed_direct_gemm_splitk_and_mcount() -> Result<()> {
        let dev = Device::new_cuda_with_stream(0)?;
        let (k, n, groups) = (288usize, 544usize, 9usize);
        for (exllama, bits) in [
            (false, 4usize),
            (false, 8),
            (true, 2),
            (true, 3),
            (true, 4),
            (true, 8),
        ] {
            let mask = (1u32 << bits) - 1;
            let (pw, pz) = (packed_words(k, bits)?, packed_words(n, bits)?);
            let mut w = vec![0u32; pw * n];
            let mut z = vec![0u32; groups * pz];
            let idx = (0..k)
                .map(|i| {
                    if exllama {
                        (k - 1 - i) as i32
                    } else {
                        (i % groups) as i32
                    }
                })
                .collect::<Vec<_>>();
            let mut dense = vec![0f32; k * n];
            for r in 0..k {
                for c in 0..n {
                    let code = ((r * 7 + c * 13 + r * c) as u32) & mask;
                    if exllama {
                        let local = r % 32;
                        let base = (r / 32) * bits;
                        if bits == 3 && local >= 30 {
                            for b in 0..3 {
                                w[(base + b) * n + c] |=
                                    ((code >> b) & 1) << (15 + (local - 30) * 16);
                            }
                        } else {
                            let (word, shift) = if bits == 3 {
                                (local / 10, ((local % 10) / 2) * 3 + (local % 2) * 16)
                            } else if bits == 8 {
                                (local / 4, (local % 4) * 8)
                            } else {
                                let width = 32 / bits;
                                (
                                    local / width,
                                    ((local % width) / 2) * bits + (local % 2) * 16,
                                )
                            };
                            w[(base + word) * n + c] |= code << shift;
                        }
                    } else {
                        let bit = r * bits;
                        w[(bit / 32) * n + c] |= code << (bit % 32);
                    }
                    let g = if exllama { r / 32 } else { idx[r] as usize };
                    let dst = if exllama { idx[r] as usize } else { r };
                    let zero = (g as u32) & mask;
                    dense[dst * n + c] = (code as i32 - zero as i32 - 1) as f32 * 0.5;
                }
            }
            for g in 0..groups {
                for c in 0..n {
                    let bit = c * bits;
                    let shift = bit % 32;
                    let code = (g as u32) & mask;
                    z[g * pz + bit / 32] |= code << shift;
                    if shift + bits > 32 {
                        z[g * pz + bit / 32 + 1] |= code >> (32 - shift);
                    }
                }
            }
            // Aligned nonzero weight offset.
            let mut ww = vec![0i32; 4];
            ww.extend(w.into_iter().map(|x| x as i32));
            let w = Tensor::from_vec(ww, pw * n + 4, &dev)?
                .narrow(0, 4, pw * n)?
                .reshape((pw, n))?;
            let z = Tensor::from_vec(
                z.into_iter().map(|x| x as i32).collect::<Vec<_>>(),
                (groups, pz),
                &dev,
            )?;
            let scale = Tensor::from_vec(vec![0.5f32; groups * n], (groups, n), &dev)?
                .to_dtype(DType::F16)?;
            let ids = Tensor::from_vec(idx, k, &dev)?;
            let admitted = ReconstructionIndex::admit(&w, &z, &scale, &ids, bits as i32, exllama)?;
            for m in 1..=if exllama { 17 } else { 8 } {
                let mut activation = vec![0f32; (m + 1) * k];
                let mut expected = vec![0f32; m * n];
                for row in 0..m {
                    // One exact term in each split-K tile, so atomic ordering is immaterial.
                    for pos in [row % 32, 128 + row % 32, 256 + row % 32] {
                        activation[(row + 1) * k + pos] = 1.0;
                        for c in 0..n {
                            expected[row * n + c] += dense[pos * n + c];
                        }
                    }
                }
                let a = Tensor::from_vec(activation, (m + 1, k), &dev)?
                    .to_dtype(DType::F16)?
                    .narrow(0, 1, m)?;
                let out = direct_gemm(&a, &w, &z, &scale, &admitted, bits as i32, exllama)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(
                    out, expected,
                    "direct GEMM bits={bits} exllama={exllama} m={m}"
                );
            }
        }
        Ok(())
    }
}
