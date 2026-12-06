//! Typed Marlin tile repack, separate from the GEMM scheduler.
//! The caller supplies checkpoint-format packed words; all permutations are
//! validated and privately copied before submission.
use crate::typed_quant_launch as q;
use candle_core::{DType, Device, Result, Tensor};
use mistralrs_kernel_runtime::universal::MAX_TENSOR_BYTES;

fn validate_perm(values: &[u32], k: usize) -> Result<()> {
    if values.len() != k {
        candle_core::bail!("Marlin permutation length")
    }
    let mut seen = vec![false; k];
    for &v in values {
        let i = usize::try_from(v).map_err(q::err)?;
        if i >= k || seen[i] {
            candle_core::bail!("Marlin permutation is not a bijection")
        }
        seen[i] = true;
    }
    Ok(())
}
pub(super) fn repack(
    weight: &Tensor,
    perm: Option<&Tensor>,
    k: usize,
    bits: i32,
    awq: bool,
) -> Result<Tensor> {
    if !matches!(bits, 4 | 8)
        || !matches!(weight.dtype(), DType::I32 | DType::U32)
        || k == 0
        || k % 16 != 0
    {
        candle_core::bail!("Marlin repack bit width/storage/K tile mismatch")
    }
    if awq && perm.is_some() {
        candle_core::bail!("AWQ repack does not accept a K permutation")
    }
    let pack = 32 / bits as usize;
    let (a, b) = weight.dims2()?;
    let n = if awq { q::mul(b, pack)? } else { b };
    if n == 0 || n % 64 != 0 || a != if awq { k } else { k / pack } {
        candle_core::bail!("Marlin repack checkpoint shape/N tile mismatch")
    }
    let count = q::mul(a, b)?;
    q::dim(k)?;
    q::dim(n)?;
    q::dim(count)?;
    // Bound the admission-time copy as well as both device spans.
    let index_bytes = if perm.is_some() { q::mul(k, 4)? } else { 0 };
    let total = q::mul(count, 8)?
        .checked_add(index_bytes)
        .ok_or_else(|| q::err("Marlin repack byte budget overflow"))?;
    if total > MAX_TENSOR_BYTES {
        candle_core::bail!("Marlin repack aggregate tensor budget")
    }
    let device = weight.device();
    q::check(weight, device, weight.dtype(), &[a, b])?;
    let permutation = if let Some(p) = perm {
        q::check(p, device, DType::U32, &[k])?;
        let values = p.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
        validate_perm(&values, k)?;
        Some(Tensor::from_vec(values, k, device)?)
    } else {
        None
    };
    let has_perm = permutation.is_some();
    let (op, wr, or) = match (awq, bits, has_perm, weight.dtype()) {
        (false, 4, false, DType::I32) => (
            "gptq4",
            "gptq_weight_4bit_i32.v1",
            "marlin_weight_int4_tile16x64_i32.v1",
        ),
        (false, 4, false, DType::U32) => (
            "gptq4",
            "gptq_weight_4bit_u32.v1",
            "marlin_weight_int4_tile16x64_u32.v1",
        ),
        (false, 4, true, DType::I32) => (
            "gptq4_perm",
            "gptq_weight_4bit_i32.v1",
            "marlin_weight_int4_tile16x64_i32.v1",
        ),
        (false, 4, true, DType::U32) => (
            "gptq4_perm",
            "gptq_weight_4bit_u32.v1",
            "marlin_weight_int4_tile16x64_u32.v1",
        ),
        (false, 8, false, DType::I32) => (
            "gptq8",
            "gptq_weight_8bit_i32.v1",
            "marlin_weight_int8_tile16x64_i32.v1",
        ),
        (false, 8, false, DType::U32) => (
            "gptq8",
            "gptq_weight_8bit_u32.v1",
            "marlin_weight_int8_tile16x64_u32.v1",
        ),
        (false, 8, true, DType::I32) => (
            "gptq8_perm",
            "gptq_weight_8bit_i32.v1",
            "marlin_weight_int8_tile16x64_i32.v1",
        ),
        (false, 8, true, DType::U32) => (
            "gptq8_perm",
            "gptq_weight_8bit_u32.v1",
            "marlin_weight_int8_tile16x64_u32.v1",
        ),
        (true, 4, false, DType::I32) => (
            "awq4",
            "awq_weight_4bit_i32.v1",
            "marlin_weight_int4_tile16x64_i32.v1",
        ),
        (true, 4, false, DType::U32) => (
            "awq4",
            "awq_weight_4bit_u32.v1",
            "marlin_weight_int4_tile16x64_u32.v1",
        ),
        (true, 8, false, DType::I32) => (
            "awq8",
            "awq_weight_8bit_i32.v1",
            "marlin_weight_int8_tile16x64_i32.v1",
        ),
        (true, 8, false, DType::U32) => (
            "awq8",
            "awq_weight_8bit_u32.v1",
            "marlin_weight_int8_tile16x64_u32.v1",
        ),
        _ => candle_core::bail!("Marlin repack unsupported profile"),
    };
    // Eight int4 pipeline stages, and a 16-element permutation when present.
    let shared = if awq {
        8 * 16 * (64 / pack / 4) * 16
    } else {
        8 * (if has_perm { 16 } else { 16 / pack }) * 16 * 16 + if has_perm { 64 } else { 0 }
    };
    let mut inputs = vec![(weight, "weight", Some(wr))];
    if let Some(p) = &permutation {
        inputs.push((p, "permutation", Some("marlin_k_permutation_u32.v1")))
    }
    let outputs = [q::Output::new("output", weight.dtype(), count, Some(or))];
    let scalars = [("k", q::dim(k)?), ("n", q::dim(n)?)];
    // Exactly one K tile per CTA. No device ordinal or cross-CTA dependency.
    let grid = [q::dim(k / 16)?, 1, 1];
    let mut out = q::from_tensors_with_shared(
        "marlin_repack",
        op,
        weight.dtype(),
        device,
        &inputs,
        &outputs,
        &scalars,
        grid,
        [256, 1, 1],
        q::dim(shared)?,
    )?;
    Ok(q::tensor(out.remove(0), (k / pack / 2, q::mul(n, 2)?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_marlin_permutation_admission() -> Result<()> {
        assert!(validate_perm(&[2, 0, 1], 3).is_ok());
        assert!(validate_perm(&[2, 0, 0], 3).is_err());
        assert!(validate_perm(&[2, 0, 3], 3).is_err());
        assert!(validate_perm(&[2, 0], 3).is_err());
        Ok(())
    }
    #[test]
    fn typed_marlin_repack_all_variants() -> Result<()> {
        use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;
        let dev = Device::new_cuda_with_stream(0)?;
        let stream = dev.as_cuda_device()?.cuda_stream();
        let context = stream.context();
        let major = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(q::err)?;
        if major < 8 {
            return Ok(());
        } // hardware test, not production admission
        let (k, n) = (32usize, 128usize);
        for bits in [4usize, 8] {
            let pack = 32 / bits;
            let mask = (1u32 << bits) - 1;
            let undo: &[usize] = if bits == 4 {
                &[0, 4, 1, 5, 2, 6, 3, 7]
            } else {
                &[0, 2, 1, 3]
            };
            let value = |r: usize, c: usize| ((r * 17 + c * 11 + r * c + 3) as u32) & mask;
            for (awq, permuted) in [(false, false), (false, true), (true, false)] {
                let shape = if awq { (k, n / pack) } else { (k / pack, n) };
                let mut packed = vec![0u32; k * n / pack];
                for r in 0..k {
                    for c in 0..n {
                        let (word, shift) = if awq {
                            (r * (n / pack) + c / pack, undo[c % pack] * bits)
                        } else {
                            (r / pack * n + c, (r % pack) * bits)
                        };
                        packed[word] |= value(r, c) << shift;
                    }
                }
                let perm = (0..k).rev().map(|r| r as u32).collect::<Vec<_>>();
                let p = if permuted {
                    Some(Tensor::from_vec(perm.clone(), k, &dev)?)
                } else {
                    None
                };
                let mut want = vec![0u32; k * n / pack];
                let tile_words = 16 * 64 / pack;
                for kt in 0..k / 16 {
                    for nt in 0..n / 64 {
                        for lane in 0..32 {
                            for warp in 0..4 {
                                let row = (lane % 4) * 2;
                                let col = warp * 16 + lane / 4;
                                let mut vals = [0u32; 8];
                                for j in 0..4 {
                                    let r = kt * 16 + row + [0, 1, 8, 9][j];
                                    let r = if permuted { perm[r] as usize } else { r };
                                    vals[j] = value(r, nt * 64 + col);
                                    vals[4 + j] = value(r, nt * 64 + col + 8);
                                }
                                let base = (kt * (n / 64) + nt) * tile_words;
                                if bits == 4 {
                                    let order = [0, 2, 4, 6, 1, 3, 5, 7];
                                    want[base + lane * 4 + warp] = order
                                        .iter()
                                        .enumerate()
                                        .fold(0, |w, (i, &j)| w | (vals[j] << (i * 4)));
                                } else {
                                    for pair in 0..2 {
                                        let order = [0, 2, 1, 3];
                                        want[base + lane * 8 + warp * 2 + pair] =
                                            order.iter().enumerate().fold(0, |w, (i, &j)| {
                                                w | (vals[pair * 4 + j] << (i * 8))
                                            });
                                    }
                                }
                            }
                        }
                    }
                }
                for dtype in [DType::I32, DType::U32] {
                    let t = if dtype == DType::I32 {
                        Tensor::from_vec(
                            packed.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                            shape,
                            &dev,
                        )?
                    } else {
                        Tensor::from_vec(packed.clone(), shape, &dev)?
                    };
                    let got = repack(&t, p.as_ref(), k, bits as i32, awq)?.flatten_all()?;
                    let raw = if dtype == DType::I32 {
                        got.to_vec1::<i32>()?
                            .into_iter()
                            .map(|v| v as u32)
                            .collect::<Vec<_>>()
                    } else {
                        got.to_vec1::<u32>()?
                    };
                    assert_eq!(
                        raw, want,
                        "Marlin repack bits={bits} AWQ={awq} perm={permuted} dtype={dtype:?}"
                    );
                }
            }
        }
        Ok(())
    }
}
