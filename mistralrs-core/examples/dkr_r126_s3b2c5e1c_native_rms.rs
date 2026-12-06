//! S9C.3B.2C.5E.1C: execute the real Candle native RMSNorm API.
//! Qualification only; no new kernel, dispatch or catalogue policy.
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Module, Tensor};
use half::f16;
use std::{env, fs, io::Write, path::Path};

fn words(bytes: &[u8]) -> Result<Vec<f16>> {
    ensure!(bytes.len().is_multiple_of(2), "odd F16 byte count");
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| f16::from_bits(u16::from_le_bytes([p[0], p[1]])))
        .collect())
}

fn bytes(values: &[f16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|x| x.to_bits().to_le_bytes())
        .collect()
}

fn run_case(
    dev: &Device,
    input: &Path,
    output: &Path,
    rows: usize,
    width: usize,
    offset: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        rows > 0 && width > 0 && rows <= 16 && width <= 32768 && offset <= 8,
        "invalid geometry"
    );
    ensure!(eps.is_finite() && eps > 0.0, "invalid epsilon");
    let n = rows.checked_mul(width).context("shape overflow")?;
    let raw = fs::read(input)?;
    ensure!(raw.len() == 2 * (n + width), "fixture size");
    let values = words(&raw)?;
    let guard = f16::from_f32(-13.25);
    let mut x = vec![guard; offset];
    x.extend_from_slice(&values[..n]);
    x.extend([guard; 8]);
    let mut w = vec![guard; offset];
    w.extend_from_slice(&values[n..]);
    w.extend([guard; 8]);
    let tx = Tensor::from_vec(x.clone(), x.len(), dev)?;
    let tw = Tensor::from_vec(w.clone(), w.len(), dev)?;
    let xs = tx.narrow(0, offset, n)?.reshape((rows, width))?;
    let alpha = tw.narrow(0, offset, width)?;
    ensure!(
        xs.is_contiguous() && alpha.is_contiguous(),
        "native path requires contiguous views"
    );

    let eval = || -> Result<Vec<u8>> {
        let y = candle_nn::ops::rms_norm(&xs, &alpha, eps)?;
        ensure!(
            y.dims() == [rows, width] && y.dtype() == candle_core::DType::F16,
            "output shape or dtype"
        );
        Ok(bytes(&y.flatten_all()?.to_vec1::<f16>()?))
    };
    let a = eval()?;
    ensure!(
        a == eval()? && a == eval()?,
        "native RMSNorm repeat mismatch"
    );
    let module = candle_nn::RmsNorm::new(alpha.clone(), eps as f64);
    let b = module.forward(&xs)?;
    ensure!(
        a == bytes(&b.flatten_all()?.to_vec1::<f16>()?),
        "module / ops parity"
    );
    ensure!(
        bytes(&tx.to_vec1::<f16>()?) == bytes(&x) && bytes(&tw.to_vec1::<f16>()?) == bytes(&w),
        "input or guard changed"
    );
    fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?
        .write_all(&a)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().collect();
    ensure!(args.len() == 3, "usage: native_rms FIXTURE_DIR OUTPUT_DIR");
    let mode = env::var("CANDLE_DKR_IMAGE_MODE")?;
    ensure!(
        mode == "cubin" || mode == "ptx",
        "explicit CUBIN/PTX mode required"
    );
    ensure!(
        env::var("MISTRALRS_DKR_ARTIFACT_SOURCE")? == "embedded",
        "embedded catalogue required"
    );
    ensure!(
        env::var_os("CANDLE_DKR_TRACE").is_some(),
        "native trace required"
    );
    let input = Path::new(&args[1]);
    let output = Path::new(&args[2]);
    fs::create_dir(output)?;
    let dev = Device::new_cuda(0)?;
    let mut count = 0usize;
    for line in fs::read_to_string(input.join("cases.tsv"))?.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        ensure!(fields.len() == 4, "invalid fixture row");
        let (rows, width, offset, eps) = (
            fields[0].parse()?,
            fields[1].parse()?,
            fields[2].parse()?,
            fields[3].parse()?,
        );
        let name = format!("case-{count:04}");
        run_case(
            &dev,
            &input.join(format!("{name}.bin")),
            &output.join(format!("{name}.bin")),
            rows,
            width,
            offset,
            eps,
        )?;
        count += 1;
    }
    ensure!(count > 0, "empty fixture set");
    println!("DKR_R126_S3B2C5E1C_CANDLE_API=PASS mode={mode} cases={count} repeat_exact=true");
    Ok(())
}
