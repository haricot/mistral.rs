// Portions of this file are adapted from the vLLM project
// (https://github.com/vllm-project/vllm)
// Licensed under the Apache License 2.0
// Copyright contributors to the vLLM project

use std::sync::{atomic::AtomicUsize, Arc};

#[cfg(not(feature = "dkr-static-closure-probe"))]
use candle_core::Context;
#[cfg(not(feature = "dkr-static-closure-probe"))]
use candle_core::{
    cuda::cudarc::{
        cublas::{result::hgemm, sys::cublasOperation_t},
        driver::CudaSlice,
    },
    cuda_backend::WrapErr,
};
#[cfg(not(feature = "dkr-static-closure-probe"))]
use candle_core::{
    cuda::{cudarc::driver::DevicePtr, CudaStorageSlice},
    CudaStorage, Storage,
};
use candle_core::{DType, Device, Result, Shape, Tensor, D};
#[cfg(not(feature = "dkr-static-closure-probe"))]
use half::f16;
#[cfg(not(feature = "dkr-static-closure-probe"))]
use std::{cell::RefCell, collections::HashMap};

use crate::{
    gptq::marlin_backend::marlin_weight_repack, has_missing_required_tensors, make_dummy_or_error,
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedConfig, QuantizedSerde,
    ShardedVarBuilder,
};

#[cfg(not(feature = "dkr-static-closure-probe"))]
use super::ffi::{gemm_half_q_half_alt, gemm_half_q_half_cuda_part};
#[cfg(feature = "dkr-static-closure-probe")]
use super::marlin_dynamic::{self, Admission};
#[cfg(not(feature = "dkr-static-closure-probe"))]
use super::{marlin_backend::marlin_matmul, marlin_ffi::HAVE_MARLIN_KERNELS};

#[cfg(not(feature = "dkr-static-closure-probe"))]
use super::ffi::{reconstruct_exllama, reconstruct_gptq};
#[cfg(feature = "dkr-static-closure-probe")]
use super::reconstruct_dynamic::{self, ReconstructionIndex};

#[cfg(not(feature = "dkr-static-closure-probe"))]
use crate::utils::get_cuda_device;

const MARLIN_BITS: usize = 4;
const MAX_Q_GEMM_ROWS_8BIT: i32 = 24;
const MAX_Q_GEMM_ROWS: i32 = 50;
const MAX_ALT_GEMM_ROWS: i32 = 8;
#[cfg(not(feature = "dkr-static-closure-probe"))]
const BLOCK_M_SIZE_MAX: i32 = 8;

#[cfg(not(feature = "dkr-static-closure-probe"))]
thread_local! {
    static ENGINE_TMP_DQS: RefCell<HashMap<usize, CudaSlice<f16>>> = RefCell::new(HashMap::new());
}

/// Get a temporary dequantization buffer for the current engine thread
#[cfg(not(feature = "dkr-static-closure-probe"))]
fn get_tmp_dq_buffer(len: usize) -> Option<*mut f16> {
    ENGINE_TMP_DQS.with(|buffers| {
        buffers
            .borrow()
            .get(&len)
            .map(|slice| slice.device_ptr(slice.stream()).0 as *mut f16)
    })
}

/// Insert a temporary dequantization buffer for the current engine thread
#[cfg(not(feature = "dkr-static-closure-probe"))]
fn insert_tmp_dq_buffer(len: usize, buffer: CudaSlice<f16>) {
    ENGINE_TMP_DQS.with(|buffers| {
        buffers.borrow_mut().insert(len, buffer);
    });
}

#[derive(Debug)]
pub struct GptqLayer {
    q_weight: Tensor,       // u32
    qzeros: Option<Tensor>, // u32
    scales: Tensor,         // f16
    bias: Option<Tensor>,   // f16
    g_idx: Option<Tensor>,  // i32
    #[cfg(feature = "dkr-static-closure-probe")]
    reconstruct_index: Option<ReconstructionIndex>,
    bits: i32,
    use_exllama: bool,
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    workspace: Option<Tensor>,
    #[cfg(feature = "dkr-static-closure-probe")]
    marlin_admission: Option<Admission>,
    is_marlin: bool,
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    is_awq: bool,
}

impl GptqLayer {
    // https://github.com/vllm-project/vllm/blob/966fe72141e8365721840b7ababfb78601c23ead/csrc/quantization/gptq/q_gemm.cu#L1490
    // https://github.com/vllm-project/vllm/blob/966fe72141e8365721840b7ababfb78601c23ead/csrc/quantization/gptq/q_gemm.cu#L1823
    #[cfg(feature = "dkr-static-closure-probe")]
    fn gptq_gemm(
        &self,
        a: Tensor,
        _g_idx: &Tensor,
        qzeros: &Tensor,
        _groups: i32,
        use_exllama: bool,
    ) -> Result<Tensor> {
        let (m, k) = a.dims2()?;
        let index = self
            .reconstruct_index
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("GPTQ reconstruction index was not admitted"))?;
        crate::typed_quant_launch::check(&a, self.q_weight.device(), DType::F16, &[m, k])?;
        let reconstruct = if use_exllama {
            m > if self.bits == 8 {
                MAX_Q_GEMM_ROWS_8BIT as usize
            } else {
                MAX_Q_GEMM_ROWS as usize
            }
        } else {
            self.bits < 4 || m > MAX_ALT_GEMM_ROWS as usize
        };
        if reconstruct {
            let dense = reconstruct_dynamic::reconstruct(
                &self.q_weight,
                qzeros,
                &self.scales,
                index,
                self.bits,
            )?;
            return a.matmul(&dense);
        }
        reconstruct_dynamic::direct_gemm(
            &a,
            &self.q_weight,
            qzeros,
            &self.scales,
            index,
            self.bits,
            use_exllama,
        )
    }

    #[cfg(not(feature = "dkr-static-closure-probe"))]
    fn gptq_gemm(
        &self,
        a: Tensor,
        g_idx: &Tensor,
        qzeros: &Tensor,
        groups: i32,
        use_exllama: bool,
    ) -> Result<Tensor> {
        if !a.is_contiguous() {
            candle_core::bail!(
                "Expected `a` to be contiguous, got strides {:?}",
                a.layout().stride()
            )
        }

        let dev = get_cuda_device(&a)?;

        #[cfg(not(feature = "dkr-static-closure-probe"))]
        let cublas_handle = match a.device() {
            Device::Cuda(dev) => dev.cublas_handle(),
            _ => unreachable!(), // invariant enforced earlier
        };

        // a
        let (a, a_l) = a.storage_and_layout();
        let a = match &*a {
            candle_core::Storage::Cuda(s) => s,
            _ => candle_core::bail!("a must be a cuda tensor"),
        };
        let (a, _a_guard) = crate::utils::slice_ptr(a.as_cuda_slice::<f16>()?, a_l.start_offset());
        let a_ptr = a as *const f16;

        // i32 -> u32 is intentional
        // qweight
        let (q_weight, _) = self.q_weight.storage_and_layout();
        let q_weight = match &*q_weight {
            candle_core::Storage::Cuda(s) => s,
            _ => candle_core::bail!("q_weight must be a cuda tensor"),
        };
        let (q_weight, _q_weight_guard) = crate::utils::slice_ptr(
            q_weight.as_cuda_slice::<i32>()?,
            self.q_weight.layout().start_offset(),
        );
        let b_q_weight = q_weight as *const u32;

        // i32 -> u32 is intentional
        // qzeros
        let (qzeros, qzeros_l) = qzeros.storage_and_layout();
        let qzeros = match &*qzeros {
            candle_core::Storage::Cuda(s) => s,
            _ => candle_core::bail!("qzeros must be a cuda tensor"),
        };
        let (qzeros, _qzeros_guard) =
            crate::utils::slice_ptr(qzeros.as_cuda_slice::<i32>()?, qzeros_l.start_offset());
        let b_qzeros = qzeros as *const u32;

        // scales
        let (scales, _) = self.scales.storage_and_layout();
        let scales = match &*scales {
            candle_core::Storage::Cuda(s) => s,
            _ => candle_core::bail!("scales must be a cuda tensor"),
        };
        let (scales, _scales_guard) = crate::utils::slice_ptr(
            scales.as_cuda_slice::<f16>()?,
            self.scales.layout().start_offset(),
        );
        let b_scales = scales as *const f16;

        // g_idx
        let (g_idx, g_idx_l) = g_idx.storage_and_layout();
        let g_idx = match &*g_idx {
            candle_core::Storage::Cuda(s) => s,
            _ => candle_core::bail!("g_idx must be a cuda tensor"),
        };
        let (g_idx, _g_idx_guard) =
            crate::utils::slice_ptr(g_idx.as_cuda_slice::<i32>()?, g_idx_l.start_offset());
        let b_g_idx = g_idx as *const i32;

        let c_shape = Shape::from_dims(&[a_l.dims()[0], self.q_weight.dims()[1]]);

        let (m, n, k) = (
            c_shape.dims()[0] as i32,
            c_shape.dims()[1] as i32,
            a_l.dims()[1] as i32,
        );

        let c = unsafe { dev.alloc::<f16>(c_shape.elem_count())? };

        let (c_ptr, c_guard) = c.device_ptr(c.stream());
        let c_ptr = c_ptr as *mut f16;

        let use_reconstruct = if use_exllama {
            (self.bits == 8 && m > MAX_Q_GEMM_ROWS_8BIT) || (self.bits != 8 && m > MAX_Q_GEMM_ROWS)
        } else {
            // The 2/3-bit kernels are somehow slower than dequant + gemm baseline, so
            // we disabled them for now.
            self.bits < 4 || m > MAX_ALT_GEMM_ROWS
        };

        if use_reconstruct {
            {
                let len =
                    (self.q_weight.dims()[0] * 32 / self.bits as usize) * self.q_weight.dims()[1];
                let temp_dq_ptr =
                    get_tmp_dq_buffer(len).expect("Temporary dequantization buffer not found");
                // Reconstruct FP16 matrix, then cuBLAS
                let reconstruct_kernel = if use_exllama {
                    reconstruct_exllama
                } else {
                    reconstruct_gptq
                };
                unsafe {
                    reconstruct_kernel(
                        b_q_weight,
                        b_qzeros,
                        b_scales,
                        b_g_idx,
                        temp_dq_ptr,
                        k,
                        n,
                        groups,
                        self.bits,
                    )
                };

                let alpha = f16::from_f32_const(1.0);
                let beta = f16::from_f32_const(0.0);

                unsafe {
                    hgemm(
                        *cublas_handle.handle(),
                        cublasOperation_t::CUBLAS_OP_N,
                        cublasOperation_t::CUBLAS_OP_N,
                        n,
                        m,
                        k,
                        &alpha,
                        temp_dq_ptr as *const _,
                        n,
                        a_ptr as *const _,
                        k,
                        &beta,
                        c_ptr,
                        n,
                    )
                    .w()?
                };
            }
        } else if use_exllama {
            let max_chunks = m / BLOCK_M_SIZE_MAX;
            let last_chunk = max_chunks * BLOCK_M_SIZE_MAX;
            let last_chunk_size = m - last_chunk;

            if max_chunks > 0 {
                unsafe {
                    gemm_half_q_half_cuda_part(
                        a_ptr as *const _,
                        b_q_weight,
                        b_qzeros,
                        b_scales,
                        b_g_idx,
                        c_ptr,
                        last_chunk,
                        n,
                        k,
                        BLOCK_M_SIZE_MAX,
                        groups,
                        self.bits,
                    )
                }
            }
            if last_chunk_size > 0 {
                unsafe {
                    gemm_half_q_half_cuda_part(
                        a_ptr.add((last_chunk * k) as usize),
                        b_q_weight,
                        b_qzeros,
                        b_scales,
                        b_g_idx,
                        c_ptr.add((last_chunk * n) as usize),
                        last_chunk_size,
                        n,
                        k,
                        last_chunk_size,
                        groups,
                        self.bits,
                    )
                }
            }
        } else {
            unsafe {
                gemm_half_q_half_alt(
                    a_ptr as *const _,
                    b_q_weight,
                    b_qzeros,
                    b_scales,
                    b_g_idx,
                    c_ptr,
                    m,
                    n,
                    k,
                    self.bits,
                )
            }
        }

        drop(c_guard);

        let storage = CudaStorage {
            slice: CudaStorageSlice::F16(c),
            device: dev.clone(),
        };
        let storage = Storage::Cuda(storage);

        Ok(Tensor::from((storage, c_shape)))
    }
}

impl QuantMethod for GptqLayer {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::GptqAwq {
                bits,
                use_exllama,
                q_weight,
                qzeros,
                scales,
                g_idx,
                bias,
                workspace,
                is_marlin,
                is_awq,
            } => {
                #[cfg(feature = "dkr-static-closure-probe")]
                let marlin_admission = if is_marlin {
                    if use_exllama || g_idx.is_some() {
                        candle_core::bail!(
                            "Marlin expects canonical prepacked weights without act-order"
                        )
                    }
                    Some(Admission::admit(
                        &q_weight,
                        &scales,
                        qzeros.as_ref(),
                        bits,
                        is_awq,
                    )?)
                } else {
                    if is_awq {
                        candle_core::bail!("AWQ has no admitted SIMT route")
                    }
                    None
                };
                #[cfg(feature = "dkr-static-closure-probe")]
                let _ = workspace;
                #[cfg(feature = "dkr-static-closure-probe")]
                let reconstruct_index = if !is_marlin && !is_awq {
                    let idx = g_idx.as_ref().ok_or_else(|| {
                        candle_core::Error::msg("GPTQ missing group index/permutation")
                    })?;
                    let zeros = qzeros
                        .as_ref()
                        .ok_or_else(|| candle_core::Error::msg("GPTQ missing packed zeros"))?;
                    Some(ReconstructionIndex::admit(
                        &q_weight,
                        zeros,
                        &scales,
                        idx,
                        bits,
                        use_exllama,
                    )?)
                } else {
                    None
                };
                #[cfg(not(feature = "dkr-static-closure-probe"))]
                if workspace.is_none() {
                    let dev = get_cuda_device(&q_weight)?;
                    let len = (q_weight.dims()[0] * 32 / bits as usize) * q_weight.dims()[1];
                    // SAFETY: used in the kernel as a tmp space, just preallocating it here.
                    if get_tmp_dq_buffer(len).is_none() {
                        let buffer = unsafe { dev.alloc::<f16>(len)? };
                        insert_tmp_dq_buffer(len, buffer);
                    }
                }
                Ok(Self {
                    q_weight,
                    qzeros,
                    scales,
                    g_idx,
                    #[cfg(feature = "dkr-static-closure-probe")]
                    reconstruct_index,
                    bits,
                    use_exllama,
                    bias,
                    #[cfg(not(feature = "dkr-static-closure-probe"))]
                    workspace,
                    #[cfg(feature = "dkr-static-closure-probe")]
                    marlin_admission,
                    is_marlin,
                    #[cfg(not(feature = "dkr-static-closure-probe"))]
                    is_awq,
                })
            }
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. } => {
                unreachable!()
            }
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        // TODO
        candle_core::bail!("GptqLayer cannot be dequantized!");
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        // https://github.com/vllm-project/vllm/blob/ba991d5c84adbc0685075af88333c688ddb06011/vllm/model_executor/layers/quantization/gptq.py#L200
        if a.rank() == 0 {
            candle_core::bail!("GPTQ scalar activation")
        }
        #[cfg(feature = "dkr-static-closure-probe")]
        if let Some(plan) = &self.marlin_admission {
            let mut shape = a.dims().to_vec();
            *shape.last_mut().unwrap() = self.scales.dim(1)?;
            let x = a.reshape(((), a.dim(D::Minus1)?))?;
            let out = plan
                .forward(&x, &self.q_weight, &self.scales, self.qzeros.as_ref())?
                .reshape(shape)?;
            return if let Some(bias) = &self.bias {
                out.broadcast_add(bias)
            } else {
                Ok(out)
            };
        }
        let out_shape = Shape::from_dims(
            &[
                &a.dims()[..a.dims().len() - 1],
                &[self.q_weight.dim(D::Minus1)?],
            ]
            .concat(),
        );
        let reshaped_a = a.reshape(((), a.dim(D::Minus1)?))?;
        if !reshaped_a.device().is_cuda() {
            candle_core::bail!("Expected CUDA input to GptqLayer");
        }

        let out = match (self.g_idx.as_ref(), self.qzeros.as_ref(), self.is_marlin) {
            (Some(g_idx), Some(qzeros), false) => self
                .gptq_gemm(
                    reshaped_a,
                    g_idx,
                    qzeros,
                    qzeros.dim(0)? as i32,
                    self.use_exllama,
                )?
                .reshape(out_shape)?,
            #[cfg(not(feature = "dkr-static-closure-probe"))]
            (_, _, true) => marlin_matmul(
                a,
                &self.q_weight,
                &self.scales,
                &self.qzeros,
                self.workspace.as_ref().context("Workspace required")?,
                self.bits,
                self.is_awq,
            )?,
            _ => candle_core::bail!("GPTQ no admitted execution route"),
        };

        if let Some(bias) = &self.bias {
            out.broadcast_add(bias)
        } else {
            Ok(out)
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        #[cfg(feature = "dkr-static-closure-probe")]
        if self.marlin_admission.is_some() {
            return Some(self.scales.dtype());
        }
        Some(DType::F16)
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        candle_core::bail!("GPTQ quantization does not support adding weight delta.")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.scales.dtype(), self.scales.device().clone())
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        let pack = 32usize / usize::try_from(self.bits).unwrap_or(1).max(1);
        let shape = vec![
            self.q_weight.dim(1)?,
            self.q_weight.dim(0)?.saturating_mul(pack),
        ];
        #[cfg(feature = "dkr-static-closure-probe")]
        let shape = if self.is_marlin {
            vec![
                self.scales.dim(1)?,
                crate::typed_quant_launch::mul(self.q_weight.dim(0)?, 16)?,
            ]
        } else {
            shape
        };
        Ok(crate::plan_weight_isq(
            self.scales.dtype(),
            self.scales.device().clone(),
            shape,
            request,
            true,
        ))
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        candle_core::bail!("GPTQ quantization does not support ISQ.")
    }
}

impl QuantizedSerde for GptqLayer {
    fn name(&self) -> &'static str {
        "gptq"
    }
}

macro_rules! pack_factor {
    ($bits:expr) => {
        32 / $bits
    };
}

pub fn gptq_linear(
    in_dim: usize,
    out_dim: usize,
    config: &QuantizedConfig,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let QuantizedConfig::GptqAwq {
        bits,
        group_size,
        checkpoint_format,
        is_awq,
    } = config
    else {
        candle_core::bail!("Unexpected quantization config.")
    };

    let is_awq = *is_awq;
    #[cfg(feature = "dkr-static-closure-probe")]
    let marlin_format = checkpoint_format
        .as_ref()
        .is_some_and(|fmt| fmt == "marlin");
    #[cfg(feature = "dkr-static-closure-probe")]
    let mut required = if marlin_format {
        vec!["B", "s"]
    } else {
        vec!["qweight", "qzeros", "scales"]
    };
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    let mut required = vec!["qweight", "qzeros", "scales"];
    if !is_awq {
        #[cfg(feature = "dkr-static-closure-probe")]
        if !marlin_format {
            required.push("g_idx");
        }
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        required.push("g_idx");
    }
    if has_missing_required_tensors(&vb, &required) {
        return make_dummy_or_error("gptq_awq_linear", &vb, &required);
    }

    // Only 4-bit Marlin matmul kernels are built; 8-bit GPTQ uses the exllama/alt kernels instead.
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    let marlin_compatible = *bits == MARLIN_BITS && HAVE_MARLIN_KERNELS;
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    let marlin_format = checkpoint_format
        .as_ref()
        .is_some_and(|fmt| fmt == "marlin")
        && HAVE_MARLIN_KERNELS;
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    if (marlin_format || is_awq) && !marlin_compatible {
        candle_core::bail!(
            "{} {bits}-bit checkpoints are not supported on CUDA: only 4-bit Marlin kernels are available",
            if is_awq { "AWQ" } else { "Marlin-format GPTQ" }
        );
    }

    #[cfg(feature = "dkr-static-closure-probe")]
    if !matches!(*bits, 2 | 3 | 4 | 8) || *group_size == 0 || in_dim % *group_size != 0 {
        candle_core::bail!("GPTQ unsupported bit width or incomplete group geometry");
    }
    #[cfg(feature = "dkr-static-closure-probe")]
    let marlin_compatible = {
        let available = *bits == MARLIN_BITS
            && marlin_dynamic::candidates(
                vb.device(),
                in_dim,
                out_dim,
                in_dim / group_size,
                DType::F16,
                is_awq,
            )?
            .is_some();
        let available =
            available && (marlin_format || marlin_dynamic::repack_available(vb.device(), is_awq)?);
        if (marlin_format || is_awq) && !available {
            candle_core::bail!("Marlin checkpoint has no admitted catalog geometry")
        }
        if marlin_format && is_awq {
            candle_core::bail!("Prepacked AWQ without explicit Marlin zero layout is unsupported")
        }
        available
    };
    // Standard three-bit GPTQ packs 32 values in three words, not 10 values per word.
    #[cfg(feature = "dkr-static-closure-probe")]
    let (packed_k, packed_n) = if *bits == 3 && !is_awq && !marlin_format {
        (
            reconstruct_dynamic::packed_words(in_dim, 3)?,
            reconstruct_dynamic::packed_words(out_dim, 3)?,
        )
    } else {
        (in_dim / pack_factor!(bits), out_dim / pack_factor!(bits))
    };
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    let (packed_k, packed_n) = (in_dim / pack_factor!(bits), out_dim / pack_factor!(bits));
    let qw_shape = if !is_awq {
        //quantized gptq (k/pack_factor, n) format
        (
            packed_k / if marlin_format { 2 } else { 1 },
            out_dim * if marlin_format { 2 } else { 1 },
        )
    } else {
        //quantized awq (k, n/pack_factor) format
        (
            in_dim * if marlin_format { 2 } else { 1 },
            packed_n / if marlin_format { 2 } else { 1 },
        )
    };

    let qweight = vb.get_with_hints_dtype(
        qw_shape,
        if marlin_format { "B" } else { "qweight" },
        Default::default(),
        DType::I32,
    )?;
    let scale_and_zero_size = in_dim / group_size;
    let scales = vb.get_with_hints_dtype(
        (scale_and_zero_size, out_dim),
        if marlin_format { "s" } else { "scales" },
        Default::default(),
        DType::F16,
    )?;
    let bias = if vb.contains_tensor("bias") {
        Some(vb.get_with_hints_dtype((out_dim,), "bias", Default::default(), DType::F16)?)
    } else {
        None
    };
    #[cfg(not(feature = "dkr-static-closure-probe"))]
    let workspace = Tensor::zeros(out_dim / pack_factor!(bits), DType::U32, vb.device())?;

    let config = if marlin_format {
        QuantMethodConfig::GptqAwq {
            bits: *bits as i32,
            use_exllama: false,
            q_weight: qweight,
            qzeros: None,
            scales,
            g_idx: None,
            bias,
            #[cfg(not(feature = "dkr-static-closure-probe"))]
            workspace: Some(workspace),
            #[cfg(feature = "dkr-static-closure-probe")]
            workspace: None,
            is_marlin: true,
            is_awq,
        }
    } else {
        fn get_scale_perms() -> (Vec<u32>, Vec<u32>) {
            let mut scale_perm: Vec<u32> = Vec::new();
            for i in 0..8 {
                scale_perm.extend((0..8).map(|j| i + 8 * j));
            }
            let mut scale_perm_single: Vec<u32> = Vec::new();
            for i in 0..4 {
                scale_perm_single.extend([0, 1, 8, 9, 16, 17, 24, 25].iter().map(|&j| 2 * i + j));
            }
            (scale_perm, scale_perm_single)
        }

        fn marlin_permute_scales(
            s: &Tensor,
            size_k: usize,
            size_n: usize,
            group_size: i32,
            _num_bits: u32,
        ) -> Result<Tensor> {
            let (scale_perm, scale_perm_single) = get_scale_perms();
            let s = if (group_size as usize) < size_k && group_size != -1 {
                let s = s.reshape(((), scale_perm.len()))?;
                let scale_perm_tensor =
                    Tensor::from_slice(&scale_perm, scale_perm.len(), s.device())?;
                s.index_select(&scale_perm_tensor, 1)?
            } else {
                let s = s.reshape(((), scale_perm_single.len()))?;
                let scale_perm_single_tensor =
                    Tensor::from_slice(&scale_perm_single, scale_perm_single.len(), s.device())?;
                s.index_select(&scale_perm_single_tensor, 1)?
            };

            let s = s.reshape(((), size_n))?.contiguous()?;
            Ok(s)
        }

        let qzeros = vb.get_with_hints_dtype(
            (scale_and_zero_size, packed_n),
            "qzeros",
            Default::default(),
            DType::I32,
        )?;

        let (g_idx, perm) = if is_awq {
            (None, None)
        } else {
            let g_idx =
                vb.get_with_hints_dtype((in_dim,), "g_idx", Default::default(), DType::I32)?;
            #[cfg(not(feature = "dkr-static-closure-probe"))]
            let perm = Some(
                g_idx
                    .to_device(&Device::Cpu)?
                    .arg_sort_last_dim(true)?
                    .to_device(g_idx.device())?,
            );
            #[cfg(feature = "dkr-static-closure-probe")]
            let perm: Option<Tensor> = None;
            (Some(g_idx), perm)
        };

        #[cfg(feature = "dkr-static-closure-probe")]
        let marlin_compatible = marlin_compatible
            && (is_awq
                || marlin_dynamic::raw_gptq_eligible(
                    &qzeros,
                    g_idx
                        .as_ref()
                        .ok_or_else(|| candle_core::Error::msg("GPTQ index missing"))?,
                    in_dim,
                    out_dim,
                    scale_and_zero_size,
                )?);
        // Repack to marlin format
        let qweight = if marlin_compatible {
            marlin_weight_repack(&qweight, &perm, in_dim, *bits as i32, is_awq)?
        } else {
            qweight
        };

        let scales = if marlin_compatible {
            marlin_permute_scales(&scales, in_dim, out_dim, *group_size as i32, *bits as u32)?
        } else {
            scales
        };
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        let workspace = if marlin_compatible {
            Some(workspace)
        } else {
            None
        };
        #[cfg(feature = "dkr-static-closure-probe")]
        let workspace = None;
        #[cfg(feature = "dkr-static-closure-probe")]
        let (g_idx, qzeros) = if marlin_compatible {
            (
                None,
                if is_awq {
                    Some(marlin_dynamic::convert_awq_zeros(
                        &qzeros,
                        scale_and_zero_size,
                        out_dim,
                    )?)
                } else {
                    None
                },
            )
        } else {
            (g_idx, Some(qzeros))
        };
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        let qzeros = Some(qzeros);

        QuantMethodConfig::GptqAwq {
            bits: *bits as i32,
            use_exllama: false,
            q_weight: qweight,
            qzeros,
            scales,
            g_idx,
            bias,
            workspace,
            is_marlin: marlin_compatible,
            is_awq,
        }
    };
    Ok(Arc::new(GptqLayer::new(config)?))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::{DType, Device, Result, Tensor};

    use super::gptq_linear;
    use crate::{QuantizedConfig, ShardedSafeTensors};

    const IN_DIM: usize = 256;
    const OUT_DIM: usize = 256;
    const GROUP_SIZE: usize = 128;
    const ROWS: usize = 16;

    struct GptqFixture {
        tensors: HashMap<String, Tensor>,
        dense: Tensor,
    }

    fn gptq_fixture(bits: usize) -> Result<GptqFixture> {
        let pack = 32 / bits;
        let levels = 1u32 << bits;
        let groups = IN_DIM / GROUP_SIZE;
        let zero = levels / 2;
        let q = |k: usize, n: usize| ((k * 7 + n * 13 + k * n) as u32) % levels;
        let scale = |g: usize, n: usize| 0.002 + 0.0005 * ((g * 3 + n) % 11) as f32;

        let mut qweight = vec![0u32; IN_DIM / pack * OUT_DIM];
        let mut dense = vec![0f32; IN_DIM * OUT_DIM];
        for k in 0..IN_DIM {
            for n in 0..OUT_DIM {
                qweight[(k / pack) * OUT_DIM + n] |= q(k, n) << ((k % pack) * bits);
                dense[n * IN_DIM + k] = (q(k, n) as f32 - zero as f32) * scale(k / GROUP_SIZE, n);
            }
        }
        let mut qzeros = vec![0u32; groups * OUT_DIM / pack];
        for g in 0..groups {
            for n in 0..OUT_DIM {
                qzeros[g * OUT_DIM / pack + n / pack] |= (zero - 1) << ((n % pack) * bits);
            }
        }
        let scales = (0..groups * OUT_DIM)
            .map(|i| scale(i / OUT_DIM, i % OUT_DIM))
            .collect::<Vec<_>>();
        let g_idx = (0..IN_DIM)
            .map(|k| (k / GROUP_SIZE) as u32)
            .collect::<Vec<_>>();
        let as_i32 = |t: Tensor| -> Result<Tensor> {
            Tensor::from_vec(
                t.flatten_all()?
                    .to_vec1::<u32>()?
                    .into_iter()
                    .map(|v| v as i32)
                    .collect::<Vec<_>>(),
                t.dims(),
                &Device::Cpu,
            )
        };
        let cpu = Device::Cpu;
        let tensors = HashMap::from([
            (
                "qweight".to_string(),
                as_i32(Tensor::from_vec(qweight, (IN_DIM / pack, OUT_DIM), &cpu)?)?,
            ),
            (
                "qzeros".to_string(),
                as_i32(Tensor::from_vec(qzeros, (groups, OUT_DIM / pack), &cpu)?)?,
            ),
            (
                "scales".to_string(),
                Tensor::from_vec(scales, (groups, OUT_DIM), &cpu)?.to_dtype(DType::F16)?,
            ),
            (
                "g_idx".to_string(),
                as_i32(Tensor::from_vec(g_idx, IN_DIM, &cpu)?)?,
            ),
        ]);
        Ok(GptqFixture {
            tensors,
            dense: Tensor::from_vec(dense, (OUT_DIM, IN_DIM), &cpu)?,
        })
    }

    fn check_gptq_bits(bits: usize) -> Result<()> {
        let device = Device::new_cuda(0)?;
        let fixture = gptq_fixture(bits)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("gptq.safetensors");
        candle_core::safetensors::save(&fixture.tensors, &path)?;
        let vb = unsafe {
            ShardedSafeTensors::sharded(
                &[&path],
                DType::F16,
                &device,
                None,
                std::sync::Arc::new(|_| true),
            )?
        };
        let config = QuantizedConfig::GptqAwq {
            bits,
            group_size: GROUP_SIZE,
            checkpoint_format: None,
            is_awq: false,
        };
        let layer = gptq_linear(IN_DIM, OUT_DIM, &config, vb)?;

        let x = Tensor::from_vec(
            (0..ROWS * IN_DIM)
                .map(|i| ((i as f32) * 0.07).sin())
                .collect::<Vec<_>>(),
            (ROWS, IN_DIM),
            &Device::Cpu,
        )?;
        let expected = x.matmul(&fixture.dense.t()?)?;
        for rows in [1, ROWS] {
            let xs = x.narrow(0, 0, rows)?;
            let got = layer
                .forward(&xs.to_dtype(DType::F16)?.to_device(&device)?)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?;
            let expected = expected.narrow(0, 0, rows)?;
            let err = (got - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                err <= 0.02 * scale,
                "{bits}-bit rows={rows}: max abs err {err} vs max |ref| {scale}"
            );
        }
        Ok(())
    }

    #[test]
    fn gptq_4bit_matches_dense_reference() -> Result<()> {
        check_gptq_bits(4)
    }

    #[test]
    fn gptq_8bit_matches_dense_reference() -> Result<()> {
        check_gptq_bits(8)
    }
}
