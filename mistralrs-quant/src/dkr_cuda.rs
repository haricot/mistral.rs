#[cfg(test)]
use candle_core::Device;
use candle_core::Result;
use mistralrs_kernel_runtime::universal_cuda::KernelExecutionCache;
use std::sync::OnceLock;

const PACKAGE_ROOT_ENV: &str = "DKR_KERNEL_PACKAGES";
pub(crate) use mistralrs_kernel_runtime::launch_plan_cache::LaunchPlanCache;

static CATALOG: OnceLock<std::result::Result<KernelExecutionCache, String>> = OnceLock::new();

pub(crate) fn catalog() -> Result<&'static KernelExecutionCache> {
    CATALOG
        .get_or_init(|| {
            KernelExecutionCache::package_root()
                .ok_or_else(|| format!("{PACKAGE_ROOT_ENV} must point to trusted CUDA packages"))
                .and_then(|root| {
                    KernelExecutionCache::discover(&root).map_err(|error| error.to_string())
                })
        })
        .as_ref()
        .map_err(|error| candle_core::Error::Msg(error.clone()))
}

#[cfg(any(
    feature = "dkr-reduce-norm",
    feature = "dkr-gemv",
    feature = "dkr-gemm"
))]
pub(crate) fn dtype(
    dtype: candle_core::DType,
) -> Result<mistralrs_kernel_runtime::universal::ElementType> {
    use candle_core::DType;
    use mistralrs_kernel_runtime::universal::ElementType;

    match dtype {
        DType::F16 => Ok(ElementType::F16),
        DType::BF16 => Ok(ElementType::Bf16),
        DType::F32 => Ok(ElementType::F32),
        _ => candle_core::bail!("DKR reduction requires F16, BF16 or F32"),
    }
}

#[cfg(any(
    feature = "dkr-reduce-norm",
    feature = "dkr-gemv",
    feature = "dkr-gemm",
    feature = "dkr-fp8-cast"
))]
pub(crate) fn tensor(
    dtype: mistralrs_kernel_runtime::universal::ElementType,
    shape: Vec<usize>,
) -> mistralrs_kernel_runtime::universal::Argument {
    mistralrs_kernel_runtime::universal::Argument::Tensor {
        dtype,
        shape,
        contiguous: true,
        start_offset: 0,
        representation: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn dkr_reduction_launch_plan_cache() -> Result<()> {
        let _dkr_runtime_evidence = mistralrs_kernel_runtime::RuntimeEvidenceGuard;
        let prepares = Cell::new(0);
        let mut cache = LaunchPlanCache::<u32, u32>::new();
        for _ in 0..3 {
            assert_eq!(
                cache.with_plan(
                    7,
                    &Device::Cpu,
                    || {
                        prepares.set(prepares.get() + 1);
                        Ok(11)
                    },
                    |plan| Ok(*plan),
                )?,
                11
            );
        }
        assert_eq!(cache.len(), 1);
        assert_eq!(prepares.get(), 1);
        Ok(())
    }
}
