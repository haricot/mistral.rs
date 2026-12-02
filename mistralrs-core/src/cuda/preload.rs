use candle_core::{cuda_backend::kernels, Device, Result};

const PTX_ENTRY_PREFIX: &str = ".visible .entry ";

pub(crate) fn preload_candle_ptx(device: &Device) -> Result<usize> {
    let Device::Cuda(cuda_device) = device else {
        return Ok(0);
    };

    let modules = [
        &kernels::AFFINE,
        &kernels::BINARY,
        &kernels::CAST,
        &kernels::CONV,
        &kernels::FILL,
        &kernels::INDEXING,
        &kernels::QUANTIZED,
        &kernels::REDUCE,
        &kernels::SORT,
        &kernels::TERNARY,
        &kernels::UNARY,
    ];

    let mut count = 0;
    let mut deferred = 0;
    for module in modules {
        // Catalogue-only Candle deliberately has no built-in PTX.
        // Do not enumerate legacy entries or preload unused DKR modules:
        // the device resolves verified catalogue images on first use.
        let Some(ptx) = module.static_ptx() else {
            deferred += 1;
            continue;
        };
        for entry in ptx_entry_names(ptx) {
            let _func = cuda_device.get_or_load_func(entry, module)?;
            count += 1;
        }
    }
    if deferred > 0 && std::env::var_os("CANDLE_DKR_TRACE").is_some() {
        eprintln!("DKR_R126_CANDLE_PRELOAD=DEFERRED modules={deferred} policy=on_demand");
    }

    Ok(count)
}

fn ptx_entry_names(ptx: &str) -> impl Iterator<Item = &str> {
    ptx.lines().filter_map(|line| {
        let entry = line.trim_start().strip_prefix(PTX_ENTRY_PREFIX)?;
        let (name, _) = entry.split_once('(')?;
        let name = name.trim();
        (!name.is_empty()).then_some(name)
    })
}
