#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::Result;

pub const ROUTED_LORA_BLOCK_SIZE: usize = 16;
pub const ROUTED_LORA_MAX_RANK: usize = 512;
pub const ROUTED_LORA_WMMA_RANK_CAP: usize = 128;
#[cfg(any(feature = "cuda", test))]
pub(super) const ROUTED_LORA_SMALL_BATCH_RANK_CAP: usize = 64;
#[cfg(any(feature = "cuda", test))]
pub(super) const ROUTED_LORA_SMALL_BATCH_ROUTE_RANK_LIMIT: usize = 1024;
#[cfg(any(feature = "cuda", test))]
const ROUTED_LORA_TARGET_CTAS_PER_SM: usize = 2;
#[cfg(any(feature = "cuda", test))]
const ROUTED_LORA_RECOMPUTE_BUDGET_NUMERATOR: usize = 3;
#[cfg(any(feature = "cuda", test))]
const ROUTED_LORA_RECOMPUTE_BUDGET_DENOMINATOR: usize = 2;
#[cfg(any(feature = "cuda", test))]
const ROUTED_LORA_DIRECT_OUTPUT_CHUNK: usize = 128;
#[cfg(any(feature = "cuda", test))]
const ROUTED_LORA_WMMA_RANK64_SPLIT_CAP: usize = 8;
#[cfg(any(feature = "cuda", test))]
const ROUTED_LORA_WMMA_RANK128_SPLIT_CAP: usize = 4;

#[cfg(any(feature = "cuda", test))]
fn validate_selected_descriptor_rank(
    max_rank_by_slice: &[usize],
    weight_slice_offset: usize,
    num_slices: usize,
    projection_max_rank: usize,
) -> Result<()> {
    let end = weight_slice_offset
        .checked_add(num_slices)
        .ok_or_else(|| candle_core::Error::msg("routed LoRA descriptor slice range overflow"))?;
    let selected_max_rank = max_rank_by_slice
        .get(weight_slice_offset..end)
        .ok_or_else(|| candle_core::Error::msg("routed LoRA descriptor slice range is invalid"))?
        .iter()
        .copied()
        .max()
        .unwrap_or(0);
    if selected_max_rank > projection_max_rank {
        candle_core::bail!(
            "routed LoRA projection max rank {projection_max_rank} is smaller than selected descriptor rank {selected_max_rank}"
        );
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
fn output_splits(
    sm_count: usize,
    base_ctas: usize,
    output_tiles: usize,
    split_cap: usize,
) -> usize {
    let target_ctas = sm_count.max(1) * ROUTED_LORA_TARGET_CTAS_PER_SM;
    target_ctas
        .div_ceil(base_ctas.max(1))
        .min(output_tiles.max(1))
        .min(split_cap)
        .max(1)
}

#[cfg(any(feature = "cuda", test))]
fn output_recompute_cap(projection: RoutedLoraProjectionLayout) -> usize {
    let total_features = projection
        .input_features()
        .saturating_add(projection.output_features());
    total_features
        .saturating_mul(ROUTED_LORA_RECOMPUTE_BUDGET_NUMERATOR)
        .checked_div(
            projection
                .input_features()
                .saturating_mul(ROUTED_LORA_RECOMPUTE_BUDGET_DENOMINATOR),
        )
        .unwrap_or(usize::MAX)
        .saturating_add(1)
        .max(1)
}

#[cfg(any(feature = "cuda", test))]
fn direct_small_batch_output_splits(
    sm_count: usize,
    metadata: RoutedLoraMetadataLayout,
    projection: RoutedLoraProjectionLayout,
) -> usize {
    let base_ctas = metadata.num_routes() * projection.num_slices();
    let output_tiles = projection
        .output_features()
        .div_ceil(ROUTED_LORA_DIRECT_OUTPUT_CHUNK);
    let target_ctas = sm_count.max(1) * ROUTED_LORA_TARGET_CTAS_PER_SM;
    let total_tile_ctas = base_ctas.saturating_mul(output_tiles);
    let tiles_per_cta = if total_tile_ctas <= target_ctas {
        1
    } else {
        total_tile_ctas.div_ceil(target_ctas)
    };
    output_tiles.div_ceil(tiles_per_cta).max(1)
}

#[cfg(any(feature = "cuda", test))]
fn direct_recompute_output_splits(
    sm_count: usize,
    metadata: RoutedLoraMetadataLayout,
    projection: RoutedLoraProjectionLayout,
) -> usize {
    output_splits(
        sm_count,
        metadata.num_routes() * projection.num_slices(),
        projection
            .output_features()
            .div_ceil(ROUTED_LORA_DIRECT_OUTPUT_CHUNK),
        output_recompute_cap(projection),
    )
}

#[cfg(any(feature = "cuda", test))]
fn grouped_wmma_output_splits(
    sm_count: usize,
    metadata: RoutedLoraMetadataLayout,
    projection: RoutedLoraProjectionLayout,
) -> usize {
    let split_cap = if projection.max_rank() <= 64 {
        ROUTED_LORA_WMMA_RANK64_SPLIT_CAP
    } else {
        ROUTED_LORA_WMMA_RANK128_SPLIT_CAP
    };
    output_splits(
        sm_count,
        metadata
            .max_blocks()
            .saturating_mul(projection.num_slices()),
        projection
            .output_features()
            .div_ceil(ROUTED_LORA_BLOCK_SIZE * 8),
        split_cap.min(output_recompute_cap(projection)),
    )
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn prefer_small_batch_direct(
    metadata: RoutedLoraMetadataLayout,
    max_rank: usize,
) -> bool {
    max_rank <= ROUTED_LORA_SMALL_BATCH_RANK_CAP
        && metadata
            .num_routes()
            .checked_mul(max_rank)
            .is_some_and(|work| work <= ROUTED_LORA_SMALL_BATCH_ROUTE_RANK_LIMIT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum RoutedLoraInputMode {
    RoutedRows = 0,
    TokenRows = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedLoraMetadataLayout {
    num_tokens: usize,
    top_k: usize,
    num_experts: usize,
    num_adapter_slots: usize,
    num_routes: usize,
    num_pairs: usize,
    block_size: usize,
    max_padded_routes: usize,
    max_blocks: usize,
}

impl RoutedLoraMetadataLayout {
    pub fn new(
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        num_adapter_slots: usize,
    ) -> Result<Self> {
        if num_tokens == 0 || top_k == 0 || num_experts == 0 || num_adapter_slots == 0 {
            candle_core::bail!(
                "routed LoRA metadata dimensions and adapter capacity must be nonzero"
            );
        }
        let num_routes = num_tokens
            .checked_mul(top_k)
            .ok_or_else(|| candle_core::Error::msg("routed LoRA route count overflow"))?;
        let num_pairs = num_experts
            .checked_mul(num_adapter_slots)
            .ok_or_else(|| candle_core::Error::msg("routed LoRA pair count overflow"))?;
        let possible_pairs = num_routes.min(num_pairs);
        let max_blocks = possible_pairs
            .checked_add((num_routes - possible_pairs) / ROUTED_LORA_BLOCK_SIZE)
            .ok_or_else(|| candle_core::Error::msg("routed LoRA block count overflow"))?;
        let max_padded_routes = max_blocks
            .checked_mul(ROUTED_LORA_BLOCK_SIZE)
            .ok_or_else(|| candle_core::Error::msg("routed LoRA padding overflow"))?;
        for (name, value) in [
            ("num_tokens", num_tokens),
            ("top_k", top_k),
            ("num_experts", num_experts),
            ("num_adapter_slots", num_adapter_slots),
            ("num_routes", num_routes),
            ("num_pairs", num_pairs),
            ("max_padded_routes", max_padded_routes),
            ("max_blocks", max_blocks),
        ] {
            if value > i32::MAX as usize {
                candle_core::bail!("routed LoRA {name} exceeds the CUDA ABI limit");
            }
        }
        Ok(Self {
            num_tokens,
            top_k,
            num_experts,
            num_adapter_slots,
            num_routes,
            num_pairs,
            block_size: ROUTED_LORA_BLOCK_SIZE,
            max_padded_routes,
            max_blocks,
        })
    }

    pub fn num_tokens(self) -> usize {
        self.num_tokens
    }

    pub fn top_k(self) -> usize {
        self.top_k
    }

    pub fn num_experts(self) -> usize {
        self.num_experts
    }

    pub fn num_adapter_slots(self) -> usize {
        self.num_adapter_slots
    }

    pub fn num_routes(self) -> usize {
        self.num_routes
    }

    pub fn num_pairs(self) -> usize {
        self.num_pairs
    }

    pub fn block_size(self) -> usize {
        self.block_size
    }

    pub fn max_padded_routes(self) -> usize {
        self.max_padded_routes
    }

    pub fn max_blocks(self) -> usize {
        self.max_blocks
    }

    pub fn hidden_elements(self, num_slices: usize, max_rank: usize) -> Result<usize> {
        self.num_routes
            .checked_mul(num_slices)
            .and_then(|elements| elements.checked_mul(max_rank))
            .ok_or_else(|| candle_core::Error::msg("routed LoRA scratch size overflow"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedLoraProjectionLayout {
    input_features: usize,
    output_features: usize,
    output_row_stride: usize,
    output_slice_stride: usize,
    num_slices: usize,
    max_rank: usize,
    input_mode: RoutedLoraInputMode,
}

impl RoutedLoraProjectionLayout {
    pub fn new(
        input_features: usize,
        output_features: usize,
        output_row_stride: usize,
        output_slice_stride: usize,
        num_slices: usize,
        max_rank: usize,
        input_mode: RoutedLoraInputMode,
    ) -> Result<Self> {
        if input_features == 0
            || output_features == 0
            || num_slices == 0
            || max_rank == 0
            || max_rank > ROUTED_LORA_MAX_RANK
        {
            candle_core::bail!("invalid routed LoRA projection dimensions");
        }
        let required_row = output_slice_stride
            .checked_mul(num_slices - 1)
            .and_then(|offset| offset.checked_add(output_features))
            .ok_or_else(|| candle_core::Error::msg("routed LoRA output stride overflow"))?;
        if output_row_stride < required_row {
            candle_core::bail!(
                "routed LoRA output row stride {output_row_stride} is smaller than {required_row}"
            );
        }
        for (name, value) in [
            ("input_features", input_features),
            ("output_features", output_features),
            ("output_row_stride", output_row_stride),
            ("output_slice_stride", output_slice_stride),
            ("num_slices", num_slices),
            ("max_rank", max_rank),
        ] {
            if value > i32::MAX as usize {
                candle_core::bail!("routed LoRA {name} exceeds the CUDA ABI limit");
            }
        }
        Ok(Self {
            input_features,
            output_features,
            output_row_stride,
            output_slice_stride,
            num_slices,
            max_rank,
            input_mode,
        })
    }

    pub fn input_features(self) -> usize {
        self.input_features
    }

    pub fn output_features(self) -> usize {
        self.output_features
    }

    pub fn output_row_stride(self) -> usize {
        self.output_row_stride
    }

    pub fn output_slice_stride(self) -> usize {
        self.output_slice_stride
    }

    pub fn num_slices(self) -> usize {
        self.num_slices
    }

    pub fn max_rank(self) -> usize {
        self.max_rank
    }

    pub fn input_mode(self) -> RoutedLoraInputMode {
        self.input_mode
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct RoutedLoraAdapterWeight {
    pub a: u64,
    pub b: u64,
    pub scales: u64,
    pub rank: u32,
    pub rank_stride: u32,
    pub scale: f32,
    pub flags: u32,
}

impl RoutedLoraAdapterWeight {
    pub const fn empty() -> Self {
        Self {
            a: 0,
            b: 0,
            scales: 0,
            rank: 0,
            rank_stride: 0,
            scale: 0.0,
            flags: 0,
        }
    }

    pub fn validate(self) -> Result<()> {
        if self.rank == 0 {
            if self.a == 0 && self.b == 0 {
                return Ok(());
            }
            candle_core::bail!("disabled routed LoRA descriptors must have null A and B pointers");
        }
        if self.a == 0 || self.b == 0 {
            candle_core::bail!("active routed LoRA descriptors require A and B pointers");
        }
        if self.rank > self.rank_stride || self.rank as usize > ROUTED_LORA_MAX_RANK {
            candle_core::bail!("invalid routed LoRA rank or rank stride");
        }
        if self.scales == 0 && !self.scale.is_finite() {
            candle_core::bail!("routed LoRA scalar scale must be finite");
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
unsafe impl candle_core::cuda::cudarc::driver::DeviceRepr for RoutedLoraAdapterWeight {}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::{
        cuda::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut},
        CudaDevice,
    };

    #[cfg(not(feature = "dkr-static-closure-probe"))]
    use super::super::moe_cuda_ffi;

    pub struct RoutedLoraCudaWeightTable {
        device: CudaDevice,
        descriptors: CudaSlice<RoutedLoraAdapterWeight>,
        num_slices: usize,
        num_adapter_slots: usize,
        max_rank: usize,
        max_rank_by_slice: Vec<usize>,
        max_rank_stride_by_slice: Vec<usize>,
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        sm80_or_newer: bool,
        sm_count: usize,
        #[cfg(feature = "dkr-static-closure-probe")]
        host_descriptors: Vec<RoutedLoraAdapterWeight>,
        #[cfg(feature = "dkr-static-closure-probe")]
        retained_weights: Vec<candle_core::Tensor>,
        #[cfg(feature = "dkr-static-closure-probe")]
        dummy_u32: CudaSlice<u32>,
        #[cfg(feature = "dkr-static-closure-probe")]
        dummy_f32: CudaSlice<f32>,
    }

    impl RoutedLoraCudaWeightTable {
        pub fn new(
            device: &CudaDevice,
            descriptors: &[RoutedLoraAdapterWeight],
            num_slices: usize,
            num_adapter_slots: usize,
        ) -> Result<Self> {
            if num_slices == 0
                || num_adapter_slots == 0
                || num_slices.checked_mul(num_adapter_slots) != Some(descriptors.len())
            {
                candle_core::bail!("routed LoRA descriptor table shape mismatch");
            }
            for descriptor in descriptors {
                descriptor.validate()?;
            }
            let max_rank = descriptors
                .iter()
                .map(|descriptor| descriptor.rank as usize)
                .max()
                .unwrap_or(0);
            let max_rank_by_slice = descriptors
                .chunks_exact(num_adapter_slots)
                .map(|slice| {
                    slice
                        .iter()
                        .map(|descriptor| descriptor.rank as usize)
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            let max_rank_stride_by_slice = descriptors
                .chunks_exact(num_adapter_slots)
                .map(|slice| {
                    slice
                        .iter()
                        .map(|descriptor| descriptor.rank_stride as usize)
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            #[cfg(feature = "dkr-static-closure-probe")]
            if descriptors
                .len()
                .checked_mul(40)
                .is_none_or(|n| n > mistralrs_kernel_runtime::universal::MAX_TENSOR_BYTES)
            {
                candle_core::bail!("routed LoRA descriptor table budget")
            }
            let info = crate::cuda_device::cuda_device_info(device);
            let mut table = unsafe { device.alloc::<RoutedLoraAdapterWeight>(descriptors.len())? };
            device.memcpy_htod(descriptors, &mut table)?;
            Ok(Self {
                device: device.clone(),
                descriptors: table,
                num_slices,
                num_adapter_slots,
                max_rank,
                max_rank_by_slice,
                max_rank_stride_by_slice,
                #[cfg(not(feature = "dkr-static-closure-probe"))]
                sm80_or_newer: info.has_bf16_mma(),
                sm_count: info.sms,
                #[cfg(feature = "dkr-static-closure-probe")]
                host_descriptors: descriptors.to_vec(),
                #[cfg(feature = "dkr-static-closure-probe")]
                retained_weights: Vec::new(),
                #[cfg(feature = "dkr-static-closure-probe")]
                dummy_u32: device.alloc_zeros::<u32>(1)?,
                #[cfg(feature = "dkr-static-closure-probe")]
                dummy_f32: device.alloc_zeros::<f32>(1)?,
            })
        }

        pub fn update(&mut self, descriptors: &[RoutedLoraAdapterWeight]) -> Result<()> {
            #[cfg(feature = "dkr-static-closure-probe")]
            if !self.retained_weights.is_empty() {
                candle_core::bail!("owned routed LoRA descriptor table is immutable")
            }
            if self.num_slices.checked_mul(self.num_adapter_slots) != Some(descriptors.len()) {
                candle_core::bail!("routed LoRA descriptor table shape mismatch");
            }
            for descriptor in descriptors {
                descriptor.validate()?;
            }
            self.device
                .memcpy_htod(descriptors, &mut self.descriptors)?;
            #[cfg(feature = "dkr-static-closure-probe")]
            {
                self.host_descriptors = descriptors.to_vec();
            }
            self.max_rank = descriptors
                .iter()
                .map(|descriptor| descriptor.rank as usize)
                .max()
                .unwrap_or(0);
            self.max_rank_by_slice = descriptors
                .chunks_exact(self.num_adapter_slots)
                .map(|slice| {
                    slice
                        .iter()
                        .map(|descriptor| descriptor.rank as usize)
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            self.max_rank_stride_by_slice = descriptors
                .chunks_exact(self.num_adapter_slots)
                .map(|slice| {
                    slice
                        .iter()
                        .map(|descriptor| descriptor.rank_stride as usize)
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            Ok(())
        }

        #[cfg(feature = "dkr-static-closure-probe")]
        pub(crate) fn retain_weights(&mut self, weights: Vec<candle_core::Tensor>) {
            self.retained_weights = weights;
        }

        #[cfg(feature = "dkr-static-closure-probe")]
        pub(crate) fn matches_stream(&self, device: &CudaDevice) -> bool {
            let a = self.device.cuda_stream();
            let b = device.cuda_stream();
            a.context().cu_ctx() == b.context().cu_ctx() && a.cu_stream() == b.cu_stream()
        }

        pub fn num_slices(&self) -> usize {
            self.num_slices
        }

        pub fn num_adapter_slots(&self) -> usize {
            self.num_adapter_slots
        }

        pub fn descriptors(&self) -> &CudaSlice<RoutedLoraAdapterWeight> {
            &self.descriptors
        }

        pub fn max_rank(&self) -> usize {
            self.max_rank
        }

        pub(crate) fn validate_projection_rank(
            &self,
            weight_slice_offset: usize,
            num_slices: usize,
            projection_max_rank: usize,
        ) -> Result<()> {
            validate_selected_descriptor_rank(
                &self.max_rank_by_slice,
                weight_slice_offset,
                num_slices,
                projection_max_rank,
            )
        }

        pub fn max_rank_stride_in_range(
            &self,
            weight_slice_offset: usize,
            num_slices: usize,
        ) -> Option<usize> {
            let end = weight_slice_offset.checked_add(num_slices)?;
            self.max_rank_stride_by_slice
                .get(weight_slice_offset..end)?
                .iter()
                .copied()
                .max()
        }

        #[cfg(not(feature = "dkr-static-closure-probe"))]
        pub fn supports_wmma(&self, projection: RoutedLoraProjectionLayout) -> bool {
            self.sm80_or_newer && projection.max_rank() <= ROUTED_LORA_WMMA_RANK_CAP
        }

        fn direct_output_splits(
            &self,
            metadata: RoutedLoraMetadataLayout,
            projection: RoutedLoraProjectionLayout,
        ) -> usize {
            if prefer_small_batch_direct(metadata, projection.max_rank()) {
                return direct_small_batch_output_splits(self.sm_count, metadata, projection);
            }
            direct_recompute_output_splits(self.sm_count, metadata, projection)
        }

        fn wmma_output_splits(
            &self,
            metadata: RoutedLoraMetadataLayout,
            projection: RoutedLoraProjectionLayout,
        ) -> usize {
            grouped_wmma_output_splits(self.sm_count, metadata, projection)
        }
    }

    pub struct RoutedLoraCudaMetadata {
        device: CudaDevice,
        layout: RoutedLoraMetadataLayout,
        route_pair_ids: CudaSlice<u32>,
        pair_counts: CudaSlice<u32>,
        pair_offsets: CudaSlice<u32>,
        pair_cursors: CudaSlice<u32>,
        sorted_route_ids: CudaSlice<u32>,
        block_pair_ids: CudaSlice<u32>,
        num_active_routes: CudaSlice<u32>,
        num_padded_routes: CudaSlice<u32>,
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        scan_workspace: CudaSlice<u8>,
        #[cfg(feature = "dkr-static-closure-probe")]
        tile_sums: CudaSlice<u32>,
        #[cfg(feature = "dkr-static-closure-probe")]
        ready: bool,
    }

    impl RoutedLoraCudaMetadata {
        pub fn new(device: &CudaDevice, layout: RoutedLoraMetadataLayout) -> Result<Self> {
            #[cfg(feature = "dkr-static-closure-probe")]
            let tiles = typed_metadata_workspace(layout)?;
            #[cfg(not(feature = "dkr-static-closure-probe"))]
            let scan_workspace_bytes = unsafe {
                moe_cuda_ffi::routed_lora_metadata_workspace_size(
                    layout.num_experts() as i32,
                    layout.num_adapter_slots() as i32,
                )
            };
            #[cfg(not(feature = "dkr-static-closure-probe"))]
            if scan_workspace_bytes == 0 {
                candle_core::bail!("failed to size routed LoRA metadata scan workspace");
            }
            Ok(Self {
                device: device.clone(),
                layout,
                route_pair_ids: unsafe { device.alloc::<u32>(layout.num_routes())? },
                pair_counts: unsafe { device.alloc::<u32>(layout.num_pairs())? },
                pair_offsets: unsafe { device.alloc::<u32>(layout.num_pairs() + 1)? },
                pair_cursors: unsafe { device.alloc::<u32>(layout.num_pairs())? },
                sorted_route_ids: unsafe { device.alloc::<u32>(layout.max_padded_routes())? },
                block_pair_ids: unsafe { device.alloc::<u32>(layout.max_blocks())? },
                num_active_routes: unsafe { device.alloc::<u32>(1)? },
                num_padded_routes: unsafe { device.alloc::<u32>(1)? },
                #[cfg(not(feature = "dkr-static-closure-probe"))]
                scan_workspace: unsafe { device.alloc::<u8>(scan_workspace_bytes)? },
                #[cfg(feature = "dkr-static-closure-probe")]
                tile_sums: unsafe { device.alloc::<u32>(tiles)? },
                #[cfg(feature = "dkr-static-closure-probe")]
                ready: false,
            })
        }

        pub fn layout(&self) -> RoutedLoraMetadataLayout {
            self.layout
        }

        pub fn sorted_route_ids(&self) -> &CudaSlice<u32> {
            &self.sorted_route_ids
        }

        pub fn block_pair_ids(&self) -> &CudaSlice<u32> {
            &self.block_pair_ids
        }

        pub fn route_pair_ids(&self) -> &CudaSlice<u32> {
            &self.route_pair_ids
        }

        pub fn pair_counts(&self) -> &CudaSlice<u32> {
            &self.pair_counts
        }

        pub fn pair_offsets(&self) -> &CudaSlice<u32> {
            &self.pair_offsets
        }

        pub fn num_active_routes(&self) -> &CudaSlice<u32> {
            &self.num_active_routes
        }

        pub fn num_padded_routes(&self) -> &CudaSlice<u32> {
            &self.num_padded_routes
        }

        /// Builds pair-sorted metadata on the current CUDA stream.
        ///
        /// # Safety
        /// `token_adapter_slots` and `topk_expert_ids` must be valid device pointers for this
        /// metadata shape and remain alive until the launch completes.
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        pub unsafe fn build(
            &mut self,
            token_adapter_slots: u64,
            topk_expert_ids: u64,
        ) -> Result<()> {
            let stream = self.device.cuda_stream();
            let (route_pair_ids, _route_pair_ids_guard) =
                self.route_pair_ids.device_ptr_mut(&stream);
            let (pair_counts, _pair_counts_guard) = self.pair_counts.device_ptr_mut(&stream);
            let (pair_offsets, _pair_offsets_guard) = self.pair_offsets.device_ptr_mut(&stream);
            let (pair_cursors, _pair_cursors_guard) = self.pair_cursors.device_ptr_mut(&stream);
            let (sorted_route_ids, _sorted_route_ids_guard) =
                self.sorted_route_ids.device_ptr_mut(&stream);
            let (block_pair_ids, _block_pair_ids_guard) =
                self.block_pair_ids.device_ptr_mut(&stream);
            let (num_active_routes, _num_active_routes_guard) =
                self.num_active_routes.device_ptr_mut(&stream);
            let (num_padded_routes, _num_padded_routes_guard) =
                self.num_padded_routes.device_ptr_mut(&stream);
            let scan_workspace_bytes = self.scan_workspace.len();
            let (scan_workspace, _scan_workspace_guard) =
                self.scan_workspace.device_ptr_mut(&stream);
            let status = moe_cuda_ffi::launch_routed_lora_build_metadata(
                token_adapter_slots as *const u32,
                topk_expert_ids as *const u32,
                route_pair_ids as *mut u32,
                pair_counts as *mut u32,
                pair_offsets as *mut u32,
                pair_cursors as *mut u32,
                sorted_route_ids as *mut u32,
                block_pair_ids as *mut u32,
                num_active_routes as *mut u32,
                num_padded_routes as *mut u32,
                self.layout.num_tokens() as i32,
                self.layout.top_k() as i32,
                self.layout.num_experts() as i32,
                self.layout.num_adapter_slots() as i32,
                self.layout.block_size() as i32,
                self.layout.max_padded_routes() as i32,
                self.layout.max_blocks() as i32,
                scan_workspace as *mut core::ffi::c_void,
                scan_workspace_bytes,
                stream.cu_stream(),
            );
            check_status(status, "metadata build")
        }
    }

    // Typed metadata uses one U32 per 256 pair counts. All owned buffers
    // and borrowed input spans are included in the conservative admission budget.
    #[cfg(feature = "dkr-static-closure-probe")]
    fn typed_metadata_workspace(l: RoutedLoraMetadataLayout) -> Result<usize> {
        use mistralrs_kernel_runtime::universal::MAX_TENSOR_BYTES;
        let tiles = l.num_pairs().div_ceil(256);
        let words = [
            l.num_tokens(),
            l.num_routes(),
            l.num_routes(),
            l.num_pairs(),
            l.num_pairs()
                .checked_add(1)
                .ok_or_else(|| candle_core::Error::msg("metadata offset overflow"))?,
            l.num_pairs(),
            l.max_padded_routes(),
            l.max_blocks(),
            2,
            tiles,
        ]
        .into_iter()
        .try_fold(0usize, |a, b| a.checked_add(b))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| candle_core::Error::msg("metadata workspace byte overflow"))?;
        if words > MAX_TENSOR_BYTES || l.block_size() != 16 {
            candle_core::bail!("routed metadata aggregate tensor budget or block size")
        }
        Ok(tiles)
    }

    #[cfg(feature = "dkr-static-closure-probe")]
    mod typed_metadata {
        use super::*;
        use crate::dkr_cuda::{catalog, LaunchPlanCache};
        use candle_core::{cuda::cudarc::driver::PushKernelArg, Device};
        use mistralrs_kernel_runtime::{
            universal::{Access, Argument, ElementType, LaunchRequest, Parameter},
            universal_cuda::PrevalidatedLaunchPlan,
        };
        use std::cell::RefCell;
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Key {
            op: &'static str,
            layout: RoutedLoraMetadataLayout,
            grid: u32,
            context: usize,
            stream: usize,
        }
        thread_local! {static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());}
        pub(super) type View = (&'static str, Access, usize, u64);
        fn err(e: impl std::fmt::Display) -> candle_core::Error {
            candle_core::Error::msg(e.to_string())
        }
        // Raw external inputs are still governed by the public unsafe build
        // contract. Checked spans here do not establish allocation provenance.
        pub(super) fn span(p: u64, n: usize) -> Result<()> {
            let bytes = n
                .checked_mul(4)
                .ok_or_else(|| err("metadata byte span overflow"))?;
            if p == 0 || p % 4 != 0 || n == 0 || p.checked_add(bytes as u64).is_none() {
                candle_core::bail!("routed metadata pointer/span mismatch")
            }
            Ok(())
        }
        pub(super) unsafe fn launch(
            device: &CudaDevice,
            layout: RoutedLoraMetadataLayout,
            op: &'static str,
            grid: usize,
            views: &[View],
            scalars: &[(&'static str, u32)],
        ) -> Result<()> {
            let grid = u32::try_from(grid).map_err(err)?;
            if grid == 0 || grid > i32::MAX as u32 {
                candle_core::bail!("routed metadata invalid grid")
            }
            for &(_, _, n, p) in views {
                span(p, n)?;
            }
            let stream = device.cuda_stream();
            stream.context().bind_to_thread().map_err(err)?;
            let dev = Device::Cuda(device.clone());
            let key = Key {
                op,
                layout,
                grid,
                context: stream.context().cu_ctx() as usize,
                stream: stream.cu_stream() as usize,
            };
            PLANS.with(|cache| {
                cache.borrow_mut().with_plan(
                    key,
                    &dev,
                    || {
                        let mut params = Vec::new();
                        let mut args = Vec::new();
                        for &(name, access, n, _) in views {
                            let repr = Some(format!("routed_lora_{name}.v1"));
                            params.push(Parameter::Tensor {
                                name: name.into(),
                                dtype: ElementType::U32,
                                rank: 1,
                                access,
                                representation: repr.clone(),
                            });
                            args.push(Argument::Tensor {
                                dtype: ElementType::U32,
                                shape: vec![n],
                                contiguous: true,
                                start_offset: 0,
                                representation: repr,
                            });
                        }
                        for &(name, _) in scalars {
                            params.push(Parameter::Scalar {
                                name: name.into(),
                                dtype: ElementType::U32,
                            });
                            args.push(Argument::Scalar {
                                dtype: ElementType::U32,
                            });
                        }
                        let entry = format!("dkr_routed_metadata_{op}_u32");
                        let mut request = LaunchRequest {
                            operation: format!("quant.routed_metadata.{op}.u32.v1"),
                            cc: 0,
                            args,
                            grid: [grid, 1, 1],
                            max_dynamic_shared_mem_bytes: 0,
                        };
                        let p = catalog()?
                            .prepare_for_device(&mut request, &dev)
                            .map_err(err)?;
                        if p.manifest.entry != entry
                            || p.manifest.implementation_id != format!("cuda.{entry}.v1")
                            || p.manifest.arguments != params
                            || p.manifest.block != [256, 1, 1]
                            || p.manifest.shared_mem_bytes != 0
                        {
                            candle_core::bail!("routed metadata exact ABI mismatch")
                        }
                        unsafe { p.prevalidate_launch_with_default_shared(&request, &dev, 0) }
                            .map_err(err)
                    },
                    |plan| {
                        unsafe {
                            plan.with_prevalidated_launch(|func, cfg| {
                                let mut b = stream.launch_builder(func);
                                for (_, _, _, p) in views {
                                    b.arg(p);
                                }
                                for (_, v) in scalars {
                                    b.arg(v);
                                }
                                b.launch(cfg)?;
                                Ok(())
                            })
                        }
                        .map_err(err)
                    },
                )
            })
        }
    }

    #[cfg(feature = "dkr-static-closure-probe")]
    impl RoutedLoraCudaMetadata {
        /// Build on the allocation's stream, preserving the legacy metadata ABI.
        ///
        /// # Safety
        /// Both external inputs must be valid, initialized U32 device spans
        /// (num_tokens and num_routes), disjoint from all owned metadata,
        /// on the same context and ordered on this stream. The caller must
        /// retain them until completion. A failed build must not be consumed.
        pub unsafe fn build(
            &mut self,
            token_adapter_slots: u64,
            topk_expert_ids: u64,
        ) -> Result<()> {
            use candle_core::cuda::cudarc::driver::DeviceSlice;
            use mistralrs_kernel_runtime::universal::Access::{Read, ReadWrite, Write};
            self.ready = false;
            let l = self.layout;
            let tiles = typed_metadata_workspace(l)?;
            let stream = self.device.cuda_stream();
            stream
                .context()
                .bind_to_thread()
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            typed_metadata::span(token_adapter_slots, l.num_tokens())?;
            typed_metadata::span(topk_expert_ids, l.num_routes())?;
            // Hold exclusive pointer guards through all six ordered launches.
            macro_rules! ptr {
                ($field:ident,$n:expr,$p:ident,$guard:ident) => {
                    if self.$field.len() != $n
                        || self.$field.stream().context().cu_ctx() != stream.context().cu_ctx()
                        || self.$field.stream().cu_stream() != stream.cu_stream()
                    {
                        candle_core::bail!(
                            "routed metadata allocation span/context/stream mismatch"
                        )
                    }
                    let ($p, $guard) = self.$field.device_ptr_mut(&stream);
                };
            }
            ptr!(route_pair_ids, l.num_routes(), rp, _rp);
            ptr!(pair_counts, l.num_pairs(), pc, _pc);
            ptr!(pair_offsets, l.num_pairs() + 1, po, _po);
            ptr!(pair_cursors, l.num_pairs(), cu, _cu);
            ptr!(sorted_route_ids, l.max_padded_routes(), sr, _sr);
            ptr!(block_pair_ids, l.max_blocks(), bp, _bp);
            ptr!(num_active_routes, 1, ac, _ac);
            ptr!(num_padded_routes, 1, pd, _pd);
            ptr!(tile_sums, tiles, ts, _ts);
            let (r, p, z, b) = (
                l.num_routes(),
                l.num_pairs(),
                l.max_padded_routes(),
                l.max_blocks(),
            );
            macro_rules! run {
                ($op:literal,$grid:expr,$views:expr,$scalars:expr) => {
                    unsafe {
                        typed_metadata::launch(&self.device, l, $op, $grid, $views, $scalars)
                    }?
                };
            }
            run!(
                "reset",
                p.max(z).max(b).div_ceil(256),
                &[
                    ("pair_counts", Write, p, pc),
                    ("sorted_route_ids", Write, z, sr),
                    ("block_pair_ids", Write, b, bp),
                    ("num_active_routes", Write, 1, ac),
                    ("num_padded_routes", Write, 1, pd)
                ],
                &[
                    ("pairs", p as u32),
                    ("padded", z as u32),
                    ("blocks", b as u32)
                ]
            );
            run!(
                "count",
                r.div_ceil(256),
                &[
                    (
                        "token_adapter_slots",
                        Read,
                        l.num_tokens(),
                        token_adapter_slots
                    ),
                    ("topk_expert_ids", Read, r, topk_expert_ids),
                    ("route_pair_ids", Write, r, rp),
                    ("pair_counts", ReadWrite, p, pc),
                    ("num_active_routes", ReadWrite, 1, ac)
                ],
                &[
                    ("routes", r as u32),
                    ("top_k", l.top_k() as u32),
                    ("experts", l.num_experts() as u32),
                    ("slots", l.num_adapter_slots() as u32)
                ]
            );
            run!(
                "scan_tiles",
                tiles,
                &[
                    ("pair_counts", Read, p, pc),
                    ("pair_offsets", Write, p, po),
                    ("tile_sums", Write, tiles, ts)
                ],
                &[("pairs", p as u32)]
            );
            run!(
                "scan_sums",
                1,
                &[("tile_sums", ReadWrite, tiles, ts)],
                &[("tiles", tiles as u32)]
            );
            run!(
                "finalize",
                tiles,
                &[
                    ("pair_counts", Read, p, pc),
                    ("tile_sums", Read, tiles, ts),
                    ("pair_offsets", ReadWrite, p + 1, po),
                    ("pair_cursors", Write, p, cu),
                    ("block_pair_ids", ReadWrite, b, bp),
                    ("num_padded_routes", Write, 1, pd)
                ],
                &[("pairs", p as u32), ("blocks", b as u32)]
            );
            run!(
                "scatter",
                r.div_ceil(256),
                &[
                    ("route_pair_ids", Read, r, rp),
                    ("pair_offsets", Read, p + 1, po),
                    ("pair_cursors", ReadWrite, p, cu),
                    ("sorted_route_ids", ReadWrite, z, sr)
                ],
                &[("routes", r as u32), ("padded", z as u32)]
            );
            self.ready = true;
            Ok(())
        }
    }

    #[cfg(all(test, feature = "dkr-static-closure-probe"))]
    #[test]
    fn typed_metadata_rebuild_and_scan_boundary() -> Result<()> {
        use candle_core::Device;
        let dev = Device::new_cuda_with_stream(0)?;
        let device = dev.as_cuda_device()?;
        let l = RoutedLoraMetadataLayout::new(37, 3, 257, 2)?;
        assert_eq!(typed_metadata_workspace(l)?, 3);
        let mut metadata = RoutedLoraCudaMetadata::new(device, l)?;
        let stream = device.cuda_stream();
        for empty in [false, true] {
            let slots = (0..37)
                .map(|i| {
                    if empty || i % 5 == 0 {
                        u32::MAX
                    } else {
                        (i % 2) as u32
                    }
                })
                .collect::<Vec<_>>();
            let experts = (0..111)
                .map(|i| {
                    if i % 7 == 0 {
                        u32::MAX
                    } else {
                        (i * 31 % 257) as u32
                    }
                })
                .collect::<Vec<_>>();
            let mut s = unsafe { device.alloc::<u32>(slots.len())? };
            let mut e = unsafe { device.alloc::<u32>(experts.len())? };
            device.memcpy_htod(&slots, &mut s)?;
            device.memcpy_htod(&experts, &mut e)?;
            let (sp, _sg) = s.device_ptr(&stream);
            let (ep, _eg) = e.device_ptr(&stream);
            unsafe {
                metadata.build(sp, ep)?;
            }
            let ids = stream
                .clone_dtoh(metadata.route_pair_ids())
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            let counts = stream
                .clone_dtoh(metadata.pair_counts())
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            let offsets = stream
                .clone_dtoh(metadata.pair_offsets())
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            let sorted = stream
                .clone_dtoh(metadata.sorted_route_ids())
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            let blocks = stream
                .clone_dtoh(metadata.block_pair_ids())
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            let mut expected = vec![Vec::<u32>::new(); 514];
            for i in 0..111 {
                let slot = slots[i / 3];
                let expert = experts[i];
                let pair = if slot < 2 && expert < 257 {
                    slot * 257 + expert
                } else {
                    u32::MAX
                };
                assert_eq!(ids[i], pair);
                if pair != u32::MAX {
                    expected[pair as usize].push(i as u32);
                }
            }
            let mut offset = 0usize;
            for (p, group) in expected.iter().enumerate() {
                assert_eq!(counts[p] as usize, group.len());
                assert_eq!(offsets[p] as usize, offset);
                let mut got = sorted[offset..offset + group.len()].to_vec();
                got.sort_unstable();
                assert_eq!(&got, group);
                let end = offset + group.len().div_ceil(16) * 16;
                assert!(sorted[offset + group.len()..end]
                    .iter()
                    .all(|&x| x == u32::MAX));
                assert!(blocks[offset / 16..end / 16].iter().all(|&x| x == p as u32));
                offset = end;
            }
            assert_eq!(offsets[514] as usize, offset);
            assert!(sorted[offset..].iter().all(|&x| x == u32::MAX));
            assert!(blocks[offset / 16..].iter().all(|&x| x == u32::MAX));
            assert_eq!(
                stream
                    .clone_dtoh(metadata.num_padded_routes())
                    .map_err(|e| candle_core::Error::msg(e.to_string()))?[0]
                    as usize,
                offset
            );
            assert_eq!(
                stream
                    .clone_dtoh(metadata.num_active_routes())
                    .map_err(|e| candle_core::Error::msg(e.to_string()))?[0]
                    as usize,
                expected.iter().map(Vec::len).sum::<usize>()
            );
        }
        Ok(())
    }

    #[derive(Clone, Copy, Debug)]
    pub struct RoutedLoraDirectLaunch {
        pub input: u64,
        pub output: u64,
        pub token_adapter_slots: u64,
        pub topk_expert_ids: u64,
        pub route_input_rows: u64,
        pub route_output_rows: u64,
        pub route_output_scales: u64,
        pub dtype: DType,
        pub metadata: RoutedLoraMetadataLayout,
        pub projection: RoutedLoraProjectionLayout,
        pub weight_slice_offset: usize,
        pub output_splits: Option<usize>,
        /// Elements between consecutive output columns of a slice; 2 writes interleaved gate/up in place.
        pub output_column_stride: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct RoutedLoraGroupedLaunch {
        pub input: u64,
        pub hidden: u64,
        pub output: u64,
        pub route_input_rows: u64,
        pub route_output_rows: u64,
        pub route_output_scales: u64,
        pub dtype: DType,
        pub projection: RoutedLoraProjectionLayout,
        pub weight_slice_offset: usize,
    }

    #[cfg(feature = "dkr-static-closure-probe")]
    mod typed_simt {
        use super::*;
        use crate::dkr_cuda::{catalog, LaunchPlanCache};
        use candle_core::{cuda::cudarc::driver::PushKernelArg, Device};
        use mistralrs_kernel_runtime::{
            universal::{
                Access, Argument, ElementType, LaunchRequest, Parameter, MAX_TENSOR_BYTES,
            },
            universal_cuda::PrevalidatedLaunchPlan,
        };
        use std::cell::RefCell;
        use Access::{Read, ReadWrite, Write};
        #[derive(Clone, PartialEq, Eq)]
        struct Key {
            op: &'static str,
            dt: ElementType,
            grid: [u32; 3],
            shared: u32,
            context: usize,
            stream: usize,
            lengths: Vec<usize>,
        }
        thread_local! {static PLANS:RefCell<LaunchPlanCache<Key,PrevalidatedLaunchPlan>>=RefCell::new(LaunchPlanCache::new());}
        type View = (&'static str, ElementType, Access, usize, u64);
        fn err(e: impl std::fmt::Display) -> candle_core::Error {
            candle_core::Error::msg(e.to_string())
        }
        fn mul(a: usize, b: usize) -> Result<usize> {
            a.checked_mul(b)
                .ok_or_else(|| err("routed SIMT span overflow"))
        }
        fn add(a: usize, b: usize) -> Result<usize> {
            a.checked_add(b)
                .ok_or_else(|| err("routed SIMT span overflow"))
        }
        fn dim(n: usize) -> Result<u32> {
            if n > i32::MAX as usize {
                candle_core::bail!("routed SIMT signed dimension overflow")
            }
            Ok(n as u32)
        }
        fn dtype(d: DType) -> Result<(ElementType, &'static str)> {
            match d {
                DType::F32 => Ok((ElementType::F32, "f32")),
                DType::F16 => Ok((ElementType::F16, "f16")),
                DType::BF16 => Ok((ElementType::Bf16, "bf16")),
                _ => candle_core::bail!("routed SIMT dtype"),
            }
        }
        fn repr(name: &str) -> Option<String> {
            match name {
                "input" | "output" => None,
                "weights" => Some("routed_lora_adapter_descriptor_40b.v1".into()),
                _ => Some(format!("routed_lora_{name}.v1")),
            }
        }
        fn span(p: u64, n: usize, dt: ElementType, alignment: usize) -> Result<usize> {
            let bytes = mul(n, dt.size_bytes())?;
            if p == 0
                || n == 0
                || p % alignment as u64 != 0
                || p.checked_add(bytes as u64).is_none()
                || bytes > MAX_TENSOR_BYTES
            {
                candle_core::bail!("routed SIMT invalid pointer/span")
            }
            Ok(bytes)
        }
        // External raw pointers still follow the public unsafe contract.
        // Plans contain no device pointer values.
        unsafe fn run(
            device: &CudaDevice,
            op: &'static str,
            dt: ElementType,
            tag: &str,
            grid: [u32; 3],
            shared: u32,
            views: &[View],
            scalars: &[(&'static str, u32)],
        ) -> Result<()> {
            if grid[0] == 0
                || grid[0] > i32::MAX as u32
                || grid[1] == 0
                || grid[1] > 65535
                || grid[2] == 0
                || grid[2] > 65535
            {
                candle_core::bail!("routed SIMT grid bounds")
            }
            let mut total = 0usize;
            for &(name, ty, _, n, p) in views {
                total = add(
                    total,
                    span(
                        p,
                        n,
                        ty,
                        if name == "weights" {
                            8
                        } else {
                            ty.size_bytes()
                        },
                    )?,
                )?;
            }
            if total > MAX_TENSOR_BYTES {
                candle_core::bail!("routed SIMT aggregate tensor budget")
            }
            let stream = device.cuda_stream();
            stream.context().bind_to_thread().map_err(err)?;
            let dev = Device::Cuda(device.clone());
            let key = Key {
                op,
                dt,
                grid,
                shared,
                context: stream.context().cu_ctx() as usize,
                stream: stream.cu_stream() as usize,
                lengths: views.iter().map(|x| x.3).collect(),
            };
            PLANS.with(|cache| {
                cache.borrow_mut().with_plan(
                    key,
                    &dev,
                    || {
                        let mut params = Vec::new();
                        let mut args = Vec::new();
                        for &(name, ty, access, n, _) in views {
                            let representation = repr(name);
                            params.push(Parameter::Tensor {
                                name: name.into(),
                                dtype: ty,
                                rank: 1,
                                access,
                                representation: representation.clone(),
                            });
                            args.push(Argument::Tensor {
                                dtype: ty,
                                shape: vec![n],
                                contiguous: true,
                                start_offset: 0,
                                representation,
                            });
                        }
                        for &(name, _) in scalars {
                            params.push(Parameter::Scalar {
                                name: name.into(),
                                dtype: ElementType::U32,
                            });
                            args.push(Argument::Scalar {
                                dtype: ElementType::U32,
                            });
                        }
                        let (family, entry_op, ceiling) = match op {
                            "grouped_wmma" => ("routed_wmma", "grouped", 16384),
                            "direct" => ("routed_simt", op, 2048),
                            _ => ("routed_simt", op, 0),
                        };
                        let entry = format!("dkr_{family}_{entry_op}_{tag}");
                        let mut request = LaunchRequest {
                            operation: format!("quant.{family}.{entry_op}.{tag}.v1"),
                            cc: 0,
                            args,
                            grid,
                            max_dynamic_shared_mem_bytes: ceiling,
                        };
                        let p = catalog()?
                            .prepare_for_device(&mut request, &dev)
                            .map_err(err)?;
                        if p.manifest.entry != entry
                            || p.manifest.implementation_id != format!("cuda.{entry}.v1")
                            || p.manifest.arguments != params
                            || p.manifest.block != [256, 1, 1]
                            || p.manifest.shared_mem_bytes != ceiling
                        {
                            candle_core::bail!("routed SIMT exact ABI mismatch")
                        }
                        unsafe { p.prevalidate_launch_with_default_shared(&request, &dev, shared) }
                            .map_err(err)
                    },
                    |plan| {
                        unsafe {
                            plan.with_prevalidated_launch(|func, cfg| {
                                let mut b = stream.launch_builder(func);
                                for (_, _, _, _, p) in views {
                                    b.arg(p);
                                }
                                for (_, v) in scalars {
                                    b.arg(v);
                                }
                                b.launch(cfg)?;
                                Ok(())
                            })
                        }
                        .map_err(err)
                    },
                )
            })
        }
        fn opt(name: &'static str, ty: ElementType, p: u64, n: usize, dummy: u64) -> View {
            (
                name,
                ty,
                Read,
                if p == 0 { 1 } else { n },
                if p == 0 { dummy } else { p },
            )
        }
        fn presence(slots: u64, ir: u64, orr: u64, sc: u64) -> u32 {
            u32::from(slots != 0)
                | u32::from(ir != 0) * 2
                | u32::from(orr != 0) * 4
                | u32::from(sc != 0) * 8
        }
        fn spans(
            w: &RoutedLoraCudaWeightTable,
            l: RoutedLoraMetadataLayout,
            p: RoutedLoraProjectionLayout,
            offset: usize,
            dt: ElementType,
            ir: u64,
        ) -> Result<(usize, usize, usize, usize)> {
            if p.num_slices() > 1 && p.output_slice_stride() < p.output_features() {
                candle_core::bail!("routed SIMT overlapping output slices")
            }
            let routes = l.num_routes();
            let input_rows = if ir != 0 || p.input_mode() == RoutedLoraInputMode::RoutedRows {
                routes
            } else {
                l.num_tokens()
            };
            let input = mul(input_rows, p.input_features())?;
            let output = add(
                mul(routes - 1, p.output_row_stride())?,
                add(
                    mul(p.num_slices() - 1, p.output_slice_stride())?,
                    p.output_features(),
                )?,
            )?;
            let begin = mul(offset, w.num_adapter_slots)?;
            let count = mul(p.num_slices(), w.num_adapter_slots)?;
            let end = add(begin, count)?;
            let desc = w
                .host_descriptors
                .get(begin..end)
                .ok_or_else(|| err("routed SIMT descriptor range"))?;
            let mut indirect = 0usize;
            for d in desc {
                d.validate()?;
                if d.rank == 0 {
                    continue;
                }
                let a = mul(
                    mul(l.num_experts(), d.rank_stride as usize)?,
                    p.input_features(),
                )?;
                let b = mul(
                    mul(l.num_experts(), p.output_features())?,
                    d.rank_stride as usize,
                )?;
                indirect = add(indirect, span(d.a, a, dt, dt.size_bytes())?)?;
                indirect = add(indirect, span(d.b, b, dt, dt.size_bytes())?)?;
                if d.scales != 0 {
                    indirect = add(
                        indirect,
                        span(d.scales, l.num_experts(), ElementType::F32, 4)?,
                    )?;
                }
            }
            // Conservative per-indirect-span and aggregate budget.
            if indirect > MAX_TENSOR_BYTES {
                candle_core::bail!("routed SIMT indirect weights budget")
            }
            Ok((input_rows, input, output, mul(count, 40)?))
        }
        pub(super) unsafe fn direct(
            w: &RoutedLoraCudaWeightTable,
            a: RoutedLoraDirectLaunch,
            weight: u64,
            splits: usize,
        ) -> Result<()> {
            let (dt, tag) = dtype(a.dtype)?;
            let l = a.metadata;
            let p = a.projection;
            let r = l.num_routes();
            let (input_rows, input, output, bytes) =
                spans(w, l, p, a.weight_slice_offset, dt, a.route_input_rows)?;
            // Native ceil and split arithmetic uses signed int.
            dim(add(p.output_features(), splits - 1)?)?;
            let stream = w.device.cuda_stream();
            let (du, _du) = w.dummy_u32.device_ptr(&stream);
            let (df, _df) = w.dummy_f32.device_ptr(&stream);
            let views = [
                ("input", dt, Read, input, a.input),
                ("output", dt, ReadWrite, output, a.output),
                ("weights", ElementType::U8, Read, bytes, weight),
                opt(
                    "token_adapter_slots",
                    ElementType::U32,
                    a.token_adapter_slots,
                    l.num_tokens(),
                    du,
                ),
                (
                    "topk_expert_ids",
                    ElementType::U32,
                    Read,
                    r,
                    a.topk_expert_ids,
                ),
                opt(
                    "route_input_rows",
                    ElementType::U32,
                    a.route_input_rows,
                    r,
                    du,
                ),
                opt(
                    "route_output_rows",
                    ElementType::U32,
                    a.route_output_rows,
                    r,
                    du,
                ),
                opt(
                    "route_output_scales",
                    ElementType::F32,
                    a.route_output_scales,
                    r,
                    df,
                ),
            ];
            let scalars = [
                ("num_routes", dim(r)?),
                ("top_k", dim(l.top_k())?),
                ("num_experts", dim(l.num_experts())?),
                ("num_adapter_slots", dim(l.num_adapter_slots())?),
                ("num_slices", dim(p.num_slices())?),
                ("input_features", dim(p.input_features())?),
                ("output_features", dim(p.output_features())?),
                ("output_row_stride", dim(p.output_row_stride())?),
                ("output_slice_stride", dim(p.output_slice_stride())?),
                ("input_mode", p.input_mode() as u32),
                ("output_splits", dim(splits)?),
                ("input_rows", dim(input_rows)?),
                (
                    "presence",
                    presence(
                        a.token_adapter_slots,
                        a.route_input_rows,
                        a.route_output_rows,
                        a.route_output_scales,
                    ),
                ),
            ];
            unsafe {
                run(
                    &w.device,
                    "direct",
                    dt,
                    tag,
                    [dim(r)?, dim(p.num_slices())?, dim(splits)?],
                    dim(mul(p.max_rank(), 4)?)?,
                    &views,
                    &scalars,
                )
            }
        }
        // Missing optional profile is normal; catalog/driver errors are not fallback.
        pub(super) fn wmma_available(
            w: &RoutedLoraCudaWeightTable,
            l: RoutedLoraMetadataLayout,
            p: RoutedLoraProjectionLayout,
            d: DType,
        ) -> Result<bool> {
            if p.max_rank() > ROUTED_LORA_WMMA_RANK_CAP
                || l.block_size() != 16
                || p.num_slices() > 65535
                || !matches!(d, DType::F16 | DType::BF16)
            {
                return Ok(false);
            }
            let (_, tag) = dtype(d)?;
            let dev = Device::Cuda(w.device.clone());
            if !catalog()?
                .supports_operation_on_device(&format!("quant.routed_wmma.grouped.{tag}.v1"), &dev)
                .map_err(err)?
            {
                return Ok(false);
            }
            // Avoid overflow in signed native tile loops (both initial base and increment).
            let splits = w.wmma_output_splits(l, p);
            if splits == 0
                || splits > 65535
                || p.input_features() > i32::MAX as usize - 15
                || add(p.output_features(), mul(splits, 128)?)? > i32::MAX as usize
            {
                return Ok(false);
            }
            let stream = w.device.cuda_stream();
            stream.context().bind_to_thread().map_err(err)?;
            use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;
            let limit = stream
                .context()
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
                .map_err(err)?;
            Ok(limit >= 16384)
        }
        pub(super) unsafe fn wmma(
            m: &RoutedLoraCudaMetadata,
            w: &RoutedLoraCudaWeightTable,
            a: RoutedLoraGroupedLaunch,
            weight: u64,
            sorted: u64,
            blocks: u64,
        ) -> Result<()> {
            let (dt, tag) = dtype(a.dtype)?;
            let l = m.layout;
            let p = a.projection;
            let r = l.num_routes();
            let (input_rows, input, output, bytes) =
                spans(w, l, p, a.weight_slice_offset, dt, a.route_input_rows)?;
            let splits = w.wmma_output_splits(l, p);
            let stream = m.device.cuda_stream();
            let (du, _du) = w.dummy_u32.device_ptr(&stream);
            let (df, _df) = w.dummy_f32.device_ptr(&stream);
            let views = [
                ("input", dt, Read, input, a.input),
                ("output", dt, ReadWrite, output, a.output),
                ("weights", ElementType::U8, Read, bytes, weight),
                (
                    "sorted_route_ids",
                    ElementType::U32,
                    Read,
                    l.max_padded_routes(),
                    sorted,
                ),
                (
                    "block_pair_ids",
                    ElementType::U32,
                    Read,
                    l.max_blocks(),
                    blocks,
                ),
                opt(
                    "route_input_rows",
                    ElementType::U32,
                    a.route_input_rows,
                    r,
                    du,
                ),
                opt(
                    "route_output_rows",
                    ElementType::U32,
                    a.route_output_rows,
                    r,
                    du,
                ),
                opt(
                    "route_output_scales",
                    ElementType::F32,
                    a.route_output_scales,
                    r,
                    df,
                ),
            ];
            let scalars = [
                ("num_routes", dim(r)?),
                ("max_blocks", dim(l.max_blocks())?),
                ("top_k", dim(l.top_k())?),
                ("num_experts", dim(l.num_experts())?),
                ("num_adapter_slots", dim(l.num_adapter_slots())?),
                ("num_slices", dim(p.num_slices())?),
                ("input_features", dim(p.input_features())?),
                ("output_features", dim(p.output_features())?),
                ("output_row_stride", dim(p.output_row_stride())?),
                ("output_slice_stride", dim(p.output_slice_stride())?),
                ("input_mode", p.input_mode() as u32),
                ("output_splits", dim(splits)?),
                ("input_rows", dim(input_rows)?),
                (
                    "presence",
                    presence(
                        0,
                        a.route_input_rows,
                        a.route_output_rows,
                        a.route_output_scales,
                    ),
                ),
            ];
            unsafe {
                run(
                    &m.device,
                    "grouped_wmma",
                    dt,
                    tag,
                    [dim(l.max_blocks())?, dim(p.num_slices())?, dim(splits)?],
                    16384,
                    &views,
                    &scalars,
                )
            }
        }

        pub(super) unsafe fn grouped(
            m: &RoutedLoraCudaMetadata,
            w: &RoutedLoraCudaWeightTable,
            a: RoutedLoraGroupedLaunch,
            weight: u64,
            sorted: u64,
            blocks: u64,
        ) -> Result<()> {
            let (dt, tag) = dtype(a.dtype)?;
            let l = m.layout;
            let p = a.projection;
            let r = l.num_routes();
            let (input_rows, input, output, bytes) =
                spans(w, l, p, a.weight_slice_offset, dt, a.route_input_rows)?;
            let hidden = l.hidden_elements(p.num_slices(), p.max_rank())?;
            let rank_tiles = p.max_rank().div_ceil(4);
            let y = mul(l.block_size() / 2, rank_tiles)?;
            let out_tiles = p.output_features().div_ceil(64);
            dim(add(p.output_features(), 63)?)?;
            if l.block_size() != 16 || y > 65535 || out_tiles > 65535 || p.num_slices() > 65535 {
                candle_core::bail!("routed SIMT grouped geometry")
            }
            let stream = m.device.cuda_stream();
            let (du, _du) = w.dummy_u32.device_ptr(&stream);
            let (df, _df) = w.dummy_f32.device_ptr(&stream);
            let weight = ("weights", ElementType::U8, Read, bytes, weight);
            let sorted = (
                "sorted_route_ids",
                ElementType::U32,
                Read,
                l.max_padded_routes(),
                sorted,
            );
            let blocks = (
                "block_pair_ids",
                ElementType::U32,
                Read,
                l.max_blocks(),
                blocks,
            );
            let pres = presence(
                0,
                a.route_input_rows,
                a.route_output_rows,
                a.route_output_scales,
            );
            let shrink = [
                ("input", dt, Read, input, a.input),
                weight,
                sorted,
                blocks,
                opt(
                    "route_input_rows",
                    ElementType::U32,
                    a.route_input_rows,
                    r,
                    du,
                ),
                ("hidden", ElementType::F32, Write, hidden, a.hidden),
            ];
            let ss = [
                ("num_routes", dim(r)?),
                ("max_blocks", dim(l.max_blocks())?),
                ("block_size", dim(l.block_size())?),
                ("top_k", dim(l.top_k())?),
                ("num_experts", dim(l.num_experts())?),
                ("num_adapter_slots", dim(l.num_adapter_slots())?),
                ("num_slices", dim(p.num_slices())?),
                ("input_features", dim(p.input_features())?),
                ("max_rank", dim(p.max_rank())?),
                ("input_mode", p.input_mode() as u32),
                ("rank_tiles", dim(rank_tiles)?),
                ("input_rows", dim(input_rows)?),
                ("presence", pres),
            ];
            let expand = [
                ("hidden", ElementType::F32, Read, hidden, a.hidden),
                ("output", dt, ReadWrite, output, a.output),
                weight,
                sorted,
                blocks,
                opt(
                    "route_output_rows",
                    ElementType::U32,
                    a.route_output_rows,
                    r,
                    du,
                ),
                opt(
                    "route_output_scales",
                    ElementType::F32,
                    a.route_output_scales,
                    r,
                    df,
                ),
            ];
            let es = [
                ("num_routes", dim(r)?),
                ("max_blocks", dim(l.max_blocks())?),
                ("block_size", dim(l.block_size())?),
                ("num_experts", dim(l.num_experts())?),
                ("num_adapter_slots", dim(l.num_adapter_slots())?),
                ("num_slices", dim(p.num_slices())?),
                ("output_features", dim(p.output_features())?),
                ("output_row_stride", dim(p.output_row_stride())?),
                ("output_slice_stride", dim(p.output_slice_stride())?),
                ("max_rank", dim(p.max_rank())?),
                ("presence", pres),
            ];
            unsafe {
                run(
                    &m.device,
                    "grouped_shrink",
                    dt,
                    tag,
                    [dim(l.max_blocks())?, dim(y)?, dim(p.num_slices())?],
                    0,
                    &shrink,
                    &ss,
                )?;
            }
            unsafe {
                run(
                    &m.device,
                    "grouped_expand",
                    dt,
                    tag,
                    [dim(l.max_blocks())?, dim(out_tiles)?, dim(p.num_slices())?],
                    0,
                    &expand,
                    &es,
                )
            }
        }
    }

    fn check_launch(
        metadata: RoutedLoraMetadataLayout,
        projection: RoutedLoraProjectionLayout,
        weights: &RoutedLoraCudaWeightTable,
        weight_slice_offset: usize,
    ) -> Result<()> {
        if weights.num_adapter_slots != metadata.num_adapter_slots()
            || weight_slice_offset
                .checked_add(projection.num_slices())
                .is_none_or(|end| end > weights.num_slices)
        {
            candle_core::bail!("routed LoRA launch and weight table shape mismatch");
        }
        weights.validate_projection_rank(
            weight_slice_offset,
            projection.num_slices(),
            projection.max_rank(),
        )?;
        Ok(())
    }

    #[cfg(not(feature = "dkr-static-closure-probe"))]
    fn check_status(status: i32, operation: &str) -> Result<()> {
        if status == 0 {
            Ok(())
        } else {
            candle_core::bail!("routed LoRA CUDA {operation} failed with CUDA error {status}")
        }
    }

    #[cfg(not(feature = "dkr-static-closure-probe"))]
    fn optional_u32(pointer: u64) -> *const u32 {
        pointer as *const u32
    }

    #[cfg(not(feature = "dkr-static-closure-probe"))]
    fn optional_f32(pointer: u64) -> *const f32 {
        pointer as *const f32
    }

    /// Launches the fused small-route kernel and accumulates into `output`.
    ///
    /// # Safety
    /// All raw pointers must reference allocations on `weights`' device, have the shapes described
    /// by the layouts, and remain alive until work on the current stream completes. Input and output
    /// regions must not overlap. Explicit output rows must be injective, and every output row and
    /// slice region must be disjoint. The pointed-to adapter weights must outlive the descriptor
    /// table and every launch that consumes it. In strict mode explicit row maps have\n    /// num_routes entries and every row index is below num_routes; the full mapped\n    /// input/output span must exist. Out-of-range map entries are not supported.
    pub unsafe fn launch_routed_lora_direct(
        weights: &RoutedLoraCudaWeightTable,
        launch: RoutedLoraDirectLaunch,
    ) -> Result<()> {
        check_launch(
            launch.metadata,
            launch.projection,
            weights,
            launch.weight_slice_offset,
        )?;
        if launch.token_adapter_slots == 0 && launch.metadata.num_adapter_slots() != 1 {
            candle_core::bail!(
                "null routed LoRA token slots require a single adapter descriptor slot"
            );
        }
        let output_splits = launch
            .output_splits
            .unwrap_or_else(|| weights.direct_output_splits(launch.metadata, launch.projection));
        if output_splits == 0 || output_splits > u16::MAX as usize {
            candle_core::bail!("invalid routed LoRA direct output split count");
        }
        let projection = launch.projection;
        let row_extent = (projection.output_features() - 1)
            .checked_mul(launch.output_column_stride)
            .zip((projection.num_slices() - 1).checked_mul(projection.output_slice_stride()))
            .and_then(|(columns, slices)| columns.checked_add(slices));
        if launch.output_column_stride == 0
            || row_extent.is_none_or(|extent| extent >= projection.output_row_stride())
        {
            candle_core::bail!("routed LoRA direct output columns overrun their row");
        }
        let stream = weights.device.cuda_stream();
        let (weight_ptr, _weight_guard) = weights.descriptors.device_ptr(&stream);
        let descriptor_offset = launch
            .weight_slice_offset
            .checked_mul(weights.num_adapter_slots)
            .and_then(|offset| offset.checked_mul(std::mem::size_of::<RoutedLoraAdapterWeight>()))
            .ok_or_else(|| candle_core::Error::msg("routed LoRA descriptor offset overflow"))?;
        let weight_ptr = weight_ptr
            .checked_add(descriptor_offset as u64)
            .ok_or_else(|| candle_core::Error::msg("routed LoRA descriptor pointer overflow"))?;
        #[cfg(feature = "dkr-static-closure-probe")]
        return unsafe { typed_simt::direct(weights, launch, weight_ptr, output_splits) };
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        {
            let args = (
                launch.input,
                launch.output,
                weight_ptr,
                launch.token_adapter_slots,
                launch.topk_expert_ids,
                launch.route_input_rows,
                launch.route_output_rows,
                launch.route_output_scales,
                launch.metadata.num_tokens() as i32,
                launch.metadata.top_k() as i32,
                launch.metadata.num_experts() as i32,
                launch.metadata.num_adapter_slots() as i32,
                launch.projection.num_slices() as i32,
                launch.projection.input_features() as i32,
                launch.projection.output_features() as i32,
                launch.projection.output_row_stride() as i32,
                launch.projection.output_slice_stride() as i32,
                launch.output_column_stride as i32,
                launch.projection.max_rank() as i32,
                launch.projection.input_mode() as i32,
                output_splits as i32,
                stream.cu_stream(),
            );
            let status = match launch.dtype {
                DType::F32 => moe_cuda_ffi::launch_routed_lora_direct_f32(
                    args.0 as *const f32,
                    args.1 as *mut f32,
                    args.2 as *const RoutedLoraAdapterWeight,
                    args.3 as *const u32,
                    args.4 as *const u32,
                    optional_u32(args.5),
                    optional_u32(args.6),
                    optional_f32(args.7),
                    args.8,
                    args.9,
                    args.10,
                    args.11,
                    args.12,
                    args.13,
                    args.14,
                    args.15,
                    args.16,
                    args.17,
                    args.18,
                    args.19,
                    args.20,
                    args.21,
                ),
                DType::F16 => moe_cuda_ffi::launch_routed_lora_direct_f16(
                    args.0 as *const half::f16,
                    args.1 as *mut half::f16,
                    args.2 as *const RoutedLoraAdapterWeight,
                    args.3 as *const u32,
                    args.4 as *const u32,
                    optional_u32(args.5),
                    optional_u32(args.6),
                    optional_f32(args.7),
                    args.8,
                    args.9,
                    args.10,
                    args.11,
                    args.12,
                    args.13,
                    args.14,
                    args.15,
                    args.16,
                    args.17,
                    args.18,
                    args.19,
                    args.20,
                    args.21,
                ),
                DType::BF16 => moe_cuda_ffi::launch_routed_lora_direct_bf16(
                    args.0 as *const half::bf16,
                    args.1 as *mut half::bf16,
                    args.2 as *const RoutedLoraAdapterWeight,
                    args.3 as *const u32,
                    args.4 as *const u32,
                    optional_u32(args.5),
                    optional_u32(args.6),
                    optional_f32(args.7),
                    args.8,
                    args.9,
                    args.10,
                    args.11,
                    args.12,
                    args.13,
                    args.14,
                    args.15,
                    args.16,
                    args.17,
                    args.18,
                    args.19,
                    args.20,
                    args.21,
                ),
                dtype => candle_core::bail!("routed LoRA CUDA does not support {dtype:?}"),
            };
            check_status(status, "direct launch")
        }
    }

    /// Launches one grouped shrink and one grouped expand across every active adapter/expert pair.
    ///
    /// # Safety
    /// The raw pointers follow the same requirements as [`launch_routed_lora_direct`]. `hidden`
    /// must contain at least `metadata.hidden_elements(num_slices, max_rank)` elements.
    pub unsafe fn launch_routed_lora_grouped(
        metadata: &RoutedLoraCudaMetadata,
        weights: &RoutedLoraCudaWeightTable,
        launch: RoutedLoraGroupedLaunch,
    ) -> Result<()> {
        check_launch(
            metadata.layout,
            launch.projection,
            weights,
            launch.weight_slice_offset,
        )?;
        #[cfg(feature = "dkr-static-closure-probe")]
        if !metadata.ready || !weights.matches_stream(&metadata.device) {
            candle_core::bail!("routed LoRA metadata not built or stream mismatch")
        }
        let stream = metadata.device.cuda_stream();
        let (weight_ptr, _weight_guard) = weights.descriptors.device_ptr(&stream);
        let descriptor_offset = launch
            .weight_slice_offset
            .checked_mul(weights.num_adapter_slots)
            .and_then(|offset| offset.checked_mul(std::mem::size_of::<RoutedLoraAdapterWeight>()))
            .ok_or_else(|| candle_core::Error::msg("routed LoRA descriptor offset overflow"))?;
        let weight_ptr = weight_ptr
            .checked_add(descriptor_offset as u64)
            .ok_or_else(|| candle_core::Error::msg("routed LoRA descriptor pointer overflow"))?;
        let (sorted_route_ids, _sorted_route_ids_guard) =
            metadata.sorted_route_ids.device_ptr(&stream);
        let (block_pair_ids, _block_pair_ids_guard) = metadata.block_pair_ids.device_ptr(&stream);
        #[cfg(feature = "dkr-static-closure-probe")]
        if typed_simt::wmma_available(weights, metadata.layout, launch.projection, launch.dtype)? {
            return unsafe {
                typed_simt::wmma(
                    metadata,
                    weights,
                    launch,
                    weight_ptr,
                    sorted_route_ids,
                    block_pair_ids,
                )
            };
        }
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        if weights.supports_wmma(launch.projection)
            && matches!(launch.dtype, DType::F16 | DType::BF16)
        {
            let output_splits = weights.wmma_output_splits(metadata.layout, launch.projection);
            let status = match launch.dtype {
                DType::F16 => moe_cuda_ffi::launch_routed_lora_grouped_wmma_f16(
                    launch.input as *const half::f16,
                    launch.output as *mut half::f16,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_input_rows),
                    optional_u32(launch.route_output_rows),
                    optional_f32(launch.route_output_scales),
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.top_k() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.input_features() as i32,
                    launch.projection.output_features() as i32,
                    launch.projection.output_row_stride() as i32,
                    launch.projection.output_slice_stride() as i32,
                    launch.projection.input_mode() as i32,
                    output_splits as i32,
                    stream.cu_stream(),
                ),
                DType::BF16 => moe_cuda_ffi::launch_routed_lora_grouped_wmma_bf16(
                    launch.input as *const half::bf16,
                    launch.output as *mut half::bf16,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_input_rows),
                    optional_u32(launch.route_output_rows),
                    optional_f32(launch.route_output_scales),
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.top_k() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.input_features() as i32,
                    launch.projection.output_features() as i32,
                    launch.projection.output_row_stride() as i32,
                    launch.projection.output_slice_stride() as i32,
                    launch.projection.input_mode() as i32,
                    output_splits as i32,
                    stream.cu_stream(),
                ),
                _ => unreachable!(),
            };
            return check_status(status, "grouped WMMA");
        }
        #[cfg(feature = "dkr-static-closure-probe")]
        return unsafe {
            typed_simt::grouped(
                metadata,
                weights,
                launch,
                weight_ptr,
                sorted_route_ids,
                block_pair_ids,
            )
        };
        #[cfg(not(feature = "dkr-static-closure-probe"))]
        {
            let shrink_status = match launch.dtype {
                DType::F32 => moe_cuda_ffi::launch_routed_lora_grouped_shrink_f32(
                    launch.input as *const f32,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_input_rows),
                    launch.hidden as *mut f32,
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.block_size() as i32,
                    metadata.layout.top_k() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.input_features() as i32,
                    launch.projection.max_rank() as i32,
                    launch.projection.input_mode() as i32,
                    stream.cu_stream(),
                ),
                DType::F16 => moe_cuda_ffi::launch_routed_lora_grouped_shrink_f16(
                    launch.input as *const half::f16,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_input_rows),
                    launch.hidden as *mut f32,
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.block_size() as i32,
                    metadata.layout.top_k() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.input_features() as i32,
                    launch.projection.max_rank() as i32,
                    launch.projection.input_mode() as i32,
                    stream.cu_stream(),
                ),
                DType::BF16 => moe_cuda_ffi::launch_routed_lora_grouped_shrink_bf16(
                    launch.input as *const half::bf16,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_input_rows),
                    launch.hidden as *mut f32,
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.block_size() as i32,
                    metadata.layout.top_k() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.input_features() as i32,
                    launch.projection.max_rank() as i32,
                    launch.projection.input_mode() as i32,
                    stream.cu_stream(),
                ),
                dtype => candle_core::bail!("routed LoRA CUDA does not support {dtype:?}"),
            };
            check_status(shrink_status, "grouped shrink")?;

            let expand_status = match launch.dtype {
                DType::F32 => moe_cuda_ffi::launch_routed_lora_grouped_expand_f32(
                    launch.hidden as *const f32,
                    launch.output as *mut f32,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_output_rows),
                    optional_f32(launch.route_output_scales),
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.block_size() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.output_features() as i32,
                    launch.projection.output_row_stride() as i32,
                    launch.projection.output_slice_stride() as i32,
                    launch.projection.max_rank() as i32,
                    stream.cu_stream(),
                ),
                DType::F16 => moe_cuda_ffi::launch_routed_lora_grouped_expand_f16(
                    launch.hidden as *const f32,
                    launch.output as *mut half::f16,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_output_rows),
                    optional_f32(launch.route_output_scales),
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.block_size() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.output_features() as i32,
                    launch.projection.output_row_stride() as i32,
                    launch.projection.output_slice_stride() as i32,
                    launch.projection.max_rank() as i32,
                    stream.cu_stream(),
                ),
                DType::BF16 => moe_cuda_ffi::launch_routed_lora_grouped_expand_bf16(
                    launch.hidden as *const f32,
                    launch.output as *mut half::bf16,
                    weight_ptr as *const RoutedLoraAdapterWeight,
                    sorted_route_ids as *const u32,
                    block_pair_ids as *const u32,
                    optional_u32(launch.route_output_rows),
                    optional_f32(launch.route_output_scales),
                    metadata.layout.num_routes() as i32,
                    metadata.layout.max_blocks() as i32,
                    metadata.layout.block_size() as i32,
                    metadata.layout.num_experts() as i32,
                    metadata.layout.num_adapter_slots() as i32,
                    launch.projection.num_slices() as i32,
                    launch.projection.output_features() as i32,
                    launch.projection.output_row_stride() as i32,
                    launch.projection.output_slice_stride() as i32,
                    launch.projection.max_rank() as i32,
                    stream.cu_stream(),
                ),
                dtype => candle_core::bail!("routed LoRA CUDA does not support {dtype:?}"),
            };
            check_status(expand_status, "grouped expand")
        }
    }

    #[cfg(all(test, feature = "dkr-static-closure-probe"))]
    #[test]
    fn typed_routed_wmma_rounding_and_tails() -> Result<()> {
        use candle_core::{cuda::cudarc::driver::DeviceRepr, Device};
        fn run<T: DeviceRepr + Copy + 'static>(
            device: &CudaDevice,
            dt: DType,
            convert: impl Fn(f32) -> T,
            back: impl Fn(T) -> f32,
        ) -> Result<()> {
            let l = RoutedLoraMetadataLayout::new(3, 2, 2, 1)?;
            let (k, n, rank) = (19usize, 131usize, 17usize);
            let p = RoutedLoraProjectionLayout::new(
                k,
                n,
                n,
                0,
                1,
                rank,
                RoutedLoraInputMode::TokenRows,
            )?;
            let stream = device.cuda_stream();
            let x = (0..3 * k).map(|i| (i % 7) as f32 - 3.).collect::<Vec<_>>();
            let mut a = vec![0f32; 2 * rank * k];
            let mut b = vec![0f32; 2 * n * rank];
            for e in 0..2 {
                for j in 0..rank {
                    a[(e * rank + j) * k + j] = 0.5;
                }
                for c in 0..n {
                    b[(e * n + c) * rank + c % rank] = if e == 0 { 0.5 } else { -0.5 };
                }
            }
            let mut av = unsafe { device.alloc::<T>(a.len())? };
            let mut bv = unsafe { device.alloc::<T>(b.len())? };
            device.memcpy_htod(
                &a.iter().copied().map(&convert).collect::<Vec<_>>(),
                &mut av,
            )?;
            device.memcpy_htod(
                &b.iter().copied().map(&convert).collect::<Vec<_>>(),
                &mut bv,
            )?;
            let (ap, _ag) = av.device_ptr(&stream);
            let (bp, _bg) = bv.device_ptr(&stream);
            let desc = RoutedLoraAdapterWeight {
                a: ap,
                b: bp,
                scales: 0,
                rank: rank as u32,
                rank_stride: rank as u32,
                scale: 0.5,
                flags: 0,
            };
            let table = RoutedLoraCudaWeightTable::new(device, &[desc], 1, 1)?;
            if !typed_simt::wmma_available(&table, l, p, dt)? {
                return Ok(());
            }
            let mut meta = RoutedLoraCudaMetadata::new(device, l)?;
            let slots = [0u32, u32::MAX, 0];
            let experts = [0u32, 1, 0, 1, 1, u32::MAX];
            let mut sv = unsafe { device.alloc::<u32>(3)? };
            let mut ev = unsafe { device.alloc::<u32>(6)? };
            device.memcpy_htod(&slots, &mut sv)?;
            device.memcpy_htod(&experts, &mut ev)?;
            let (sp, _sg) = sv.device_ptr(&stream);
            let (ep, _eg) = ev.device_ptr(&stream);
            unsafe {
                meta.build(sp, ep)?;
            }
            let mut xv = unsafe { device.alloc::<T>(x.len())? };
            let mut yv = unsafe { device.alloc::<T>(6 * n)? };
            device.memcpy_htod(
                &x.iter().copied().map(&convert).collect::<Vec<_>>(),
                &mut xv,
            )?;
            device.memcpy_htod(&vec![convert(1.0); 6 * n], &mut yv)?;
            let (xp, _xg) = xv.device_ptr(&stream);
            {
                let (yp, _yg) = yv.device_ptr_mut(&stream);
                // No global hidden allocation: success requires the WMMA route.
                unsafe {
                    launch_routed_lora_grouped(
                        &meta,
                        &table,
                        RoutedLoraGroupedLaunch {
                            input: xp,
                            hidden: 0,
                            output: yp,
                            route_input_rows: 0,
                            route_output_rows: 0,
                            route_output_scales: 0,
                            dtype: dt,
                            projection: p,
                            weight_slice_offset: 0,
                        },
                    )?;
                }
            }
            let got = stream
                .clone_dtoh(&yv)
                .map_err(|e| candle_core::Error::msg(e.to_string()))?;
            for r in 0..6 {
                for c in 0..n {
                    let want = if slots[r / 2] == u32::MAX || experts[r] >= 2 {
                        1.0
                    } else {
                        let sign = if experts[r] == 0 { 1.0 } else { -1.0 };
                        1.0 + sign * x[(r / 2) * k + c % rank] * 0.125
                    };
                    assert_eq!(back(got[r * n + c]), back(convert(want)));
                }
            }
            Ok(())
        }
        let dev = Device::new_cuda_with_stream(0)?;
        let device = dev.as_cuda_device()?;
        run(device, DType::F16, half::f16::from_f32, half::f16::to_f32)?;
        run(
            device,
            DType::BF16,
            half::bf16::from_f32,
            half::bf16::to_f32,
        )
    }

    pub use self::RoutedLoraCudaMetadata as Metadata;
    pub use self::RoutedLoraCudaWeightTable as WeightTable;
    pub use self::RoutedLoraDirectLaunch as DirectLaunch;
    pub use self::RoutedLoraGroupedLaunch as GroupedLaunch;
}

#[cfg(feature = "cuda")]
pub use cuda::{
    launch_routed_lora_direct, launch_routed_lora_grouped, DirectLaunch as RoutedLoraDirectLaunch,
    GroupedLaunch as RoutedLoraGroupedLaunch, Metadata as RoutedLoraCudaMetadata,
    WeightTable as RoutedLoraCudaWeightTable,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_abi_matches_cuda() {
        assert_eq!(std::mem::size_of::<RoutedLoraAdapterWeight>(), 40);
        assert_eq!(std::mem::align_of::<RoutedLoraAdapterWeight>(), 8);
        assert_eq!(std::mem::offset_of!(RoutedLoraAdapterWeight, rank), 24);
        assert_eq!(std::mem::offset_of!(RoutedLoraAdapterWeight, scale), 32);
    }

    #[test]
    fn metadata_capacity_covers_worst_case_pair_fragmentation() -> Result<()> {
        let layout = RoutedLoraMetadataLayout::new(64, 8, 128, 8)?;
        assert_eq!(layout.num_routes(), 512);
        assert_eq!(layout.num_pairs(), 1024);
        assert_eq!(layout.max_blocks(), 512);
        assert_eq!(layout.max_padded_routes(), 8192);
        let one_pair = RoutedLoraMetadataLayout::new(64, 8, 1, 1)?;
        assert_eq!(one_pair.max_blocks(), 32);
        assert_eq!(one_pair.max_padded_routes(), 512);
        Ok(())
    }

    #[test]
    fn projection_layout_supports_packed_gate_up_and_routed_down() -> Result<()> {
        let gate_up = RoutedLoraProjectionLayout::new(
            4096,
            14336,
            28672,
            14336,
            2,
            128,
            RoutedLoraInputMode::TokenRows,
        )?;
        assert_eq!(gate_up.num_slices(), 2);
        assert_eq!(gate_up.output_row_stride(), 28672);

        let down = RoutedLoraProjectionLayout::new(
            14336,
            4096,
            4096,
            0,
            1,
            128,
            RoutedLoraInputMode::RoutedRows,
        )?;
        assert_eq!(down.input_mode(), RoutedLoraInputMode::RoutedRows);
        Ok(())
    }

    #[test]
    fn descriptors_reject_invalid_rank_and_partial_pointers() {
        let partial = RoutedLoraAdapterWeight {
            a: 1,
            rank: 8,
            rank_stride: 8,
            ..RoutedLoraAdapterWeight::empty()
        };
        assert!(partial.validate().is_err());

        let bad_rank = RoutedLoraAdapterWeight {
            a: 1,
            b: 2,
            rank: 16,
            rank_stride: 8,
            scale: 1.0,
            ..RoutedLoraAdapterWeight::empty()
        };
        assert!(bad_rank.validate().is_err());
        assert!(RoutedLoraAdapterWeight::empty().validate().is_ok());
    }

    #[test]
    fn selected_descriptor_rank_validation_uses_only_requested_slices() -> Result<()> {
        let ranks = [64, 128, 32];
        validate_selected_descriptor_rank(&ranks, 0, 1, 64)?;
        validate_selected_descriptor_rank(&ranks, 2, 1, 32)?;
        assert!(validate_selected_descriptor_rank(&ranks, 0, 2, 64).is_err());
        assert!(validate_selected_descriptor_rank(&ranks, 1, 1, 127).is_err());
        Ok(())
    }

    #[test]
    fn selected_descriptor_rank_validation_rejects_invalid_ranges() {
        let ranks = [8, 16, 32];
        assert!(validate_selected_descriptor_rank(&ranks, 3, 1, 32).is_err());
        assert!(validate_selected_descriptor_rank(&ranks, usize::MAX, 2, 32).is_err());
    }

    #[test]
    fn output_split_heuristic_fills_small_grids_with_bounded_duplication() {
        assert_eq!(output_splits(120, 16, 56, 16), 15);
        assert_eq!(output_splits(120, 4, 56, 8), 8);
        assert_eq!(output_splits(120, 256, 56, 16), 1);
        assert_eq!(output_splits(120, 8, 2, 16), 2);
    }

    #[test]
    fn direct_small_batch_split_plan_matches_vllm_chunking() -> Result<()> {
        let topk_eight = RoutedLoraMetadataLayout::new(1, 8, 128, 1)?;
        let topk_two = RoutedLoraMetadataLayout::new(1, 2, 8, 1)?;
        for rank in [8, 16, 64] {
            let gate_up = RoutedLoraProjectionLayout::new(
                4096,
                14336,
                28672,
                14336,
                2,
                rank,
                RoutedLoraInputMode::TokenRows,
            )?;
            let down = RoutedLoraProjectionLayout::new(
                14336,
                4096,
                4096,
                0,
                1,
                rank,
                RoutedLoraInputMode::RoutedRows,
            )?;
            assert_eq!(
                direct_small_batch_output_splits(132, topk_eight, gate_up),
                16
            );
            assert_eq!(direct_small_batch_output_splits(132, topk_eight, down), 32);
            assert_eq!(
                direct_small_batch_output_splits(120, topk_eight, gate_up),
                14
            );
            assert_eq!(direct_small_batch_output_splits(120, topk_eight, down), 16);
            assert_eq!(direct_small_batch_output_splits(132, topk_two, gate_up), 56);
            assert_eq!(direct_small_batch_output_splits(132, topk_two, down), 32);
        }
        Ok(())
    }

    #[test]
    fn direct_rank128_uses_one_shot_recompute_budget() -> Result<()> {
        let metadata = RoutedLoraMetadataLayout::new(1, 8, 128, 1)?;
        let gate_up = RoutedLoraProjectionLayout::new(
            4096,
            14336,
            28672,
            14336,
            2,
            128,
            RoutedLoraInputMode::TokenRows,
        )?;
        let down = RoutedLoraProjectionLayout::new(
            14336,
            4096,
            4096,
            0,
            1,
            128,
            RoutedLoraInputMode::RoutedRows,
        )?;
        assert!(!prefer_small_batch_direct(metadata, 128));
        assert_eq!(direct_recompute_output_splits(132, metadata, gate_up), 7);
        assert_eq!(direct_recompute_output_splits(132, metadata, down), 2);
        Ok(())
    }

    #[test]
    fn grouped_wmma_split_plan_uses_the_launched_grid() -> Result<()> {
        let metadata = RoutedLoraMetadataLayout::new(32, 8, 128, 1)?;
        let gate_up = RoutedLoraProjectionLayout::new(
            4096,
            1536,
            3072,
            1536,
            2,
            64,
            RoutedLoraInputMode::TokenRows,
        )?;
        let down = RoutedLoraProjectionLayout::new(
            1536,
            4096,
            4096,
            0,
            1,
            64,
            RoutedLoraInputMode::RoutedRows,
        )?;
        assert_eq!(metadata.max_blocks(), 136);
        assert_eq!(grouped_wmma_output_splits(120, metadata, gate_up), 1);
        assert_eq!(grouped_wmma_output_splits(120, metadata, down), 2);
        Ok(())
    }

    #[test]
    fn output_recompute_cap_balances_occupancy_and_redundant_shrink() -> Result<()> {
        let gate_up = RoutedLoraProjectionLayout::new(
            4096,
            14336,
            28672,
            14336,
            2,
            64,
            RoutedLoraInputMode::TokenRows,
        )?;
        let down = RoutedLoraProjectionLayout::new(
            14336,
            4096,
            4096,
            0,
            1,
            64,
            RoutedLoraInputMode::RoutedRows,
        )?;
        assert_eq!(output_recompute_cap(gate_up), 7);
        assert_eq!(output_recompute_cap(down), 2);
        Ok(())
    }
}
