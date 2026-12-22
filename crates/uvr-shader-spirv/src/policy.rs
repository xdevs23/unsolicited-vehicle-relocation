// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use spirv::{LoopControl, SelectionControl};
use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BranchLoweringPolicy, EmissionErrorKind, FragmentOutputTypes, IrModule, LoopControlPolicy,
    LoweringFeatureFlags, LoweringProfile, LoweringTarget, SelectLoweringPolicy, ShaderError,
    ShaderStage, ValueId, WaveSize,
};

use crate::policy_precision::compute_relaxed_precision;
use crate::policy_scan::{ModuleUsage, scan_module};
use crate::policy_wave::{fits_workgroup_subgroup_limit, resolve_wave_lowering};
use crate::types::WAVE32_LANES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmulateWorkgroupLayout {
    SplitX,
    Linearized3D,
    PaddedLinearized3D { total_threads: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveLowering {
    AnySubgroup,
    RequireNative(u32),
    EmulateWave64OnWave32(EmulateWorkgroupLayout),
    NarrowWave64ToWave32,
}

impl WaveLowering {
    #[must_use]
    pub const fn is_emulate_wave64(self) -> bool {
        matches!(self, Self::EmulateWave64OnWave32(_))
    }

    #[must_use]
    pub const fn padded_tail_threads(self) -> Option<u32> {
        match self {
            Self::EmulateWave64OnWave32(EmulateWorkgroupLayout::PaddedLinearized3D {
                total_threads,
            }) => Some(total_threads),
            _ => None,
        }
    }

    #[must_use]
    pub const fn remaps_invocation_ids(self) -> bool {
        matches!(
            self,
            Self::EmulateWave64OnWave32(_) | Self::NarrowWave64ToWave32
        )
    }
}

#[derive(Debug)]
pub struct LoweringPlan {
    pub wave_lowering: WaveLowering,
    pub required_subgroup_size: Option<u32>,
    pub max_subgroup_size: u32,
    pub require_full_subgroups: bool,
    pub workgroup_x_divisor: u32,
    pub local_size: [u32; 3],
    pub shared_mem_words: u32,
    pub uniform_vec4_count: u32,
    pub active_features: LoweringFeatureFlags,
    pub selection_control: SelectionControl,
    pub guarded_selection_control: SelectionControl,
    pub loop_control: LoopControl,
    pub select_lowering: SelectLoweringPolicy,
    pub fragment_output_types: FragmentOutputTypes,
    pub relaxed_outputs: BTreeSet<u32>,
    pub relaxed_values: BTreeSet<ValueId>,
    pub usage: ModuleUsage,
}

impl LoweringPlan {
    #[must_use]
    pub const fn select_splits_inline(&self) -> bool {
        matches!(self.select_lowering, SelectLoweringPolicy::StructuredBranch)
    }

    #[must_use]
    pub const fn use_subgroup_arithmetic(&self) -> bool {
        self.usage
            .subgroup_ops
            .contains(SubgroupOperationFlags::ARITHMETIC)
    }
    #[must_use]
    pub const fn native_f16(&self) -> bool {
        self.active_features.contains(LoweringFeatureFlags::FLOAT16)
    }

    #[must_use]
    pub const fn native_i16(&self) -> bool {
        self.active_features.contains(LoweringFeatureFlags::INT16)
    }

    #[must_use]
    pub const fn native_f64(&self) -> bool {
        self.active_features.contains(LoweringFeatureFlags::FLOAT64)
    }

    #[must_use]
    pub const fn native_i64(&self) -> bool {
        self.active_features.contains(LoweringFeatureFlags::INT64)
    }

    #[must_use]
    pub const fn use_demote_ext(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::DEMOTE_TO_HELPER)
    }

    #[must_use]
    pub const fn use_formatless_storage_image(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::STORAGE_IMAGE_FORMATLESS)
    }

    #[must_use]
    pub const fn dual_src_blend(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::DUAL_SRC_BLEND)
    }

    #[must_use]
    pub const fn use_storage_image_multisample(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE)
    }

    #[must_use]
    pub const fn use_min_lod(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD)
    }

    #[must_use]
    pub const fn use_shader_image_int64_atomics(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::SHADER_IMAGE_INT64_ATOMICS)
    }

    #[must_use]
    pub const fn use_draw_parameters(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::SHADER_DRAW_PARAMETERS)
    }

    #[must_use]
    pub const fn use_sample_rate_shading(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::SAMPLE_RATE_SHADING)
    }

    #[must_use]
    pub(crate) const fn uses_mesh_wave64_local_lane(
        &self,
        stage: ShaderStage,
        wave_size: WaveSize,
    ) -> bool {
        matches!(stage, ShaderStage::Mesh)
            && matches!(wave_size, WaveSize::Wave64)
            && matches!(
                self.wave_lowering,
                WaveLowering::RequireNative(WAVE32_LANES)
            )
    }
}

fn validate_required_target_features(
    stage: ShaderStage,
    usage: &ModuleUsage,
    target: &LoweringTarget,
) -> Result<(), ShaderError> {
    if (usage.uses_global_memory
        || usage
            .feature_needs
            .contains(LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS))
        && !target.supports_buffer_device_address()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedGlobalMemory,
        });
    }
    if usage.feature_needs.contains(LoweringFeatureFlags::FLOAT64) && !target.supports_float64() {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedPrecision,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::SHADER_IMAGE_INT64_ATOMICS)
        && !target.supports_shader_image_int64_atomics()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedImageInt64Atomics,
        });
    }
    if usage.feature_needs.contains(LoweringFeatureFlags::INT64) && !target.supports_int64() {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedPrecision,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE)
        && !target.supports_storage_image_multisample()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedOperation,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::SAMPLER_HEAP_INDEXING)
        && !target.supports_sampler_heap_indexing()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedSamplerHeapIndexing,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::RESOURCE_HEAP_INDEXING)
        && !target.supports_resource_heap_indexing()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedResourceHeapIndexing,
        });
    }
    if usage
        .resource_heap_storage_images
        .keys()
        .any(|key| !key.is_atomic)
        && !target.supports_storage_image_formatless()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedResourceHeapIndexing,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD)
        && !target.supports_shader_resource_min_lod()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedMinLod,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::SAMPLE_RATE_SHADING)
        && !target.supports_sample_rate_shading()
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedOperation,
        });
    }
    Ok(())
}

fn validate_stage_and_mesh(module: &IrModule, target: &LoweringTarget) -> Result<(), ShaderError> {
    let stage = module.stage;
    if !matches!(
        stage,
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute | ShaderStage::Mesh
    ) {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedStage,
        });
    }
    if stage == ShaderStage::Mesh {
        if !target.supports_mesh_shaders() {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::UnsupportedStage,
            });
        }
        let Some(mesh) = module.mesh.as_ref() else {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::UnsupportedStage,
            });
        };
        if mesh.threads == 0
            || mesh.max_vertices == 0
            || mesh.max_primitives == 0
            || mesh.threads > 1024
            || mesh.max_vertices > 1023
            || mesh.max_primitives > 1023
        {
            return Err(ShaderError::EmissionFailed {
                stage,
                reason: EmissionErrorKind::UnsupportedOperation,
            });
        }
    }
    Ok(())
}

fn resolve_active_features(
    module: &IrModule,
    usage: &ModuleUsage,
    profile: &LoweringProfile,
) -> LoweringFeatureFlags {
    let mut active_features = usage.feature_needs.intersection(profile.target.features);
    if !profile.precision.native_f16() {
        active_features.remove(LoweringFeatureFlags::FLOAT16);
    }
    if !profile.precision.native_i16() {
        active_features.remove(LoweringFeatureFlags::INT16);
    }
    if !profile.control_flow.prefer_demote_to_helper {
        active_features.remove(LoweringFeatureFlags::DEMOTE_TO_HELPER);
    }
    if module.stage == ShaderStage::Fragment && profile.target.dual_src_blend() {
        active_features.insert(LoweringFeatureFlags::DUAL_SRC_BLEND);
    }
    active_features
}

const fn resolve_control_hints(
    profile: &LoweringProfile,
) -> (SelectionControl, SelectionControl, LoopControl) {
    let (selection_control, guarded_selection_control) = match (
        profile.control_flow.branch_lowering,
        profile.control_flow.select_lowering,
    ) {
        (BranchLoweringPolicy::DriverDefault, _) => {
            (SelectionControl::NONE, SelectionControl::NONE)
        }
        (BranchLoweringPolicy::PreferPredicatedSelect, SelectLoweringPolicy::PredicatedSelect) => {
            (SelectionControl::FLATTEN, SelectionControl::NONE)
        }
        (BranchLoweringPolicy::PreferPredicatedSelect, SelectLoweringPolicy::StructuredBranch)
        | (BranchLoweringPolicy::PreferStructuredBranch, _) => (
            SelectionControl::DONT_FLATTEN,
            SelectionControl::DONT_FLATTEN,
        ),
    };
    let loop_control = match profile.control_flow.loop_control {
        LoopControlPolicy::DriverDefault => LoopControl::NONE,
        LoopControlPolicy::DontUnroll => LoopControl::DONT_UNROLL,
        LoopControlPolicy::PreferUnroll => LoopControl::UNROLL,
    };
    (selection_control, guarded_selection_control, loop_control)
}

pub fn plan_lowering_with_profile(
    module: &IrModule,
    raw_profile: &LoweringProfile,
) -> Result<LoweringPlan, ShaderError> {
    let profile = raw_profile.sanitized();
    let target = &profile.target;
    let stage = module.stage;
    validate_stage_and_mesh(module, target)?;
    if module.blocks.is_empty() {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::EmptyModule,
        });
    }
    if !module.blocks.iter().any(|b| b.id == module.entry_block) {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::MissingEntryBlock,
        });
    }

    let mut usage = scan_module(module)?;
    if usage.uses_shared_memory && !matches!(stage, ShaderStage::Compute | ShaderStage::Mesh) {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedStage,
        });
    }
    if usage
        .feature_needs
        .contains(LoweringFeatureFlags::DEMOTE_TO_HELPER)
        && stage != ShaderStage::Fragment
    {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedStage,
        });
    }

    let wave = resolve_wave_lowering(module, &profile, &mut usage)?;
    validate_required_target_features(stage, &usage, target)?;

    let local_size = wave.local_size;
    let eff_sg = wave.required_subgroup_size.unwrap_or(target.subgroup_size);
    if !fits_workgroup_subgroup_limit(stage, target, local_size, eff_sg) {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        });
    }

    let active_features = resolve_active_features(module, &usage, &profile);
    let (selection_control, guarded_selection_control, loop_control) =
        resolve_control_hints(&profile);
    let relaxed = compute_relaxed_precision(
        module,
        &usage,
        profile.precision,
        active_features.contains(LoweringFeatureFlags::FLOAT16),
        active_features.contains(LoweringFeatureFlags::DUAL_SRC_BLEND),
    );
    let shared_mem_words = match module.mesh.as_ref() {
        Some(mesh) if stage == ShaderStage::Mesh && mesh.lds_bytes > 0 => {
            mesh.lds_bytes.div_ceil(4).max(1)
        }
        _ => (target.max_compute_shared_memory_bytes / 4).max(1),
    };
    let uniform_vec4_count = (target.max_uniform_buffer_bytes / 16).max(1);

    Ok(LoweringPlan {
        wave_lowering: wave.lowering,
        required_subgroup_size: wave.required_subgroup_size,
        max_subgroup_size: target.subgroup_max_bound(),
        require_full_subgroups: wave.require_full_subgroups,
        workgroup_x_divisor: wave.workgroup_x_divisor,
        local_size,
        shared_mem_words,
        uniform_vec4_count,
        active_features,
        selection_control,
        guarded_selection_control,
        loop_control,
        select_lowering: profile.control_flow.select_lowering,
        fragment_output_types: profile.fragment_output_types,
        relaxed_outputs: relaxed.outputs,
        relaxed_values: relaxed.values,
        usage,
    })
}
