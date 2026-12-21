// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    EmissionErrorKind, IrModule, LoweringFeatureFlags, LoweringTarget, ShaderError, ShaderStage,
};

use crate::policy_scan::{ModuleUsage, scan_module};
use crate::policy_wave::resolve_wave_lowering;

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
    pub require_full_subgroups: bool,
    pub workgroup_x_divisor: u32,
    pub local_size: [u32; 3],
    pub shared_mem_words: u32,
    pub uniform_vec4_count: u32,
    pub active_features: LoweringFeatureFlags,
    pub usage: ModuleUsage,
}

impl LoweringPlan {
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

pub fn plan_lowering(
    module: &IrModule,
    target: &LoweringTarget,
) -> Result<LoweringPlan, ShaderError> {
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

    let wave = resolve_wave_lowering(module, target, &mut usage)?;
    validate_required_target_features(stage, &usage, target)?;

    let local_size = wave.local_size;

    if stage == ShaderStage::Compute
        && let Some(max_subgroups) = target.max_compute_workgroup_subgroups
    {
        let eff_sg = wave.required_subgroup_size.unwrap_or(target.subgroup_size);
        if eff_sg > 0 {
            let total_threads =
                u64::from(local_size[0]) * u64::from(local_size[1]) * u64::from(local_size[2]);
            let needed_subgroups = total_threads.div_ceil(u64::from(eff_sg));
            if needed_subgroups > u64::from(max_subgroups) {
                return Err(ShaderError::EmissionFailed {
                    stage,
                    reason: EmissionErrorKind::UnsupportedWaveLowering,
                });
            }
        }
    }

    let mut active_features = usage.feature_needs.intersection(target.features);
    if stage == ShaderStage::Fragment && target.dual_src_blend() {
        active_features.insert(LoweringFeatureFlags::DUAL_SRC_BLEND);
    }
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
        require_full_subgroups: wave.require_full_subgroups,
        workgroup_x_divisor: wave.workgroup_x_divisor,
        local_size,
        shared_mem_words,
        uniform_vec4_count,
        active_features,
        usage,
    })
}
