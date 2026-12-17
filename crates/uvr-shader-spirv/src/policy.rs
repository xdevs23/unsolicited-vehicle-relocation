// SPDX-License-Identifier: MIT

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{
    EmissionErrorKind, IrModule, LoweringFeatureFlags, LoweringTarget, ShaderError, ShaderStage,
    WaveSize,
};

use crate::policy_scan::{ModuleUsage, scan_module};
use crate::types::{WAVE32_LANES, WAVE64_LANES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveLowering {
    AnySubgroup,
    RequireNative(u32),
    EmulateWave64OnWave32,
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
    pub const fn use_storage_image_multisample(&self) -> bool {
        self.active_features
            .contains(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE)
    }
}

struct WavePlan {
    lowering: WaveLowering,
    required_subgroup_size: Option<u32>,
    require_full_subgroups: bool,
    workgroup_x_divisor: u32,
}

fn resolve_wave_lowering(
    module: &IrModule,
    target: &LoweringTarget,
    usage: &mut ModuleUsage,
) -> Result<WavePlan, ShaderError> {
    let stage = module.stage;
    let stage_mask = stage.to_stage_mask();
    let stage_has_subgroups = target.subgroup_supported_stages.contains(stage_mask);
    let stage_has_quad = stage_has_subgroups
        || (target.subgroup_quad_operations_in_all_stages
            && target
                .subgroup_operations
                .contains(SubgroupOperationFlags::QUAD));

    if !usage.uses_full_subgroup_ops && !usage.uses_quad_ops {
        return Ok(WavePlan {
            lowering: WaveLowering::AnySubgroup,
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
        });
    }

    if !usage.uses_full_subgroup_ops && usage.uses_quad_ops {
        if target.subgroup_size >= 4
            && stage_has_quad
            && target
                .subgroup_operations
                .contains(SubgroupOperationFlags::QUAD)
        {
            return Ok(WavePlan {
                lowering: WaveLowering::AnySubgroup,
                required_subgroup_size: None,
                require_full_subgroups: false,
                workgroup_x_divisor: 1,
            });
        }
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        });
    }

    if !stage_has_subgroups {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        });
    }

    let min_sub = target.subgroup_min_size.unwrap_or(target.subgroup_size);
    let max_sub = target.subgroup_max_size.unwrap_or(target.subgroup_size);
    let requested = module.wave_size.lanes();
    let can_require_size = target
        .subgroup_controls
        .contains(SubgroupControlFlags::SIZE_CONTROL)
        && target.subgroup_required_size_stages.contains(stage_mask);

    if requested >= min_sub
        && requested <= max_sub
        && (min_sub == max_sub || can_require_size || requested == target.subgroup_size)
        && target.subgroup_operations.contains(usage.subgroup_ops)
    {
        let req_size = can_require_size.then_some(requested);
        let eff_sg = req_size.unwrap_or(target.subgroup_size);
        let require_full_subgroups = stage == ShaderStage::Compute
            && target
                .subgroup_controls
                .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
            && module.workgroup_size[0] > 0
            && eff_sg > 0
            && module.workgroup_size[0].is_multiple_of(eff_sg);
        return Ok(WavePlan {
            lowering: WaveLowering::RequireNative(requested),
            required_subgroup_size: req_size,
            require_full_subgroups,
            workgroup_x_divisor: 1,
        });
    }

    let mut emu_ops = usage.subgroup_ops;
    if usage.subgroup_ops.contains(SubgroupOperationFlags::BALLOT) {
        emu_ops.insert(SubgroupOperationFlags::SHUFFLE);
    }
    let wg_x = module.workgroup_size[0];
    let can_pin_wave32_full = target.subgroup_controls.contains(
        SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
    ) && target
        .subgroup_required_size_stages
        .contains(PipelineStageMask::COMPUTE)
        && min_sub <= WAVE32_LANES
        && WAVE32_LANES <= max_sub;

    if module.wave_size == WaveSize::Wave64
        && stage == ShaderStage::Compute
        && wg_x > 0
        && wg_x.is_multiple_of(WAVE64_LANES)
        && can_pin_wave32_full
        && target.subgroup_operations.contains(emu_ops)
    {
        usage.subgroup_ops = emu_ops;
        return Ok(WavePlan {
            lowering: WaveLowering::EmulateWave64OnWave32,
            required_subgroup_size: Some(WAVE32_LANES),
            require_full_subgroups: true,
            workgroup_x_divisor: WAVE64_LANES / WAVE32_LANES,
        });
    }

    Err(ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::UnsupportedWaveLowering,
    })
}

pub fn plan_lowering(
    module: &IrModule,
    target: &LoweringTarget,
) -> Result<LoweringPlan, ShaderError> {
    let stage = module.stage;
    if !matches!(
        stage,
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute
    ) {
        return Err(ShaderError::EmissionFailed {
            stage,
            reason: EmissionErrorKind::UnsupportedStage,
        });
    }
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
    if usage.uses_shared_memory && stage != ShaderStage::Compute {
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

    let local_size = [
        module.workgroup_size[0]
            .div_ceil(wave.workgroup_x_divisor)
            .max(1),
        module.workgroup_size[1].max(1),
        module.workgroup_size[2].max(1),
    ];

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

    let active_features = usage.feature_needs.intersection(target.features);
    let shared_mem_words = (target.max_compute_shared_memory_bytes / 4).max(1);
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
