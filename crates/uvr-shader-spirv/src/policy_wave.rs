// SPDX-License-Identifier: MIT

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{
    EmissionErrorKind, FullSubgroupPolicy, IrModule, LoweringProfile, LoweringTarget, ShaderError,
    ShaderStage, StageSubgroupWidth, SubgroupPolicy, WaveNarrowingPolicy, WaveSize,
};

use crate::policy::{EmulateWorkgroupLayout, WaveLowering};
use crate::policy_scan::{CrossHalfUsage, ModuleUsage};
use crate::types::{WAVE32_LANES, WAVE64_LANES};

fn compute_full_subgroups(
    stage: ShaderStage,
    target: &LoweringTarget,
    policy: &SubgroupPolicy,
    wg_x: u32,
    eff_sg: u32,
) -> bool {
    policy.full_subgroups == FullSubgroupPolicy::WhenDivisible
        && stage == ShaderStage::Compute
        && target
            .subgroup_controls
            .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        && wg_x > 0
        && eff_sg > 0
        && wg_x.is_multiple_of(eff_sg)
}

pub(crate) struct WavePlan {
    pub(crate) lowering: WaveLowering,
    pub(crate) required_subgroup_size: Option<u32>,
    pub(crate) require_full_subgroups: bool,
    pub(crate) workgroup_x_divisor: u32,
    pub(crate) local_size: [u32; 3],
}

fn workgroup_thread_count(workgroup_size: [u32; 3]) -> Option<u32> {
    let [wg_x, wg_y, wg_z] = workgroup_size;
    if wg_x == 0 || wg_y == 0 || wg_z == 0 {
        return None;
    }
    wg_x.checked_mul(wg_y)?.checked_mul(wg_z)
}

fn compute_emulate_layout(workgroup_size: [u32; 3]) -> Option<(EmulateWorkgroupLayout, [u32; 3])> {
    let [wg_x, wg_y, wg_z] = workgroup_size;
    let divisor = WAVE64_LANES / WAVE32_LANES;
    if wg_x > 0 && wg_x.is_multiple_of(WAVE64_LANES) {
        return Some((
            EmulateWorkgroupLayout::SplitX,
            [wg_x / divisor, wg_y.max(1), wg_z.max(1)],
        ));
    }
    let total = workgroup_thread_count(workgroup_size)?;
    if total.is_multiple_of(WAVE64_LANES) {
        return Some((
            EmulateWorkgroupLayout::Linearized3D,
            [total / divisor, 1, 1],
        ));
    }
    None
}

fn compute_padded_emulate_layout(
    workgroup_size: [u32; 3],
) -> Option<(EmulateWorkgroupLayout, [u32; 3])> {
    let total_threads = workgroup_thread_count(workgroup_size)?;
    let num_waves = total_threads.div_ceil(WAVE64_LANES);
    let local_x = num_waves.checked_mul(WAVE32_LANES)?;
    Some((
        EmulateWorkgroupLayout::PaddedLinearized3D { total_threads },
        [local_x, 1, 1],
    ))
}

const fn emulate_wave64_plan(layout: EmulateWorkgroupLayout, local_size: [u32; 3]) -> WavePlan {
    WavePlan {
        lowering: WaveLowering::EmulateWave64OnWave32(layout),
        required_subgroup_size: Some(WAVE32_LANES),
        require_full_subgroups: true,
        workgroup_x_divisor: WAVE64_LANES / WAVE32_LANES,
        local_size,
    }
}

fn resolve_wave64_narrowing(
    module: &IrModule,
    target: &LoweringTarget,
    policy: &SubgroupPolicy,
    usage: &ModuleUsage,
    min_sub: u32,
    max_sub: u32,
    can_require_size: bool,
) -> Option<WavePlan> {
    if module.stage != ShaderStage::Compute
        || usage.subgroup_usage.cross_half == CrossHalfUsage::LaneIndex
        || min_sub > WAVE32_LANES
        || WAVE32_LANES > max_sub
        || !target.subgroup_operations.contains(usage.subgroup_ops)
    {
        return None;
    }
    let threads = workgroup_thread_count(module.workgroup_size)?;
    if threads > WAVE32_LANES {
        return None;
    }
    let explicit_w32_pin = can_require_size
        && policy.stage_width(module.stage) == StageSubgroupWidth::PreferWidth(WAVE32_LANES);
    if threads <= min_sub && !explicit_w32_pin {
        return Some(WavePlan {
            lowering: WaveLowering::RequireNative(min_sub),
            required_subgroup_size: None,
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            local_size: module.workgroup_size,
        });
    }
    if !can_require_size {
        return None;
    }
    let [_, wg_y, wg_z] = module.workgroup_size;
    let is_1d = wg_y == 1 && wg_z == 1;
    let local_size = if is_1d {
        module.workgroup_size
    } else {
        [threads, 1, 1]
    };
    let lowering = if is_1d {
        WaveLowering::RequireNative(WAVE32_LANES)
    } else {
        WaveLowering::NarrowWave64ToWave32
    };
    let require_full_subgroups =
        compute_full_subgroups(module.stage, target, policy, local_size[0], WAVE32_LANES);
    Some(WavePlan {
        lowering,
        required_subgroup_size: Some(WAVE32_LANES),
        require_full_subgroups,
        workgroup_x_divisor: 1,
        local_size,
    })
}

fn resolve_non_compute_wave32_narrowing(
    module: &IrModule,
    target: &LoweringTarget,
    usage: &ModuleUsage,
    default_local_size: [u32; 3],
    min_sub: u32,
    max_sub: u32,
    can_require_size: bool,
) -> Option<WavePlan> {
    if module.stage != ShaderStage::Compute
        && usage.subgroup_usage.cross_half != CrossHalfUsage::LaneIndex
        && min_sub <= WAVE32_LANES
        && WAVE32_LANES <= max_sub
        && (min_sub == max_sub || can_require_size || target.subgroup_size == WAVE32_LANES)
        && target.subgroup_operations.contains(usage.subgroup_ops)
    {
        return Some(WavePlan {
            lowering: WaveLowering::RequireNative(WAVE32_LANES),
            required_subgroup_size: can_require_size.then_some(WAVE32_LANES),
            require_full_subgroups: false,
            workgroup_x_divisor: 1,
            local_size: default_local_size,
        });
    }
    None
}

fn resolve_wave64_fallback(
    module: &IrModule,
    target: &LoweringTarget,
    policy: &SubgroupPolicy,
    usage: &mut ModuleUsage,
    default_local_size: [u32; 3],
    can_require_size: bool,
) -> Option<WavePlan> {
    if module.wave_size != WaveSize::Wave64 {
        return None;
    }
    let stage = module.stage;
    let min_sub = target.subgroup_min_bound();
    let max_sub = target.subgroup_max_bound();
    let allow_narrowing = policy.wave_narrowing != WaveNarrowingPolicy::EmulateOnly;

    let mut emu_ops = usage.subgroup_ops;
    if usage.subgroup_ops.contains(SubgroupOperationFlags::BALLOT) {
        emu_ops.insert(SubgroupOperationFlags::SHUFFLE);
    }
    let can_pin_wave32_full = target.subgroup_controls.contains(
        SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
    ) && target
        .subgroup_required_size_stages
        .contains(PipelineStageMask::COMPUTE)
        && min_sub <= WAVE32_LANES
        && WAVE32_LANES <= max_sub;

    let can_emulate = stage == ShaderStage::Compute
        && can_pin_wave32_full
        && target.subgroup_operations.contains(emu_ops);

    if can_emulate && let Some((layout, local_size)) = compute_emulate_layout(module.workgroup_size)
    {
        usage.subgroup_ops = emu_ops;
        return Some(emulate_wave64_plan(layout, local_size));
    }

    if allow_narrowing
        && let Some(plan) = resolve_wave64_narrowing(
            module,
            target,
            policy,
            usage,
            min_sub,
            max_sub,
            can_require_size,
        )
    {
        return Some(plan);
    }

    if can_emulate
        && let Some((layout, local_size)) = compute_padded_emulate_layout(module.workgroup_size)
    {
        usage.subgroup_ops = emu_ops;
        return Some(emulate_wave64_plan(layout, local_size));
    }

    if allow_narrowing {
        return resolve_non_compute_wave32_narrowing(
            module,
            target,
            usage,
            default_local_size,
            min_sub,
            max_sub,
            can_require_size,
        );
    }

    None
}

fn resolve_preferred_no_subgroup_plan(
    module: &IrModule,
    target: &LoweringTarget,
    policy: &SubgroupPolicy,
    default_local_size: [u32; 3],
) -> WavePlan {
    let stage = module.stage;
    let preferred = match policy.stage_width(stage) {
        StageSubgroupWidth::PreferWidth(w) if target.supports_required_subgroup_size(stage, w) => {
            Some(w)
        }
        StageSubgroupWidth::Auto | StageSubgroupWidth::PreferWidth(_) => None,
    };
    let require_full_subgroups = preferred
        .is_some_and(|w| compute_full_subgroups(stage, target, policy, default_local_size[0], w));
    WavePlan {
        lowering: WaveLowering::AnySubgroup,
        required_subgroup_size: preferred,
        require_full_subgroups,
        workgroup_x_divisor: 1,
        local_size: default_local_size,
    }
}

fn try_prefer_wave32_narrowing(
    module: &IrModule,
    target: &LoweringTarget,
    policy: &SubgroupPolicy,
    usage: &ModuleUsage,
    default_local_size: [u32; 3],
    can_require_size: bool,
) -> Option<WavePlan> {
    if module.wave_size != WaveSize::Wave64
        || policy.wave_narrowing != WaveNarrowingPolicy::PreferNarrowing
        || policy.stage_width(module.stage) != StageSubgroupWidth::PreferWidth(WAVE32_LANES)
    {
        return None;
    }
    let min_sub = target.subgroup_min_bound();
    let max_sub = target.subgroup_max_bound();
    resolve_wave64_narrowing(
        module,
        target,
        policy,
        usage,
        min_sub,
        max_sub,
        can_require_size,
    )
    .or_else(|| {
        resolve_non_compute_wave32_narrowing(
            module,
            target,
            usage,
            default_local_size,
            min_sub,
            max_sub,
            can_require_size,
        )
    })
}

pub(crate) fn resolve_wave_lowering(
    module: &IrModule,
    profile: &LoweringProfile,
    usage: &mut ModuleUsage,
) -> Result<WavePlan, ShaderError> {
    let target = &profile.target;
    let policy = &profile.subgroup;
    let stage = module.stage;
    let stage_mask = stage.to_stage_mask();
    let stage_has_subgroups = target.subgroup_supported_stages.contains(stage_mask);
    let stage_has_quad = stage_has_subgroups
        || (target.subgroup_quad_operations_in_all_stages
            && target
                .subgroup_operations
                .contains(SubgroupOperationFlags::QUAD));

    let default_local_size = [
        module.workgroup_size[0].max(1),
        module.workgroup_size[1].max(1),
        module.workgroup_size[2].max(1),
    ];

    if !usage.subgroup_usage.full_ops && !usage.subgroup_usage.quad_ops {
        return Ok(resolve_preferred_no_subgroup_plan(
            module,
            target,
            policy,
            default_local_size,
        ));
    }

    if !usage.subgroup_usage.full_ops && usage.subgroup_usage.quad_ops {
        if target.subgroup_size >= 4
            && stage_has_quad
            && target
                .subgroup_operations
                .contains(SubgroupOperationFlags::QUAD)
        {
            return Ok(resolve_preferred_no_subgroup_plan(
                module,
                target,
                policy,
                default_local_size,
            ));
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

    let min_sub = target.subgroup_min_bound();
    let max_sub = target.subgroup_max_bound();
    let requested = module.wave_size.lanes();
    let can_require_size = target
        .subgroup_controls
        .contains(SubgroupControlFlags::SIZE_CONTROL)
        && target.subgroup_required_size_stages.contains(stage_mask);

    if let Some(plan) = try_prefer_wave32_narrowing(
        module,
        target,
        policy,
        usage,
        default_local_size,
        can_require_size,
    ) {
        return Ok(plan);
    }

    if requested >= min_sub
        && requested <= max_sub
        && (min_sub == max_sub || can_require_size || requested == target.subgroup_size)
        && target.subgroup_operations.contains(usage.subgroup_ops)
    {
        let req_size = can_require_size.then_some(requested);
        let eff_sg = req_size.unwrap_or(target.subgroup_size);
        let require_full_subgroups =
            compute_full_subgroups(stage, target, policy, module.workgroup_size[0], eff_sg);
        return Ok(WavePlan {
            lowering: WaveLowering::RequireNative(requested),
            required_subgroup_size: req_size,
            require_full_subgroups,
            workgroup_x_divisor: 1,
            local_size: default_local_size,
        });
    }

    if let Some(plan) = resolve_wave64_fallback(
        module,
        target,
        policy,
        usage,
        default_local_size,
        can_require_size,
    ) {
        return Ok(plan);
    }

    Err(ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::UnsupportedWaveLowering,
    })
}
