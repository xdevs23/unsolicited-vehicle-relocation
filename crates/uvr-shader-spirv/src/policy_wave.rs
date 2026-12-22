// SPDX-License-Identifier: MIT

use uvr_gfx_core::{SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{
    EmissionErrorKind, FullSubgroupPolicy, IrModule, LoweringProfile, LoweringTarget, ShaderError,
    ShaderStage, StageSubgroupWidth, SubgroupPolicy, WaveNarrowingPolicy, WaveSize,
};

use crate::policy::{EmulateWorkgroupLayout, WaveLowering};
use crate::policy_scan::{CrossHalfUsage, ModuleUsage, WaveWidthSensitivity};
use crate::types::{WAVE32_LANES, WAVE64_LANES};

pub(crate) fn fits_workgroup_subgroup_limit(
    stage: ShaderStage,
    target: &LoweringTarget,
    local_size: [u32; 3],
    eff_sg: u32,
) -> bool {
    if stage != ShaderStage::Compute {
        return true;
    }
    let Some(max_subgroups) = target.max_compute_workgroup_subgroups else {
        return true;
    };
    if eff_sg == 0 {
        return true;
    }
    let total_threads =
        u64::from(local_size[0]) * u64::from(local_size[1]) * u64::from(local_size[2]);
    total_threads.div_ceil(u64::from(eff_sg)) <= u64::from(max_subgroups)
}

fn supports_full_subgroups_for_workgroup(
    stage: ShaderStage,
    target: &LoweringTarget,
    wg_x: u32,
    eff_sg: u32,
) -> bool {
    stage == ShaderStage::Compute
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

fn is_lane_count_invariant_for_narrowing(module: &IrModule, usage: &ModuleUsage) -> bool {
    if usage.subgroup_usage.cross_half != CrossHalfUsage::None {
        return false;
    }
    match usage.subgroup_usage.width_sensitivity {
        WaveWidthSensitivity::Invariant => true,
        WaveWidthSensitivity::LaneIdOnly => {
            module.stage == ShaderStage::Compute
                && workgroup_thread_count(module.workgroup_size)
                    .is_some_and(|threads| threads <= WAVE32_LANES)
        }
        WaveWidthSensitivity::WaveWidthDependent => false,
    }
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
    can_require_w32: bool,
) -> Option<WavePlan> {
    let min_sub = target.subgroup_min_bound();
    let max_sub = target.subgroup_max_bound();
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
    let explicit_w32_pin = can_require_w32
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
    if !can_require_w32 {
        return None;
    }
    let [_, wg_y, wg_z] = module.workgroup_size;
    let is_1d = wg_y == 1 && wg_z == 1;
    let local_size = if is_1d {
        module.workgroup_size
    } else {
        [threads, 1, 1]
    };
    if !fits_workgroup_subgroup_limit(module.stage, target, local_size, WAVE32_LANES) {
        return None;
    }
    let lowering = if is_1d {
        WaveLowering::RequireNative(WAVE32_LANES)
    } else {
        WaveLowering::NarrowWave64ToWave32
    };
    let require_full_subgroups =
        supports_full_subgroups_for_workgroup(module.stage, target, local_size[0], WAVE32_LANES);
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
    can_require_w32: bool,
) -> Option<WavePlan> {
    let min_sub = target.subgroup_min_bound();
    let max_sub = target.subgroup_max_bound();
    if module.stage != ShaderStage::Compute
        && usage.subgroup_usage.cross_half != CrossHalfUsage::LaneIndex
        && min_sub <= WAVE32_LANES
        && WAVE32_LANES <= max_sub
        && (min_sub == max_sub || can_require_w32 || target.subgroup_size == WAVE32_LANES)
        && target.subgroup_operations.contains(usage.subgroup_ops)
    {
        return Some(WavePlan {
            lowering: WaveLowering::RequireNative(WAVE32_LANES),
            required_subgroup_size: can_require_w32.then_some(WAVE32_LANES),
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
    can_require_w32: bool,
) -> Option<WavePlan> {
    if module.wave_size != WaveSize::Wave64 {
        return None;
    }
    let stage = module.stage;
    let allow_narrowing = policy.wave_narrowing != WaveNarrowingPolicy::EmulateOnly;

    let mut emu_ops = usage.subgroup_ops;
    if usage.subgroup_ops.contains(SubgroupOperationFlags::BALLOT) {
        emu_ops.insert(SubgroupOperationFlags::SHUFFLE);
    }
    let can_pin_wave32_full = target
        .subgroup_controls
        .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        && target.supports_required_subgroup_size(ShaderStage::Compute, WAVE32_LANES);

    let can_emulate = stage == ShaderStage::Compute
        && can_pin_wave32_full
        && target.subgroup_operations.contains(emu_ops);

    if can_emulate && let Some((layout, local_size)) = compute_emulate_layout(module.workgroup_size)
    {
        usage.subgroup_ops = emu_ops;
        return Some(emulate_wave64_plan(layout, local_size));
    }

    if allow_narrowing
        && let Some(plan) = resolve_wave64_narrowing(module, target, policy, usage, can_require_w32)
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
            can_require_w32,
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
        StageSubgroupWidth::PreferWidth(w)
            if target.supports_required_subgroup_size(stage, w)
                && fits_workgroup_subgroup_limit(stage, target, default_local_size, w) =>
        {
            Some(w)
        }
        StageSubgroupWidth::Auto | StageSubgroupWidth::PreferWidth(_) => None,
    };
    let require_full_subgroups = preferred.is_some_and(|w| {
        policy.full_subgroups == FullSubgroupPolicy::WhenDivisible
            && supports_full_subgroups_for_workgroup(stage, target, default_local_size[0], w)
    });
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
    can_require_w32: bool,
) -> Option<WavePlan> {
    if module.wave_size != WaveSize::Wave64
        || policy.wave_narrowing != WaveNarrowingPolicy::PreferNarrowing
        || policy.stage_width(module.stage) != StageSubgroupWidth::PreferWidth(WAVE32_LANES)
        || !is_lane_count_invariant_for_narrowing(module, usage)
    {
        return None;
    }
    if let Some(plan) = resolve_wave64_narrowing(module, target, policy, usage, can_require_w32) {
        return Some(plan);
    }
    if module.stage == ShaderStage::Compute
        && can_require_w32
        && target.subgroup_operations.contains(usage.subgroup_ops)
        && fits_workgroup_subgroup_limit(module.stage, target, default_local_size, WAVE32_LANES)
    {
        let require_full_subgroups = supports_full_subgroups_for_workgroup(
            module.stage,
            target,
            default_local_size[0],
            WAVE32_LANES,
        );
        return Some(WavePlan {
            lowering: WaveLowering::RequireNative(WAVE32_LANES),
            required_subgroup_size: Some(WAVE32_LANES),
            require_full_subgroups,
            workgroup_x_divisor: 1,
            local_size: default_local_size,
        });
    }
    resolve_non_compute_wave32_narrowing(module, target, usage, default_local_size, can_require_w32)
}

fn lower_subgroup_reduce_ops(target: &LoweringTarget, usage: &mut ModuleUsage) {
    if usage
        .subgroup_ops
        .contains(SubgroupOperationFlags::ARITHMETIC)
        && !target
            .subgroup_operations
            .contains(SubgroupOperationFlags::ARITHMETIC)
    {
        usage
            .subgroup_ops
            .remove(SubgroupOperationFlags::ARITHMETIC);
        usage
            .subgroup_ops
            .insert(SubgroupOperationFlags::BALLOT | SubgroupOperationFlags::SHUFFLE);
    }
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

    lower_subgroup_reduce_ops(target, usage);

    let min_sub = target.subgroup_min_bound();
    let max_sub = target.subgroup_max_bound();
    let requested = module.wave_size.lanes();
    let can_require_requested = target.supports_required_subgroup_size(stage, requested);
    let can_require_w32 = target.supports_required_subgroup_size(stage, WAVE32_LANES);

    if let Some(plan) = try_prefer_wave32_narrowing(
        module,
        target,
        policy,
        usage,
        default_local_size,
        can_require_w32,
    ) {
        return Ok(plan);
    }

    if requested >= min_sub
        && requested <= max_sub
        && (min_sub == max_sub || can_require_requested || requested == target.subgroup_size)
        && target.subgroup_operations.contains(usage.subgroup_ops)
    {
        let req_size = can_require_requested.then_some(requested);
        let eff_sg = req_size.unwrap_or(target.subgroup_size);
        let require_full_subgroups =
            supports_full_subgroups_for_workgroup(stage, target, module.workgroup_size[0], eff_sg);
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
        can_require_w32,
    ) {
        return Ok(plan);
    }

    Err(ShaderError::EmissionFailed {
        stage,
        reason: EmissionErrorKind::UnsupportedWaveLowering,
    })
}
