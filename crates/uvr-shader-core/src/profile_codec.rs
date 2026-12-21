// SPDX-License-Identifier: MIT

use uvr_gfx_core::{PipelineStageMask, PipelineTier, SubgroupControlFlags, SubgroupOperationFlags};

use crate::profile::{
    BranchLoweringPolicy, ControlFlowPolicy, FullSubgroupPolicy, LoopControlPolicy,
    LoweringProfile, PrecisionFlags, PrecisionPolicy, RelaxedPrecisionMode, SelectLoweringPolicy,
    StageSubgroupWidth, SubgroupPolicy, WaveNarrowingPolicy,
};
use crate::target::{LoweringFeatureFlags, LoweringTarget};

const PROFILE_MAGIC: &[u8; 8] = b"UVR_LP01";

const fn tier_tag(tier: PipelineTier) -> u8 {
    match tier {
        PipelineTier::Tier1FastLinked => 0,
        PipelineTier::Tier1Monolithic => 1,
        PipelineTier::Tier2Optimized => 2,
    }
}

const fn tier_from_tag(tag: u8) -> Option<PipelineTier> {
    match tag {
        0 => Some(PipelineTier::Tier1FastLinked),
        1 => Some(PipelineTier::Tier1Monolithic),
        2 => Some(PipelineTier::Tier2Optimized),
        _ => None,
    }
}

fn push_opt_u32(out: &mut Vec<u8>, value: Option<u32>) {
    match value {
        Some(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        None => out.push(0),
    }
}

fn push_stage_width(out: &mut Vec<u8>, width: StageSubgroupWidth) {
    match width {
        StageSubgroupWidth::Auto => out.push(0),
        StageSubgroupWidth::PreferWidth(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

pub(crate) fn encode_profile(profile: &LoweringProfile) -> Vec<u8> {
    let LoweringProfile {
        target,
        precision,
        subgroup,
        control_flow,
        pipeline_tier,
    } = *profile;
    let LoweringTarget {
        subgroup_size,
        subgroup_min_size,
        subgroup_max_size,
        max_compute_workgroup_subgroups,
        max_compute_shared_memory_bytes,
        max_uniform_buffer_bytes,
        subgroup_supported_stages,
        subgroup_required_size_stages,
        subgroup_quad_operations_in_all_stages,
        subgroup_operations,
        subgroup_controls,
        features,
    } = target;

    let mut out = Vec::with_capacity(96);
    out.extend_from_slice(PROFILE_MAGIC);
    out.extend_from_slice(&subgroup_size.to_le_bytes());
    push_opt_u32(&mut out, subgroup_min_size);
    push_opt_u32(&mut out, subgroup_max_size);
    push_opt_u32(&mut out, max_compute_workgroup_subgroups);
    out.extend_from_slice(&max_compute_shared_memory_bytes.to_le_bytes());
    out.extend_from_slice(&max_uniform_buffer_bytes.to_le_bytes());
    out.extend_from_slice(&subgroup_supported_stages.bits().to_le_bytes());
    out.extend_from_slice(&subgroup_required_size_stages.bits().to_le_bytes());
    out.push(u8::from(subgroup_quad_operations_in_all_stages));
    out.extend_from_slice(&subgroup_operations.bits().to_le_bytes());
    out.extend_from_slice(&subgroup_controls.bits().to_le_bytes());
    out.extend_from_slice(&features.bits().to_le_bytes());

    out.push(precision.flags.bits());
    out.push(precision.relaxed_precision.tag());
    out.push(precision.relaxed_fragment_output_mask);

    push_stage_width(&mut out, subgroup.vertex_width);
    push_stage_width(&mut out, subgroup.fragment_width);
    push_stage_width(&mut out, subgroup.compute_width);
    push_stage_width(&mut out, subgroup.mesh_width);
    out.push(subgroup.wave_narrowing.tag());
    out.push(subgroup.full_subgroups.tag());

    out.push(control_flow.branch_lowering.tag());
    out.push(control_flow.select_lowering.tag());
    out.push(control_flow.loop_control.tag());
    out.push(u8::from(control_flow.prefer_demote_to_helper));

    out.push(tier_tag(pipeline_tier));
    out
}

struct DecodeFailed;

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take_u8(&mut self) -> Result<u8, DecodeFailed> {
        let &byte = self.bytes.get(self.pos).ok_or(DecodeFailed)?;
        self.pos += 1;
        Ok(byte)
    }

    fn take_bool(&mut self) -> Result<bool, DecodeFailed> {
        match self.take_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(DecodeFailed),
        }
    }

    fn take_u32(&mut self) -> Result<u32, DecodeFailed> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or(DecodeFailed)?;
        let arr: [u8; 4] = slice.try_into().map_err(|_| DecodeFailed)?;
        self.pos += 4;
        Ok(u32::from_le_bytes(arr))
    }

    fn take_opt_u32(&mut self) -> Result<Option<u32>, DecodeFailed> {
        match self.take_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.take_u32()?)),
            _ => Err(DecodeFailed),
        }
    }

    fn take_stage_width(&mut self) -> Result<StageSubgroupWidth, DecodeFailed> {
        match self.take_u8()? {
            0 => Ok(StageSubgroupWidth::Auto),
            1 => Ok(StageSubgroupWidth::PreferWidth(self.take_u32()?)),
            _ => Err(DecodeFailed),
        }
    }
}

fn decode_profile_inner(bytes: &[u8]) -> Result<LoweringProfile, DecodeFailed> {
    if bytes.get(..PROFILE_MAGIC.len()).ok_or(DecodeFailed)? != PROFILE_MAGIC {
        return Err(DecodeFailed);
    }
    let mut cur = Cursor::new(bytes.get(PROFILE_MAGIC.len()..).ok_or(DecodeFailed)?);
    let subgroup_size = cur.take_u32()?;
    let subgroup_min_size = cur.take_opt_u32()?;
    let subgroup_max_size = cur.take_opt_u32()?;
    let max_compute_workgroup_subgroups = cur.take_opt_u32()?;
    let max_compute_shared_memory_bytes = cur.take_u32()?;
    let max_uniform_buffer_bytes = cur.take_u32()?;
    let subgroup_supported_stages =
        PipelineStageMask::from_bits(cur.take_u32()?).ok_or(DecodeFailed)?;
    let subgroup_required_size_stages =
        PipelineStageMask::from_bits(cur.take_u32()?).ok_or(DecodeFailed)?;
    let subgroup_quad_operations_in_all_stages = cur.take_bool()?;
    let subgroup_operations =
        SubgroupOperationFlags::from_bits(cur.take_u32()?).ok_or(DecodeFailed)?;
    let subgroup_controls = SubgroupControlFlags::from_bits(cur.take_u32()?).ok_or(DecodeFailed)?;
    let features = LoweringFeatureFlags::from_bits(cur.take_u32()?).ok_or(DecodeFailed)?;

    let precision = PrecisionPolicy {
        flags: PrecisionFlags::from_bits(cur.take_u8()?).ok_or(DecodeFailed)?,
        relaxed_precision: RelaxedPrecisionMode::from_tag(cur.take_u8()?).ok_or(DecodeFailed)?,
        relaxed_fragment_output_mask: cur.take_u8()?,
    };
    let subgroup = SubgroupPolicy {
        vertex_width: cur.take_stage_width()?,
        fragment_width: cur.take_stage_width()?,
        compute_width: cur.take_stage_width()?,
        mesh_width: cur.take_stage_width()?,
        wave_narrowing: WaveNarrowingPolicy::from_tag(cur.take_u8()?).ok_or(DecodeFailed)?,
        full_subgroups: FullSubgroupPolicy::from_tag(cur.take_u8()?).ok_or(DecodeFailed)?,
    };
    let control_flow = ControlFlowPolicy {
        branch_lowering: BranchLoweringPolicy::from_tag(cur.take_u8()?).ok_or(DecodeFailed)?,
        select_lowering: SelectLoweringPolicy::from_tag(cur.take_u8()?).ok_or(DecodeFailed)?,
        loop_control: LoopControlPolicy::from_tag(cur.take_u8()?).ok_or(DecodeFailed)?,
        prefer_demote_to_helper: cur.take_bool()?,
    };
    let pipeline_tier = tier_from_tag(cur.take_u8()?).ok_or(DecodeFailed)?;

    if cur.pos != cur.bytes.len() {
        return Err(DecodeFailed);
    }

    Ok(LoweringProfile {
        target: LoweringTarget {
            subgroup_size,
            subgroup_min_size,
            subgroup_max_size,
            max_compute_workgroup_subgroups,
            max_compute_shared_memory_bytes,
            max_uniform_buffer_bytes,
            subgroup_supported_stages,
            subgroup_required_size_stages,
            subgroup_quad_operations_in_all_stages,
            subgroup_operations,
            subgroup_controls,
            features,
        },
        precision,
        subgroup,
        control_flow,
        pipeline_tier,
    })
}

pub(crate) fn decode_profile(bytes: &[u8]) -> Option<LoweringProfile> {
    decode_profile_inner(bytes).ok()
}
