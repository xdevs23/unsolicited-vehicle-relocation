// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use uvr_gfx_core::{PipelineStageMask, PipelineTier, SubgroupControlFlags, SubgroupOperationFlags};

use crate::profile::{
    BranchLoweringPolicy, ControlFlowPolicy, FullSubgroupPolicy, LoopControlPolicy,
    LoweringProfile, PrecisionFlags, PrecisionPolicy, RelaxedPrecisionMode, SelectLoweringPolicy,
    StageSubgroupWidth, SubgroupPolicy, WaveNarrowingPolicy,
};
use crate::stage::FragmentOutputTypes;
use crate::target::{LoweringFeatureFlags, LoweringTarget};

const PROFILE_MAGIC: &[u8; 8] = b"UVR_LP02";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileDecodeError {
    InvalidMagic,
    UnexpectedEof { offset: usize },
    InvalidBool { offset: usize, value: u8 },
    InvalidOptionTag { offset: usize, tag: u8 },
    InvalidBitflags { offset: usize, bits: u32 },
    InvalidPolicyTag { offset: usize, tag: u8 },
    TrailingBytes { remaining: usize },
}

impl fmt::Display for ProfileDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidMagic => write!(f, "invalid lowering profile header magic"),
            Self::UnexpectedEof { offset } => {
                write!(f, "unexpected end of lowering profile at offset {offset}")
            }
            Self::InvalidBool { offset, value } => {
                write!(
                    f,
                    "invalid lowering profile boolean {value} at offset {offset}"
                )
            }
            Self::InvalidOptionTag { offset, tag } => {
                write!(
                    f,
                    "invalid lowering profile option tag {tag} at offset {offset}"
                )
            }
            Self::InvalidBitflags { offset, bits } => {
                write!(
                    f,
                    "invalid lowering profile bitflags 0x{bits:x} at offset {offset}"
                )
            }
            Self::InvalidPolicyTag { offset, tag } => {
                write!(
                    f,
                    "invalid lowering profile policy tag {tag} at offset {offset}"
                )
            }
            Self::TrailingBytes { remaining } => {
                write!(
                    f,
                    "lowering profile has {remaining} trailing byte(s) after canonical payload"
                )
            }
        }
    }
}

impl Error for ProfileDecodeError {}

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
        fragment_output_types,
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

    let mut out = Vec::new();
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
    out.extend_from_slice(&fragment_output_types.to_bits().to_le_bytes());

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

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take_magic(&mut self) -> Result<(), ProfileDecodeError> {
        let Some(head) = self.bytes.get(..PROFILE_MAGIC.len()) else {
            return Err(ProfileDecodeError::InvalidMagic);
        };
        if head != PROFILE_MAGIC {
            return Err(ProfileDecodeError::InvalidMagic);
        }
        self.pos = PROFILE_MAGIC.len();
        Ok(())
    }

    fn take_u8(&mut self) -> Result<u8, ProfileDecodeError> {
        let &byte = self
            .bytes
            .get(self.pos)
            .ok_or(ProfileDecodeError::UnexpectedEof { offset: self.pos })?;
        self.pos += 1;
        Ok(byte)
    }

    fn take_bool(&mut self) -> Result<bool, ProfileDecodeError> {
        let offset = self.pos;
        match self.take_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            value => Err(ProfileDecodeError::InvalidBool { offset, value }),
        }
    }

    fn take_u16(&mut self) -> Result<u16, ProfileDecodeError> {
        let offset = self.pos;
        let end = offset
            .checked_add(2)
            .ok_or(ProfileDecodeError::UnexpectedEof { offset })?;
        let slice = self
            .bytes
            .get(offset..end)
            .ok_or(ProfileDecodeError::UnexpectedEof { offset })?;
        let arr: [u8; 2] = slice
            .try_into()
            .map_err(|_| ProfileDecodeError::UnexpectedEof { offset })?;
        self.pos = end;
        Ok(u16::from_le_bytes(arr))
    }

    fn take_u32(&mut self) -> Result<u32, ProfileDecodeError> {
        let offset = self.pos;
        let end = offset
            .checked_add(4)
            .ok_or(ProfileDecodeError::UnexpectedEof { offset })?;
        let slice = self
            .bytes
            .get(offset..end)
            .ok_or(ProfileDecodeError::UnexpectedEof { offset })?;
        let arr: [u8; 4] = slice
            .try_into()
            .map_err(|_| ProfileDecodeError::UnexpectedEof { offset })?;
        self.pos = end;
        Ok(u32::from_le_bytes(arr))
    }

    fn take_opt_u32(&mut self) -> Result<Option<u32>, ProfileDecodeError> {
        let offset = self.pos;
        match self.take_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.take_u32()?)),
            tag => Err(ProfileDecodeError::InvalidOptionTag { offset, tag }),
        }
    }

    fn take_stage_width(&mut self) -> Result<StageSubgroupWidth, ProfileDecodeError> {
        let offset = self.pos;
        match self.take_u8()? {
            0 => Ok(StageSubgroupWidth::Auto),
            1 => Ok(StageSubgroupWidth::PreferWidth(self.take_u32()?)),
            tag => Err(ProfileDecodeError::InvalidOptionTag { offset, tag }),
        }
    }

    fn take_flags_u32<T>(&mut self, parse: fn(u32) -> Option<T>) -> Result<T, ProfileDecodeError> {
        let offset = self.pos;
        let bits = self.take_u32()?;
        parse(bits).ok_or(ProfileDecodeError::InvalidBitflags { offset, bits })
    }

    fn take_flags_u8<T>(&mut self, parse: fn(u8) -> Option<T>) -> Result<T, ProfileDecodeError> {
        let offset = self.pos;
        let bits = self.take_u8()?;
        parse(bits).ok_or(ProfileDecodeError::InvalidBitflags {
            offset,
            bits: u32::from(bits),
        })
    }

    fn take_policy<T>(&mut self, parse: fn(u8) -> Option<T>) -> Result<T, ProfileDecodeError> {
        let offset = self.pos;
        let tag = self.take_u8()?;
        parse(tag).ok_or(ProfileDecodeError::InvalidPolicyTag { offset, tag })
    }
}

pub(crate) fn decode_profile(bytes: &[u8]) -> Result<LoweringProfile, ProfileDecodeError> {
    let mut cur = Cursor::new(bytes);
    cur.take_magic()?;

    let subgroup_size = cur.take_u32()?;
    let subgroup_min_size = cur.take_opt_u32()?;
    let subgroup_max_size = cur.take_opt_u32()?;
    let max_compute_workgroup_subgroups = cur.take_opt_u32()?;
    let max_compute_shared_memory_bytes = cur.take_u32()?;
    let max_uniform_buffer_bytes = cur.take_u32()?;
    let subgroup_supported_stages = cur.take_flags_u32(PipelineStageMask::from_bits)?;
    let subgroup_required_size_stages = cur.take_flags_u32(PipelineStageMask::from_bits)?;
    let subgroup_quad_operations_in_all_stages = cur.take_bool()?;
    let subgroup_operations = cur.take_flags_u32(SubgroupOperationFlags::from_bits)?;
    let subgroup_controls = cur.take_flags_u32(SubgroupControlFlags::from_bits)?;
    let features = cur.take_flags_u32(LoweringFeatureFlags::from_bits)?;

    let precision = PrecisionPolicy {
        flags: cur.take_flags_u8(PrecisionFlags::from_bits)?,
        relaxed_precision: cur.take_policy(RelaxedPrecisionMode::from_tag)?,
        relaxed_fragment_output_mask: cur.take_u8()?,
    };
    let frag_out_offset = cur.pos;
    let frag_out_bits = cur.take_u16()?;
    let fragment_output_types = FragmentOutputTypes::from_bits(frag_out_bits).ok_or(
        ProfileDecodeError::InvalidBitflags {
            offset: frag_out_offset,
            bits: u32::from(frag_out_bits),
        },
    )?;
    let subgroup = SubgroupPolicy {
        vertex_width: cur.take_stage_width()?,
        fragment_width: cur.take_stage_width()?,
        compute_width: cur.take_stage_width()?,
        mesh_width: cur.take_stage_width()?,
        wave_narrowing: cur.take_policy(WaveNarrowingPolicy::from_tag)?,
        full_subgroups: cur.take_policy(FullSubgroupPolicy::from_tag)?,
    };
    let control_flow = ControlFlowPolicy {
        branch_lowering: cur.take_policy(BranchLoweringPolicy::from_tag)?,
        select_lowering: cur.take_policy(SelectLoweringPolicy::from_tag)?,
        loop_control: cur.take_policy(LoopControlPolicy::from_tag)?,
        prefer_demote_to_helper: cur.take_bool()?,
    };
    let pipeline_tier = cur.take_policy(tier_from_tag)?;

    if cur.pos != cur.bytes.len() {
        return Err(ProfileDecodeError::TrailingBytes {
            remaining: cur.bytes.len() - cur.pos,
        });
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
        fragment_output_types,
    })
}
