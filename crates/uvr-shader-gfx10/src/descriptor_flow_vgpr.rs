// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::WaveSize;

use crate::decoder_inst::Gfx10InstKind;
use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_flow_lattice::{
    ConflictSources, SgprFlowState, SgprOrigin, eval_src32, eval_src64, meet_flow_states,
    meet_origin,
};
use crate::descriptor_track::ranges_overlap;
use crate::opcodes::{
    SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64, VOP_CNDMASK_B32,
    VOP_MOV_B32, VOP_READFIRSTLANE_B32, VOP_SWAP_B32, VOP3_READLANE_B32, VOP3_WRITELANE_B32,
};
use crate::operand::{OutputModifier, ScalarDst, SrcOperand, Vop3Modifiers};
use crate::vgpr_effects::{VgprWriteRange, inst_written_vgpr_range};

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct DescriptorFlowState {
    pub(crate) sgprs: SgprFlowState,
    pub(crate) vgprs: BTreeMap<u8, SgprOrigin>,
    pub(crate) spill_lanes: BTreeMap<(u8, u8), SgprOrigin>,
}

impl DescriptorFlowState {
    pub(crate) const fn from_sgprs(sgprs: SgprFlowState) -> Self {
        Self {
            sgprs,
            vgprs: BTreeMap::new(),
            spill_lanes: BTreeMap::new(),
        }
    }

    pub(crate) fn sgpr(&self, reg: u8) -> &SgprOrigin {
        self.sgprs
            .get(usize::from(reg))
            .unwrap_or(&SgprOrigin::Unknown)
    }

    pub(crate) fn vgpr(&self, reg: u8) -> &SgprOrigin {
        self.vgprs.get(&reg).unwrap_or(&SgprOrigin::Unknown)
    }

    pub(crate) fn spill_lane(&self, reg: u8, lane: u8) -> &SgprOrigin {
        self.spill_lanes
            .get(&(reg, lane))
            .unwrap_or(&SgprOrigin::Unknown)
    }

    fn set_vgpr(&mut self, reg: u8, origin: SgprOrigin) {
        self.spill_lanes.retain(|&(v, _), _| v != reg);
        if is_tracked_vgpr_origin(&origin) {
            self.vgprs.extend([(reg, origin)]);
        } else {
            self.vgprs.retain(|&k, _| k != reg);
        }
    }

    fn set_spill_lane(&mut self, reg: u8, lane: u8, origin: SgprOrigin) {
        self.vgprs.retain(|&k, _| k != reg);
        if origin == SgprOrigin::Unknown {
            self.spill_lanes.retain(|&k, _| k != (reg, lane));
        } else {
            self.spill_lanes.extend([((reg, lane), origin)]);
        }
    }

    fn clear_vgpr_range(&mut self, start: u8, count: u8) {
        if count == 0 {
            return;
        }
        let end = start.saturating_add(count);
        self.vgprs
            .retain(|&v, _| !ranges_overlap(v, v.saturating_add(1), start, end));
        self.spill_lanes
            .retain(|&(v, _), _| !ranges_overlap(v, v.saturating_add(1), start, end));
    }

    pub(crate) fn vgpr_has_sampler_spill(&self, reg: u8) -> bool {
        self.spill_lanes
            .iter()
            .any(|(&(v, _), origin)| v == reg && is_sampler_heap_origin(origin))
    }

    pub(crate) fn vgpr_holds_sampler_heap(&self, reg: u8) -> bool {
        is_sampler_heap_origin(self.vgpr(reg)) || self.vgpr_has_sampler_spill(reg)
    }
}

pub(crate) const fn is_sampler_heap_origin(origin: &SgprOrigin) -> bool {
    matches!(
        origin,
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            ..
        }
    )
}

const fn is_tracked_vgpr_origin(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::Const(_) | SgprOrigin::Unknown => false,
        SgprOrigin::Conflict(flags) => {
            flags.contains(ConflictSources::USER_OTHER)
                || flags.contains(ConflictSources::SAMPLER_HEAP_BASE)
                || flags.contains(ConflictSources::RESOURCE_HEAP_BASE)
                || flags.contains(ConflictSources::TABLE_FETCH)
                || flags.contains(ConflictSources::SAMPLER_HEAP_FETCH)
                || flags.contains(ConflictSources::RESOURCE_HEAP_FETCH)
                || flags.contains(ConflictSources::ROOT_DESCRIPTOR)
                || flags.contains(ConflictSources::SPILL_TABLE_PTR)
        }
        _ => true,
    }
}

fn meet_origin_map<K: Ord + Copy>(
    a: &BTreeMap<K, SgprOrigin>,
    b: &BTreeMap<K, SgprOrigin>,
    keep: impl Fn(&SgprOrigin) -> bool,
) -> BTreeMap<K, SgprOrigin> {
    if a.is_empty() && b.is_empty() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (&k, va) in a {
        let vb = b.get(&k).unwrap_or(&SgprOrigin::Unknown);
        let merged = meet_origin(va, vb);
        if keep(&merged) {
            out.extend([(k, merged)]);
        }
    }
    for (&k, vb) in b {
        if a.contains_key(&k) {
            continue;
        }
        let merged = meet_origin(&SgprOrigin::Unknown, vb);
        if keep(&merged) {
            out.extend([(k, merged)]);
        }
    }
    out
}

pub(crate) fn meet_descriptor_flow_states(
    a: &DescriptorFlowState,
    b: &DescriptorFlowState,
) -> DescriptorFlowState {
    DescriptorFlowState {
        sgprs: meet_flow_states(&a.sgprs, &b.sgprs),
        vgprs: meet_origin_map(&a.vgprs, &b.vgprs, is_tracked_vgpr_origin),
        spill_lanes: meet_origin_map(&a.spill_lanes, &b.spill_lanes, |o| {
            *o != SgprOrigin::Unknown
        }),
    }
}

pub(crate) fn const_lane_index(src: Option<SrcOperand>, wave_size: WaveSize) -> Option<u8> {
    let lanes = wave_size.lanes();
    match src {
        Some(SrcOperand::InlineInt(n)) if n >= 0 => u32::try_from(n)
            .ok()
            .filter(|&v| v < lanes)
            .and_then(|v| u8::try_from(v).ok()),
        Some(SrcOperand::Literal(n)) if n < lanes => u8::try_from(n).ok(),
        _ => None,
    }
}

pub(crate) const fn vop_has_modifiers(modifiers: Vop3Modifiers) -> bool {
    modifiers.clamp
        || !matches!(modifiers.omod, OutputModifier::None)
        || modifiers.opsel != 0
        || modifiers.src[0].abs
        || modifiers.src[0].neg
        || modifiers.src[1].abs
        || modifiers.src[1].neg
        || modifiers.src[2].abs
        || modifiers.src[2].neg
}

pub(crate) const fn vop_has_dpp_or_sdwa(src0: SrcOperand) -> bool {
    matches!(
        src0,
        SrcOperand::Dpp16(_) | SrcOperand::Dpp8(_) | SrcOperand::Sdwa(_)
    )
}

pub(crate) fn eval_val32(src: SrcOperand, state: &DescriptorFlowState) -> SgprOrigin {
    match src {
        SrcOperand::Vgpr(reg) => state.vgpr(reg).clone(),
        other => eval_src32(other, &state.sgprs),
    }
}

pub(crate) fn eval_val64(src: SrcOperand, state: &DescriptorFlowState) -> (SgprOrigin, SgprOrigin) {
    match src {
        SrcOperand::Vgpr(reg) => (
            state.vgpr(reg).clone(),
            state.vgpr(reg.saturating_add(1)).clone(),
        ),
        other => eval_src64(other, &state.sgprs),
    }
}

fn write_sgpr(state: &mut DescriptorFlowState, reg: u8, val: SgprOrigin) {
    if let Some(slot) = state.sgprs.get_mut(usize::from(reg)) {
        *slot = val;
    }
}

fn step_scalar_select_flow(kind: &Gfx10InstKind, state: &mut DescriptorFlowState) -> bool {
    match *kind {
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_CMOV_B32,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let val = meet_origin(state.sgpr(reg), &eval_src32(src0, &state.sgprs));
            write_sgpr(state, reg, val);
            true
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_CMOV_B64,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let (lo, hi) = eval_src64(src0, &state.sgprs);
            let next_lo = meet_origin(state.sgpr(reg), &lo);
            let next_hi = meet_origin(state.sgpr(reg.saturating_add(1)), &hi);
            write_sgpr(state, reg, next_lo);
            write_sgpr(state, reg.saturating_add(1), next_hi);
            true
        }
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_CSELECT_B32,
            sdst: ScalarDst::Sgpr(reg),
            src0,
            src1,
        } => {
            let val = meet_origin(
                &eval_src32(src0, &state.sgprs),
                &eval_src32(src1, &state.sgprs),
            );
            write_sgpr(state, reg, val);
            true
        }
        Gfx10InstKind::Sop2 {
            op: SOP2_OP_CSELECT_B64,
            sdst: ScalarDst::Sgpr(reg),
            src0,
            src1,
        } => {
            let (lo0, hi0) = eval_src64(src0, &state.sgprs);
            let (lo1, hi1) = eval_src64(src1, &state.sgprs);
            write_sgpr(state, reg, meet_origin(&lo0, &lo1));
            write_sgpr(state, reg.saturating_add(1), meet_origin(&hi0, &hi1));
            true
        }
        _ => false,
    }
}

fn step_vop_lane_spill_flow(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    state: &mut DescriptorFlowState,
) -> bool {
    match *kind {
        Gfx10InstKind::Vop {
            op: VOP3_WRITELANE_B32,
            vdst,
            src0,
            src1,
            modifiers,
            ..
        } => {
            if !vop_has_modifiers(modifiers)
                && !vop_has_dpp_or_sdwa(src0)
                && let Some(lane) = const_lane_index(src1, wave_size)
            {
                let val = eval_val32(src0, state);
                state.set_spill_lane(vdst, lane, val);
            } else {
                state.clear_vgpr_range(vdst, 1);
            }
            true
        }
        Gfx10InstKind::Vop {
            op: VOP3_READLANE_B32,
            sdst: Some(ScalarDst::Sgpr(reg)),
            src0: SrcOperand::Vgpr(vsrc),
            src1,
            modifiers,
            ..
        } => {
            let val = if !vop_has_modifiers(modifiers)
                && let Some(lane) = const_lane_index(src1, wave_size)
            {
                state
                    .spill_lanes
                    .get(&(vsrc, lane))
                    .unwrap_or_else(|| state.vgpr(vsrc))
                    .clone()
            } else {
                SgprOrigin::Unknown
            };
            write_sgpr(state, reg, val);
            true
        }
        Gfx10InstKind::Vop {
            op: VOP_READFIRSTLANE_B32,
            sdst: Some(ScalarDst::Sgpr(reg)),
            src0,
            modifiers,
            ..
        } => {
            let val = if !vop_has_modifiers(modifiers) && !vop_has_dpp_or_sdwa(src0) {
                eval_val32(src0, state)
            } else {
                SgprOrigin::Unknown
            };
            write_sgpr(state, reg, val);
            true
        }
        _ => false,
    }
}

fn step_vop_copy_flow(kind: &Gfx10InstKind, state: &mut DescriptorFlowState) -> bool {
    match *kind {
        Gfx10InstKind::Vop {
            op: VOP_MOV_B32,
            vdst,
            src0,
            modifiers,
            ..
        } => {
            if !vop_has_modifiers(modifiers) && !vop_has_dpp_or_sdwa(src0) {
                let val = eval_val32(src0, state);
                state.set_vgpr(vdst, val);
            } else {
                state.clear_vgpr_range(vdst, 1);
            }
            true
        }
        Gfx10InstKind::Vop {
            op: VOP_CNDMASK_B32,
            vdst,
            src0,
            src1: Some(src1),
            modifiers,
            ..
        } => {
            if !vop_has_modifiers(modifiers) && !vop_has_dpp_or_sdwa(src0) {
                let merged = meet_origin(&eval_val32(src0, state), &eval_val32(src1, state));
                state.set_vgpr(vdst, merged);
            } else {
                state.clear_vgpr_range(vdst, 1);
            }
            true
        }
        Gfx10InstKind::Vop {
            op: VOP_SWAP_B32,
            vdst,
            src0: SrcOperand::Vgpr(src_v),
            modifiers,
            ..
        } => {
            if !vop_has_modifiers(modifiers)
                && !state.vgpr_has_sampler_spill(vdst)
                && !state.vgpr_has_sampler_spill(src_v)
            {
                let a = state.vgpr(vdst).clone();
                let b = state.vgpr(src_v).clone();
                state.set_vgpr(vdst, b);
                state.set_vgpr(src_v, a);
            } else {
                state.clear_vgpr_range(vdst, 1);
                state.clear_vgpr_range(src_v, 1);
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn step_handle_transport(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    state: &mut DescriptorFlowState,
) -> bool {
    if step_scalar_select_flow(kind, state)
        || step_vop_lane_spill_flow(kind, wave_size, state)
        || step_vop_copy_flow(kind, state)
    {
        return true;
    }
    if !state.vgprs.is_empty() || !state.spill_lanes.is_empty() {
        match inst_written_vgpr_range(kind) {
            VgprWriteRange::None => {}
            VgprWriteRange::Range(start, count) => state.clear_vgpr_range(start, count),
            VgprWriteRange::FromBase(base) => {
                state.vgprs.retain(|&v, _| v < base);
                state.spill_lanes.retain(|&(v, _), _| v < base);
            }
        }
    }
    false
}
