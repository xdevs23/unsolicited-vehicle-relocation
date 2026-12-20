// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    BlockId, DecodedContainer, RootArgumentLayout, UserSgprContent, UserSgprSlot, WaveSize,
};

use crate::decoder::Gfx10InstKind;
use crate::descriptor_flow::{DescriptorFlowAnalysis, DescriptorHeapKind, TableFetchInfo};
use crate::descriptor_track::{
    DESCRIPTOR_SLOT_STRIDE_BYTES, GFX10_SGPR_COUNT, SAMPLER_SLOT_STRIDE_BYTES,
    inst_written_sgpr_range, smem_load_dwords, smem_uses_buffer_descriptor,
};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP2_OP_AND_B32, SOP2_OP_OR_B32, SOPK_OP_MOVK_I32,
};
use crate::operand::{SMEM_SOFFSET_NULL, ScalarDst, SrcOperand};
use crate::spill_table::{
    SpillLoadSite, eval_sop2_bitwise_origin, seed_spill_table_pointer, step_smem_spill_load,
};

#[derive(Clone, Copy)]
pub(crate) struct FlowStepEnv<'a> {
    pub(crate) wave_size: WaveSize,
    pub(crate) root_layout: &'a RootArgumentLayout,
    pub(crate) spilled_slots: &'a [UserSgprSlot],
}

const RESOURCE_TABLE_STRIDE_DWORDS: u8 = 8;
const SAMPLER_TABLE_STRIDE_DWORDS: u8 = 4;
const MAX_TABLE_CANDIDATES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ConflictSources(u16);

impl ConflictSources {
    pub(crate) const CONST: Self = Self(1 << 0);
    pub(crate) const USER_OTHER: Self = Self(1 << 1);
    pub(crate) const SAMPLER_HEAP_BASE: Self = Self(1 << 2);
    pub(crate) const RESOURCE_HEAP_BASE: Self = Self(1 << 3);
    pub(crate) const TABLE_FETCH: Self = Self(1 << 4);
    pub(crate) const SAMPLER_HEAP_FETCH: Self = Self(1 << 5);
    pub(crate) const RESOURCE_HEAP_FETCH: Self = Self(1 << 6);
    pub(crate) const UNKNOWN: Self = Self(1 << 7);
    pub(crate) const ROOT_DESCRIPTOR: Self = Self(1 << 8);
    pub(crate) const SPILL_TABLE_PTR: Self = Self(1 << 9);

    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    pub(crate) const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

pub(crate) fn table_stride_bytes(root_layout: &RootArgumentLayout, parameter: u32) -> u32 {
    if root_layout.table_is_sampler(parameter) == Some(true) {
        SAMPLER_SLOT_STRIDE_BYTES
    } else {
        DESCRIPTOR_SLOT_STRIDE_BYTES
    }
}

pub(crate) fn table_stride_dwords(root_layout: &RootArgumentLayout, parameter: u32) -> u8 {
    if root_layout.table_is_sampler(parameter) == Some(true) {
        SAMPLER_TABLE_STRIDE_DWORDS
    } else {
        RESOURCE_TABLE_STRIDE_DWORDS
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum SgprOrigin {
    Unvisited,
    Const(u32),
    UserBase(UserSgprContent),
    RootDescriptorLo {
        parameter: u32,
    },
    RootDescriptorHi {
        parameter: u32,
    },
    SpillTablePtrLo,
    SpillTablePtrHi,
    TableFetch {
        parameter: u32,
        slot: u32,
    },
    TableSet {
        entries: BTreeSet<(u32, u32)>,
        has_unknown: bool,
    },
    HeapFetch {
        heap: DescriptorHeapKind,
        lane: u8,
    },
    Unknown,
    Conflict(ConflictSources),
}

pub(crate) type SgprFlowState = [SgprOrigin; GFX10_SGPR_COUNT];

pub(crate) fn unvisited_flow_state() -> SgprFlowState {
    std::array::from_fn(|_| SgprOrigin::Unvisited)
}

const fn origin_source_flag(origin: &SgprOrigin) -> ConflictSources {
    match origin {
        SgprOrigin::Const(_) => ConflictSources::CONST,
        SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) => {
            ConflictSources::SAMPLER_HEAP_BASE
        }
        SgprOrigin::UserBase(UserSgprContent::ResourceHeapBase) => {
            ConflictSources::RESOURCE_HEAP_BASE
        }
        SgprOrigin::UserBase(UserSgprContent::RootDescriptor { .. })
        | SgprOrigin::RootDescriptorLo { .. }
        | SgprOrigin::RootDescriptorHi { .. } => ConflictSources::ROOT_DESCRIPTOR,
        SgprOrigin::SpillTablePtrLo | SgprOrigin::SpillTablePtrHi => {
            ConflictSources::SPILL_TABLE_PTR
        }
        SgprOrigin::UserBase(_) => ConflictSources::USER_OTHER,
        SgprOrigin::TableFetch { .. } => ConflictSources::TABLE_FETCH,
        SgprOrigin::TableSet { has_unknown, .. } => {
            if *has_unknown {
                ConflictSources::TABLE_FETCH.union(ConflictSources::UNKNOWN)
            } else {
                ConflictSources::TABLE_FETCH
            }
        }
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            ..
        } => ConflictSources::SAMPLER_HEAP_FETCH,
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Resource,
            ..
        } => ConflictSources::RESOURCE_HEAP_FETCH,
        SgprOrigin::Unknown | SgprOrigin::Unvisited => ConflictSources::UNKNOWN,
        SgprOrigin::Conflict(flags) => *flags,
    }
}

fn push_table_candidates(
    origin: &SgprOrigin,
    out: &mut BTreeSet<(u32, u32)>,
    has_unknown: &mut bool,
) -> bool {
    match origin {
        SgprOrigin::TableFetch { parameter, slot } => {
            out.extend([(*parameter, *slot)]);
            true
        }
        SgprOrigin::TableSet {
            entries,
            has_unknown: u,
        } => {
            out.extend(entries.iter().copied());
            *has_unknown |= *u;
            true
        }
        SgprOrigin::Unknown => {
            *has_unknown = true;
            true
        }
        _ => false,
    }
}

pub(crate) fn meet_origin(a: &SgprOrigin, b: &SgprOrigin) -> SgprOrigin {
    if *a == SgprOrigin::Unvisited {
        return b.clone();
    }
    if *b == SgprOrigin::Unvisited || a == b {
        return a.clone();
    }
    let mut merged = BTreeSet::new();
    let mut has_unknown = false;
    if push_table_candidates(a, &mut merged, &mut has_unknown)
        && push_table_candidates(b, &mut merged, &mut has_unknown)
        && !merged.is_empty()
    {
        if merged.len() > MAX_TABLE_CANDIDATES {
            let flags = if has_unknown {
                ConflictSources::TABLE_FETCH.union(ConflictSources::UNKNOWN)
            } else {
                ConflictSources::TABLE_FETCH
            };
            return SgprOrigin::Conflict(flags);
        }
        if !has_unknown
            && merged.len() == 1
            && let Some(&(parameter, slot)) = merged.iter().next()
        {
            return SgprOrigin::TableFetch { parameter, slot };
        }
        return SgprOrigin::TableSet {
            entries: merged,
            has_unknown,
        };
    }
    SgprOrigin::Conflict(origin_source_flag(a).union(origin_source_flag(b)))
}

fn eval_src32(src: SrcOperand, state: &SgprFlowState) -> SgprOrigin {
    match src {
        SrcOperand::Literal(bits) => SgprOrigin::Const(bits),
        SrcOperand::InlineInt(val) => SgprOrigin::Const(u32::from_ne_bytes(val.to_ne_bytes())),
        SrcOperand::InlineFloat(kind) => SgprOrigin::Const(kind.f32_bits()),
        SrcOperand::Null => SgprOrigin::Const(0),
        SrcOperand::Sgpr(reg) => state
            .get(usize::from(reg))
            .cloned()
            .unwrap_or(SgprOrigin::Unknown),
        _ => SgprOrigin::Unknown,
    }
}

fn eval_src64(src: SrcOperand, state: &SgprFlowState) -> (SgprOrigin, SgprOrigin) {
    match src {
        SrcOperand::InlineInt(val) => {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = i64::from(val).to_le_bytes();
            (
                SgprOrigin::Const(u32::from_le_bytes([b0, b1, b2, b3])),
                SgprOrigin::Const(u32::from_le_bytes([b4, b5, b6, b7])),
            )
        }
        SrcOperand::InlineFloat(kind) => {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = kind.f64_bits().to_le_bytes();
            (
                SgprOrigin::Const(u32::from_le_bytes([b0, b1, b2, b3])),
                SgprOrigin::Const(u32::from_le_bytes([b4, b5, b6, b7])),
            )
        }
        SrcOperand::Literal(bits) => (SgprOrigin::Const(bits), SgprOrigin::Const(0)),
        SrcOperand::Null => (SgprOrigin::Const(0), SgprOrigin::Const(0)),
        SrcOperand::Sgpr(reg) => {
            let lo = state
                .get(usize::from(reg))
                .cloned()
                .unwrap_or(SgprOrigin::Unknown);
            let hi = state
                .get(usize::from(reg.saturating_add(1)))
                .cloned()
                .unwrap_or(SgprOrigin::Unknown);
            (lo, hi)
        }
        _ => (SgprOrigin::Unknown, SgprOrigin::Unknown),
    }
}

pub(crate) fn build_entry_state(container: &DecodedContainer) -> SgprFlowState {
    let mut entry: SgprFlowState = std::array::from_fn(|_| SgprOrigin::Unknown);
    let hw_limit = u32::from(container.register_contract.user_sgpr_count);
    for slot in &container.user_sgpr_layout.slots {
        let count = slot.sgpr_count();
        let Some(end) = u32::from(slot.first_sgpr).checked_add(count) else {
            continue;
        };
        if end > hw_limit {
            continue;
        }
        for i in 0..count {
            if let Ok(reg) = usize::try_from(u32::from(slot.first_sgpr).saturating_add(i))
                && reg < GFX10_SGPR_COUNT
            {
                entry[reg] = match slot.content {
                    UserSgprContent::RootDescriptor { parameter } if i == 0 => {
                        SgprOrigin::RootDescriptorLo { parameter }
                    }
                    UserSgprContent::RootDescriptor { parameter } => {
                        SgprOrigin::RootDescriptorHi { parameter }
                    }
                    other => SgprOrigin::UserBase(other),
                };
            }
        }
    }
    seed_spill_table_pointer(container, &mut entry);
    entry
}

#[derive(Clone, Copy)]
struct SmemFlowLoad {
    dst: u8,
    dwords: u8,
    sbase: u8,
    soffset: u8,
    offset: i32,
}

pub(crate) fn fill_lanes(
    state: &mut SgprFlowState,
    dst: u8,
    dwords: u8,
    mut make: impl FnMut(u8) -> SgprOrigin,
) {
    for lane in 0..dwords {
        if let Some(slot) = state.get_mut(usize::from(dst.saturating_add(lane))) {
            *slot = make(lane);
        }
    }
}

fn step_smem_descriptor_load(
    load: SmemFlowLoad,
    env: FlowStepEnv<'_>,
    state: &mut SgprFlowState,
    block: BlockId,
    pc: usize,
    analysis: &mut Option<&mut DescriptorFlowAnalysis>,
) {
    let SmemFlowLoad {
        dst,
        dwords,
        sbase,
        soffset,
        offset,
    } = load;
    let lo = state
        .get(usize::from(sbase))
        .cloned()
        .unwrap_or(SgprOrigin::Unknown);
    let hi = state
        .get(usize::from(sbase.saturating_add(1)))
        .cloned()
        .unwrap_or(SgprOrigin::Unknown);
    match (lo, hi) {
        (SgprOrigin::SpillTablePtrLo, SgprOrigin::SpillTablePtrHi)
            if soffset == SMEM_SOFFSET_NULL && !env.spilled_slots.is_empty() =>
        {
            step_smem_spill_load(
                SpillLoadSite {
                    block,
                    pc,
                    dst,
                    dwords,
                    offset,
                },
                env.spilled_slots,
                state,
                analysis,
            );
        }
        (SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase), SgprOrigin::Const(0))
            if matches!(dwords, 4 | 8) =>
        {
            if let Some(out) = analysis.as_mut() {
                out.record_sampler_heap_fetch(pc);
            }
            fill_lanes(state, dst, dwords, |lane| SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: lane % 4,
            });
        }
        (SgprOrigin::UserBase(UserSgprContent::ResourceHeapBase), SgprOrigin::Const(_))
            if matches!(dwords, 4 | 8 | 16) =>
        {
            if let Some(out) = analysis.as_mut() {
                out.record_resource_heap_fetch(pc);
            }
            fill_lanes(state, dst, dwords, |lane| SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Resource,
                lane: lane % 8,
            });
        }
        (
            SgprOrigin::UserBase(UserSgprContent::DescriptorTable { parameter, .. }),
            SgprOrigin::Const(_),
        ) if soffset == SMEM_SOFFSET_NULL && matches!(dwords, 4 | 8 | 16) => {
            let stride = table_stride_bytes(env.root_layout, parameter);
            if let Ok(byte_off) = u32::try_from(offset)
                && byte_off.is_multiple_of(stride)
            {
                let base_slot = byte_off / stride;
                let slot_dwords = table_stride_dwords(env.root_layout, parameter);
                if let Some(out) = analysis.as_mut() {
                    let desc_count = (dwords / slot_dwords).max(1);
                    let bindings = (0..desc_count)
                        .map(|idx| {
                            env.root_layout
                                .table_binding(parameter, base_slot.saturating_add(u32::from(idx)))
                        })
                        .collect();
                    out.record_table_fetch(
                        block,
                        pc,
                        TableFetchInfo {
                            slot_dwords,
                            bindings,
                        },
                    );
                }
                fill_lanes(state, dst, dwords, |lane| SgprOrigin::TableFetch {
                    parameter,
                    slot: base_slot.saturating_add(u32::from(lane / slot_dwords)),
                });
            } else {
                fill_lanes(state, dst, dwords, |_| SgprOrigin::Unknown);
            }
        }
        _ => fill_lanes(state, dst, dwords, |_| SgprOrigin::Unknown),
    }
}

pub(crate) fn step_flow_inst(
    kind: &Gfx10InstKind,
    env: FlowStepEnv<'_>,
    state: &mut SgprFlowState,
    block: BlockId,
    pc: usize,
    analysis: &mut Option<&mut DescriptorFlowAnalysis>,
) {
    match kind {
        Gfx10InstKind::Sopk {
            op: SOPK_OP_MOVK_I32,
            sdst: ScalarDst::Sgpr(reg),
            simm16,
            ..
        } => {
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = SgprOrigin::Const(u32::from_ne_bytes(i32::from(*simm16).to_ne_bytes()));
            }
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let val = eval_src32(*src0, state);
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = val;
            }
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B64,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let (lo, hi) = eval_src64(*src0, state);
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = lo;
            }
            if let Some(slot) = state.get_mut(usize::from(reg.saturating_add(1))) {
                *slot = hi;
            }
        }
        Gfx10InstKind::Sop2 {
            op: op @ (SOP2_OP_AND_B32 | SOP2_OP_OR_B32),
            sdst: ScalarDst::Sgpr(reg),
            src0,
            src1,
        } => {
            let val =
                eval_sop2_bitwise_origin(*op, eval_src32(*src0, state), eval_src32(*src1, state));
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = val;
            }
        }
        Gfx10InstKind::Smem {
            op,
            sdata: ScalarDst::Sgpr(dst),
            sbase,
            soffset,
            offset,
            ..
        } if !smem_uses_buffer_descriptor(*op)
            && matches!(smem_load_dwords(*op), 1 | 2 | 4 | 8 | 16) =>
        {
            step_smem_descriptor_load(
                SmemFlowLoad {
                    dst: *dst,
                    dwords: smem_load_dwords(*op),
                    sbase: *sbase,
                    soffset: *soffset,
                    offset: *offset,
                },
                env,
                state,
                block,
                pc,
                analysis,
            );
        }
        _ => {
            if let Some((start, end)) = inst_written_sgpr_range(kind, env.wave_size) {
                for reg in start..end {
                    if let Some(slot) = state.get_mut(usize::from(reg)) {
                        *slot = SgprOrigin::Unknown;
                    }
                }
            }
        }
    }
}
