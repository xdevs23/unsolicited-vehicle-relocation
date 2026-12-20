// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};

use uvr_gfx10_desc::decode_gfx10_inline_sampler_descriptor;
use uvr_shader_core::{BlockId, ResourceBinding, SamplerDesc, WaveSize};

use crate::cfg::ControlFlowGraph;
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::descriptor_flow::{DescriptorFlowAnalysis, ResolvedBindings};
use crate::descriptor_track::{
    DescriptorFetchKind, GFX10_SGPR_COUNT, SAMPLER_SLOT_STRIDE_BYTES, inst_written_sgpr_range,
    smem_load_dwords,
};
use crate::opcodes::{SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOPK_OP_MOVK_I32};
use crate::operand::{ScalarDst, SrcOperand};

#[derive(Clone, Copy, PartialEq, Eq)]
enum SgprConst {
    Unvisited,
    Known(u32),
    Unknown,
}

type SgprState = [SgprConst; GFX10_SGPR_COUNT];

const fn meet_value(a: SgprConst, b: SgprConst) -> SgprConst {
    match (a, b) {
        (SgprConst::Unvisited, other) | (other, SgprConst::Unvisited) => other,
        (SgprConst::Known(x), SgprConst::Known(y)) if x == y => SgprConst::Known(x),
        _ => SgprConst::Unknown,
    }
}

fn eval_const_src32(src: SrcOperand, state: &SgprState) -> SgprConst {
    match src {
        SrcOperand::Literal(bits) => SgprConst::Known(bits),
        SrcOperand::InlineInt(val) => SgprConst::Known(u32::from_ne_bytes(val.to_ne_bytes())),
        SrcOperand::InlineFloat(kind) => SgprConst::Known(kind.f32_bits()),
        SrcOperand::Null => SgprConst::Known(0),
        SrcOperand::Sgpr(reg) => state
            .get(usize::from(reg))
            .copied()
            .unwrap_or(SgprConst::Unknown),
        _ => SgprConst::Unknown,
    }
}

fn eval_const_src64(src: SrcOperand, state: &SgprState) -> (SgprConst, SgprConst) {
    match src {
        SrcOperand::InlineInt(val) => {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = i64::from(val).to_le_bytes();
            (
                SgprConst::Known(u32::from_le_bytes([b0, b1, b2, b3])),
                SgprConst::Known(u32::from_le_bytes([b4, b5, b6, b7])),
            )
        }
        SrcOperand::InlineFloat(kind) => {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = kind.f64_bits().to_le_bytes();
            (
                SgprConst::Known(u32::from_le_bytes([b0, b1, b2, b3])),
                SgprConst::Known(u32::from_le_bytes([b4, b5, b6, b7])),
            )
        }
        SrcOperand::Literal(bits) => (SgprConst::Known(bits), SgprConst::Known(0)),
        SrcOperand::Null => (SgprConst::Known(0), SgprConst::Known(0)),
        SrcOperand::Sgpr(reg) => {
            let lo = state
                .get(usize::from(reg))
                .copied()
                .unwrap_or(SgprConst::Unknown);
            let hi = state
                .get(usize::from(reg.saturating_add(1)))
                .copied()
                .unwrap_or(SgprConst::Unknown);
            (lo, hi)
        }
        _ => (SgprConst::Unknown, SgprConst::Unknown),
    }
}

fn step_inst(kind: &Gfx10InstKind, wave_size: WaveSize, state: &mut SgprState) {
    match kind {
        Gfx10InstKind::Sopk {
            op: SOPK_OP_MOVK_I32,
            sdst: ScalarDst::Sgpr(reg),
            simm16,
            ..
        } => {
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = SgprConst::Known(u32::from_ne_bytes(i32::from(*simm16).to_ne_bytes()));
            }
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let val = eval_const_src32(*src0, state);
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = val;
            }
        }
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B64,
            sdst: ScalarDst::Sgpr(reg),
            src0,
        } => {
            let (lo, hi) = eval_const_src64(*src0, state);
            if let Some(slot) = state.get_mut(usize::from(*reg)) {
                *slot = lo;
            }
            if let Some(slot) = state.get_mut(usize::from(reg.saturating_add(1))) {
                *slot = hi;
            }
        }
        _ => {
            if let Some((start, end)) = inst_written_sgpr_range(kind, wave_size) {
                for reg in start..end {
                    if let Some(slot) = state.get_mut(usize::from(reg)) {
                        *slot = SgprConst::Unknown;
                    }
                }
            }
        }
    }
}

fn read_const_quad(state: &SgprState, base: u8) -> Option<[u32; 4]> {
    let idx = usize::from(base);
    let slice = state.get(idx..idx.checked_add(4)?)?;
    match *slice {
        [
            SgprConst::Known(w0),
            SgprConst::Known(w1),
            SgprConst::Known(w2),
            SgprConst::Known(w3),
        ] => Some([w0, w1, w2, w3]),
        _ => None,
    }
}

fn find_inline_sampler_pcs(
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
) -> HashMap<(BlockId, usize), SamplerDesc> {
    let block_count = cfg.blocks.len();
    let mut entry_states = vec![[SgprConst::Unvisited; GFX10_SGPR_COUNT]; block_count];
    let mut exit_states = vec![[SgprConst::Unvisited; GFX10_SGPR_COUNT]; block_count];
    let mut visited = vec![false; block_count];

    let mut changed = true;
    while changed {
        changed = false;
        for (idx, block) in cfg.blocks.iter().enumerate() {
            let mut next_entry = if idx == 0 {
                [SgprConst::Unknown; GFX10_SGPR_COUNT]
            } else {
                [SgprConst::Unvisited; GFX10_SGPR_COUNT]
            };
            let mut has_input = idx == 0;
            for &pred in &block.preds {
                let Ok(pred_idx) = usize::try_from(pred.0) else {
                    continue;
                };
                if pred_idx < block_count && visited[pred_idx] {
                    has_input = true;
                    for reg in 0..GFX10_SGPR_COUNT {
                        next_entry[reg] = meet_value(next_entry[reg], exit_states[pred_idx][reg]);
                    }
                }
            }
            if !has_input {
                continue;
            }
            if visited[idx] && next_entry == entry_states[idx] {
                continue;
            }
            entry_states[idx] = next_entry;
            visited[idx] = true;
            let mut cur = next_entry;
            for inst in &program.instructions[block.inst_start..block.inst_end] {
                step_inst(&inst.kind, program.wave_size, &mut cur);
            }
            if cur != exit_states[idx] {
                exit_states[idx] = cur;
                changed = true;
            }
        }
    }

    let mut inline_pcs = HashMap::new();
    for (idx, block) in cfg.blocks.iter().enumerate() {
        if !visited[idx] {
            continue;
        }
        let mut cur = entry_states[idx];
        for inst in &program.instructions[block.inst_start..block.inst_end] {
            if let Gfx10InstKind::Mimg {
                op: op @ 0x20..=0x5F,
                ssamp,
                ..
            } = inst.kind
                && let Some(words) = read_const_quad(&cur, ssamp)
            {
                let desc = decode_gfx10_inline_sampler_descriptor(words, (op & 0x08) != 0);
                inline_pcs.extend([((block.id, inst.pc), desc)]);
            }
            step_inst(&inst.kind, program.wave_size, &mut cur);
        }
    }
    inline_pcs
}

fn compute_first_inline_slot(
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    descriptor_fetch_pcs: &HashMap<usize, DescriptorFetchKind>,
    descriptor_flow: &DescriptorFlowAnalysis,
    explicit_bindings: &[ResourceBinding],
    inline_pcs: &HashMap<(BlockId, usize), SamplerDesc>,
) -> u32 {
    let mut max_dynamic: Option<u32> = None;
    let mut record_dynamic = |slot: u32| {
        max_dynamic = Some(max_dynamic.map_or(slot, |prev| prev.max(slot)));
    };

    for binding in explicit_bindings {
        if binding.kind.is_sampler() || binding.set == 2 {
            record_dynamic(binding.binding);
        }
    }

    for inst in &program.instructions {
        if descriptor_flow.is_sampler_heap_fetch(inst.pc)
            || descriptor_flow.is_table_fetch(inst.pc)
            || descriptor_flow.is_spill_fetch(inst.pc)
            || descriptor_fetch_pcs.get(&inst.pc) != Some(&DescriptorFetchKind::Sampler16)
        {
            continue;
        }
        if let Gfx10InstKind::Smem { op, offset, .. } = inst.kind {
            let count = u32::from(smem_load_dwords(op) / 4);
            let Ok(byte_offset) = u32::try_from(offset) else {
                continue;
            };
            if count > 0 {
                let base_slot = byte_offset / SAMPLER_SLOT_STRIDE_BYTES;
                record_dynamic(base_slot.saturating_add(count - 1));
            }
        }
    }

    for block in &cfg.blocks {
        for inst in &program.instructions[block.inst_start..block.inst_end] {
            if let Gfx10InstKind::Mimg {
                op: 0x20..=0x5F,
                ssamp,
                ..
            } = inst.kind
                && !inline_pcs.contains_key(&(block.id, inst.pc))
                && !descriptor_flow.is_sampler_heap_mimg(block.id, inst.pc)
            {
                match descriptor_flow.resolve_descriptor_bindings(block.id, inst.pc, ssamp, 4) {
                    Ok(ResolvedBindings::Single(binding)) => record_dynamic(binding),
                    Ok(ResolvedBindings::Multi(bindings)) => {
                        for binding in bindings {
                            record_dynamic(binding);
                        }
                    }
                    Ok(ResolvedBindings::Fallback) | Err(_) => {
                        record_dynamic(u32::from(ssamp / 4));
                    }
                }
            }
        }
    }

    max_dynamic.map_or(0, |slot| slot.saturating_add(1))
}

pub struct InlineSamplerTracker {
    inline_pcs: HashMap<(BlockId, usize), SamplerDesc>,
    next_slot: u32,
    slot_by_desc: HashMap<SamplerDesc, u32>,
    desc_by_slot: BTreeMap<u32, SamplerDesc>,
}

impl InlineSamplerTracker {
    #[must_use]
    pub fn analyze(
        program: &DecodedProgram,
        cfg: &ControlFlowGraph,
        descriptor_fetch_pcs: &HashMap<usize, DescriptorFetchKind>,
        descriptor_flow: &DescriptorFlowAnalysis,
        explicit_bindings: &[ResourceBinding],
    ) -> Self {
        let inline_pcs = find_inline_sampler_pcs(program, cfg);
        let next_slot = compute_first_inline_slot(
            program,
            cfg,
            descriptor_fetch_pcs,
            descriptor_flow,
            explicit_bindings,
            &inline_pcs,
        );
        Self {
            inline_pcs,
            next_slot,
            slot_by_desc: HashMap::new(),
            desc_by_slot: BTreeMap::new(),
        }
    }

    pub fn resolve_for_op(&mut self, block: BlockId, pc: usize) -> Option<u32> {
        let desc = self.inline_pcs.get(&(block, pc)).copied()?;
        if let Some(&slot) = self.slot_by_desc.get(&desc) {
            return Some(slot);
        }
        let slot = self.next_slot;
        self.next_slot = self.next_slot.saturating_add(1);
        self.slot_by_desc.extend([(desc, slot)]);
        self.desc_by_slot.extend([(slot, desc)]);
        Some(slot)
    }

    #[must_use]
    pub const fn bindings_by_slot(&self) -> &BTreeMap<u32, SamplerDesc> {
        &self.desc_by_slot
    }
}
