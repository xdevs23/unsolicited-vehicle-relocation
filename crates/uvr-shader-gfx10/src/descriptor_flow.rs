// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_shader_core::{BlockId, DecodedContainer, IrErrorKind, ShaderError, UserSgprContent};

use crate::cfg::ControlFlowGraph;
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::descriptor_flow_lattice::{
    ConflictSources, SgprFlowState, SgprOrigin, build_entry_state, meet_origin, step_flow_inst,
};
use crate::descriptor_track::{
    GFX10_SGPR_COUNT, inst_reads_scalar_range, inst_uses_resource_descriptor, mimg_uses_sampler,
    smem_is_cache_op, smem_load_dwords, smem_uses_buffer_descriptor,
};
use crate::opcodes::{SOP1_OP_MOV_B32, SOP1_OP_MOV_B64};
use crate::operand::ScalarDst;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorHeapKind {
    Sampler,
    Resource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MimgSamplerSource {
    InlineConst,
    SamplerHeap,
    TableBinding,
}

#[derive(Debug, Default)]
pub struct DescriptorFlowAnalysis {
    sampler_heap_fetch_pcs: HashSet<usize>,
    mimg_sampler_sources: HashMap<(BlockId, usize), MimgSamplerSource>,
}

impl DescriptorFlowAnalysis {
    pub(crate) fn record_sampler_heap_fetch(&mut self, pc: usize) {
        if !self.sampler_heap_fetch_pcs.contains(&pc) {
            let inserted = self.sampler_heap_fetch_pcs.insert(pc);
            debug_assert!(inserted);
        }
    }

    #[must_use]
    pub fn is_sampler_heap_fetch(&self, pc: usize) -> bool {
        self.sampler_heap_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_sampler_heap_mimg(&self, block: BlockId, pc: usize) -> bool {
        self.mimg_sampler_sources.get(&(block, pc)) == Some(&MimgSamplerSource::SamplerHeap)
    }
}

const fn is_clean_sgpr_copy(kind: &Gfx10InstKind) -> bool {
    matches!(
        kind,
        Gfx10InstKind::Sop1 {
            op: SOP1_OP_MOV_B32 | SOP1_OP_MOV_B64,
            sdst: ScalarDst::Sgpr(_),
            ..
        }
    )
}

const fn origin_reaches_sampler_heap_base(origin: SgprOrigin) -> bool {
    match origin {
        SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::SAMPLER_HEAP_BASE),
        _ => false,
    }
}

fn validate_smem_heap_fetch(
    block: BlockId,
    kind: &Gfx10InstKind,
    state: &SgprFlowState,
) -> Result<(), ShaderError> {
    let Gfx10InstKind::Smem {
        op, sdata, sbase, ..
    } = *kind
    else {
        return Ok(());
    };
    if smem_is_cache_op(op) {
        return Ok(());
    }
    let lo = state
        .get(usize::from(sbase))
        .copied()
        .unwrap_or(SgprOrigin::Unknown);
    if !origin_reaches_sampler_heap_base(lo) {
        return Ok(());
    }
    let hi = state
        .get(usize::from(sbase.saturating_add(1)))
        .copied()
        .unwrap_or(SgprOrigin::Unknown);
    let valid_base =
        lo == SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) && hi == SgprOrigin::Const(0);
    let valid_load = !smem_uses_buffer_descriptor(op)
        && matches!(smem_load_dwords(op), 4 | 8)
        && matches!(sdata, ScalarDst::Sgpr(_));
    if !valid_base || !valid_load {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource,
        });
    }
    Ok(())
}

fn validate_sampler_heap_reads(
    block: BlockId,
    kind: &Gfx10InstKind,
    state: &SgprFlowState,
) -> Result<(), ShaderError> {
    if is_clean_sgpr_copy(kind) {
        return Ok(());
    }
    for (reg_idx, &origin) in state.iter().enumerate() {
        if !matches!(
            origin,
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                ..
            }
        ) {
            continue;
        }
        let Ok(reg) = u8::try_from(reg_idx) else {
            continue;
        };
        let reg_end = reg.saturating_add(1);
        if inst_reads_scalar_range(kind, reg, reg_end) {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            });
        }
        if inst_uses_resource_descriptor(kind, reg, reg_end) {
            return Err(ShaderError::InvalidIr {
                block,
                reason: IrErrorKind::ConflictingDescriptorSource,
            });
        }
    }
    Ok(())
}

fn classify_mimg_sampler(
    block: BlockId,
    ssamp: u8,
    state: &SgprFlowState,
) -> Result<MimgSamplerSource, ShaderError> {
    let idx = usize::from(ssamp);
    let Some(slice) = idx.checked_add(4).and_then(|end| state.get(idx..end)) else {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource,
        });
    };
    if slice.iter().all(|o| matches!(o, SgprOrigin::Const(_))) {
        return Ok(MimgSamplerSource::InlineConst);
    }
    if matches!(
        *slice,
        [
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 0
            },
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 1
            },
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 2
            },
            SgprOrigin::HeapFetch {
                heap: DescriptorHeapKind::Sampler,
                lane: 3
            },
        ]
    ) {
        return Ok(MimgSamplerSource::SamplerHeap);
    }
    let has_heap = slice.iter().any(|o| match *o {
        SgprOrigin::HeapFetch { .. } => true,
        SgprOrigin::Conflict(sources) => {
            sources.contains(ConflictSources::SAMPLER_HEAP_FETCH)
                || sources.contains(ConflictSources::RESOURCE_HEAP_FETCH)
        }
        _ => false,
    });
    if has_heap {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource,
        });
    }
    let has_const = slice.iter().any(|o| match *o {
        SgprOrigin::Const(_) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::CONST),
        _ => false,
    });
    let has_table = slice.iter().any(|o| match *o {
        SgprOrigin::TableFetch { .. } => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::TABLE_FETCH),
        _ => false,
    });
    if has_const && has_table {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource,
        });
    }
    Ok(MimgSamplerSource::TableBinding)
}

pub fn analyze_descriptor_flow(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
) -> Result<DescriptorFlowAnalysis, ShaderError> {
    let block_count = cfg.blocks.len();
    let entry_init = build_entry_state(container);
    let mut entry_states = vec![[SgprOrigin::Unvisited; GFX10_SGPR_COUNT]; block_count];
    let mut exit_states = vec![[SgprOrigin::Unvisited; GFX10_SGPR_COUNT]; block_count];
    let mut visited = vec![false; block_count];

    let mut changed = true;
    while changed {
        changed = false;
        for (idx, block) in cfg.blocks.iter().enumerate() {
            let mut next_entry = if idx == 0 {
                entry_init
            } else {
                [SgprOrigin::Unvisited; GFX10_SGPR_COUNT]
            };
            let mut has_input = idx == 0;
            for &pred in &block.preds {
                let Ok(pred_idx) = usize::try_from(pred.0) else {
                    continue;
                };
                if pred_idx < block_count && visited[pred_idx] {
                    has_input = true;
                    for reg in 0..GFX10_SGPR_COUNT {
                        next_entry[reg] = meet_origin(next_entry[reg], exit_states[pred_idx][reg]);
                    }
                }
            }
            if !has_input || (visited[idx] && next_entry == entry_states[idx]) {
                continue;
            }
            entry_states[idx] = next_entry;
            visited[idx] = true;
            let mut cur = next_entry;
            let mut none_out = None;
            for inst in &program.instructions[block.inst_start..block.body_end] {
                if cfg.folded_execz_pcs.contains(&inst.pc) {
                    continue;
                }
                step_flow_inst(
                    &inst.kind,
                    program.wave_size,
                    &mut cur,
                    inst.pc,
                    &mut none_out,
                );
            }
            if cur != exit_states[idx] {
                exit_states[idx] = cur;
                changed = true;
            }
        }
    }

    let mut analysis = DescriptorFlowAnalysis::default();
    for (idx, block) in cfg.blocks.iter().enumerate() {
        if !visited[idx] {
            continue;
        }
        let mut cur = entry_states[idx];
        for inst in &program.instructions[block.inst_start..block.body_end] {
            if cfg.folded_execz_pcs.contains(&inst.pc) {
                continue;
            }
            validate_smem_heap_fetch(block.id, &inst.kind, &cur)?;
            validate_sampler_heap_reads(block.id, &inst.kind, &cur)?;
            if let Gfx10InstKind::Mimg { op, ssamp, .. } = inst.kind
                && mimg_uses_sampler(op)
            {
                let source = classify_mimg_sampler(block.id, ssamp, &cur)?;
                if let Some(prev) = analysis
                    .mimg_sampler_sources
                    .insert((block.id, inst.pc), source)
                    && prev != source
                {
                    return Err(ShaderError::InvalidIr {
                        block: block.id,
                        reason: IrErrorKind::ConflictingDescriptorSource,
                    });
                }
            }
            let mut out_ref = Some(&mut analysis);
            step_flow_inst(
                &inst.kind,
                program.wave_size,
                &mut cur,
                inst.pc,
                &mut out_ref,
            );
        }
    }

    Ok(analysis)
}
