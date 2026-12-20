// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_shader_core::{
    BlockId, DecodedContainer, IrErrorKind, RootArgumentLayout, ShaderError, UserSgprContent,
};

use crate::cfg::ControlFlowGraph;
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::descriptor_flow_lattice::{
    ConflictSources, SgprFlowState, SgprOrigin, build_entry_state, meet_origin, step_flow_inst,
    unvisited_flow_state,
};
use crate::descriptor_flow_resolve::{
    DescriptorOriginResolution, record_inst_descriptor_resolutions, validate_smem_table_fetch,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedBindings {
    Single(u32),
    Multi(Vec<u32>),
    Fallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TableFetchInfo {
    pub(crate) slot_dwords: u8,
    pub(crate) bindings: Vec<Option<u32>>,
}

#[derive(Debug, Default)]
pub struct DescriptorFlowAnalysis {
    sampler_heap_fetch_pcs: HashSet<usize>,
    table_fetch_pcs: HashSet<usize>,
    table_fetches: HashMap<(BlockId, usize), TableFetchInfo>,
    resource_heap_fetch_pcs: HashSet<usize>,
    mimg_sampler_sources: HashMap<(BlockId, usize), MimgSamplerSource>,
    descriptor_resolutions: HashMap<(BlockId, usize, u8, u8), DescriptorOriginResolution>,
    max_resolved_resource_binding: Option<u32>,
}

impl DescriptorFlowAnalysis {
    pub(crate) fn record_sampler_heap_fetch(&mut self, pc: usize) {
        self.sampler_heap_fetch_pcs.extend([pc]);
    }

    pub(crate) fn record_table_fetch(&mut self, block: BlockId, pc: usize, info: TableFetchInfo) {
        self.table_fetch_pcs.extend([pc]);
        self.table_fetches.extend([((block, pc), info)]);
    }

    pub(crate) fn record_resource_heap_fetch(&mut self, pc: usize) {
        self.resource_heap_fetch_pcs.extend([pc]);
    }

    pub(crate) fn record_descriptor_resolution(
        &mut self,
        block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
        is_sampler: bool,
        resolution: DescriptorOriginResolution,
    ) {
        if !is_sampler {
            match &resolution {
                DescriptorOriginResolution::Single(b) => {
                    self.max_resolved_resource_binding =
                        Some(self.max_resolved_resource_binding.map_or(*b, |m| m.max(*b)));
                }
                DescriptorOriginResolution::Multi(bindings) => {
                    for &b in bindings {
                        self.max_resolved_resource_binding =
                            Some(self.max_resolved_resource_binding.map_or(b, |m| m.max(b)));
                    }
                }
                DescriptorOriginResolution::ResourceHeap | DescriptorOriginResolution::Error(_) => {
                }
            }
        }
        self.descriptor_resolutions
            .extend([((block, pc, base_sgpr, dwords), resolution)]);
    }

    pub(crate) fn mimg_sampler_source(
        &self,
        block: BlockId,
        pc: usize,
    ) -> Option<MimgSamplerSource> {
        self.mimg_sampler_sources.get(&(block, pc)).copied()
    }

    pub(crate) fn table_fetch_info(&self, block: BlockId, pc: usize) -> Option<&TableFetchInfo> {
        self.table_fetches.get(&(block, pc))
    }

    #[must_use]
    pub const fn max_resolved_resource_binding(&self) -> Option<u32> {
        self.max_resolved_resource_binding
    }

    #[must_use]
    pub fn is_sampler_heap_fetch(&self, pc: usize) -> bool {
        self.sampler_heap_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_table_fetch(&self, pc: usize) -> bool {
        self.table_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_resource_heap_fetch(&self, pc: usize) -> bool {
        self.resource_heap_fetch_pcs.contains(&pc)
    }

    #[must_use]
    pub fn is_sampler_heap_mimg(&self, block: BlockId, pc: usize) -> bool {
        self.mimg_sampler_sources.get(&(block, pc)) == Some(&MimgSamplerSource::SamplerHeap)
    }

    pub fn resolve_descriptor_bindings(
        &self,
        block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> Result<ResolvedBindings, ShaderError> {
        match self
            .descriptor_resolutions
            .get(&(block, pc, base_sgpr, dwords))
        {
            Some(DescriptorOriginResolution::Single(binding)) => {
                Ok(ResolvedBindings::Single(*binding))
            }
            Some(DescriptorOriginResolution::Multi(bindings)) => {
                Ok(ResolvedBindings::Multi(bindings.clone()))
            }
            Some(DescriptorOriginResolution::Error(reason)) => Err(ShaderError::InvalidIr {
                block,
                reason: *reason,
            }),
            Some(DescriptorOriginResolution::ResourceHeap) | None => Ok(ResolvedBindings::Fallback),
        }
    }

    #[must_use]
    pub fn is_resource_heap_descriptor(
        &self,
        block: BlockId,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> bool {
        self.descriptor_resolutions
            .get(&(block, pc, base_sgpr, dwords))
            == Some(&DescriptorOriginResolution::ResourceHeap)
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

const fn origin_reaches_sampler_heap_base(origin: &SgprOrigin) -> bool {
    match origin {
        SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::SAMPLER_HEAP_BASE),
        _ => false,
    }
}

fn validate_smem_heap_fetch(
    block: BlockId,
    pc: usize,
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
        .unwrap_or(&SgprOrigin::Unknown);
    if !origin_reaches_sampler_heap_base(lo) {
        return Ok(());
    }
    let hi = state
        .get(usize::from(sbase.saturating_add(1)))
        .unwrap_or(&SgprOrigin::Unknown);
    let valid_base = *lo == SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase)
        && *hi == SgprOrigin::Const(0);
    let valid_load = !smem_uses_buffer_descriptor(op)
        && matches!(smem_load_dwords(op), 4 | 8)
        && matches!(sdata, ScalarDst::Sgpr(_));
    if !valid_base || !valid_load {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: sbase,
            },
        });
    }
    Ok(())
}

fn validate_sampler_heap_reads(
    block: BlockId,
    pc: usize,
    kind: &Gfx10InstKind,
    state: &SgprFlowState,
) -> Result<(), ShaderError> {
    if is_clean_sgpr_copy(kind) {
        return Ok(());
    }
    for (reg_idx, origin) in state.iter().enumerate() {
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
                reason: IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr: reg },
            });
        }
    }
    Ok(())
}

fn classify_mimg_sampler(
    block: BlockId,
    pc: usize,
    ssamp: u8,
    state: &SgprFlowState,
) -> Result<MimgSamplerSource, ShaderError> {
    let idx = usize::from(ssamp);
    let Some(slice) = idx.checked_add(4).and_then(|end| state.get(idx..end)) else {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: ssamp,
            },
        });
    };
    if slice.iter().all(|o| matches!(o, SgprOrigin::Const(_))) {
        return Ok(MimgSamplerSource::InlineConst);
    }
    if matches!(
        slice,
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
    let has_heap = slice.iter().any(|o| match o {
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
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: ssamp,
            },
        });
    }
    let has_const = slice.iter().any(|o| match o {
        SgprOrigin::Const(_) => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::CONST),
        _ => false,
    });
    let has_table = slice.iter().any(|o| match o {
        SgprOrigin::TableFetch { .. } | SgprOrigin::TableSet { .. } => true,
        SgprOrigin::Conflict(sources) => sources.contains(ConflictSources::TABLE_FETCH),
        _ => false,
    });
    if has_const && has_table {
        return Err(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::ConflictingDescriptorSource {
                pc,
                base_sgpr: ssamp,
            },
        });
    }
    Ok(MimgSamplerSource::TableBinding)
}

fn solve_descriptor_flow_states(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    root_layout: &RootArgumentLayout,
) -> (Vec<SgprFlowState>, Vec<bool>) {
    let block_count = cfg.blocks.len();
    let entry_init = build_entry_state(container);
    let mut entry_states: Vec<SgprFlowState> =
        (0..block_count).map(|_| unvisited_flow_state()).collect();
    let mut exit_states: Vec<SgprFlowState> =
        (0..block_count).map(|_| unvisited_flow_state()).collect();
    let mut visited = vec![false; block_count];

    let mut changed = true;
    while changed {
        changed = false;
        for (idx, block) in cfg.blocks.iter().enumerate() {
            let mut next_entry = if idx == 0 {
                entry_init.clone()
            } else {
                unvisited_flow_state()
            };
            let mut has_input = idx == 0;
            for &pred in &block.preds {
                let Ok(pred_idx) = usize::try_from(pred.0) else {
                    continue;
                };
                if pred_idx < block_count && visited[pred_idx] {
                    has_input = true;
                    for reg in 0..GFX10_SGPR_COUNT {
                        next_entry[reg] =
                            meet_origin(&next_entry[reg], &exit_states[pred_idx][reg]);
                    }
                }
            }
            if !has_input || (visited[idx] && next_entry == entry_states[idx]) {
                continue;
            }
            entry_states[idx].clone_from(&next_entry);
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
                    root_layout,
                    &mut cur,
                    block.id,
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
    (entry_states, visited)
}

pub fn analyze_descriptor_flow(
    container: &DecodedContainer,
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    root_layout: &RootArgumentLayout,
) -> Result<DescriptorFlowAnalysis, ShaderError> {
    let (entry_states, visited) =
        solve_descriptor_flow_states(container, program, cfg, root_layout);
    let mut analysis = DescriptorFlowAnalysis::default();
    for (idx, block) in cfg.blocks.iter().enumerate() {
        if !visited[idx] {
            continue;
        }
        let mut cur = entry_states[idx].clone();
        for inst in &program.instructions[block.inst_start..block.body_end] {
            if cfg.folded_execz_pcs.contains(&inst.pc) {
                continue;
            }
            validate_smem_heap_fetch(block.id, inst.pc, &inst.kind, &cur)?;
            validate_smem_table_fetch(block.id, &inst.kind, root_layout, &cur)?;
            validate_sampler_heap_reads(block.id, inst.pc, &inst.kind, &cur)?;
            if let Gfx10InstKind::Mimg { op, ssamp, .. } = inst.kind
                && mimg_uses_sampler(op)
            {
                let source = classify_mimg_sampler(block.id, inst.pc, ssamp, &cur)?;
                if let Some(prev) = analysis
                    .mimg_sampler_sources
                    .insert((block.id, inst.pc), source)
                    && prev != source
                {
                    return Err(ShaderError::InvalidIr {
                        block: block.id,
                        reason: IrErrorKind::ConflictingDescriptorSource {
                            pc: inst.pc,
                            base_sgpr: ssamp,
                        },
                    });
                }
            }
            record_inst_descriptor_resolutions(
                block.id,
                inst.pc,
                &inst.kind,
                root_layout,
                &cur,
                &mut analysis,
            );
            let mut out_ref = Some(&mut analysis);
            step_flow_inst(
                &inst.kind,
                program.wave_size,
                root_layout,
                &mut cur,
                block.id,
                inst.pc,
                &mut out_ref,
            );
        }
    }

    Ok(analysis)
}
