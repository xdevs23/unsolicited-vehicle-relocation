// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashSet};

use uvr_shader_core::{ComparePredicate, ScalarType, WaveSize};

use crate::cfg::{BranchCondKind, CfgTerminator, ControlFlowGraph};
use crate::cfg_flow::EdgeSide;
use crate::cfg_flow_solve::RoutedFlowResult;
use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::cfg_scalar_liveness::ScalarBits;
use crate::decoder::{DecodedInst, DecodedProgram, Gfx10InstKind};
use crate::descriptor_flow::step_descriptor_flow_inst;
use crate::descriptor_flow_guard::{
    BlockGuard, VgprGuardAnalysis, const_u32_src, inst_writes_exec, record_written_vgprs,
};
use crate::descriptor_flow_lattice::{FlowStepEnv, SgprOrigin};
use crate::descriptor_flow_vgpr::{
    DescriptorFlowState, origin_contains_sampler_heap, vop_has_dpp_or_sdwa, vop_has_modifiers,
};
use crate::descriptor_track::{
    BitwiseOp, GFX10_SGPR_COUNT, matches_wave_width, ranges_overlap, sop2_is_64bit,
    wave_size_lane_dwords,
};
use crate::opcodes::{
    SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64, VOP2_BASE, VopcKind, decode_vopc_op, sopc_src_widths,
    vopc_writes_exec,
};
use crate::operand::{ScalarDst, SrcOperand};

#[derive(Clone, Debug)]
pub(crate) struct ShortCircuitCmp {
    pub(crate) block_idx: usize,
    pub(crate) cmp_pc: usize,
    pub(crate) vreg: u8,
    pub(crate) expected: u32,
    pub(crate) skip_side: EdgeSide,
    pub(crate) cmp_sgprs: Vec<u8>,
    pub(crate) tmp_reg: u8,
    pub(crate) tmp_width: u8,
    pub(crate) after_or_offset: usize,
}

const fn is_zero_src(src: SrcOperand) -> bool {
    matches!(
        src,
        SrcOperand::InlineInt(0) | SrcOperand::Literal(0) | SrcOperand::Null
    )
}

const fn is_all_ones_src(src: SrcOperand, is_64: bool) -> bool {
    match src {
        SrcOperand::InlineInt(-1) => true,
        SrcOperand::Literal(u32::MAX) => !is_64,
        _ => false,
    }
}

fn sopc_read_sgprs(kind: &Gfx10InstKind) -> Option<Vec<u8>> {
    let Gfx10InstKind::Sopc { op, src0, src1 } = *kind else {
        return None;
    };
    let (w0, w1) = sopc_src_widths(op);
    let mut regs = Vec::new();
    if let SrcOperand::Sgpr(r) = src0 {
        for off in 0..w0 {
            regs.push(r.saturating_add(off));
        }
    }
    if let SrcOperand::Sgpr(r) = src1 {
        for off in 0..w1 {
            regs.push(r.saturating_add(off));
        }
    }
    Some(regs)
}

#[derive(Default)]
struct ShortCircuitScan {
    stage: u8,
    vreg: u8,
    expected: u32,
    mask_reg: u8,
    cmp_pc: usize,
    cmp_sgprs: Vec<u8>,
    tmp_reg: u8,
    after_or_offset: usize,
}

fn match_vopc_eq_const(kind: &Gfx10InstKind, written_vgprs: &BTreeSet<u8>) -> Option<(u8, u32)> {
    let Gfx10InstKind::Vop {
        op,
        sdst,
        src0,
        src1: Some(src1),
        modifiers,
        ..
    } = *kind
    else {
        return None;
    };
    if op >= VOP2_BASE
        || vop_has_modifiers(modifiers)
        || vop_has_dpp_or_sdwa(src0)
        || vopc_writes_exec(op.to_le_bytes()[0])
        || !matches!(sdst, None | Some(ScalarDst::VccLo))
    {
        return None;
    }
    let (v, c) = match (src0, src1) {
        (c, SrcOperand::Vgpr(v)) | (SrcOperand::Vgpr(v), c) => (v, const_u32_src(c)?),
        _ => return None,
    };
    let Some(VopcKind::Compare {
        scalar: ScalarType::I32 | ScalarType::U32,
        predicate: ComparePredicate::Eq,
        ..
    }) = decode_vopc_op(op.to_le_bytes()[0])
    else {
        return None;
    };
    (!written_vgprs.contains(&v)).then_some((v, c))
}

fn step_short_circuit_combine(
    scan: &mut ShortCircuitScan,
    offset: usize,
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    mask_w: u8,
) -> bool {
    let &Gfx10InstKind::Sop2 {
        op,
        sdst,
        src0,
        src1,
    } = kind
    else {
        return false;
    };
    match (scan.stage, sdst) {
        (3, ScalarDst::Sgpr(dst))
            if matches!(op, SOP2_OP_CSELECT_B32 | SOP2_OP_CSELECT_B64)
                && matches_wave_width(op == SOP2_OP_CSELECT_B64, wave_size)
                && ((src0 == SrcOperand::ExecLo && is_zero_src(src1))
                    || (src1 == SrcOperand::ExecLo && is_zero_src(src0)))
                && !ranges_overlap(
                    dst,
                    dst.saturating_add(mask_w),
                    scan.mask_reg,
                    scan.mask_reg.saturating_add(mask_w),
                ) =>
        {
            scan.tmp_reg = dst;
            scan.stage = 4;
            true
        }
        (4, ScalarDst::Sgpr(dst))
            if BitwiseOp::from_sop2(op) == Some(BitwiseOp::Or)
                && matches_wave_width(sop2_is_64bit(op), wave_size)
                && dst == scan.mask_reg
                && ((src0 == SrcOperand::Sgpr(scan.mask_reg)
                    && src1 == SrcOperand::Sgpr(scan.tmp_reg))
                    || (src1 == SrcOperand::Sgpr(scan.mask_reg)
                        && src0 == SrcOperand::Sgpr(scan.tmp_reg))) =>
        {
            scan.after_or_offset = offset + 1;
            scan.stage = 5;
            true
        }
        (5, ScalarDst::VccLo)
            if BitwiseOp::from_sop2(op) == Some(BitwiseOp::And)
                && matches_wave_width(sop2_is_64bit(op), wave_size)
                && ((src0 == SrcOperand::ExecLo && src1 == SrcOperand::Sgpr(scan.mask_reg))
                    || (src1 == SrcOperand::ExecLo && src0 == SrcOperand::Sgpr(scan.mask_reg))) =>
        {
            scan.stage = 6;
            true
        }
        _ => false,
    }
}

fn step_short_circuit_scan(
    scan: &mut ShortCircuitScan,
    offset: usize,
    inst: &DecodedInst,
    written_vgprs: &BTreeSet<u8>,
    wave_size: WaveSize,
    mask_w: u8,
) -> bool {
    match (scan.stage, &inst.kind) {
        (0, kind) => {
            if let Some((v, c)) = match_vopc_eq_const(kind, written_vgprs) {
                scan.vreg = v;
                scan.expected = c;
                scan.stage = 1;
            }
            true
        }
        (
            1,
            &Gfx10InstKind::Sop2 {
                op,
                sdst: ScalarDst::Sgpr(dst),
                src0,
                src1,
            },
        ) if BitwiseOp::from_sop2(op) == Some(BitwiseOp::Xor)
            && matches_wave_width(sop2_is_64bit(op), wave_size)
            && ((src0 == SrcOperand::VccLo && is_all_ones_src(src1, sop2_is_64bit(op)))
                || (src1 == SrcOperand::VccLo && is_all_ones_src(src0, sop2_is_64bit(op)))) =>
        {
            scan.mask_reg = dst;
            scan.stage = 2;
            true
        }
        (2, kind) => {
            let Some(regs) = sopc_read_sgprs(kind) else {
                return false;
            };
            if regs.is_empty() {
                return false;
            }
            scan.cmp_pc = inst.pc;
            scan.cmp_sgprs = regs;
            scan.stage = 3;
            true
        }
        (3..=5, kind) => step_short_circuit_combine(scan, offset, kind, wave_size, mask_w),
        (6, other) => !inst_scalar_effects(other, wave_size)
            .may_writes
            .intersects(ScalarBits::VCC),
        _ => false,
    }
}

pub(crate) fn detect_fused_short_circuit_guard(
    block_idx: usize,
    insts: &[DecodedInst],
    terminator: CfgTerminator,
    wave_size: WaveSize,
) -> Option<(BlockGuard, ShortCircuitCmp)> {
    let CfgTerminator::CondBranch {
        cond: cond @ (BranchCondKind::Vccnz | BranchCondKind::Vccz),
        ..
    } = terminator
    else {
        return None;
    };
    if insts.iter().any(|i| inst_writes_exec(&i.kind)) {
        return None;
    }
    let mask_w = wave_size_lane_dwords(wave_size);
    let mut written_vgprs = BTreeSet::new();
    let mut scan = ShortCircuitScan::default();
    for (offset, inst) in insts.iter().enumerate() {
        if !step_short_circuit_scan(&mut scan, offset, inst, &written_vgprs, wave_size, mask_w) {
            return None;
        }
        record_written_vgprs(&inst.kind, &mut written_vgprs);
    }
    if scan.stage != 6 {
        return None;
    }
    let skip_side = match cond {
        BranchCondKind::Vccnz => EdgeSide::True,
        BranchCondKind::Vccz => EdgeSide::False,
        _ => return None,
    };
    Some((
        BlockGuard::AllActiveEqOrSkip {
            vreg: scan.vreg,
            expected: scan.expected,
            skip_side,
        },
        ShortCircuitCmp {
            block_idx,
            cmp_pc: scan.cmp_pc,
            vreg: scan.vreg,
            expected: scan.expected,
            skip_side,
            cmp_sgprs: scan.cmp_sgprs,
            tmp_reg: scan.tmp_reg,
            tmp_width: mask_w,
            after_or_offset: scan.after_or_offset,
        },
    ))
}

fn block_scalar_use_def(insts: &[DecodedInst], wave_size: WaveSize) -> (ScalarBits, ScalarBits) {
    let mut b_use = ScalarBits::EMPTY;
    let mut b_def = ScalarBits::EMPTY;
    for inst in insts {
        let eff = inst_scalar_effects(&inst.kind, wave_size);
        b_use = b_use.union(eff.reads.diff(b_def));
        b_def = b_def.union(eff.must_writes);
    }
    (b_use, b_def)
}

fn tmp_bits_for_mask(tmp_reg: u8, mask: u8) -> ScalarBits {
    let mut bits = ScalarBits::EMPTY;
    if (mask & 1) != 0 {
        bits.set_range(0, tmp_reg, 1, GFX10_SGPR_COUNT);
    }
    if (mask & 2) != 0 {
        bits.set_range(0, tmp_reg.saturating_add(1), 1, GFX10_SGPR_COUNT);
    }
    bits
}

fn remaining_mask_after_def(tmp_reg: u8, mask: u8, def: ScalarBits) -> u8 {
    let mut out = mask;
    if (out & 1) != 0 && def.contains(usize::from(tmp_reg)) {
        out &= !1;
    }
    if (out & 2) != 0 && def.contains(usize::from(tmp_reg.saturating_add(1))) {
        out &= !2;
    }
    out
}

fn tmp_dead_along_routed_paths(
    cand: &ShortCircuitCmp,
    start_route: usize,
    init_mask: u8,
    routed: &RoutedFlowResult<DescriptorFlowState>,
    block_effects: &[(ScalarBits, ScalarBits)],
) -> bool {
    if init_mask == 0 {
        return true;
    }
    let mut stack = Vec::new();
    let mut visited = HashSet::new();
    for &(side, tb, tr) in &routed.edges[cand.block_idx][start_route] {
        if side == cand.skip_side && visited.insert((tb, tr, init_mask)) {
            stack.push((tb, tr, init_mask));
        }
    }
    while let Some((b, r, mask)) = stack.pop() {
        let (b_use, b_def) = block_effects[b];
        if b_use.intersects(tmp_bits_for_mask(cand.tmp_reg, mask)) {
            return false;
        }
        let next_mask = remaining_mask_after_def(cand.tmp_reg, mask, b_def);
        if next_mask == 0 {
            continue;
        }
        for &(_, tb, tr) in &routed.edges[b][r] {
            if visited.insert((tb, tr, next_mask)) {
                stack.push((tb, tr, next_mask));
            }
        }
    }
    true
}

pub(crate) fn verified_annihilated_cmp_pcs(
    program: &DecodedProgram,
    cfg: &ControlFlowGraph,
    env: FlowStepEnv<'_>,
    guards: &VgprGuardAnalysis,
    routed: &RoutedFlowResult<DescriptorFlowState>,
) -> HashSet<usize> {
    if guards.short_circuit_cmps.is_empty() {
        return HashSet::new();
    }
    let block_effects: Vec<(ScalarBits, ScalarBits)> = cfg
        .blocks
        .iter()
        .map(|b| {
            block_scalar_use_def(
                &program.instructions[b.inst_start..b.inst_end],
                program.wave_size,
            )
        })
        .collect();
    let mut verified = HashSet::new();
    for cand in &guards.short_circuit_cmps {
        let block = &cfg.blocks[cand.block_idx];
        let block_insts = &program.instructions[block.inst_start..block.body_end];
        let full_mask = if cand.tmp_width == 2 { 3u8 } else { 1u8 };
        let (rem_use, rem_def) = block_scalar_use_def(
            &program.instructions[block.inst_start + cand.after_or_offset..block.inst_end],
            program.wave_size,
        );
        if rem_use.intersects(tmp_bits_for_mask(cand.tmp_reg, full_mask)) {
            continue;
        }
        let exit_mask = remaining_mask_after_def(cand.tmp_reg, full_mask, rem_def);
        let routes_ok = routed.states[cand.block_idx]
            .iter()
            .enumerate()
            .all(|(ri, st)| {
                let mut at_cmp = st.clone();
                let mut none_out = None;
                for inst in block_insts {
                    if inst.pc == cand.cmp_pc {
                        break;
                    }
                    if cfg.folded_execz_pcs.contains(&inst.pc) {
                        continue;
                    }
                    step_descriptor_flow_inst(
                        &inst.kind,
                        env,
                        &mut at_cmp,
                        block.id,
                        inst.pc,
                        guards,
                        &mut none_out,
                    );
                }
                let any_sampler = cand
                    .cmp_sgprs
                    .iter()
                    .any(|&r| origin_contains_sampler_heap(at_cmp.sgpr(r)));
                !any_sampler
                    || (matches!(*st.vgpr(cand.vreg), SgprOrigin::Const(val) if val != cand.expected)
                        && tmp_dead_along_routed_paths(
                            cand,
                            ri,
                            exit_mask,
                            routed,
                            &block_effects,
                        ))
            });
        if routes_ok {
            verified.extend([cand.cmp_pc]);
        }
    }
    verified
}
