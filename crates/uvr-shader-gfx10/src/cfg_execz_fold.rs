// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap, HashSet};

use uvr_shader_core::{ShaderError, WaveSize};

use crate::cfg::{discover_raw_block_map, resolve_branch_target};
use crate::cfg_scalar_effects::{
    InstScalarEffects, inst_scalar_effects, is_known_sop1, is_known_sop2, is_known_sopc,
};
use crate::cfg_scalar_liveness::{ScalarBits, compute_block_live_in};
use crate::decoder_inst::{DecodedProgram, Gfx10InstKind, classify_sopp_branch};
use crate::descriptor_track::{
    BitwiseOp, DS_OP_BPERMUTE_B32, DS_OP_SWIZZLE_B32, sop1_is_64bit, sop2_is_64bit,
    wave_size_lane_dwords,
};
use crate::opcodes::{
    SOP1_OP_ANDN1_WREXEC_B32, SOP1_OP_ANDN1_WREXEC_B64, SOP1_OP_ANDN2_WREXEC_B32,
    SOP1_OP_ANDN2_WREXEC_B64, SOP1_OP_BITSET0_B32, SOP1_OP_BITSET0_B64, SOP1_OP_CMOV_B32,
    SOP1_OP_CMOV_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64,
    SOP1_OP_WQM_B32, SOP1_OP_WQM_B64, SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64, SOPK_OP_ADDK_I32,
    SOPK_OP_CMOVK_I32, SOPK_OP_CMPK_EQ_I32, SOPK_OP_CMPK_LE_U32, SOPK_OP_GETREG_B32,
    SOPK_OP_MOVK_I32, SOPK_OP_MULK_I32, SOPK_OP_SETREG_B32, SOPK_OP_SETREG_IMM32_B32,
    SOPK_OP_WAITCNT_VSCNT, SOPP_OP_CBRANCH_EXECZ, SOPP_OP_CLAUSE, SOPP_OP_DENORM_MODE,
    SOPP_OP_INST_PREFETCH, SOPP_OP_NOP, SOPP_OP_ROUND_MODE, SOPP_OP_SETPRIO, SOPP_OP_WAITCNT,
    SOPP_OP_WAITCNT_DEPCTR, VOP_READFIRSTLANE_B32, VOP2_BASE, VOP3_PERMLANE16_B32,
    VOP3_PERMLANEX16_B32, VOP3_READLANE_B32, VOP3_WRITELANE_B32, is_vop3b_opcode, sop1_writes_exec,
    vopc_writes_exec,
};
use crate::operand::{ScalarDst, SrcOperand};

struct RegionState {
    wave_size: WaveSize,
    zero_scalars: ScalarBits,
    written_scalars: ScalarBits,
}

impl RegionState {
    const fn new(wave_size: WaveSize) -> Self {
        Self {
            wave_size,
            zero_scalars: ScalarBits::EMPTY,
            written_scalars: ScalarBits::EMPTY,
        }
    }

    const fn record_clobber(&mut self, may_writes: ScalarBits) {
        self.written_scalars = self.written_scalars.union(may_writes);
        self.zero_scalars = self.zero_scalars.diff(may_writes);
    }

    fn step_sop1(
        &mut self,
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
        effects: &InstScalarEffects,
    ) -> bool {
        if !is_known_sop1(op) || matches!(op, SOP1_OP_SETPC_B64 | SOP1_OP_SWAPPC_B64) {
            return false;
        }
        let wide = sop1_is_64bit(op);
        let dst_w = if wide { 2 } else { 1 };
        let src_is_zero = self.zero_scalars.is_src_zero(src0, wide, self.wave_size);
        if sop1_writes_exec(op) {
            if wide && self.wave_size != WaveSize::Wave64 {
                return false;
            }
            let keeps_exec_zero = match op {
                SOP1_OP_ANDN1_WREXEC_B64 | SOP1_OP_ANDN1_WREXEC_B32 => true,
                SOP1_OP_ANDN2_WREXEC_B64 | SOP1_OP_ANDN2_WREXEC_B32 => src_is_zero,
                _ => match BitwiseOp::from_saveexec(op) {
                    Some(BitwiseOp::And) => true,
                    Some(BitwiseOp::Or | BitwiseOp::Xor | BitwiseOp::Andn2) => src_is_zero,
                    _ => false,
                },
            };
            if !keeps_exec_zero {
                return false;
            }
            self.record_clobber(effects.may_writes);
            self.zero_scalars.add_sdst(sdst, dst_w);
            return true;
        }
        if sdst.is_exec() {
            return match op {
                SOP1_OP_MOV_B64 | SOP1_OP_WQM_B64 | SOP1_OP_CMOV_B64 | SOP1_OP_MOV_B32
                | SOP1_OP_WQM_B32 | SOP1_OP_CMOV_B32 => src_is_zero,
                SOP1_OP_BITSET0_B32 | SOP1_OP_BITSET0_B64 => true,
                _ => false,
            };
        }
        self.record_clobber(effects.may_writes);
        if src_is_zero
            && matches!(
                op,
                SOP1_OP_MOV_B64 | SOP1_OP_WQM_B64 | SOP1_OP_MOV_B32 | SOP1_OP_WQM_B32
            )
        {
            self.zero_scalars.add_sdst(sdst, dst_w);
        }
        true
    }

    fn step_sop2(
        &mut self,
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
        src1: SrcOperand,
        effects: &InstScalarEffects,
    ) -> bool {
        if !is_known_sop2(op) {
            return false;
        }
        let wide = sop2_is_64bit(op);
        let z0 = self.zero_scalars.is_src_zero(src0, wide, self.wave_size);
        let z1 = self.zero_scalars.is_src_zero(src1, wide, self.wave_size);
        let result_zero = if let Some(bit_op) = BitwiseOp::from_sop2(op) {
            match bit_op {
                BitwiseOp::And => z0 || z1,
                BitwiseOp::Or | BitwiseOp::Xor => z0 && z1,
                BitwiseOp::Andn2 => z0,
                BitwiseOp::Orn2 | BitwiseOp::Nand | BitwiseOp::Nor | BitwiseOp::Xnor => false,
            }
        } else {
            matches!(op, SOP2_OP_CSELECT_B32 | SOP2_OP_CSELECT_B64) && z0 && z1
        };
        if sdst.is_exec() {
            if !result_zero {
                return false;
            }
            self.record_clobber(effects.may_writes);
            return true;
        }
        self.record_clobber(effects.may_writes);
        if result_zero {
            self.zero_scalars.add_sdst(sdst, if wide { 2 } else { 1 });
        }
        true
    }

    fn step_sopk(
        &mut self,
        op: u8,
        sdst: ScalarDst,
        simm16: i16,
        effects: &InstScalarEffects,
    ) -> bool {
        if matches!(op, SOPK_OP_SETREG_B32 | SOPK_OP_SETREG_IMM32_B32)
            || !matches!(
                op,
                SOPK_OP_MOVK_I32 | SOPK_OP_CMOVK_I32 | SOPK_OP_CMPK_EQ_I32
                    ..=SOPK_OP_CMPK_LE_U32
                        | SOPK_OP_ADDK_I32
                        | SOPK_OP_MULK_I32
                        | SOPK_OP_GETREG_B32
                        | SOPK_OP_WAITCNT_VSCNT
            )
        {
            return false;
        }
        let writes_dst = matches!(
            op,
            SOPK_OP_MOVK_I32
                | SOPK_OP_CMOVK_I32
                | SOPK_OP_ADDK_I32
                | SOPK_OP_MULK_I32
                | SOPK_OP_GETREG_B32
        );
        if writes_dst && sdst.is_exec() {
            return op == SOPK_OP_MOVK_I32 && simm16 == 0;
        }
        self.record_clobber(effects.may_writes);
        if op == SOPK_OP_MOVK_I32 && simm16 == 0 {
            self.zero_scalars.add_sdst(sdst, 1);
        }
        true
    }

    fn step_vop(
        &mut self,
        op: u16,
        sdst: Option<ScalarDst>,
        src0: SrcOperand,
        src1: Option<SrcOperand>,
        src2: Option<SrcOperand>,
        effects: &InstScalarEffects,
    ) -> bool {
        if matches!(
            op,
            VOP_READFIRSTLANE_B32
                | VOP3_READLANE_B32
                | VOP3_WRITELANE_B32
                | VOP3_PERMLANE16_B32
                | VOP3_PERMLANEX16_B32
        ) {
            return false;
        }
        let has_dpp = |src: SrcOperand| matches!(src, SrcOperand::Dpp16(_) | SrcOperand::Dpp8(_));
        if has_dpp(src0) || src1.is_some_and(has_dpp) || src2.is_some_and(has_dpp) {
            return false;
        }
        if op >= VOP2_BASE && sdst.is_some_and(ScalarDst::is_exec) {
            return false;
        }
        let lane_width = wave_size_lane_dwords(self.wave_size);
        self.record_clobber(effects.may_writes);
        if op < VOP2_BASE {
            if !vopc_writes_exec(op.to_le_bytes()[0]) {
                self.zero_scalars
                    .add_sdst(sdst.unwrap_or(ScalarDst::VccLo), lane_width);
            }
        } else if sdst.is_some() || is_vop3b_opcode(op) {
            self.zero_scalars
                .add_sdst(sdst.unwrap_or(ScalarDst::VccLo), lane_width);
        }
        true
    }

    fn step_inst(&mut self, kind: &Gfx10InstKind) -> bool {
        let effects = inst_scalar_effects(kind, self.wave_size);
        match kind {
            Gfx10InstKind::Sopp { op, .. } => matches!(
                *op,
                SOPP_OP_NOP
                    | SOPP_OP_WAITCNT
                    | SOPP_OP_WAITCNT_DEPCTR
                    | SOPP_OP_INST_PREFETCH
                    | SOPP_OP_CLAUSE
                    | SOPP_OP_SETPRIO
                    | SOPP_OP_ROUND_MODE
                    | SOPP_OP_DENORM_MODE
            ),
            Gfx10InstKind::Sopc { op, .. } => {
                if !is_known_sopc(*op) {
                    return false;
                }
                self.record_clobber(effects.may_writes);
                true
            }
            Gfx10InstKind::Sop1 { op, sdst, src0 } => self.step_sop1(*op, *sdst, *src0, &effects),
            Gfx10InstKind::Sopk {
                op, sdst, simm16, ..
            } => self.step_sopk(*op, *sdst, *simm16, &effects),
            Gfx10InstKind::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } => self.step_sop2(*op, *sdst, *src0, *src1, &effects),
            Gfx10InstKind::Vop {
                op,
                sdst,
                src0,
                src1,
                src2,
                ..
            } => self.step_vop(*op, *sdst, *src0, *src1, *src2, &effects),
            Gfx10InstKind::Vop3p { .. }
            | Gfx10InstKind::Vintrp { .. }
            | Gfx10InstKind::VintrpF16(_)
            | Gfx10InstKind::Mubuf { .. }
            | Gfx10InstKind::Mtbuf { .. }
            | Gfx10InstKind::Mimg { .. }
            | Gfx10InstKind::Flat { .. } => true,
            Gfx10InstKind::Ds { op, .. } => !matches!(*op, DS_OP_SWIZZLE_B32 | DS_OP_BPERMUTE_B32),
            Gfx10InstKind::Smem { .. } | Gfx10InstKind::Exp { .. } => false,
        }
    }
}

pub(crate) fn find_foldable_execz_branches(
    program: &DecodedProgram,
    pc_to_idx: &BTreeMap<usize, usize>,
    setpc_targets: &HashMap<usize, usize>,
) -> Result<HashSet<usize>, ShaderError> {
    let inst_count = program.instructions.len();
    let mut branch_targets = vec![None; inst_count];
    let mut incoming_branches = vec![0usize; inst_count];
    let mut candidates: Vec<(usize, usize, usize)> = Vec::new();

    for (idx, inst) in program.instructions.iter().enumerate() {
        if let Some(&target_idx) = setpc_targets.get(&idx) {
            branch_targets[idx] = Some(target_idx);
            incoming_branches[target_idx] += 1;
            continue;
        }
        let Gfx10InstKind::Sopp { op, simm16 } = inst.kind else {
            continue;
        };
        if classify_sopp_branch(op).is_none() {
            continue;
        }
        let target_idx = resolve_branch_target(inst.pc, simm16, pc_to_idx)?;
        branch_targets[idx] = Some(target_idx);
        incoming_branches[target_idx] += 1;
        if op == SOPP_OP_CBRANCH_EXECZ && target_idx > idx + 1 {
            candidates.push((target_idx - idx, idx, target_idx));
        }
    }

    if candidates.is_empty() {
        return Ok(HashSet::new());
    }

    let raw_map = discover_raw_block_map(program, pc_to_idx, setpc_targets, &HashSet::new())?;
    let live_in = compute_block_live_in(program, &raw_map);
    candidates.sort_unstable();

    let mut folded = HashSet::new();
    for (_, idx, target_idx) in candidates {
        let Some(&target_block) = raw_map.start_to_block.get(&target_idx) else {
            continue;
        };
        let Some(&target_live) = live_in.get(target_block) else {
            continue;
        };
        let mut state = RegionState::new(program.wave_size);
        let mut can_fold = true;

        for k in (idx + 1)..target_idx {
            if incoming_branches[k] > 0 {
                can_fold = false;
                break;
            }
            if folded.contains(&k) {
                continue;
            }
            if branch_targets[k].is_some()
                || !state.step_inst(&program.instructions[k].kind)
                || state.written_scalars.intersects(target_live)
            {
                can_fold = false;
                break;
            }
        }

        if can_fold {
            let inserted = folded.insert(idx);
            debug_assert!(inserted);
            incoming_branches[target_idx] -= 1;
        }
    }

    Ok(folded)
}
