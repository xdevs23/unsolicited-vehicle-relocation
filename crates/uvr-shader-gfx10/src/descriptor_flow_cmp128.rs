// SPDX-License-Identifier: MIT

use uvr_shader_core::{ComparePredicate, ScalarType, WaveSize};

use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::cfg_scalar_liveness::ScalarBits;
use crate::decoder::{DecodedInst, Gfx10InstKind};
use crate::descriptor_flow_guard::inst_may_write_vgpr;
use crate::descriptor_flow_vgpr::{
    DescriptorFlowState, eval_val64, is_exact_sampler_heap_lane, vop_has_dpp_or_sdwa,
    vop_has_modifiers,
};
use crate::descriptor_track::{
    BitwiseOp, GFX10_SGPR_COUNT, inst_written_sgpr_range, matches_wave_width, ranges_overlap,
    sop2_is_64bit, wave_size_lane_dwords,
};
use crate::opcodes::{VOP2_BASE, VopcKind, decode_vopc_op, vopc_writes_exec};
use crate::operand::{ScalarDst, SrcOperand};

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskDst {
    Vcc,
    Sgpr(u8),
}

impl MaskDst {
    const fn from_vopc_sdst(sdst: Option<ScalarDst>) -> Option<Self> {
        match sdst {
            None | Some(ScalarDst::VccLo) => Some(Self::Vcc),
            Some(ScalarDst::Sgpr(r)) => Some(Self::Sgpr(r)),
            _ => None,
        }
    }

    const fn matches_src(self, src: SrcOperand) -> bool {
        matches!((self, src), (Self::Vcc, SrcOperand::VccLo))
            || matches!((self, src), (Self::Sgpr(a), SrcOperand::Sgpr(b)) if a == b)
    }

    const fn matches_sdst(self, dst: ScalarDst) -> bool {
        matches!((self, dst), (Self::Vcc, ScalarDst::VccLo))
            || matches!((self, dst), (Self::Sgpr(a), ScalarDst::Sgpr(b)) if a == b)
    }

    fn scalar_bits(self, wave_size: WaveSize) -> ScalarBits {
        let mut bits = ScalarBits::EMPTY;
        let width = wave_size_lane_dwords(wave_size);
        match self {
            Self::Vcc => bits.add_sdst(ScalarDst::VccLo, width),
            Self::Sgpr(reg) => bits.set_range(0, reg, width, GFX10_SGPR_COUNT),
        }
        bits
    }
}

fn decode_vopc_u64_eq_ne(
    kind: &Gfx10InstKind,
) -> Option<(ComparePredicate, MaskDst, SrcOperand, SrcOperand)> {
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
    {
        return None;
    }
    let Some(VopcKind::Compare {
        scalar: ScalarType::I64 | ScalarType::U64,
        predicate: pred @ (ComparePredicate::Eq | ComparePredicate::Ne),
        ..
    }) = decode_vopc_op(op.to_le_bytes()[0])
    else {
        return None;
    };
    let dst = MaskDst::from_vopc_sdst(sdst)?;
    Some((pred, dst, src0, src1))
}

const fn src_plus_two(src: SrcOperand) -> Option<SrcOperand> {
    match src {
        SrcOperand::Sgpr(r) if r <= 102 => Some(SrcOperand::Sgpr(r + 2)),
        SrcOperand::Vgpr(r) if r <= 253 => Some(SrcOperand::Vgpr(r + 2)),
        _ => None,
    }
}

fn pair_matches_lo_hi(lo0: SrcOperand, lo1: SrcOperand, hi0: SrcOperand, hi1: SrcOperand) -> bool {
    let direct = src_plus_two(lo0) == Some(hi0) && src_plus_two(lo1) == Some(hi1);
    let swapped = src_plus_two(lo0) == Some(hi1) && src_plus_two(lo1) == Some(hi0);
    direct || swapped
}

fn inst_writes_handle_src(kind: &Gfx10InstKind, src: SrcOperand, wave_size: WaveSize) -> bool {
    match src {
        SrcOperand::Sgpr(r) => inst_written_sgpr_range(kind, wave_size)
            .is_some_and(|(s, e)| ranges_overlap(s, e, r, r.saturating_add(4))),
        SrcOperand::Vgpr(v) => (0..4u8).any(|off| inst_may_write_vgpr(kind, v.saturating_add(off))),
        _ => false,
    }
}

fn src_touches_spill64(src: SrcOperand, state: &DescriptorFlowState) -> bool {
    let SrcOperand::Vgpr(reg) = src else {
        return false;
    };
    state.vgpr_has_sampler_spill(reg) || state.vgpr_has_sampler_spill(reg.saturating_add(1))
}

fn dst_overwritten_before_read(
    insts: &[DecodedInst],
    dst_bits: ScalarBits,
    wave_size: WaveSize,
) -> bool {
    let mut remaining = dst_bits;
    for inst in insts {
        let eff = inst_scalar_effects(&inst.kind, wave_size);
        if eff.reads.intersects(remaining) {
            return false;
        }
        remaining = remaining.diff(eff.must_writes);
        if remaining == ScalarBits::EMPTY {
            return true;
        }
    }
    false
}

pub(crate) fn is_paired_sampler_cmp64_hi(
    block_insts: &[DecodedInst],
    hi_idx: usize,
    state: &DescriptorFlowState,
    wave_size: WaveSize,
) -> bool {
    let Some((pred, dst_hi, hi0, hi1)) = decode_vopc_u64_eq_ne(&block_insts[hi_idx].kind) else {
        return false;
    };
    if src_touches_spill64(hi0, state) || src_touches_spill64(hi1, state) {
        return false;
    }
    let (h0_lo, h0_hi) = eval_val64(hi0, state);
    let (h1_lo, h1_hi) = eval_val64(hi1, state);
    let is_lane_2_3 = is_exact_sampler_heap_lane(&h0_lo, 2)
        && is_exact_sampler_heap_lane(&h0_hi, 3)
        && is_exact_sampler_heap_lane(&h1_lo, 2)
        && is_exact_sampler_heap_lane(&h1_hi, 3);
    if !is_lane_2_3 {
        return false;
    }
    let want_bitop = match pred {
        ComparePredicate::Eq => BitwiseOp::And,
        ComparePredicate::Ne => BitwiseOp::Or,
        _ => return false,
    };
    let dst_hi_bits = dst_hi.scalar_bits(wave_size);

    for (lo_idx, lo_inst) in block_insts.iter().enumerate() {
        if lo_idx == hi_idx {
            continue;
        }
        let Some((lo_pred, dst_lo, lo0, lo1)) = decode_vopc_u64_eq_ne(&lo_inst.kind) else {
            continue;
        };
        if lo_pred != pred
            || dst_lo == dst_hi
            || !pair_matches_lo_hi(lo0, lo1, hi0, hi1)
            || src_touches_spill64(lo0, state)
            || src_touches_spill64(lo1, state)
        {
            continue;
        }
        let (l0_lo, l0_hi) = eval_val64(lo0, state);
        let (l1_lo, l1_hi) = eval_val64(lo1, state);
        let is_lane_0_1 = is_exact_sampler_heap_lane(&l0_lo, 0)
            && is_exact_sampler_heap_lane(&l0_hi, 1)
            && is_exact_sampler_heap_lane(&l1_lo, 0)
            && is_exact_sampler_heap_lane(&l1_hi, 1);
        if !is_lane_0_1 {
            continue;
        }
        let dst_lo_bits = dst_lo.scalar_bits(wave_size);
        let first = lo_idx.min(hi_idx);
        let second = lo_idx.max(hi_idx);
        let first_dst_bits = if first == lo_idx {
            dst_lo_bits
        } else {
            dst_hi_bits
        };
        if block_insts[(first + 1)..second].iter().any(|mid| {
            let eff = inst_scalar_effects(&mid.kind, wave_size);
            inst_writes_handle_src(&mid.kind, lo0, wave_size)
                || inst_writes_handle_src(&mid.kind, lo1, wave_size)
                || eff.may_writes.intersects(first_dst_bits)
                || (first == hi_idx && eff.reads.intersects(dst_hi_bits))
        }) {
            continue;
        }
        for (comb_idx, comb_inst) in block_insts.iter().enumerate().skip(second + 1) {
            if let Gfx10InstKind::Sop2 {
                op,
                sdst,
                src0,
                src1,
            } = comb_inst.kind
                && BitwiseOp::from_sop2(op) == Some(want_bitop)
                && matches_wave_width(sop2_is_64bit(op), wave_size)
                && ((dst_lo.matches_src(src0) && dst_hi.matches_src(src1))
                    || (dst_lo.matches_src(src1) && dst_hi.matches_src(src0)))
            {
                if dst_hi.matches_sdst(sdst)
                    || dst_overwritten_before_read(
                        &block_insts[(comb_idx + 1)..],
                        dst_hi_bits,
                        wave_size,
                    )
                {
                    return true;
                }
                break;
            }
            let eff = inst_scalar_effects(&comb_inst.kind, wave_size);
            if eff.reads.intersects(dst_hi_bits)
                || eff.may_writes.intersects(dst_hi_bits)
                || eff.may_writes.intersects(dst_lo_bits)
            {
                break;
            }
        }
    }
    false
}
