// SPDX-License-Identifier: MIT

use uvr_shader_core::WaveSize;

use crate::cfg::{RawBlockMap, RawTerm};
use crate::cfg_scalar_effects::inst_scalar_effects;
use crate::decoder_inst::DecodedProgram;
use crate::descriptor_track::GFX10_SGPR_COUNT;
use crate::operand::{ScalarDst, SrcOperand};

pub(crate) const BIT_VCC_LO: usize = 106;
pub(crate) const BIT_VCC_HI: usize = 107;
pub(crate) const TTMP_BASE: usize = 108;
pub(crate) const TTMP_COUNT: usize = 16;
pub(crate) const BIT_M0: usize = 124;
pub(crate) const BIT_SCC: usize = 125;
const BIT_COUNT: usize = 126;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ScalarBits([u64; 2]);

impl ScalarBits {
    pub(crate) const EMPTY: Self = Self([0, 0]);
    pub(crate) const ALL: Self = Self([u64::MAX, (1u64 << (BIT_COUNT - 64)) - 1]);
    pub(crate) const VCC: Self =
        Self([0, (1u64 << (BIT_VCC_LO - 64)) | (1u64 << (BIT_VCC_HI - 64))]);

    pub(crate) const fn set(&mut self, bit: usize) {
        if bit < 64 {
            self.0[0] |= 1u64 << bit;
        } else if bit < BIT_COUNT {
            self.0[1] |= 1u64 << (bit - 64);
        }
    }

    pub(crate) const fn contains(self, bit: usize) -> bool {
        if bit < 64 {
            (self.0[0] & (1u64 << bit)) != 0
        } else if bit < BIT_COUNT {
            (self.0[1] & (1u64 << (bit - 64))) != 0
        } else {
            false
        }
    }

    pub(crate) const fn union(self, other: Self) -> Self {
        Self([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }

    pub(crate) const fn diff(self, other: Self) -> Self {
        Self([self.0[0] & !other.0[0], self.0[1] & !other.0[1]])
    }

    pub(crate) const fn intersects(self, other: Self) -> bool {
        ((self.0[0] & other.0[0]) | (self.0[1] & other.0[1])) != 0
    }

    pub(crate) fn set_range(&mut self, base: usize, start: u8, width: u8, limit: usize) {
        let lo = usize::from(start);
        let hi = lo.saturating_add(usize::from(width)).min(limit);
        for off in lo..hi {
            self.set(base + off);
        }
    }

    pub(crate) fn add_sdst(&mut self, dst: ScalarDst, width: u8) {
        match dst {
            ScalarDst::Sgpr(r) => self.set_range(0, r, width, GFX10_SGPR_COUNT),
            ScalarDst::VccLo => {
                self.set(BIT_VCC_LO);
                if width > 1 {
                    self.set(BIT_VCC_HI);
                }
            }
            ScalarDst::VccHi => {
                self.set(BIT_VCC_HI);
                if width > 1 {
                    self.set(BIT_VCC_LO);
                }
            }
            ScalarDst::Ttmp(r) => self.set_range(TTMP_BASE, r, width, TTMP_COUNT),
            ScalarDst::M0 => self.set(BIT_M0),
            ScalarDst::Null | ScalarDst::ExecLo | ScalarDst::ExecHi => {}
        }
    }

    pub(crate) fn add_raw_scalar_code(&mut self, code: u8) {
        match code {
            0..=105 => self.set(usize::from(code)),
            106 => self.set(BIT_VCC_LO),
            107 => self.set(BIT_VCC_HI),
            108..=123 => self.set(TTMP_BASE + usize::from(code - 108)),
            124 => self.set(BIT_M0),
            _ => {}
        }
    }

    pub(crate) fn add_src(&mut self, src: SrcOperand, width: u8) {
        match src {
            SrcOperand::Sgpr(r) => self.set_range(0, r, width, GFX10_SGPR_COUNT),
            SrcOperand::VccLo => {
                self.set(BIT_VCC_LO);
                if width > 1 {
                    self.set(BIT_VCC_HI);
                }
            }
            SrcOperand::VccHi => {
                self.set(BIT_VCC_HI);
                if width > 1 {
                    self.set(BIT_VCC_LO);
                }
            }
            SrcOperand::Ttmp(r) => self.set_range(TTMP_BASE, r, width, TTMP_COUNT),
            SrcOperand::M0 => self.set(BIT_M0),
            SrcOperand::Vccz => {
                self.set(BIT_VCC_LO);
                self.set(BIT_VCC_HI);
            }
            SrcOperand::Scc => self.set(BIT_SCC),
            SrcOperand::Sdwa(ctrl) => self.add_src(ctrl.src0.to_src_operand(), width),
            _ => {}
        }
    }

    pub(crate) fn is_src_zero(self, src: SrcOperand, wide: bool, wave_size: WaveSize) -> bool {
        let pair = |base: usize, r: usize, limit: usize| {
            if wide {
                r + 1 < limit && self.contains(base + r) && self.contains(base + r + 1)
            } else {
                r < limit && self.contains(base + r)
            }
        };
        match src {
            SrcOperand::InlineInt(0) | SrcOperand::Literal(0) | SrcOperand::Null => true,
            SrcOperand::ExecLo => !wide || wave_size == WaveSize::Wave64,
            SrcOperand::ExecHi => wave_size == WaveSize::Wave64,
            SrcOperand::Sgpr(r) => pair(0, usize::from(r), GFX10_SGPR_COUNT),
            SrcOperand::Ttmp(r) => pair(TTMP_BASE, usize::from(r), TTMP_COUNT),
            SrcOperand::VccLo => self.contains(BIT_VCC_LO) && (!wide || self.contains(BIT_VCC_HI)),
            SrcOperand::VccHi => self.contains(BIT_VCC_HI) && (!wide || self.contains(BIT_VCC_LO)),
            SrcOperand::M0 => !wide && self.contains(BIT_M0),
            _ => false,
        }
    }
}

pub(crate) fn compute_block_live_in(
    program: &DecodedProgram,
    raw_map: &RawBlockMap,
) -> Vec<ScalarBits> {
    let block_count = raw_map.blocks.len();
    let mut block_use = vec![ScalarBits::EMPTY; block_count];
    let mut block_def = vec![ScalarBits::EMPTY; block_count];
    let mut block_succs: Vec<[Option<usize>; 2]> = vec![[None, None]; block_count];

    for (block_idx, block) in raw_map.blocks.iter().enumerate() {
        let mut b_use = ScalarBits::EMPTY;
        let mut b_def = ScalarBits::EMPTY;
        for inst in &program.instructions[block.inst_start..block.inst_end] {
            let eff = inst_scalar_effects(&inst.kind, program.wave_size);
            b_use = b_use.union(eff.reads.diff(b_def));
            b_def = b_def.union(eff.must_writes);
        }
        block_use[block_idx] = b_use;
        block_def[block_idx] = b_def;
        block_succs[block_idx] = match block.term {
            RawTerm::Branch(target) => [Some(target), None],
            RawTerm::CondBranch {
                taken, fallthrough, ..
            } => [Some(taken), Some(fallthrough)],
            RawTerm::Endpgm | RawTerm::Missing => [None, None],
        };
    }

    let mut live_in = vec![ScalarBits::EMPTY; block_count];
    loop {
        let mut changed = false;
        for b in (0..block_count).rev() {
            let mut out = ScalarBits::EMPTY;
            for succ in block_succs[b].into_iter().flatten() {
                if let Some(&succ_live) = live_in.get(succ) {
                    out = out.union(succ_live);
                }
            }
            let next_in = block_use[b].union(out.diff(block_def[b]));
            if next_in != live_in[b] {
                live_in[b] = next_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    live_in
}
