// SPDX-License-Identifier: MIT

use uvr_shader_core::WaveSize;

use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_EXECNZ, SOPP_OP_CBRANCH_EXECZ, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_CBRANCH_VCCNZ, SOPP_OP_CBRANCH_VCCZ,
};
use crate::operand::{OutputModifier, ScalarDst, SrcOperand, Vop3Modifiers};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VintrpF16Op {
    P1ll,
    P1lv,
    P2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VintrpF16Args {
    pub op: VintrpF16Op,
    pub vdst: u8,
    pub vsrc: Option<u8>,
    pub attr: u8,
    pub attr_chan: u8,
    pub high: bool,
    pub dst_hi: bool,
    pub clamp: bool,
    pub omod: OutputModifier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SoppBranchCond {
    Scc0,
    Scc1,
    Vccz,
    Vccnz,
    Execz,
    Execnz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SoppBranchKind {
    Unconditional,
    Conditional(SoppBranchCond),
}

pub(crate) const fn classify_sopp_branch(op: u8) -> Option<SoppBranchKind> {
    match op {
        SOPP_OP_BRANCH => Some(SoppBranchKind::Unconditional),
        SOPP_OP_CBRANCH_SCC0 => Some(SoppBranchKind::Conditional(SoppBranchCond::Scc0)),
        SOPP_OP_CBRANCH_SCC1 => Some(SoppBranchKind::Conditional(SoppBranchCond::Scc1)),
        SOPP_OP_CBRANCH_VCCZ => Some(SoppBranchKind::Conditional(SoppBranchCond::Vccz)),
        SOPP_OP_CBRANCH_VCCNZ => Some(SoppBranchKind::Conditional(SoppBranchCond::Vccnz)),
        SOPP_OP_CBRANCH_EXECZ => Some(SoppBranchKind::Conditional(SoppBranchCond::Execz)),
        SOPP_OP_CBRANCH_EXECNZ => Some(SoppBranchKind::Conditional(SoppBranchCond::Execnz)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatSegment {
    Flat,
    Scratch,
    Global,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gfx10InstKind {
    Sopp {
        op: u8,
        simm16: i16,
    },
    Sopc {
        op: u8,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    Sop1 {
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
    },
    Sopk {
        op: u8,
        sdst: ScalarDst,
        simm16: i16,
        imm32: Option<u32>,
    },
    Sop2 {
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    Vop {
        op: u16,
        vdst: u8,
        sdst: Option<ScalarDst>,
        src0: SrcOperand,
        src1: Option<SrcOperand>,
        src2: Option<SrcOperand>,
        literal: Option<u32>,
        modifiers: Vop3Modifiers,
    },
    Vop3p {
        op: u8,
        vdst: u8,
        src0: SrcOperand,
        src1: SrcOperand,
        src2: Option<SrcOperand>,
        clamp: bool,
        opsel: u8,
        opsel_hi: u8,
        neg: u8,
        neg_hi: u8,
    },
    Vintrp {
        op: u8,
        vdst: u8,
        attr: u8,
        attr_chan: u8,
        vsrc: u8,
    },
    VintrpF16(VintrpF16Args),
    Smem {
        op: u8,
        sdata: ScalarDst,
        sbase: u8,
        soffset: u8,
        offset: i32,
        glc: bool,
        dlc: bool,
    },
    Mubuf {
        op: u8,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: SrcOperand,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        dlc: bool,
    },
    Mtbuf {
        op: u8,
        format: u8,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: SrcOperand,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        dlc: bool,
    },
    Mimg {
        op: u8,
        dmask: u8,
        dim: u8,
        vdata: u8,
        vaddrs: Vec<u8>,
        srsrc: u8,
        ssamp: u8,
        r128: bool,
        unorm: bool,
        tfe: bool,
        lwe: bool,
        glc: bool,
        dlc: bool,
        a16: bool,
        d16: bool,
    },
    Ds {
        op: u8,
        vdst: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        offset0: u8,
        offset1: u8,
        gds: bool,
    },
    Flat {
        segment: FlatSegment,
        op: u8,
        vdst: u8,
        addr: u8,
        data: u8,
        saddr: u8,
        offset: i32,
        glc: bool,
        dlc: bool,
    },
    Exp {
        en: u8,
        target: u8,
        compr: bool,
        done: bool,
        vm: bool,
        vsrc: [u8; 4],
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInst {
    pub pc: usize,
    pub byte_len: usize,
    pub kind: Gfx10InstKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedProgram {
    pub wave_size: WaveSize,
    pub instructions: Vec<DecodedInst>,
}
