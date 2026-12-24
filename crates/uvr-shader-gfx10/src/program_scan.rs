// SPDX-License-Identifier: MIT

use uvr_shader_core::DecodedContainer;

use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::opcodes::{
    SOP1_OP_GETPC_B64, SOP1_OP_SWAPPC_B64, VOP_SWAP_B32, VOP2_BASE, sop1_writes_exec,
    vopc_writes_exec,
};
use crate::operand::{ScalarDst, SrcOperand};

pub fn program_writes_exec(program: &DecodedProgram) -> bool {
    program.instructions.iter().any(|inst| match &inst.kind {
        Gfx10InstKind::Sop1 { op, sdst, .. } => sdst.is_exec() || sop1_writes_exec(*op),
        Gfx10InstKind::Sop2 { sdst, .. }
        | Gfx10InstKind::Sopk { sdst, .. }
        | Gfx10InstKind::Smem { sdata: sdst, .. } => sdst.is_exec(),
        Gfx10InstKind::Vop { op, sdst, .. } => {
            sdst.is_some_and(ScalarDst::is_exec)
                || (*op < VOP2_BASE && u8::try_from(*op).is_ok_and(vopc_writes_exec))
        }
        _ => false,
    })
}

pub fn program_reads_pc(program: &DecodedProgram) -> bool {
    program.instructions.iter().any(|inst| {
        matches!(
            inst.kind,
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_GETPC_B64 | SOP1_OP_SWAPPC_B64,
                ..
            }
        )
    })
}

pub fn program_has_vintrp(program: &DecodedProgram) -> bool {
    program.instructions.iter().any(|inst| {
        matches!(
            inst.kind,
            Gfx10InstKind::Vintrp { .. } | Gfx10InstKind::VintrpF16(_)
        )
    })
}

fn program_has_fetch_shader(program: &DecodedProgram) -> bool {
    program.instructions.iter().any(|inst| {
        matches!(
            inst.kind,
            Gfx10InstKind::Sop1 {
                op: SOP1_OP_SWAPPC_B64,
                ..
            }
        )
    })
}

pub fn program_max_vgpr(program: &DecodedProgram, input_vgprs: u8) -> u8 {
    let mut max_v = input_vgprs.saturating_sub(1);
    for inst in &program.instructions {
        match &inst.kind {
            Gfx10InstKind::Vop { op, vdst, src0, .. } => {
                max_v = max_v.max(*vdst);
                if *op == VOP_SWAP_B32
                    && let SrcOperand::Vgpr(src_v) = *src0
                {
                    max_v = max_v.max(src_v);
                }
            }
            Gfx10InstKind::VintrpF16(args) => max_v = max_v.max(args.vdst),
            Gfx10InstKind::Vop3p { vdst, .. }
            | Gfx10InstKind::Vintrp { vdst, .. }
            | Gfx10InstKind::Ds { vdst, .. }
            | Gfx10InstKind::Flat { vdst, .. } => max_v = max_v.max(*vdst),
            Gfx10InstKind::Mubuf { vdata, .. }
            | Gfx10InstKind::Mtbuf { vdata, .. }
            | Gfx10InstKind::Mimg { vdata, .. } => max_v = max_v.max(vdata.saturating_add(3)),
            _ => {}
        }
    }
    max_v
}

pub fn uses_fetch_shader(container: &DecodedContainer, program: &DecodedProgram) -> bool {
    program_has_fetch_shader(program)
        || container
            .register_contract
            .vs_stage
            .as_ref()
            .is_some_and(|vs| vs.has_fetch_subroutine)
}
