// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, DecodedContainer, IrInst, IrModule, IrOp, IrType,
    IsaLifterSlot, RegisterContract, ScalarType, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32,
    SOP2_OP_AND_B32, SOPP_OP_CBRANCH_EXECNZ, SOPP_OP_ENDPGM, VOP_MOV_B32, VOP_READFIRSTLANE_B32,
    VOP1_BASE,
};
use crate::register;

const SRC_VCC_LO: u8 = 106;
const SRC_EXEC_LO: u8 = 126;
const SRC_EXEC_HI: u8 = 127;
pub(super) const SRC_INLINE_0: u8 = 128;
pub(super) const SRC_INLINE_1: u8 = 129;
const SOP2_OP_XOR_B32: u8 = SOP2_OP_AND_B32 + 4;
const SOP2_OP_XOR_B64: u8 = SOP2_OP_AND_B32 + 5;
const VOPC_OP_CMP_EQ_U32: u8 = 0xC2;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

pub(super) fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

pub(super) fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    (0x2u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(src1) << 8)
        | u32::from(src0)
}

pub(super) fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    let op_offset = u8::try_from(op - VOP1_BASE).unwrap_or(0);
    (0x3Fu32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op_offset) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

pub(super) fn mubuf_store_dword(vdata: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0x0FFF);
    let w1 = (128u32 << 24) | (u32::from(vdata) << 8);
    [w0, w1]
}

pub(super) fn lift_compute(words: &[u32], wave_size: WaveSize) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 12,
            input_vgpr_count: 4,
            wave_size,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [0x66u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected compute shader to lift cleanly, got {err}"),
    }
}

type DefMap<'a> = BTreeMap<ValueId, (BlockId, &'a IrInst)>;

fn index_defs(module: &IrModule) -> DefMap<'_> {
    let mut defs = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result {
                defs.extend([(id, (block.id, inst))]);
            }
        }
    }
    defs
}

fn def_of<'a>(defs: &DefMap<'a>, id: ValueId) -> (BlockId, &'a IrInst) {
    match defs.get(&id).copied() {
        Some(entry) => entry,
        None => panic!("missing SSA def {id:?}"),
    }
}

fn find_broadcast_firsts(module: &IrModule) -> Vec<(BlockId, &[ValueId])> {
    module
        .blocks
        .iter()
        .flat_map(|b| {
            b.instructions.iter().filter_map(move |inst| {
                if let IrOp::Subgroup {
                    op: SubgroupOp::BroadcastFirst,
                    args,
                } = &inst.op
                {
                    Some((b.id, args.as_slice()))
                } else {
                    None
                }
            })
        })
        .collect()
}

fn assert_ballot_true(defs: &DefMap<'_>, val: ValueId, expected_scalar: ScalarType) {
    let (block, inst) = def_of(defs, val);
    assert_eq!(block, BlockId(0));
    assert_eq!(inst.result_type, IrType::Scalar(expected_scalar));
    let IrOp::Subgroup {
        op: SubgroupOp::Ballot,
        args,
    } = &inst.op
    else {
        panic!("expected Ballot(true), got {:?}", inst.op);
    };
    assert_eq!(args.len(), 1);
    let (const_block, const_inst) = def_of(defs, args[0]);
    assert_eq!(const_block, BlockId(0));
    assert_eq!(const_inst.result_type, IrType::Scalar(ScalarType::Bool));
    assert_eq!(const_inst.op, IrOp::Const { bits: 1 });
}

fn trace_lane_mask_from_predicate(defs: &DefMap<'_>, pred: ValueId) -> ValueId {
    let IrOp::Compare {
        predicate: ComparePredicate::Ne,
        lhs: bit,
        ..
    } = def_of(defs, pred).1.op
    else {
        panic!("expected Compare(Ne) predicate");
    };
    let IrOp::Binary {
        op: BinaryOp::BitAnd,
        lhs: shifted,
        ..
    } = def_of(defs, bit).1.op
    else {
        panic!("expected BitAnd in lane mask bit");
    };
    let IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: mask,
        ..
    } = def_of(defs, shifted).1.op
    else {
        panic!("expected ShrLogical in lane mask bit");
    };
    mask
}

fn assert_entry_phi_incoming(
    defs: &DefMap<'_>,
    phi_id: ValueId,
    expected_block: BlockId,
) -> ValueId {
    let (phi_block, phi_inst) = def_of(defs, phi_id);
    assert_eq!(phi_block, expected_block);
    let IrOp::Phi { incoming } = &phi_inst.op else {
        panic!("expected EXEC Phi, got {:?}", phi_inst.op);
    };
    assert_eq!(incoming.len(), 2);
    let Some(&(_, entry_val)) = incoming.iter().find(|&&(b, _)| b == BlockId(0)) else {
        panic!("EXEC Phi must receive entry edge from BlockId(0)");
    };
    let Some(&(_, back_val)) = incoming.iter().find(|&&(b, _)| b != BlockId(0)) else {
        panic!("EXEC Phi must receive backedge from loop");
    };
    assert_ne!(entry_val, back_val);
    entry_val
}

#[test]
fn wave32_waterfall_uses_exec_phi_broadcast_first_and_entry_ballot() {
    let words = [
        sop1(SOP1_OP_MOV_B32, 4, SRC_INLINE_0),
        vop1(VOP_READFIRSTLANE_B32, 0, 256),
        vopc(VOPC_OP_CMP_EQ_U32, 0, 0),
        sop1(SOP1_OP_AND_SAVEEXEC_B32, 1, SRC_VCC_LO),
        sop2(SOP2_OP_ADD_U32, 4, 4, 0),
        sop2(SOP2_OP_XOR_B32, SRC_EXEC_LO, SRC_EXEC_LO, 1),
        sopp(SOPP_OP_CBRANCH_EXECNZ, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = lift_compute(&words, WaveSize::Wave32);
    let defs = index_defs(&module);
    let broadcasts = find_broadcast_firsts(&module);
    assert_eq!(broadcasts.len(), 1);
    let (loop_block, args) = broadcasts[0];
    assert_ne!(loop_block, BlockId(0));
    assert_eq!(args.len(), 2);

    let exec_phi = trace_lane_mask_from_predicate(&defs, args[1]);
    let entry_exec = assert_entry_phi_incoming(&defs, exec_phi, loop_block);
    assert_ballot_true(&defs, entry_exec, ScalarType::U32);
}

#[test]
fn wave64_waterfall_splits_entry_ballot_and_preserves_partial_entry_write() {
    let words = [
        sop1(SOP1_OP_MOV_B32, 4, SRC_INLINE_0),
        vop1(VOP_READFIRSTLANE_B32, 0, 256),
        vopc(VOPC_OP_CMP_EQ_U32, 0, 0),
        sop1(SOP1_OP_AND_SAVEEXEC_B64, 2, SRC_VCC_LO),
        sop2(SOP2_OP_ADD_U32, 4, 4, 0),
        sop2(SOP2_OP_XOR_B64, SRC_EXEC_LO, SRC_EXEC_LO, 2),
        sopp(SOPP_OP_CBRANCH_EXECNZ, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = lift_compute(&words, WaveSize::Wave64);
    let defs = index_defs(&module);
    let broadcasts = find_broadcast_firsts(&module);
    assert_eq!(broadcasts.len(), 1);
    let (loop_block, args) = broadcasts[0];
    assert_ne!(loop_block, BlockId(0));
    assert_eq!(args.len(), 2);

    let exec64 = trace_lane_mask_from_predicate(&defs, args[1]);
    let IrOp::Binary {
        op: BinaryOp::BitOr,
        lhs: lo64,
        rhs: hi_shifted,
    } = def_of(&defs, exec64).1.op
    else {
        panic!("expected BitOr packing ExecLo/ExecHi");
    };
    let IrOp::Convert { value: lo_phi } = def_of(&defs, lo64).1.op else {
        panic!("expected Convert(ExecLo phi)");
    };
    let IrOp::Binary {
        op: BinaryOp::Shl,
        lhs: hi64,
        ..
    } = def_of(&defs, hi_shifted).1.op
    else {
        panic!("expected Shl(ExecHi)");
    };
    let IrOp::Convert { value: hi_phi } = def_of(&defs, hi64).1.op else {
        panic!("expected Convert(ExecHi phi)");
    };

    let entry_lo = assert_entry_phi_incoming(&defs, lo_phi, loop_block);
    let entry_hi = assert_entry_phi_incoming(&defs, hi_phi, loop_block);

    let (lo_blk, entry_lo_inst) = def_of(&defs, entry_lo);
    assert_eq!(lo_blk, BlockId(0));
    assert_eq!(entry_lo_inst.result_type, IrType::Scalar(ScalarType::U32));
    let IrOp::Convert { value: ballot64 } = entry_lo_inst.op else {
        panic!("expected Convert(ballot64)");
    };
    assert_ballot_true(&defs, ballot64, ScalarType::U64);

    let (hi_blk, entry_hi_inst) = def_of(&defs, entry_hi);
    assert_eq!(hi_blk, BlockId(0));
    assert_eq!(entry_hi_inst.result_type, IrType::Scalar(ScalarType::U32));
    let IrOp::Convert { value: ballot_hi64 } = entry_hi_inst.op else {
        panic!("expected Convert(ShrLogical(ballot64, 32))");
    };
    let IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: shr_lhs,
        rhs: shr_rhs,
    } = def_of(&defs, ballot_hi64).1.op
    else {
        panic!("expected ShrLogical(ballot64, 32)");
    };
    assert_eq!(shr_lhs, ballot64);
    assert_eq!(def_of(&defs, shr_rhs).1.op, IrOp::Const { bits: 32 });

    let partial_words = [
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_INLINE_1),
        sop1(SOP1_OP_MOV_B32, 0, SRC_EXEC_HI),
        sop1(SOP1_OP_MOV_B32, 1, SRC_EXEC_LO),
        vop1(VOP_MOV_B32, 1, 1),
        mubuf_store_dword(1, 0)[0],
        mubuf_store_dword(1, 0)[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let partial_mod = lift_compute(&partial_words, WaveSize::Wave64);
    let p_defs = index_defs(&partial_mod);
    let Some(store_val) = partial_mod.blocks[0].instructions.iter().find_map(|i| {
        if let IrOp::BufferStore { value, .. } = i.op {
            Some(value)
        } else {
            None
        }
    }) else {
        panic!("expected BufferStore");
    };
    let IrOp::Select { if_true, .. } = def_of(&p_defs, store_val).1.op else {
        panic!("expected predicated VGPR write Select");
    };
    assert_eq!(def_of(&p_defs, if_true).1.op, IrOp::Const { bits: 1 });
}

#[test]
fn readfirstlane_without_exec_writes_emits_one_arg_and_unread_exec_emits_no_ballot() {
    let mut rfl_words = vec![vop1(VOP_READFIRSTLANE_B32, 0, 256), vop1(VOP_MOV_B32, 1, 0)];
    rfl_words.extend_from_slice(&mubuf_store_dword(1, 0));
    rfl_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let rfl_mod = lift_compute(&rfl_words, WaveSize::Wave32);
    let broadcasts = find_broadcast_firsts(&rfl_mod);
    assert_eq!(broadcasts.len(), 1);
    assert_eq!(broadcasts[0].1.len(), 1);
    let has_ballot = |m: &IrModule| {
        m.blocks.iter().any(|b| {
            b.instructions.iter().any(|i| {
                matches!(
                    i.op,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        ..
                    }
                )
            })
        })
    };
    assert!(!has_ballot(&rfl_mod));

    let plain = [
        sop2(SOP2_OP_ADD_U32, 0, SRC_INLINE_1, SRC_INLINE_1),
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    assert!(!has_ballot(&lift_compute(&plain, WaveSize::Wave32)));
    assert!(!has_ballot(&lift_compute(&plain, WaveSize::Wave64)));
}
