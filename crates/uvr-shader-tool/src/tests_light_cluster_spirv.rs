// SPDX-License-Identifier: MIT

use uvr_gfx_core::SubgroupOperationFlags;
use uvr_shader_core::{
    BindingCount, DecodedContainer, IrModule, IsaLifterSlot, LoweringTarget, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, ShaderStage, SpirvBinary, SpirvEmitterSlot,
    UserSgprLayout, WaveSize,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, default_target, exp_mrt, sop1, sopp, v_mov_b32_sgpr,
    validate_spirv, vop1_mov_lit, words_to_bytes,
};

const VOP2_MIN_U32: u8 = 0x13;
const VOP2_MAX_U32: u8 = 0x14;
const VOP2_OR_B32: u8 = 0x1C;
const VOP3_CNDMASK_B32: u16 = 0x101;
const VOP3_READLANE_B32: u16 = 0x360;
const VOP3_WRITELANE_B32: u16 = 0x361;
const VOP3_PERMLANEX16_B32: u16 = 0x378;
const SRC_DPP8_FI1: u16 = 0xEA;
const SRC_DPP16: u16 = 0xFA;
const INLINE_0: u16 = 128;
const INLINE_1: u16 = 129;
const EXEC_LO: u8 = 126;
const INLINE_NEG1: u8 = 193;
const SAVED_EXEC: u8 = 4;
const SPILL_VGPR: u8 = 31;

const OP_CAPABILITY: u32 = 17;
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
const OP_FUNCTION_CALL: u32 = 57;
const OP_BROADCAST: u32 = 337;
const OP_REDUCE_UMIN: u32 = 354;
const OP_REDUCE_UMAX: u32 = 357;
const OP_REDUCE_BITWISE_OR: u32 = 360;

fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op) << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
}

fn vop3(op: u16, dst: u8, src: [u16; 3]) -> [u32; 2] {
    [
        (0x35u32 << 26) | (u32::from(op) << 16) | u32::from(dst),
        (u32::from(src[2]) << 18) | (u32::from(src[1]) << 9) | u32::from(src[0]),
    ]
}

fn dpp8(op: u8, vreg: u8, lane_sel: [u8; 8]) -> [u32; 2] {
    let selectors = lane_sel.iter().zip(0u32..).fold(0, |bits, (&sel, idx)| {
        bits | (u32::from(sel) << (8 + idx * 3))
    });
    [
        vop2(op, vreg, SRC_DPP8_FI1, vreg),
        u32::from(vreg) | selectors,
    ]
}

fn buffer_load_format_xy_offen(vdata: u8, vaddr: u8) -> [u32; 2] {
    let load_format_xy = 1u32 << 18;
    let offset_from_vaddr = 1u32 << 12;
    [
        (0x38u32 << 26) | load_format_xy | offset_from_vaddr,
        (u32::from(INLINE_0) << 24) | (u32::from(vdata) << 8) | u32::from(vaddr),
    ]
}

fn whole_wave_reduction(op: u8, source: u8, identity: u32, result_sgpr: u8) -> Vec<u32> {
    let (ladder, cross_row, identity_reg) = (10, 11, 12);
    let vgpr = |index: u8| 256 + u16::from(index);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, SAVED_EXEC, EXEC_LO),
        sop1(SOP1_OP_MOV_B32, EXEC_LO, INLINE_NEG1),
    ];
    words.extend(vop1_mov_lit(identity_reg, identity));
    words.extend(vop3(
        VOP3_CNDMASK_B32,
        ladder,
        [vgpr(identity_reg), vgpr(source), u16::from(SAVED_EXEC)],
    ));
    for lane_sel in [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 3, 0, 1, 6, 7, 4, 5],
        [4, 5, 6, 7, 0, 1, 2, 3],
    ] {
        words.extend(dpp8(op, ladder, lane_sel));
    }
    words.push(vop2(op, ladder, SRC_DPP16, ladder));
    words.push(u32::from(ladder) | (0x140 << 8) | (1 << 18) | (0xFF << 24));
    words.extend(vop3(
        VOP3_PERMLANEX16_B32,
        cross_row,
        [vgpr(ladder), INLINE_0, INLINE_0],
    ));
    words.push(vop2(op, ladder, vgpr(cross_row), ladder));
    words.extend(vop3(
        VOP3_READLANE_B32,
        result_sgpr,
        [vgpr(ladder), INLINE_0, 0],
    ));
    words.push(sop1(SOP1_OP_MOV_B32, EXEC_LO, SAVED_EXEC));
    words
}

fn light_cluster_fragment() -> Vec<u32> {
    let spilled = u16::from(SAVED_EXEC) + 4;
    let mut words = buffer_load_format_xy_offen(1, 0).to_vec();
    words.extend(vop3(VOP3_WRITELANE_B32, SPILL_VGPR, [spilled, INLINE_1, 0]));
    words.extend(whole_wave_reduction(VOP2_MIN_U32, 1, u32::MAX, 5));
    words.extend(whole_wave_reduction(VOP2_MAX_U32, 2, 0, 6));
    words.extend(whole_wave_reduction(VOP2_OR_B32, 2, 0, 7));
    words.extend(vop3(
        VOP3_READLANE_B32,
        9,
        [256 + u16::from(SPILL_VGPR), INLINE_1, 0],
    ));
    for (vdst, sgpr) in [(20, 5), (21, 6), (22, 7), (23, 9)] {
        words.push(v_mov_b32_sgpr(vdst, sgpr));
    }
    words.extend(exp_mrt(0, [20, 21, 22, 23], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn lift(words: &[u32]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        register_contract: RegisterContract {
            user_sgpr_count: 10,
            input_vgpr_count: 1,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x6Cu8; 32],
    };
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("light cluster fragment must lift: {err}"),
    }
}

fn emit(target: &LoweringTarget) -> Result<SpirvBinary, ShaderError> {
    let store = uvr_shader_registry::build_store();
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    emitter.emit(&lift(&light_cluster_fragment()), target)
}

fn count_opcode(words: &[u32], opcode: u32) -> usize {
    let mut rest = &words[5..];
    let mut count = 0;
    while let Some(&head) = rest.first() {
        let Ok(length) = usize::try_from(head >> 16) else {
            panic!("instruction length must fit in usize");
        };
        count += usize::from(head & 0xFFFF == opcode);
        rest = &rest[length..];
    }
    count
}

#[test]
fn light_cluster_fragment_decodes_typed_bounds_and_reduces_over_active_lanes() {
    let spirv = match emit(&default_target()) {
        Ok(spirv) => spirv,
        Err(err) => panic!("light cluster fragment must emit: {err}"),
    };
    validate_spirv(&spirv.words);
    for (opcode, expected) in [
        (OP_REDUCE_UMIN, 1),
        (OP_REDUCE_UMAX, 1),
        (OP_REDUCE_BITWISE_OR, 1),
        (OP_BROADCAST, 0),
        (OP_FUNCTION_CALL, 1),
    ] {
        assert_eq!(
            count_opcode(&spirv.words, opcode),
            expected,
            "opcode {opcode}"
        );
    }
}

fn has_capability_word(words: &[u32], capability: u32) -> bool {
    let mut rest = &words[5..];
    while let Some(&head) = rest.first() {
        let Ok(length) = usize::try_from(head >> 16) else {
            panic!("instruction length must fit in usize");
        };
        if (head & 0xFFFF) == OP_CAPABILITY && rest.get(1) == Some(&capability) {
            return true;
        }
        rest = &rest[length..];
    }
    false
}

#[test]
fn light_cluster_fragment_emits_without_subgroup_arithmetic_capability() {
    let mut target = default_target();
    target
        .subgroup_operations
        .remove(SubgroupOperationFlags::ARITHMETIC);
    let spirv = match emit(&target) {
        Ok(spirv) => spirv,
        Err(err) => panic!("light cluster fragment must emit without ARITHMETIC: {err}"),
    };
    validate_spirv(&spirv.words);
    assert!(!has_capability_word(
        &spirv.words,
        CAP_GROUP_NON_UNIFORM_ARITHMETIC
    ));
    for opcode in [OP_REDUCE_UMIN, OP_REDUCE_UMAX, OP_REDUCE_BITWISE_OR] {
        assert_eq!(count_opcode(&spirv.words, opcode), 0, "opcode {opcode}");
    }
}
