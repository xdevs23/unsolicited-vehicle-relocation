// SPDX-License-Identifier: MIT

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{
    DecodedContainer, EmissionErrorKind, IsaLifterSlot, LoweringFeatureFlags, LoweringTarget,
    RegisterContract, ShaderError, ShaderStage, SpirvEmitterSlot, UserSgprLayout, WaveSize,
};

use crate::tests_spirv_support::{
    SOPP_OP_ENDPGM, exp_mrt, sopp, v_mov_b32_sgpr, validate_spirv, vop1_mov_lit, words_to_bytes,
};

const VOP2_MIN_U32_OP: u8 = 0x13;
const VOP2_MAX_U32_OP: u8 = 0x14;
const VOP2_OR_B32_OP: u8 = 0x1C;
const VOP2_ADD_NC_U32_OP: u8 = 0x25;
const VOP3_READLANE_B32: u16 = 0x360;
const VOP3_PERMLANEX16_B32: u16 = 0x378;
const SRC_DPP8_FI1: u16 = 0xEA;
const SRC_DPP16: u16 = 0xFA;
const SRC_INLINE_0: u16 = 128;
const SPIRV_OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
const SPIRV_OP_CONSTANT: u32 = 43;

fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn vop3(op: u16, dst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(dst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn dpp8_word(src0: u8, lane_sel: [u8; 8]) -> u32 {
    let mut word = u32::from(src0);
    for (idx, &sel) in lane_sel.iter().enumerate() {
        word |= u32::from(sel & 7) << (8 + idx * 3);
    }
    word
}

fn dpp16_word(src0: u8, dpp_ctrl: u16) -> u32 {
    u32::from(src0)
        | (u32::from(dpp_ctrl & 0x1FF) << 8)
        | (1u32 << 18)
        | (1u32 << 19)
        | (0xFu32 << 24)
        | (0xFu32 << 28)
}

fn wave32_target() -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(16),
        subgroup_max_size: Some(32),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 65536,
        max_uniform_buffer_bytes: 65536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

fn wave64_fragment_container(words: &[u32]) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 2,
            input_vgpr_count: 2,
            wave_size: WaveSize::Wave64,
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
        content_digest: [0x64u8; 32],
    }
}

fn broadcast_lanes(spv_words: &[u32]) -> Vec<Option<u32>> {
    let mut const_u32 = std::collections::BTreeMap::new();
    let mut lanes = Vec::new();
    let mut idx = 5;
    while idx < spv_words.len() {
        let word = spv_words[idx];
        let opcode = word & 0xFFFF;
        let Ok(len) = usize::try_from(word >> 16) else {
            panic!("SPIR-V instruction length overflow");
        };
        assert!(len >= 1 && idx + len <= spv_words.len());
        if opcode == SPIRV_OP_CONSTANT && len == 4 {
            const_u32.extend([(spv_words[idx + 2], spv_words[idx + 3])]);
        } else if opcode == SPIRV_OP_GROUP_NON_UNIFORM_BROADCAST && len == 6 {
            lanes.push(const_u32.get(&spv_words[idx + 5]).copied());
        }
        idx += len;
    }
    lanes
}

#[test]
fn narrows_wave64_fragment_gfx10_reduction_chain_to_wave32_spirv() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 7));

    let ops = [
        (VOP2_MIN_U32_OP, 1u8),
        (VOP2_MAX_U32_OP, 2u8),
        (VOP2_OR_B32_OP, 3u8),
        (VOP2_ADD_NC_U32_OP, 4u8),
    ];
    for (op, out_vgpr) in ops {
        words.push(vop2(op, 5, 0, SRC_DPP8_FI1));
        words.push(dpp8_word(0, [1, 0, 3, 2, 5, 4, 7, 6]));
        words.push(vop2(op, 5, 5, SRC_DPP16));
        words.push(dpp16_word(5, 0x140));
        words.extend_from_slice(&vop3(
            VOP3_PERMLANEX16_B32,
            6,
            256 + 5,
            SRC_INLINE_0,
            SRC_INLINE_0,
        ));
        words.push(vop2(op, 5, 5, 256 + 6));
        words.extend_from_slice(&vop3(VOP3_READLANE_B32, 0, 256 + 5, SRC_INLINE_0 + 32, 0));
        words.push(vop2(op, 5, 5, 0));
        words.extend_from_slice(&vop3(VOP3_READLANE_B32, 1, 256 + 5, SRC_INLINE_0, 0));
        words.push(v_mov_b32_sgpr(out_vgpr, 1));
    }

    words.extend_from_slice(&exp_mrt(0, [1, 2, 3, 4], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let Ok(module) = lifter.lift(&wave64_fragment_container(&words), None) else {
        panic!("wave64 fragment reduction shader must lift cleanly");
    };
    let Ok(spv) = emitter.emit(&module, &wave32_target()) else {
        panic!("wave64 fragment reduction shader must narrow to wave32");
    };
    let lanes = broadcast_lanes(&spv.words);
    assert_eq!(lanes, vec![Some(0), Some(0), Some(0), Some(0)]);
    validate_spirv(&spv.words);
}

#[test]
fn rejects_wave64_fragment_non_reduction_readlane_32_on_wave32() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 42));
    words.extend_from_slice(&vop3(VOP3_READLANE_B32, 0, 256, SRC_INLINE_0 + 32, 0));
    words.push(v_mov_b32_sgpr(1, 0));
    words.extend_from_slice(&exp_mrt(0, [1, 1, 1, 1], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let Ok(module) = lifter.lift(&wave64_fragment_container(&words), None) else {
        panic!("non-reduction shader must lift cleanly");
    };
    assert_eq!(
        emitter.emit(&module, &wave32_target()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
}

const VOP2_LSHLREV_B32_OP: u8 = 0x1A;
const VOP2_AND_B32_OP: u8 = 0x1B;
const VOP2_XOR_B32_OP: u8 = 0x1D;
const VOP3_MBCNT_LO_U32_B32: u16 = 0x365;
const VOP3_MBCNT_HI_U32_B32: u16 = 0x366;
const SRC_INLINE_NEG1: u16 = 193;
const DS_OP_BPERMUTE_B32: u8 = 0xB3;
const SOP2_OP_ADD_U32: u8 = 0x00;
const SOP2_OP_MIN_U32: u8 = 0x07;
const SOP2_OP_MAX_U32: u8 = 0x09;
const SOP2_OP_AND_B32: u8 = 0x0E;
const SOP2_OP_OR_B32: u8 = 0x10;
const SOP2_OP_MUL_I32: u8 = 0x26;

fn sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (2u32 << 30)
        | (u32::from(op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn ds_bpermute(vdst: u8, addr: u8, data0: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x36u32 << 26)
        | (u32::from(DS_OP_BPERMUTE_B32) << 18)
        | (u32::from(offset & 0xFF) << 8)
        | u32::from(offset >> 8);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn emit_lane_id(words: &mut Vec<u32>, vdst: u8) {
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_LO_U32_B32,
        vdst,
        SRC_INLINE_NEG1,
        SRC_INLINE_0,
        0,
    ));
    words.extend_from_slice(&vop3(
        VOP3_MBCNT_HI_U32_B32,
        vdst,
        SRC_INLINE_NEG1,
        256 + u16::from(vdst),
        0,
    ));
}

#[test]
fn narrows_wave64_fragment_intra_half_ds_bpermute_to_wave32_and_rejects_cross_half() {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };

    let mut intra = Vec::new();
    emit_lane_id(&mut intra, 0);
    intra.extend_from_slice(&vop1_mov_lit(1, 9));
    intra.push(vop2(VOP2_XOR_B32_OP, 2, 0, SRC_INLINE_0 + 1));
    intra.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    intra.extend_from_slice(&ds_bpermute(3, 2, 1, 0));
    intra.push(vop2(VOP2_AND_B32_OP, 2, 0, SRC_INLINE_0 + 0x38));
    intra.push(vop2(VOP2_OR_B32_OP, 2, 2, SRC_INLINE_0 + 3));
    intra.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    intra.extend_from_slice(&ds_bpermute(4, 2, 3, 0));
    intra.extend_from_slice(&exp_mrt(0, [3, 4, 3, 4], true));
    intra.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(intra_mod) = lifter.lift(&wave64_fragment_container(&intra), None) else {
        panic!("intra-half bpermute fragment must lift cleanly");
    };
    let Ok(spv) = emitter.emit(&intra_mod, &wave32_target()) else {
        panic!("intra-half bpermute wave64 fragment must narrow to wave32");
    };
    validate_spirv(&spv.words);

    let mut cross = Vec::new();
    emit_lane_id(&mut cross, 0);
    cross.extend_from_slice(&vop1_mov_lit(1, 9));
    cross.push(vop2(VOP2_XOR_B32_OP, 2, 0, SRC_INLINE_0 + 32));
    cross.push(vop2(VOP2_LSHLREV_B32_OP, 2, 2, SRC_INLINE_0 + 2));
    cross.extend_from_slice(&ds_bpermute(3, 2, 1, 0));
    cross.extend_from_slice(&exp_mrt(0, [3, 3, 3, 3], true));
    cross.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(cross_mod) = lifter.lift(&wave64_fragment_container(&cross), None) else {
        panic!("cross-half bpermute fragment must lift cleanly");
    };
    assert_eq!(
        emitter.emit(&cross_mod, &wave32_target()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedWaveLowering,
        })
    );
}

#[test]
fn narrows_wave64_fragment_broadcast0_and_broadcast32_reduction_finish_to_wave32() {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };

    let cases = [
        (VOP2_MIN_U32_OP, SOP2_OP_MIN_U32, false, false),
        (VOP2_MAX_U32_OP, SOP2_OP_MAX_U32, true, true),
        (VOP2_AND_B32_OP, SOP2_OP_AND_B32, true, false),
        (VOP2_OR_B32_OP, SOP2_OP_OR_B32, false, true),
        (VOP2_ADD_NC_U32_OP, SOP2_OP_ADD_U32, false, false),
        (VOP2_ADD_NC_U32_OP, SOP2_OP_MUL_I32, true, true),
    ];

    for (vop, sop, emit_lane32_first, swap_operands) in cases {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 7));
        words.push(vop2(vop, 5, 0, SRC_DPP8_FI1));
        words.push(dpp8_word(0, [1, 0, 3, 2, 5, 4, 7, 6]));
        words.extend_from_slice(&vop3(
            VOP3_PERMLANEX16_B32,
            6,
            256 + 5,
            SRC_INLINE_0,
            SRC_INLINE_0,
        ));
        words.push(vop2(vop, 5, 5, 256 + 6));
        if emit_lane32_first {
            words.extend_from_slice(&vop3(VOP3_READLANE_B32, 1, 256 + 5, SRC_INLINE_0 + 32, 0));
            words.extend_from_slice(&vop3(VOP3_READLANE_B32, 0, 256 + 5, SRC_INLINE_0, 0));
        } else {
            words.extend_from_slice(&vop3(VOP3_READLANE_B32, 0, 256 + 5, SRC_INLINE_0, 0));
            words.extend_from_slice(&vop3(VOP3_READLANE_B32, 1, 256 + 5, SRC_INLINE_0 + 32, 0));
        }
        let (lhs, rhs) = if swap_operands { (1, 0) } else { (0, 1) };
        words.push(sop2(sop, 2, lhs, rhs));
        words.push(v_mov_b32_sgpr(1, 2));
        words.extend_from_slice(&exp_mrt(0, [1, 1, 1, 1], true));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let Ok(module) = lifter.lift(&wave64_fragment_container(&words), None) else {
            panic!("broadcast(0)/broadcast(32) reduction fragment must lift");
        };
        let Ok(spv) = emitter.emit(&module, &wave32_target()) else {
            panic!("broadcast(0)/broadcast(32) reduction (sop={sop:#x}) must narrow to wave32");
        };
        for lane in broadcast_lanes(&spv.words) {
            assert_eq!(lane, Some(0));
        }
        validate_spirv(&spv.words);
    }
}
