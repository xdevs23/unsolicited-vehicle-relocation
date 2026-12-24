// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    IrErrorKind, IrModule, IrOp, ShaderError, UserSgprLayout, WaveSize, verify_module,
};

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, SOP1_OP_BREV_B32, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32,
    SOP2_OP_AND_B32, SOP2_OP_CSELECT_B32, SOP2_OP_OR_B32, SOP2_OP_SUB_U32, SOPC_OP_CMP_LG_U32,
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_bvh_audit::{fetch_view, lift_table};
use crate::tests_bvh_support::{
    INVALID_NODE, encode_bvh_nsa, mov_sgpr_literal, sopp, try_lift_compute, write_box32_node,
};
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_inline_samplers::sop1;
use crate::tests_ir_eval::{as_u32, eval_module_with_buffer, vop1_mov_lit};
use crate::tests_resource_heap::resource_heap_layout;
use crate::tests_sampler_heap::{smem_soff, sop2, sopc, try_lift_fragment};

const TABLE: u8 = 28;
const VIEW: u8 = 8;
const OTHER_VIEW: u8 = 12;
const MERGED: u8 = 16;
const LOOP_CTR: u8 = 20;
const LITERAL: u8 = 255;
const INLINE_ZERO: u8 = 0x80;
const INLINE_ONE: u8 = 0x81;
const BOX_SORT_WORD: u32 = 0x8000_0000;
const BVH_TYPE_WORD: u32 = 0x8900_03FF;
const VADDRS: [u8; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const NODE_BASE: u32 = 0x80;
const EXPECTED_SORTED: [u32; 4] = [0x300, 0x100, INVALID_NODE, INVALID_NODE];

fn box32_fixture() -> BTreeMap<u32, u32> {
    let mut node = BTreeMap::new();
    let far = ([-1.0, -1.0, 6.0], [1.0, 1.0, 7.0]);
    let near = ([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]);
    let missed = ([5.0, 5.0, 2.0], [6.0, 6.0, 3.0]);
    write_box32_node(
        &mut node,
        NODE_BASE,
        [0x100, 0x200, 0x300, INVALID_NODE],
        [far, missed, near, near],
    );
    node
}

fn push_box32_ray(words: &mut Vec<u32>) {
    let vals = [
        (NODE_BASE >> 3) | 5,
        10.0_f32.to_bits(),
        0.0_f32.to_bits(),
        0.0_f32.to_bits(),
        0.0_f32.to_bits(),
        0.0_f32.to_bits(),
        0.0_f32.to_bits(),
        1.0_f32.to_bits(),
        100.0_f32.to_bits(),
        100.0_f32.to_bits(),
        1.0_f32.to_bits(),
    ];
    for (reg, &lit) in (0u8..).zip(&vals) {
        words.extend_from_slice(&vop1_mov_lit(reg, lit));
    }
}

fn push_bvh_and_store(words: &mut Vec<u32>, srsrc: u8) {
    words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        srsrc,
        &VADDRS,
        true,
        false,
    ));
    for lane in 0..4u8 {
        words.extend_from_slice(&mubuf_store_dword(12 + lane, u16::from(lane) * 4));
    }
}

fn lift_heap_with_body(body: &[u32]) -> IrModule {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, TABLE, 4),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, INLINE_ZERO),
    ];
    words.extend_from_slice(body);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let layout: UserSgprLayout = resource_heap_layout(false).0;
    let module = match try_lift_fragment(&words, 8, layout, None) {
        Ok(module) => module,
        Err(err) => panic!("heap BVH shader must lift cleanly, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

fn assert_nearest_first_sorted(module: &IrModule) {
    let has_runtime_sort_mask =
        module.blocks.iter().flat_map(|b| &b.instructions).any(
            |inst| matches!(inst.op, IrOp::Const { bits } if bits == u64::from(BOX_SORT_WORD)),
        );
    assert!(
        !has_runtime_sort_mask,
        "fetched BVH view must keep static NearestFirst without runtime bit-31 mask"
    );
    let (stores, _) = eval_module_with_buffer(module, box32_fixture());
    assert_eq!(
        [0, 4, 8, 12].map(|off| as_u32(stores[&off])),
        EXPECTED_SORTED
    );
}

#[test]
fn fetched_bvh_in_loop_preserves_nearest_first_for_table_and_heap() {
    for iterations in [1u32, 2u32] {
        let mut body = Vec::new();
        push_box32_ray(&mut body);
        body.extend_from_slice(&fetch_view(VIEW, 2));
        body.extend_from_slice(&mov_sgpr_literal(LOOP_CTR, iterations));
        let loop_start = body.len();
        push_bvh_and_store(&mut body, VIEW);
        body.push(sop2(SOP2_OP_SUB_U32, LOOP_CTR, LOOP_CTR, INLINE_ONE));
        body.push(sopc(SOPC_OP_CMP_LG_U32, LOOP_CTR, INLINE_ZERO));
        let Ok(back) = i16::try_from(body.len() + 1 - loop_start) else {
            panic!("loop offset overflow");
        };
        body.push(sopp(SOPP_OP_CBRANCH_SCC1, -back));

        assert_nearest_first_sorted(&lift_table(&body));
        assert_nearest_first_sorted(&lift_heap_with_body(&body));
    }
}

#[test]
fn fetched_bvh_cselect_and_cfg_phi_and_grow_mask_preserve_nearest_first() {
    let mut cselect_body = Vec::new();
    push_box32_ray(&mut cselect_body);
    cselect_body.extend_from_slice(&fetch_view(VIEW, 2));
    cselect_body.extend_from_slice(&fetch_view(OTHER_VIEW, 3));
    cselect_body.push(sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO));
    for word in 0..4u8 {
        cselect_body.push(sop2(
            SOP2_OP_CSELECT_B32,
            MERGED + word,
            VIEW + word,
            OTHER_VIEW + word,
        ));
    }
    push_bvh_and_store(&mut cselect_body, MERGED);
    assert_nearest_first_sorted(&lift_table(&cselect_body));
    assert_nearest_first_sorted(&lift_heap_with_body(&cselect_body));

    let mut branch1 = fetch_view(VIEW, 2).to_vec();
    for word in 0..4u8 {
        branch1.push(sop1(SOP1_OP_MOV_B32, MERGED + word, VIEW + word));
    }
    let mut branch2 = fetch_view(OTHER_VIEW, 3).to_vec();
    for word in 0..4u8 {
        branch2.push(sop1(SOP1_OP_MOV_B32, MERGED + word, OTHER_VIEW + word));
    }
    let Ok(skip_b2) = i16::try_from(branch2.len()) else {
        panic!("branch2 offset overflow");
    };
    branch1.push(sopp(SOPP_OP_BRANCH, skip_b2));
    let Ok(skip_b1) = i16::try_from(branch1.len()) else {
        panic!("branch1 offset overflow");
    };
    let mut phi_body = Vec::new();
    push_box32_ray(&mut phi_body);
    phi_body.push(sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO));
    phi_body.push(sopp(SOPP_OP_CBRANCH_SCC0, skip_b1));
    phi_body.extend(branch1);
    phi_body.extend(branch2);
    push_bvh_and_store(&mut phi_body, MERGED);
    assert_nearest_first_sorted(&lift_table(&phi_body));
    assert_nearest_first_sorted(&lift_heap_with_body(&phi_body));

    let mut mask_body = Vec::new();
    push_box32_ray(&mut mask_body);
    mask_body.extend_from_slice(&fetch_view(VIEW, 2));
    mask_body.push(sop2(SOP2_OP_AND_B32, VIEW + 1, VIEW + 1, LITERAL));
    mask_body.push(!(0xFFu32 << 23));
    push_bvh_and_store(&mut mask_body, VIEW);
    assert_nearest_first_sorted(&lift_table(&mask_body));
    assert_nearest_first_sorted(&lift_heap_with_body(&mask_body));
}

#[test]
fn inline_bvh_rejects_unproven_zero_box_grow_values() {
    let assert_rejected = |label: &str, setup_word1: &[u32]| {
        let mut words = Vec::new();
        words.extend_from_slice(&mov_sgpr_literal(8, 0x1000));
        words.extend_from_slice(setup_word1);
        words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
        words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
        words.extend_from_slice(&encode_bvh_nsa(
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            0xF,
            12,
            8,
            &VADDRS,
            true,
            false,
        ));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let err = try_lift_compute(&words, WaveSize::Wave32);
        assert!(
            matches!(
                err,
                Err(ShaderError::InvalidIr {
                    reason: IrErrorKind::UnsupportedBvhBoxGrow { base_sgpr: 8, .. },
                    ..
                })
            ),
            "{label} must fail with UnsupportedBvhBoxGrow, got {err:?}"
        );
    };

    let mut raw_load = Vec::new();
    raw_load.extend_from_slice(&mov_sgpr_literal(16, 0x2000));
    raw_load.extend_from_slice(&mov_sgpr_literal(17, 0));
    raw_load.extend_from_slice(&smem_soff(0x00, 9, 16, SMEM_SOFFSET_NULL, 0));
    assert_rejected("raw runtime load", &raw_load);

    let mut load_plus_grow6 = raw_load.clone();
    load_plus_grow6.push(sop2(SOP2_OP_ADD_U32, 9, 9, LITERAL));
    load_plus_grow6.push(BOX_SORT_WORD | (6u32 << 23));
    assert_rejected("load + (sort | grow6)", &load_plus_grow6);

    let mut b1 = mov_sgpr_literal(9, BOX_SORT_WORD | (6u32 << 23)).to_vec();
    let b2 = mov_sgpr_literal(9, BOX_SORT_WORD | (7u32 << 23)).to_vec();
    let Ok(skip_b2) = i16::try_from(b2.len()) else {
        panic!("b2 offset overflow");
    };
    b1.push(sopp(SOPP_OP_BRANCH, skip_b2));
    let Ok(skip_b1) = i16::try_from(b1.len()) else {
        panic!("b1 offset overflow");
    };
    let mut phi_grow = vec![
        sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO),
        sopp(SOPP_OP_CBRANCH_SCC0, skip_b1),
    ];
    phi_grow.extend(b1);
    phi_grow.extend(b2);
    assert_rejected("phi(grow 6, grow 7)", &phi_grow);

    let mut masked_valid = raw_load;
    masked_valid.push(sop2(SOP2_OP_AND_B32, 9, 9, LITERAL));
    masked_valid.push(0xFF);
    masked_valid.push(sop2(SOP2_OP_OR_B32, 9, 9, LITERAL));
    masked_valid.push(BOX_SORT_WORD);
    let mut ok_words = Vec::new();
    ok_words.extend_from_slice(&mov_sgpr_literal(8, 0x1000));
    ok_words.extend_from_slice(&masked_valid);
    ok_words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
    ok_words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
    ok_words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        8,
        &VADDRS,
        true,
        false,
    ));
    ok_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = match try_lift_compute(&ok_words, WaveSize::Wave32) {
        Ok(module) => module,
        Err(err) => panic!("masked inline word1 with proven-zero box grow must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
}

#[test]
fn inline_bvh_word1_from_s_brev_b32_constant_folds_sort_and_grow_bits() {
    let build = |src_inline: u8| {
        let mut words = Vec::new();
        words.extend_from_slice(&mov_sgpr_literal(8, 0x1000));
        words.push(sop1(SOP1_OP_BREV_B32, 9, src_inline));
        words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
        words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
        words.extend_from_slice(&encode_bvh_nsa(
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            0xF,
            12,
            8,
            &VADDRS,
            true,
            false,
        ));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        words
    };

    let module = match try_lift_compute(&build(INLINE_ONE), WaveSize::Wave32) {
        Ok(module) => module,
        Err(err) => panic!("s_brev_b32 s9, 1 (= 0x8000_0000) must lift cleanly, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));

    let err = try_lift_compute(&build(0x82), WaveSize::Wave32);
    assert!(
        matches!(
            err,
            Err(ShaderError::InvalidIr {
                reason: IrErrorKind::UnsupportedBvhBoxGrow { base_sgpr: 8, .. },
                ..
            })
        ),
        "s_brev_b32 s9, 2 (= 0x4000_0000, non-zero grow) must be rejected, got {err:?}"
    );
}
