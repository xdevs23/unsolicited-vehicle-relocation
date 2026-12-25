// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    IrErrorKind, IrInst, IrModule, IrOp, IrType, ScalarType, ShaderError, ValueId, WaveSize,
    verify_module,
};

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOP2_OP_AND_B32,
    SOP2_OP_CSELECT_B32, SOPC_OP_CMP_LG_U32, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_bvh_audit::{fetch_view, lift_table};
use crate::tests_bvh_support::{
    INVALID_NODE, encode_bvh_nsa, lift_compute, mov_sgpr_literal, smem_load_x4, sopp,
    try_lift_compute, write_box16_node, write_box32_node, write_triangle_node,
};
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_ir_eval::{
    as_f32, as_u32, eval_module_with_buffer, eval_module_with_global_mem, vop1_mov_lit,
};
use crate::tests_ir_eval_ops::{eval_binary, eval_convert, scalar_of};
use crate::tests_sampler_heap::{smem_soff, sop2, sopc};

const VIEW: u8 = 8;
const LITERAL: u8 = 255;
const INLINE_ZERO: u8 = 0x80;
const BOX_SORT_WORD: u32 = 0x8000_0000;
const BVH_TYPE_WORD: u32 = 0x8900_03FF;
const BVH_NO_BARYCENTRICS_WORD: u32 = 0x8800_03FF;
const VADDRS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

fn instructions(module: &IrModule) -> impl Iterator<Item = &IrInst> {
    module.blocks.iter().flat_map(|block| &block.instructions)
}

fn eval_addr(module: &IrModule, id: ValueId) -> u64 {
    let find = |id: ValueId| {
        let Some(inst) = instructions(module).find(|inst| inst.result == Some(id)) else {
            panic!("{id:?} must be defined");
        };
        inst
    };
    let inst = find(id);
    let scalar = scalar_of(inst.result_type);
    match inst.op {
        IrOp::Const { bits } => bits,
        IrOp::Bitcast { value } => eval_addr(module, value),
        IrOp::Convert { value } => eval_convert(
            scalar_of(find(value).result_type),
            scalar,
            eval_addr(module, value),
        ),
        IrOp::Binary { op, lhs, rhs } => {
            eval_binary(op, scalar, eval_addr(module, lhs), eval_addr(module, rhs))
        }
        IrOp::LoadInput { .. } | IrOp::LoadBuiltIn(_) => 0,
        ref other => panic!("unexpected {other:?} in address expression"),
    }
}

#[test]
fn fetched_bvh64_and_high_32bit_node_ptr_keep_untruncated_64bit_offsets() {
    let mut bvh64_words = Vec::new();
    bvh64_words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
    bvh64_words.extend_from_slice(&vop1_mov_lit(0, 0x2468_AF05));
    bvh64_words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0002));
    bvh64_words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
        0xF,
        12,
        4,
        &VADDRS,
        true,
        false,
    ));
    bvh64_words.extend_from_slice(&mubuf_store_dword(12, 0));
    bvh64_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let bvh64_mod = lift_compute(&bvh64_words);
    assert_eq!(verify_module(&bvh64_mod), Ok(()));
    let bvh64_min = instructions(&bvh64_mod)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad { byte_offset, .. } => Some(eval_addr(&bvh64_mod, byte_offset)),
            _ => None,
        })
        .min();
    assert_eq!(bvh64_min, Some(0x0000_0002_2468_AF00u64 << 3));

    let mut bvh32_words = Vec::new();
    bvh32_words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
    bvh32_words.extend_from_slice(&vop1_mov_lit(0, 0x2000_0005));
    bvh32_words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        4,
        &VADDRS[..11],
        true,
        false,
    ));
    bvh32_words.extend_from_slice(&mubuf_store_dword(12, 0));
    bvh32_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let bvh32_mod = lift_compute(&bvh32_words);
    assert_eq!(verify_module(&bvh32_mod), Ok(()));
    let bvh32_min = instructions(&bvh32_mod)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad { byte_offset, .. } => Some(eval_addr(&bvh32_mod, byte_offset)),
            _ => None,
        })
        .min();
    assert_eq!(bvh32_min, Some(0x2000_0000u64 << 3));
}

#[test]
fn nonzero_box_grow_value_and_missing_barycentric_return_mode_are_rejected() {
    for bad_word1 in [0x8080_0000u32, 0x0100_0000u32] {
        let mut words = Vec::new();
        words.extend_from_slice(&mov_sgpr_literal(8, 0x1000));
        words.extend_from_slice(&mov_sgpr_literal(9, bad_word1));
        words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
        words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
        words.extend_from_slice(&encode_bvh_nsa(
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            0xF,
            12,
            8,
            &VADDRS[..11],
            true,
            false,
        ));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let err = try_lift_compute(&words, WaveSize::Wave32);
        assert!(matches!(
            err,
            Err(ShaderError::InvalidIr {
                reason: IrErrorKind::UnsupportedBvhBoxGrow { base_sgpr: 8, .. },
                ..
            })
        ));
    }

    let mut no_bary = Vec::new();
    no_bary.extend_from_slice(&mov_sgpr_literal(8, 0x1000));
    no_bary.extend_from_slice(&mov_sgpr_literal(9, BOX_SORT_WORD));
    no_bary.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
    no_bary.extend_from_slice(&mov_sgpr_literal(11, BVH_NO_BARYCENTRICS_WORD));
    no_bary.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        8,
        &VADDRS[..11],
        true,
        false,
    ));
    no_bary.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_compute(&no_bary, WaveSize::Wave32),
        Err(ShaderError::UnsupportedInstruction { .. })
    ));
}

#[test]
fn inline_bvh_base_high_masks_to_low_8_bits() {
    let mut words = Vec::new();
    words.extend_from_slice(&mov_sgpr_literal(8, 0x1234_5600));
    words.extend_from_slice(&mov_sgpr_literal(9, 0x8000_AB12));
    words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
    words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0015));
    words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        8,
        &VADDRS[..11],
        true,
        false,
    ));
    words.extend_from_slice(&mubuf_store_dword(12, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_compute(&words);
    let min_addr = instructions(&module)
        .filter_map(|inst| match inst.op {
            IrOp::GlobalLoad { addr, .. } => Some(eval_addr(&module, addr)),
            _ => None,
        })
        .min();
    let expected_base = (0x0000_0012_1234_5600u64) << 8;
    let expected_offset = (0x15u64 & !7) << 3;
    assert_eq!(min_addr, Some(expected_base + expected_offset));
}

#[test]
fn inline_and_fetched_bvh_honor_dynamic_and_disabled_box_sort() {
    let mut node = BTreeMap::new();
    let node_base = 0x80u32;
    let far = ([-1.0, -1.0, 6.0], [1.0, 1.0, 7.0]);
    let near = ([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]);
    let missed = ([5.0, 5.0, 2.0], [6.0, 6.0, 3.0]);
    write_box32_node(
        &mut node,
        node_base,
        [0x100, 0x200, 0x300, INVALID_NODE],
        [far, missed, near, near],
    );

    let push_ray = |words: &mut Vec<u32>, node_ptr: u32| {
        let vals = [
            node_ptr,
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
    };

    let mut fetched_unsorted = Vec::new();
    push_ray(&mut fetched_unsorted, (node_base >> 3) | 5);
    fetched_unsorted.extend_from_slice(&fetch_view(VIEW, 2));
    fetched_unsorted.push(sop2(SOP2_OP_AND_B32, VIEW + 1, VIEW + 1, LITERAL));
    fetched_unsorted.push(0x7FFF_FFFF);
    fetched_unsorted.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        VIEW,
        &VADDRS[..11],
        true,
        false,
    ));
    for lane in 0..4u8 {
        fetched_unsorted.extend_from_slice(&mubuf_store_dword(12 + lane, u16::from(lane) * 4));
    }
    let fetched_mod = lift_table(&fetched_unsorted);
    let (stores, _) = eval_module_with_buffer(&fetched_mod, node.clone());
    assert_eq!(
        [0, 4, 8, 12].map(|off| as_u32(stores[&off])),
        [0x100, INVALID_NODE, 0x300, INVALID_NODE]
    );

    let bvh_base = 0x0010_0000u64;
    let flag_addr = 0x0020_0000u64;
    let mut dynamic_words = Vec::new();
    push_ray(&mut dynamic_words, (node_base >> 3) | 5);
    dynamic_words.extend_from_slice(&mov_sgpr_literal(16, u32::try_from(flag_addr).unwrap_or(0)));
    dynamic_words.extend_from_slice(&mov_sgpr_literal(17, 0));
    dynamic_words.extend_from_slice(&smem_soff(0x00, 18, 16, SMEM_SOFFSET_NULL, 0));
    dynamic_words.push(sopc(SOPC_OP_CMP_LG_U32, 18, INLINE_ZERO));
    dynamic_words.extend_from_slice(&mov_sgpr_literal(19, BOX_SORT_WORD));
    dynamic_words.extend_from_slice(&mov_sgpr_literal(
        8,
        u32::try_from(bvh_base >> 8).unwrap_or(0),
    ));
    dynamic_words.push(sop2(SOP2_OP_CSELECT_B32, 9, 19, INLINE_ZERO));
    dynamic_words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
    dynamic_words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
    dynamic_words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        8,
        &VADDRS[..11],
        true,
        false,
    ));
    for lane in 0..4u8 {
        dynamic_words.extend_from_slice(&mubuf_store_dword(12 + lane, u16::from(lane) * 4));
    }
    dynamic_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let dynamic_mod = lift_compute(&dynamic_words);
    for (flag, expected) in [
        (1u32, [0x300, 0x100, INVALID_NODE, INVALID_NODE]),
        (0u32, [0x100, INVALID_NODE, 0x300, INVALID_NODE]),
    ] {
        let mut mem: BTreeMap<u64, u32> = node
            .iter()
            .map(|(&off, &word)| (bvh_base + u64::from(off), word))
            .collect();
        mem.extend([(flag_addr, flag)]);
        let (stores, _) = eval_module_with_global_mem(&dynamic_mod, mem);
        assert_eq!([0, 4, 8, 12].map(|off| as_u32(stores[&off])), expected);
    }
}

#[test]
fn fetched_buffer_descriptor_numerically_intersects_triangle_and_box16() {
    let mut tri_buf = BTreeMap::new();
    let base = 64u32;
    write_triangle_node(
        &mut tri_buf,
        base,
        &[[0.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 1.0, -2.0]],
    );
    let eval_fetched = |node_ptr: u32, origin: [f32; 3], dir: [f32; 3], inv_dir: [f32; 3], buf| {
        let mut words = Vec::new();
        let vals = [
            node_ptr,
            10.0_f32.to_bits(),
            origin[0].to_bits(),
            origin[1].to_bits(),
            origin[2].to_bits(),
            dir[0].to_bits(),
            dir[1].to_bits(),
            dir[2].to_bits(),
            inv_dir[0].to_bits(),
            inv_dir[1].to_bits(),
            inv_dir[2].to_bits(),
        ];
        for (reg, &lit) in (0u8..).zip(&vals) {
            words.extend_from_slice(&vop1_mov_lit(reg, lit));
        }
        words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
        words.extend_from_slice(&encode_bvh_nsa(
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            0xF,
            12,
            4,
            &VADDRS[..11],
            true,
            false,
        ));
        for lane in 0..4u8 {
            words.extend_from_slice(&mubuf_store_dword(12 + lane, u16::from(lane) * 4));
        }
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_compute(&words);
        let (stores, _) = eval_module_with_buffer(&module, buf);
        [0, 4, 8, 12].map(|off| as_u32(stores[&off]))
    };

    let hit = eval_fetched(
        base >> 3,
        [0.25, 0.25, 0.0],
        [0.0, 0.0, -1.0],
        [f32::INFINITY, f32::INFINITY, -1.0],
        tri_buf,
    );
    let t = as_f32(u64::from(hit[0])) / as_f32(u64::from(hit[1]));
    let u = as_f32(u64::from(hit[2])) / as_f32(u64::from(hit[1]));
    let v = as_f32(u64::from(hit[3])) / as_f32(u64::from(hit[1]));
    assert!((t - 2.0).abs() < 1e-5);
    assert!((u - 0.25).abs() < 1e-5);
    assert!((v - 0.25).abs() < 1e-5);

    let mut box_buf = BTreeMap::new();
    write_box16_node(
        &mut box_buf,
        base,
        [0x105, 0x205, 0x300, 0x404],
        [
            ([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            ([5.0, 5.0, 1.0], [6.0, 6.0, 2.0]),
            ([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            ([-1.0, -1.0, 3.0], [1.0, 1.0, 5.0]),
        ],
    );
    let box_hit = eval_fetched(
        (base >> 3) | 4,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1e4, 1e4, 1.0],
        box_buf,
    );
    assert_eq!(box_hit, [0x300, 0x404, 0x105, INVALID_NODE]);
}

#[test]
fn wave64_guarded_bvh_zeros_inactive_lane_node_address_for_inline_and_fetched() {
    let mut inline_words = Vec::new();
    inline_words.extend_from_slice(&mov_sgpr_literal(8, 0x1000));
    inline_words.extend_from_slice(&mov_sgpr_literal(9, BOX_SORT_WORD));
    inline_words.extend_from_slice(&mov_sgpr_literal(10, u32::MAX));
    inline_words.extend_from_slice(&mov_sgpr_literal(11, BVH_TYPE_WORD));
    inline_words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        8,
        &VADDRS[..11],
        true,
        false,
    ));
    inline_words.extend_from_slice(&mubuf_store_dword(12, 0));
    inline_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let mut fetched_words = Vec::new();
    fetched_words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
    fetched_words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        4,
        &VADDRS[..11],
        true,
        false,
    ));
    fetched_words.extend_from_slice(&mubuf_store_dword(12, 0));
    fetched_words.push(sopp(SOPP_OP_ENDPGM, 0));

    for (label, words) in [("inline", &inline_words), ("fetched", &fetched_words)] {
        let Ok(module) = try_lift_compute(words, WaveSize::Wave64) else {
            panic!("{label} Wave64 BVH shader must lift");
        };
        assert_eq!(verify_module(&module), Ok(()));
        let zero_select_count = instructions(&module)
            .filter(|inst| {
                inst.result_type == IrType::Scalar(ScalarType::U64)
                    && matches!(
                        inst.op,
                        IrOp::Select { if_false, .. }
                            if instructions(&module).any(|d| d.result == Some(if_false)
                                && matches!(d.op, IrOp::Const { bits: 0 }))
                    )
            })
            .count();
        assert!(
            zero_select_count >= 3,
            "{label} Wave64 BVH must zero inactive lane addresses across all 3 stages, got {zero_select_count}"
        );
    }
}
