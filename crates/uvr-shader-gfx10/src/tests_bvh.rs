// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::ResourceKind;

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOPP_OP_ENDPGM,
};
use crate::tests_bvh_support::{
    INVALID_NODE, RaySpec, encode_bvh_nsa, eval_bvh_ray, lift_compute, smem_load_x4, sopp,
    write_box16_node, write_box32_node, write_triangle_node,
};
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_ir_eval::as_f32;

fn assert_tri_hit(
    out: [u32; 4],
    expect_pos_denom: bool,
    expect_t: f32,
    expect_u: f32,
    expect_v: f32,
) {
    let t_num = as_f32(u64::from(out[0]));
    let t_denom = as_f32(u64::from(out[1]));
    let i_num = as_f32(u64::from(out[2]));
    let j_num = as_f32(u64::from(out[3]));
    assert_eq!(t_denom > 0.0, expect_pos_denom);
    assert!(((t_num / t_denom) - expect_t).abs() < 1e-5);
    assert!(((i_num / t_denom) - expect_u).abs() < 1e-5);
    assert!(((j_num / t_denom) - expect_v).abs() < 1e-5);
}

#[test]
fn triangle_hit_and_miss_match_bvh_rational_result_format() {
    let mut buf = BTreeMap::new();
    let node_base = 64u32;
    write_triangle_node(
        &mut buf,
        node_base,
        &[[0.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 1.0, -2.0]],
    );
    let node_ptr = node_base >> 3;

    let hit_ray = RaySpec {
        node_ptr,
        extent: 10.0,
        origin: [0.25, 0.25, 0.0],
        dir: [0.0, 0.0, -1.0],
        inv_dir: [f32::INFINITY, f32::INFINITY, -1.0],
        box_sort: true,
    };
    let out = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        false,
        0xF,
        true,
        &hit_ray,
        buf.clone(),
    );
    assert_tri_hit(out, true, 2.0, 0.25, 0.25);

    let miss_ray = RaySpec {
        node_ptr,
        extent: 10.0,
        origin: [0.8, 0.8, 0.0],
        dir: [0.0, 0.0, -1.0],
        inv_dir: [f32::INFINITY, f32::INFINITY, -1.0],
        box_sort: true,
    };
    let miss = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        false,
        0xF,
        false,
        &miss_ray,
        buf,
    );
    assert_eq!(miss, [f32::INFINITY.to_bits(), 1.0_f32.to_bits(), 0, 0]);
}

#[test]
fn triangle_type1_and_backface_preserve_winding_sign() {
    let mut buf = BTreeMap::new();
    let node_base = 128u32;
    write_triangle_node(
        &mut buf,
        node_base,
        &[
            [9.0, 9.0, 9.0],
            [0.0, 0.0, 4.0],
            [0.0, 2.0, 4.0],
            [2.0, 0.0, 4.0],
        ],
    );
    let node_ptr = (node_base >> 3) | 1;
    let ray = RaySpec {
        node_ptr,
        extent: 10.0,
        origin: [0.5, 0.5, 0.0],
        dir: [0.0, 0.0, 1.0],
        inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        box_sort: true,
    };
    let out = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        false,
        0xF,
        false,
        &ray,
        buf,
    );
    assert_tri_hit(out, false, 4.0, 0.25, 0.25);
}

#[test]
fn box16_node_sorts_hit_children_by_ascending_distance() {
    let mut buf = BTreeMap::new();
    let node_base = 64u32;
    let c0 = 0x100u32 | 5;
    let c1 = 0x200u32 | 5;
    let c2 = 0x300u32;
    let c3 = 0x400u32 | 4;
    write_box16_node(
        &mut buf,
        node_base,
        [c0, c1, c2, c3],
        [
            ([-1.0, -1.0, 6.0], [1.0, 1.0, 8.0]),
            ([5.0, 5.0, 1.0], [6.0, 6.0, 2.0]),
            ([-1.0, -1.0, 1.0], [1.0, 1.0, 2.0]),
            ([-1.0, -1.0, 3.0], [1.0, 1.0, 5.0]),
        ],
    );
    let ray = RaySpec {
        node_ptr: (node_base >> 3) | 4,
        extent: 10.0,
        origin: [0.0, 0.0, 0.0],
        dir: [0.0, 0.0, 1.0],
        inv_dir: [1e4, 1e4, 1.0],
        box_sort: true,
    };
    let out = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        false,
        0xF,
        false,
        &ray,
        buf,
    );
    assert_eq!(out, [c2, c3, c0, INVALID_NODE]);
}

#[test]
fn box32_node_rejects_inverted_and_out_of_extent_boxes_with_a16_and_bvh64() {
    let mut buf = BTreeMap::new();
    let node_base = 128u32;
    let c0 = 0x10u32;
    let c1 = 0x20u32;
    let c2 = 0x30u32;
    let c3 = 0x40u32;
    write_box32_node(
        &mut buf,
        node_base,
        [c0, c1, c2, c3],
        [
            ([2.0, 2.0, 2.0], [-2.0, -2.0, -2.0]),
            ([-1.0, -1.0, 4.0], [1.0, 1.0, 5.0]),
            ([-1.0, -1.0, 20.0], [1.0, 1.0, 25.0]),
            ([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]),
        ],
    );
    let ray = RaySpec {
        node_ptr: (node_base >> 3) | 5,
        extent: 10.0,
        origin: [0.0, 0.0, 0.0],
        dir: [0.0, 0.0, 1.0],
        inv_dir: [100.0, 100.0, 1.0],
        box_sort: true,
    };
    let out_bvh32_a16 = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        true,
        0xF,
        false,
        &ray,
        buf.clone(),
    );
    assert_eq!(out_bvh32_a16, [c3, c1, INVALID_NODE, INVALID_NODE]);

    let out_bvh64_a16 = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
        true,
        0xF,
        false,
        &ray,
        buf.clone(),
    );
    assert_eq!(out_bvh64_a16, [c3, c1, INVALID_NODE, INVALID_NODE]);

    let masked_bvh64 = eval_bvh_ray(
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
        false,
        0x5,
        false,
        &ray,
        buf,
    );
    assert_eq!(masked_bvh64[0], c3);
    assert_eq!(masked_bvh64[1], INVALID_NODE);
    assert_eq!(masked_bvh64[2], 0xDEAD_0002);
    assert_eq!(masked_bvh64[3], 0xDEAD_0003);
}

#[test]
fn invalid_and_instance_node_types_return_invalid_without_reading_a_node() {
    for node_ptr in [0x0000_0006u32, INVALID_NODE] {
        let ray = RaySpec {
            node_ptr,
            extent: 10.0,
            origin: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [1.0, 1.0, 1.0],
            box_sort: true,
        };
        let out = eval_bvh_ray(
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            false,
            0xF,
            false,
            &ray,
            BTreeMap::new(),
        );
        assert_eq!(out, [INVALID_NODE; 4]);
    }
}

#[test]
fn smem_x4_descriptor_fetch_for_bvh_binds_as_storage_buffer() {
    let mut words = Vec::new();
    words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
    words.extend_from_slice(&encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        4,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        true,
        false,
    ));
    words.extend_from_slice(&mubuf_store_dword(12, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words);
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.binding == 2 && b.kind == ResourceKind::StorageBuffer)
    );
    assert!(
        module
            .bindings
            .iter()
            .all(|b| b.kind == ResourceKind::StorageBuffer)
    );
}
