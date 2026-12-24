// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::opcodes::MIMG_OP_IMAGE_BVH_INTERSECT_RAY;
use crate::tests_bvh_support::{
    INVALID_NODE, RaySpec, eval_bvh_ray, write_box32_node, write_triangle_node,
};

const NODE: u32 = 0x80;
const TRIANGLE_ID_OFFSET: u32 = 60;
const NODE_VERTICES: [[f32; 3]; 5] = [
    [0.0, 0.0, 4.0],
    [4.0, 0.0, 4.0],
    [0.0, 4.0, 4.0],
    [4.0, 4.0, 4.0],
    [-4.0, 8.0, 4.0],
];
const TRIANGLE_VERTICES: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
const WEIGHTS: [f32; 3] = [0.5, 0.125, 0.375];

fn point_with_weights(corners: [usize; 3], weights: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| {
        corners
            .iter()
            .zip(weights)
            .map(|(&corner, weight)| NODE_VERTICES[corner][axis] * weight)
            .sum()
    })
}

fn hit_triangle(kind: u32, corners: [usize; 3], id_word: u32) -> [f32; 4] {
    let mut node = BTreeMap::new();
    write_triangle_node(&mut node, NODE, &NODE_VERTICES);
    node.extend([(NODE + TRIANGLE_ID_OFFSET, id_word)]);
    let [x, y, _] = point_with_weights(corners, WEIGHTS);
    let ray = RaySpec {
        node_ptr: (NODE >> 3) | kind,
        extent: 10.0,
        origin: [x, y, 0.0],
        dir: [0.0, 0.0, 1.0],
        inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
        box_sort: true,
    };
    eval_bvh_ray(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        false,
        0xF,
        false,
        &ray,
        node,
    )
    .map(f32::from_bits)
}

fn assert_near(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-5,
        "{what}: {actual} is not {expected}"
    );
}

#[test]
fn every_triangle_of_a_node_uses_its_own_vertex_order() {
    for (kind, corners) in (0u32..).zip(TRIANGLE_VERTICES) {
        let [t_num, denominator, i_num, j_num] = hit_triangle(kind, corners, 0x0909_0909);
        assert_near(t_num / denominator, 4.0, "distance");
        assert_near(i_num / denominator, WEIGHTS[1], "second vertex weight");
        assert_near(j_num / denominator, WEIGHTS[2], "third vertex weight");
    }
}

#[test]
fn both_triangles_of_a_quad_face_the_same_way() {
    let first = hit_triangle(0, TRIANGLE_VERTICES[0], 0x0909_0909)[1];
    let second = hit_triangle(1, TRIANGLE_VERTICES[1], 0x0909_0909)[1];
    assert!(first * second > 0.0);
}

#[test]
fn barycentrics_follow_the_id_byte_of_the_hit_triangle() {
    for (kind, corners) in (0u32..).zip(TRIANGLE_VERTICES) {
        for (i_source, i_weight) in (0u32..).zip(WEIGHTS) {
            for (j_source, j_weight) in (0u32..).zip(WEIGHTS) {
                let id_word = (i_source | (j_source << 2)) << (kind * 8);
                let [_, denominator, i_num, j_num] = hit_triangle(kind, corners, id_word);
                assert_near(i_num / denominator, i_weight, "I weight");
                assert_near(j_num / denominator, j_weight, "J weight");
            }
        }
    }
}

#[test]
fn unsorted_descriptors_return_box_hits_in_child_order() {
    let mut node = BTreeMap::new();
    let far = ([-1.0, -1.0, 6.0], [1.0, 1.0, 7.0]);
    let near = ([-1.0, -1.0, 2.0], [1.0, 1.0, 3.0]);
    let missed = ([5.0, 5.0, 2.0], [6.0, 6.0, 3.0]);
    let children = [0x100, 0x200, 0x300, INVALID_NODE];
    write_box32_node(&mut node, NODE, children, [far, missed, near, near]);
    let trace = |box_sort| {
        let ray = RaySpec {
            node_ptr: (NODE >> 3) | 5,
            extent: 10.0,
            origin: [0.0; 3],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [100.0, 100.0, 1.0],
            box_sort,
        };
        eval_bvh_ray(
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            false,
            0xF,
            false,
            &ray,
            node.clone(),
        )
    };
    assert_eq!(trace(true), [0x300, 0x100, INVALID_NODE, INVALID_NODE]);
    assert_eq!(trace(false), [0x100, INVALID_NODE, 0x300, INVALID_NODE]);
}
