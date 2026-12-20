// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrModule, IsaLifterSlot, RegisterContract, ResourceKind, ShaderStage,
    UserSgprLayout, WaveSize,
};

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOPP_OP_ENDPGM,
};
use crate::register;
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_ir_eval::{as_f32, as_u32, eval_module_with_buffer, f32_to_f16, vop1_mov_lit};

const INVALID_NODE: u32 = 0xFFFF_FFFF;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn smem_load_x4(sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn encode_bvh_nsa(
    op: u8,
    dmask: u8,
    vdata: u8,
    srsrc: u8,
    vaddrs: &[u8],
    r128: bool,
    a16: bool,
) -> Vec<u32> {
    let Some((&first_reg, rest)) = vaddrs.split_first() else {
        panic!("vaddrs must be non-empty");
    };
    let mut extra_words = Vec::new();
    for chunk in rest.chunks(4) {
        let mut bytes = [0u8; 4];
        for (slot, &reg) in bytes.iter_mut().zip(chunk) {
            *slot = reg;
        }
        extra_words.push(u32::from_le_bytes(bytes));
    }
    let Ok(nsa_dwords) = u32::try_from(extra_words.len()) else {
        panic!("NSA dword count overflow");
    };
    assert!(nsa_dwords <= 3);
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(r128) << 15)
        | (u32::from(dmask & 0xF) << 8)
        | (nsa_dwords << 1)
        | u32::from((op >> 7) & 1);
    let w1 = (u32::from(a16) << 30)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(first_reg);
    let mut words = Vec::with_capacity(2 + extra_words.len());
    words.push(w0);
    words.push(w1);
    words.extend(extra_words);
    words
}

fn lift_compute(words: &[u32]) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x61u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected BVH shader to lift cleanly: {err}"),
    }
}

fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    u32::from(f32_to_f16(lo)) | (u32::from(f32_to_f16(hi)) << 16)
}

fn store_f32(buf: &mut BTreeMap<u32, u32>, byte_offset: u32, val: f32) {
    buf.extend([(byte_offset, val.to_bits())]);
}

fn write_triangle_node(buf: &mut BTreeMap<u32, u32>, base: u32, verts: &[[f32; 3]]) {
    for (v_idx, v) in verts.iter().enumerate() {
        let Ok(v_off) = u32::try_from(v_idx * 12) else {
            panic!("vertex offset overflow");
        };
        store_f32(buf, base + v_off, v[0]);
        store_f32(buf, base + v_off + 4, v[1]);
        store_f32(buf, base + v_off + 8, v[2]);
    }
}

fn write_box_children(buf: &mut BTreeMap<u32, u32>, base: u32, children: [u32; 4]) {
    for (i, &child) in children.iter().enumerate() {
        let Ok(off) = u32::try_from(i * 4) else {
            panic!("child offset overflow");
        };
        buf.extend([(base + off, child)]);
    }
}

fn write_box16_node(
    buf: &mut BTreeMap<u32, u32>,
    base: u32,
    children: [u32; 4],
    aabbs: [([f32; 3], [f32; 3]); 4],
) {
    write_box_children(buf, base, children);
    for (i, (bmin, bmax)) in aabbs.iter().enumerate() {
        let Ok(aabb_off) = u32::try_from(16 + i * 12) else {
            panic!("box16 offset overflow");
        };
        buf.extend([(base + aabb_off, pack_f16x2(bmin[0], bmin[1]))]);
        buf.extend([(base + aabb_off + 4, pack_f16x2(bmin[2], bmax[0]))]);
        buf.extend([(base + aabb_off + 8, pack_f16x2(bmax[1], bmax[2]))]);
    }
}

fn write_box32_node(
    buf: &mut BTreeMap<u32, u32>,
    base: u32,
    children: [u32; 4],
    aabbs: [([f32; 3], [f32; 3]); 4],
) {
    write_box_children(buf, base, children);
    for (i, (bmin, bmax)) in aabbs.iter().enumerate() {
        let Ok(aabb_off) = u32::try_from(16 + i * 24) else {
            panic!("box32 offset overflow");
        };
        for (axis, (&lo, &hi)) in bmin.iter().zip(bmax).enumerate() {
            let Ok(axis_off) = u32::try_from(axis * 4) else {
                panic!("axis offset overflow");
            };
            store_f32(buf, base + aabb_off + axis_off, lo);
            store_f32(buf, base + aabb_off + 12 + axis_off, hi);
        }
    }
}

struct RaySpec {
    node_ptr: u32,
    extent: f32,
    origin: [f32; 3],
    dir: [f32; 3],
    inv_dir: [f32; 3],
}

fn eval_bvh_ray(
    op: u8,
    a16: bool,
    dmask: u8,
    alias_vdata_v0: bool,
    ray: &RaySpec,
    bvh_buf: BTreeMap<u32, u32>,
) -> [u32; 4] {
    let mut words = Vec::new();
    let is_bvh64 = op == MIMG_OP_IMAGE_BVH64_INTERSECT_RAY;
    let mut vaddrs = Vec::new();
    let mut next_reg = 0u8;
    let mut push_lit = |words: &mut Vec<u32>, lit: u32| {
        let r = next_reg;
        next_reg = next_reg.wrapping_add(1);
        words.extend_from_slice(&vop1_mov_lit(r, lit));
        vaddrs.push(r);
    };

    push_lit(&mut words, ray.node_ptr);
    if is_bvh64 {
        push_lit(&mut words, 0);
    }
    push_lit(&mut words, ray.extent.to_bits());
    for &c in &ray.origin {
        push_lit(&mut words, c.to_bits());
    }
    if a16 {
        push_lit(&mut words, pack_f16x2(ray.dir[0], ray.dir[1]));
        push_lit(&mut words, pack_f16x2(ray.dir[2], ray.inv_dir[0]));
        push_lit(&mut words, pack_f16x2(ray.inv_dir[1], ray.inv_dir[2]));
    } else {
        for &c in &ray.dir {
            push_lit(&mut words, c.to_bits());
        }
        for &c in &ray.inv_dir {
            push_lit(&mut words, c.to_bits());
        }
    }

    let vdata = if alias_vdata_v0 { 0u8 } else { 20u8 };
    if !alias_vdata_v0 {
        for lane in 0..4u8 {
            words.extend_from_slice(&vop1_mov_lit(vdata + lane, 0xDEAD_0000 | u32::from(lane)));
        }
    }
    words.extend_from_slice(&encode_bvh_nsa(op, dmask, vdata, 0, &vaddrs, true, a16));
    for lane in 0..4u8 {
        words.extend_from_slice(&mubuf_store_dword(vdata + lane, u16::from(lane) * 4));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words);
    assert!(
        module
            .bindings
            .iter()
            .all(|b| b.kind == ResourceKind::StorageBuffer)
    );
    let (stores, _) = eval_module_with_buffer(&module, bvh_buf);
    let read_out = |off: u32| -> u32 {
        let Some(&v) = stores.get(&off) else {
            panic!("missing output store at {off}");
        };
        as_u32(v)
    };
    [read_out(0), read_out(4), read_out(8), read_out(12)]
}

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
            [2.0, 0.0, 4.0],
            [0.0, 2.0, 4.0],
        ],
    );
    let node_ptr = (node_base >> 3) | 1;
    let ray = RaySpec {
        node_ptr,
        extent: 10.0,
        origin: [0.5, 0.5, 0.0],
        dir: [0.0, 0.0, 1.0],
        inv_dir: [f32::INFINITY, f32::INFINITY, 1.0],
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
fn invalid_and_instance_node_types_return_invalid_without_buffer_loads() {
    for node_ptr in [0x0000_0006u32, INVALID_NODE] {
        let ray = RaySpec {
            node_ptr,
            extent: 10.0,
            origin: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, 1.0],
            inv_dir: [1.0, 1.0, 1.0],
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
