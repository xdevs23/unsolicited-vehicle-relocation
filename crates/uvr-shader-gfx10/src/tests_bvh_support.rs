// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IrModule, IsaLifterSlot, RegisterContract, ResourceKind, ShaderError,
    ShaderStage, UserSgprLayout, WaveSize,
};

use crate::opcodes::{MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::register;
use crate::tests_exec_waterfall::mubuf_store_dword;
use crate::tests_inline_samplers::sop1;
use crate::tests_ir_eval::{as_u32, eval_module_with_global_mem, f32_to_f16, vop1_mov_lit};

pub(crate) const INVALID_NODE: u32 = 0xFFFF_FFFF;
const BVH_BASE: u64 = 0x00AB_1234_5600;
const DESCRIPTOR_SGPR: u8 = 8;
const LITERAL: u8 = 255;
const BOX_SORT_WORD: u32 = 0x8000_0000;
const BVH_TYPE_WORD: u32 = 0x8900_03FF;

pub(crate) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(crate) fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

pub(crate) fn mov_sgpr_literal(sgpr: u8, literal: u32) -> [u32; 2] {
    [sop1(SOP1_OP_MOV_B32, sgpr, LITERAL), literal]
}

pub(crate) fn inline_bvh_descriptor(first_sgpr: u8, base: u64, box_sort: bool) -> Vec<u32> {
    let base_units = base >> 8;
    let Ok(low) = u32::try_from(base_units & u64::from(u32::MAX)) else {
        panic!("base low word overflow");
    };
    let Ok(high) = u32::try_from(base_units >> 32) else {
        panic!("base high word overflow");
    };
    let sort = if box_sort { BOX_SORT_WORD } else { 0 };
    [low, high | sort, u32::MAX, BVH_TYPE_WORD]
        .into_iter()
        .zip(first_sgpr..)
        .flat_map(|(word, sgpr)| mov_sgpr_literal(sgpr, word))
        .collect()
}

pub(crate) fn smem_load_x4(sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

pub(crate) fn encode_bvh_nsa(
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

pub(crate) fn try_lift_compute(
    words: &[u32],
    wave_size: WaveSize,
) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 16,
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
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0x61u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, None)
}

pub(crate) fn lift_compute(words: &[u32]) -> IrModule {
    match try_lift_compute(words, WaveSize::Wave32) {
        Ok(module) => module,
        Err(err) => panic!("expected BVH shader to lift cleanly: {err}"),
    }
}

pub(crate) fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    u32::from(f32_to_f16(lo)) | (u32::from(f32_to_f16(hi)) << 16)
}

pub(crate) fn store_f32(buf: &mut BTreeMap<u32, u32>, byte_offset: u32, val: f32) {
    buf.extend([(byte_offset, val.to_bits())]);
}

pub(crate) fn write_triangle_node(buf: &mut BTreeMap<u32, u32>, base: u32, verts: &[[f32; 3]]) {
    for (v_idx, v) in verts.iter().enumerate() {
        let Ok(v_off) = u32::try_from(v_idx * 12) else {
            panic!("vertex offset overflow");
        };
        store_f32(buf, base + v_off, v[0]);
        store_f32(buf, base + v_off + 4, v[1]);
        store_f32(buf, base + v_off + 8, v[2]);
    }
    buf.extend([(base + 60, 0x0909_0909)]);
}

pub(crate) fn write_box_children(buf: &mut BTreeMap<u32, u32>, base: u32, children: [u32; 4]) {
    for (i, &child) in children.iter().enumerate() {
        let Ok(off) = u32::try_from(i * 4) else {
            panic!("child offset overflow");
        };
        buf.extend([(base + off, child)]);
    }
}

pub(crate) fn write_box16_node(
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

pub(crate) fn write_box32_node(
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

pub(crate) struct RaySpec {
    pub(crate) node_ptr: u32,
    pub(crate) extent: f32,
    pub(crate) origin: [f32; 3],
    pub(crate) dir: [f32; 3],
    pub(crate) inv_dir: [f32; 3],
    pub(crate) box_sort: bool,
}

pub(crate) fn eval_bvh_ray(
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

    let descriptor_base = if is_bvh64 { 0 } else { BVH_BASE };
    let node_base = if is_bvh64 { BVH_BASE >> 3 } else { 0 };
    let node_ptr = if ray.node_ptr == INVALID_NODE {
        u64::from(INVALID_NODE)
    } else {
        node_base + u64::from(ray.node_ptr)
    };
    let [p0, p1, p2, p3, p4, p5, p6, p7] = node_ptr.to_le_bytes();
    push_lit(&mut words, u32::from_le_bytes([p0, p1, p2, p3]));
    if is_bvh64 {
        push_lit(&mut words, u32::from_le_bytes([p4, p5, p6, p7]));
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
    words.extend(inline_bvh_descriptor(
        DESCRIPTOR_SGPR,
        descriptor_base,
        ray.box_sort,
    ));
    words.extend_from_slice(&encode_bvh_nsa(
        op,
        dmask,
        vdata,
        DESCRIPTOR_SGPR,
        &vaddrs,
        true,
        a16,
    ));
    for lane in 0..4u8 {
        words.extend_from_slice(&mubuf_store_dword(vdata + lane, u16::from(lane) * 4));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute(&words);
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::GlobalVaTable)
    );
    let bvh_memory = bvh_buf
        .into_iter()
        .map(|(offset, word)| (BVH_BASE + u64::from(offset), word))
        .collect();
    let (stores, _) = eval_module_with_global_mem(&module, bvh_memory);
    let read_out = |off: u32| -> u32 {
        let Some(&v) = stores.get(&off) else {
            panic!("missing output store at {off}");
        };
        as_u32(v)
    };
    [read_out(0), read_out(4), read_out(8), read_out(12)]
}
