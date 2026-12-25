// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    IrModule, IrOp, MemoryScope, OptimizationProfile, ResourceBinding, ResourceKind,
    optimize_module,
};

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, MUBUF_OP_GL0_INV,
    MUBUF_OP_GL1_INV, SOPP_OP_ENDPGM,
};
use crate::tests_buffer_idxen::{
    BufferEnc, SOFFSET_INLINE_ZERO, fixed_binding, lift_vertex, mtbuf, mubuf, sopp,
};
use crate::tests_bvh_support::{encode_bvh_nsa, inline_bvh_descriptor, lift_compute, smem_load_x4};
use crate::tests_image_dim::mimg;
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_root_descriptor_stride::{
    indexed_access, inline_descriptor, keep_register_alive, lift_root_uav,
};
use crate::tests_sampler_heap::{smem_soff, v_mov_b32_sgpr};

const SMEM_GLC: u32 = 1 << 16;
const SMEM_DLC: u32 = 1 << 14;
const BUFFER_GLC: u32 = 1 << 14;
const BUFFER_DLC: u32 = 1 << 15;
const FLAT_GLC: u32 = 1 << 16;
const FLAT_DLC: u32 = 1 << 12;
const IMAGE_GLC: u32 = 1 << 13;
const IMAGE_DLC: u32 = 1 << 7;
const SMEM_SOFFSET_NULL: u8 = 0x7D;
const BUF_FMT_32_UINT: u8 = 20;
const SCALAR_DESTINATION: u8 = 8;
const BUF_FMT_8_UINT: u8 = 5;

fn memory_coherence(module: &IrModule) -> Vec<bool> {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad { coherent, .. }
            | IrOp::BufferStore { coherent, .. }
            | IrOp::BufferMaskedStore { coherent, .. }
            | IrOp::BufferFormatLoad { coherent, .. }
            | IrOp::BufferFormatStore { coherent, .. }
            | IrOp::GlobalLoad { coherent, .. }
            | IrOp::GlobalStore { coherent, .. }
            | IrOp::ImageLoad { coherent, .. }
            | IrOp::ImageStore { coherent, .. } => Some(coherent),
            _ => None,
        })
        .collect()
}

fn assert_follows_cache_bits(
    name: &str,
    access: [u32; 2],
    cache_bits: [u32; 2],
    lift: impl Fn([u32; 2]) -> IrModule,
) {
    let [glc, dlc] = cache_bits;
    for (bits, expected) in [(0, false), (glc, true), (dlc, true), (glc | dlc, true)] {
        let coherence = memory_coherence(&lift([access[0] | bits, access[1]]));
        assert!(!coherence.is_empty(), "{name} must access memory");
        assert!(
            coherence.iter().all(|&coherent| coherent == expected),
            "{name} with cache bits {bits:#x}: {coherence:?}"
        );
    }
}

fn lift_root_uav_access(access: [u32; 2]) -> IrModule {
    let mut words = inline_descriptor(8);
    words.extend_from_slice(&access);
    words.push(v_mov_b32_sgpr(2, SCALAR_DESTINATION));
    words.extend_from_slice(&keep_register_alive(1));
    words.extend_from_slice(&keep_register_alive(2));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_root_uav(&words)
}

fn global(op: u8) -> [u32; 2] {
    let w0 = (0x37u32 << 26) | (u32::from(op) << 18) | (2 << 14);
    [w0, (5 << 24) | (0x7F << 16) | (2 << 8)]
}

fn lift_global_access(access: [u32; 2]) -> IrModule {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x1000));
    words.extend_from_slice(&vop1_mov_lit(1, 4));
    words.extend_from_slice(&access);
    words.extend_from_slice(&keep_register_alive(5));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_compute(&words)
}

#[test]
fn untyped_and_typed_buffer_accesses_follow_glc_and_dlc() {
    for (name, access) in [
        ("load dwordx3", mubuf(indexed_access(0x0F))),
        ("load ubyte", mubuf(indexed_access(0x08))),
        ("load format xy", mubuf(indexed_access(0x01))),
        ("store dwordx2", mubuf(indexed_access(0x1D))),
        ("store short", mubuf(indexed_access(0x1A))),
        ("store format x", mubuf(indexed_access(0x04))),
        ("typed load", mtbuf(indexed_access(0), BUF_FMT_32_UINT)),
        ("typed store", mtbuf(indexed_access(4), BUF_FMT_32_UINT)),
        ("typed byte store", mtbuf(indexed_access(4), BUF_FMT_8_UINT)),
    ] {
        assert_follows_cache_bits(name, access, [BUFFER_GLC, BUFFER_DLC], lift_root_uav_access);
    }
}

#[test]
fn global_accesses_follow_glc_and_dlc() {
    for (name, op) in [
        ("load dwordx2", 0x0D),
        ("load sbyte", 0x09),
        ("store dwordx4", 0x1E),
    ] {
        assert_follows_cache_bits(name, global(op), [FLAT_GLC, FLAT_DLC], lift_global_access);
    }
}

#[test]
fn scalar_memory_loads_follow_glc_and_dlc() {
    assert_follows_cache_bits(
        "buffer load",
        smem_soff(0x08, SCALAR_DESTINATION, 4, SMEM_SOFFSET_NULL, 0),
        [SMEM_GLC, SMEM_DLC],
        lift_root_uav_access,
    );
}

#[test]
fn image_loads_and_stores_follow_glc_and_dlc() {
    for (name, op) in [("image load", 0x00), ("image store", 0x08)] {
        assert_follows_cache_bits(
            name,
            mimg(op, 0xF, 1, 4, 0, 8, 0),
            [IMAGE_GLC, IMAGE_DLC],
            |access| {
                let mut words = access.to_vec();
                words.extend_from_slice(&keep_register_alive(4));
                words.push(sopp(SOPP_OP_ENDPGM, 0));
                lift_compute(&words)
            },
        );
    }
}

fn lift_exported_load(load: [u32; 2], bindings: Vec<ResourceBinding>) -> IrModule {
    let export_position = [(0x3E << 26) | (12 << 4) | 0xF, 0x0101_0101];
    let words = [load, export_position].concat();
    lift_vertex(&[words, vec![sopp(SOPP_OP_ENDPGM, 0)]].concat(), bindings)
}

#[test]
fn coherently_read_constant_buffer_stays_uniform_and_keeps_its_vec4_stride() {
    let [w0, w1] = mubuf(BufferEnc {
        srsrc: 0,
        ..indexed_access(0x0C)
    });
    let bindings = vec![
        fixed_binding(0, ResourceKind::UniformBuffer),
        fixed_binding(1, ResourceKind::UniformBuffer),
    ];
    let incoherent = lift_exported_load([w0, w1], bindings.clone());
    assert_eq!(incoherent.bindings, bindings);
    assert_eq!(memory_coherence(&incoherent), [false]);
    let coherent = lift_exported_load([w0 | BUFFER_GLC, w1], bindings.clone());
    assert_eq!(coherent.bindings, bindings);
    assert_eq!(memory_coherence(&coherent), [true]);
    assert!(!coherent.blocks.iter().any(|block| {
        block
            .instructions
            .iter()
            .any(|inst| matches!(inst.op, IrOp::BufferStride { .. }))
    }));
}

fn bvh_node_load_coherence(module: &IrModule) -> Vec<bool> {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad { coherent, .. } | IrOp::GlobalLoad { coherent, .. } => Some(coherent),
            _ => None,
        })
        .collect()
}

#[test]
fn bvh_intersect_ray_node_loads_follow_glc_and_dlc() {
    let vaddrs11 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let vaddrs12 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let cases: &[(&str, u8, &[u8], bool)] = &[
        (
            "bvh32 inline",
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            &vaddrs11,
            true,
        ),
        (
            "bvh64 inline",
            MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
            &vaddrs12,
            true,
        ),
        (
            "bvh32 fetched",
            MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
            &vaddrs11,
            false,
        ),
        (
            "bvh64 fetched",
            MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
            &vaddrs12,
            false,
        ),
    ];

    for &(name, op, vaddrs, is_inline) in cases {
        for (bits, expected) in [
            (0, false),
            (IMAGE_GLC, true),
            (IMAGE_DLC, true),
            (IMAGE_GLC | IMAGE_DLC, true),
        ] {
            let mut words = Vec::new();
            let srsrc = if is_inline {
                words.extend(inline_bvh_descriptor(8, 0x00AB_1234_5600, true));
                8
            } else {
                words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
                4
            };
            let mut bvh = encode_bvh_nsa(op, 0xF, 12, srsrc, vaddrs, true, false);
            bvh[0] |= bits;
            words.extend(bvh);
            words.extend_from_slice(&keep_register_alive(12));
            words.push(sopp(SOPP_OP_ENDPGM, 0));

            let module = lift_compute(&words);
            let coherence = bvh_node_load_coherence(&module);
            assert!(!coherence.is_empty(), "{name} must emit BVH node loads");
            assert!(
                coherence.iter().all(|&coherent| coherent == expected),
                "{name} with cache bits {bits:#x}: {coherence:?}"
            );
        }
    }
}

fn count_buffer_loads(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| matches!(inst.op, IrOp::BufferLoad { .. }))
        .count()
}

fn count_device_memory_barriers(module: &IrModule) -> usize {
    module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|inst| {
            matches!(
                inst.op,
                IrOp::Barrier {
                    execution: None,
                    memory: MemoryScope::Device,
                }
            )
        })
        .count()
}

fn lift_repeated_load_around(between: Option<[u32; 2]>) -> IrModule {
    let load = |vdata: u8| {
        mubuf(BufferEnc {
            op: 0x0C,
            vdata,
            vaddr: 0,
            srsrc: 0,
            soffset: SOFFSET_INLINE_ZERO,
            offset: 0,
            offen: false,
            idxen: false,
        })
    };
    let store = |vdata: u8, offset: u16| {
        mubuf(BufferEnc {
            op: 0x1C,
            vdata,
            vaddr: 0,
            srsrc: 0,
            soffset: SOFFSET_INLINE_ZERO,
            offset,
            offen: false,
            idxen: false,
        })
    };
    let mut words = Vec::new();
    words.extend_from_slice(&load(1));
    if let Some(op) = between {
        words.extend_from_slice(&op);
    }
    words.extend_from_slice(&load(2));
    words.extend_from_slice(&store(1, 8));
    words.extend_from_slice(&store(2, 12));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_compute(&words)
}

#[test]
fn cache_invalidate_ops_emit_device_barriers_and_prevent_tier2_load_merging() {
    let baseline = lift_repeated_load_around(None);
    assert_eq!(count_device_memory_barriers(&baseline), 0);
    let Ok(baseline_opt) = optimize_module(&baseline, OptimizationProfile::Tier2HotThroughput)
    else {
        panic!("baseline shader must optimize cleanly");
    };
    assert_eq!(count_buffer_loads(&baseline_opt), 1);

    let mubuf_cache = |op: u8| {
        mubuf(BufferEnc {
            op,
            vdata: 0,
            vaddr: 0,
            srsrc: 0,
            soffset: SOFFSET_INLINE_ZERO,
            offset: 0,
            offen: false,
            idxen: false,
        })
    };
    let smem_cache = |op: u8| [(0x3Du32 << 26) | (u32::from(op) << 18), 0];

    for (name, cache_op) in [
        ("buffer_gl0_inv", mubuf_cache(MUBUF_OP_GL0_INV)),
        ("buffer_gl1_inv", mubuf_cache(MUBUF_OP_GL1_INV)),
        ("s_gl1_inv", smem_cache(0x1F)),
        ("s_dcache_inv", smem_cache(0x20)),
        ("s_dcache_inv_vol", smem_cache(0x22)),
    ] {
        let lifted = lift_repeated_load_around(Some(cache_op));
        assert_eq!(
            count_device_memory_barriers(&lifted),
            1,
            "{name} must emit one device memory barrier"
        );
        let Ok(optimized) = optimize_module(&lifted, OptimizationProfile::Tier2HotThroughput)
        else {
            panic!("{name} shader must optimize cleanly");
        };
        assert_eq!(
            count_buffer_loads(&optimized),
            2,
            "{name} must prevent Tier 2 from merging loads across cache invalidation"
        );
        assert_eq!(
            count_device_memory_barriers(&optimized),
            1,
            "{name} barrier must survive Tier 2 optimization"
        );
    }
}
