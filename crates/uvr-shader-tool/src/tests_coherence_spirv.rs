// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, DecodedContainer, IrModule, IrOp, IsaLifterSlot, MemoryScope,
    OptimizationProfile, RegisterContract, ResourceBinding, ResourceKind, ShaderStage,
    SpirvEmitterSlot, UserSgprLayout, WaveSize, optimize_module,
};

use crate::tests_spirv_support::{
    SOP1_OP_MOV_B32, SOPP_OP_ENDPGM, SPIRV_OP_MEMORY_BARRIER, count_spirv_opcode, default_target,
    exp_mrt, mubuf_store_dword, sop1, sopp, validate_spirv_vulkan13, vop1_mov_lit, words_to_bytes,
};

const BUFFER_GLC: u32 = 1 << 14;
const IMAGE_GLC: u32 = 1 << 13;
const IMAGE_DLC: u32 = 1 << 7;
const MIMG_OP_IMAGE_BVH_INTERSECT_RAY: u8 = 0xE6;
const MIMG_OP_IMAGE_BVH64_INTERSECT_RAY: u8 = 0xE7;
const MUBUF_OP_GL0_INV: u8 = 0x71;
const MUBUF_OP_GL1_INV: u8 = 0x72;
const DESCRIPTOR_SGPR: u8 = 8;
const LITERAL: u8 = 255;

fn mubuf_load_dword(vdata: u8, srsrc: u8, offset: u16, flags: u32) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x0Cu32 << 18) | flags | u32::from(offset & 0x0FFF);
    let w1 = (0x80u32 << 24) | (u32::from((srsrc / 4) & 0x1F) << 16) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn mubuf_cache_op(op: u8) -> [u32; 2] {
    [(0x38u32 << 26) | (u32::from(op) << 18), 0x80u32 << 24]
}

fn smem_cache_op(op: u8) -> [u32; 2] {
    [(0x3Du32 << 26) | (u32::from(op) << 18), 0]
}

fn smem_load_x4(sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn inline_bvh_descriptor() -> Vec<u32> {
    [0x1234_5600, 0x8000_0000, u32::MAX, 0x8900_03FF]
        .into_iter()
        .zip(DESCRIPTOR_SGPR..)
        .flat_map(|(word, sgpr)| [sop1(SOP1_OP_MOV_B32, sgpr, LITERAL), word])
        .collect()
}

fn encode_bvh_nsa(op: u8, vdata: u8, srsrc: u8, vaddrs: &[u8], cache_bits: u32) -> Vec<u32> {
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
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (1u32 << 15)
        | (0xFu32 << 8)
        | (nsa_dwords << 1)
        | u32::from((op >> 7) & 1)
        | cache_bits;
    let w1 = (u32::from((srsrc / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(first_reg);
    let mut words = Vec::with_capacity(2 + extra_words.len());
    words.push(w0);
    words.push(w1);
    words.extend(extra_words);
    words
}

fn container_for(
    stage: ShaderStage,
    words: &[u32],
    bindings: Vec<ResourceBinding>,
    digest_seed: u8,
) -> DecodedContainer {
    let workgroup_size = if stage == ShaderStage::Compute {
        [64, 1, 1]
    } else {
        [1, 1, 1]
    };
    DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: words_to_bytes(words),
        bindings,
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size,
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [digest_seed; 32],
    }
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
fn vs_coherent_cbv_and_ps_incoherent_cbv_keep_uniform_binding_and_validate_spirv() {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let cbv = vec![ResourceBinding::new(
        0,
        0,
        ResourceKind::UniformBuffer,
        BindingCount::Fixed(1),
    )];

    let mut vs_words = Vec::new();
    vs_words.extend_from_slice(&mubuf_load_dword(1, 0, 0, BUFFER_GLC));
    vs_words.extend_from_slice(&exp_mrt(12, [1, 1, 1, 1], true));
    vs_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let mut ps_words = Vec::new();
    ps_words.extend_from_slice(&mubuf_load_dword(1, 0, 0, 0));
    ps_words.extend_from_slice(&exp_mrt(0, [1, 1, 1, 1], true));
    ps_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(vs_ir) = lifter.lift(
        &container_for(ShaderStage::Vertex, &vs_words, cbv.clone(), 0x81),
        None,
    ) else {
        panic!("VS with coherent CBV read must lift");
    };
    let Ok(ps_ir) = lifter.lift(
        &container_for(ShaderStage::Fragment, &ps_words, cbv.clone(), 0x82),
        None,
    ) else {
        panic!("PS with normal CBV read must lift");
    };
    assert_eq!(vs_ir.bindings, cbv);
    assert_eq!(ps_ir.bindings, cbv);
    assert!(vs_ir.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::BufferLoad { coherent: true, .. }))
    }));
    assert!(ps_ir.blocks.iter().any(|b| {
        b.instructions.iter().any(|i| {
            matches!(
                i.op,
                IrOp::BufferLoad {
                    coherent: false,
                    ..
                }
            )
        })
    }));

    let target = default_target();
    let Ok(vs_spv) = emitter.emit(&vs_ir, &target) else {
        panic!("VS SPIR-V must emit");
    };
    let Ok(ps_spv) = emitter.emit(&ps_ir, &target) else {
        panic!("PS SPIR-V must emit");
    };
    validate_spirv_vulkan13(&vs_spv.words);
    validate_spirv_vulkan13(&ps_spv.words);
}

#[test]
fn bvh_ray_intersect_coherence_bits_propagate_and_validate_spirv() {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let target = default_target();
    let vaddrs11 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let vaddrs12 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

    for &(op, vaddrs, is_inline) in &[
        (MIMG_OP_IMAGE_BVH_INTERSECT_RAY, vaddrs11.as_slice(), true),
        (MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, vaddrs12.as_slice(), true),
        (
            MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
            vaddrs12.as_slice(),
            false,
        ),
    ] {
        for (bits, expected) in [
            (0, false),
            (IMAGE_GLC, true),
            (IMAGE_DLC, true),
            (IMAGE_GLC | IMAGE_DLC, true),
        ] {
            let mut words = Vec::new();
            let srsrc = if is_inline {
                words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0008));
                words.extend(inline_bvh_descriptor());
                DESCRIPTOR_SGPR
            } else {
                words.extend_from_slice(&smem_load_x4(4, 0, 0x40));
                words.extend_from_slice(&vop1_mov_lit(0, 0x2468_AF05));
                words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0002));
                4
            };
            words.extend(encode_bvh_nsa(op, 12, srsrc, vaddrs, bits));
            words.extend_from_slice(&mubuf_store_dword(12, 0));
            words.push(sopp(SOPP_OP_ENDPGM, 0));

            let Ok(ir) = lifter.lift(
                &container_for(ShaderStage::Compute, &words, Vec::new(), 0x83),
                None,
            ) else {
                panic!("BVH shader must lift");
            };
            let coherence = bvh_node_load_coherence(&ir);
            assert_ne!(coherence.len(), 0, "BVH shader must emit node loads");
            assert!(coherence.iter().all(|&coherent| coherent == expected));

            let Ok(spv) = emitter.emit(&ir, &target) else {
                panic!("BVH shader must emit SPIR-V");
            };
            validate_spirv_vulkan13(&spv.words);
        }
    }
}

#[test]
fn cache_invalidate_ops_prevent_tier2_load_merging_and_validate_spirv() {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let target = default_target();

    for (name, cache_op) in [
        ("buffer_gl0_inv", mubuf_cache_op(MUBUF_OP_GL0_INV)),
        ("buffer_gl1_inv", mubuf_cache_op(MUBUF_OP_GL1_INV)),
        ("s_gl1_inv", smem_cache_op(0x1F)),
        ("s_dcache_inv", smem_cache_op(0x20)),
    ] {
        let mut words = Vec::new();
        words.extend_from_slice(&mubuf_load_dword(1, 0, 0, 0));
        words.extend_from_slice(&cache_op);
        words.extend_from_slice(&mubuf_load_dword(2, 0, 0, 0));
        words.extend_from_slice(&mubuf_store_dword(1, 8));
        words.extend_from_slice(&mubuf_store_dword(2, 12));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let Ok(ir) = lifter.lift(
            &container_for(ShaderStage::Compute, &words, Vec::new(), 0x84),
            None,
        ) else {
            panic!("{name} shader must lift");
        };
        let Ok(opt) = optimize_module(&ir, OptimizationProfile::Tier2HotThroughput) else {
            panic!("{name} shader must optimize cleanly");
        };
        let load_count = opt
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter(|i| matches!(i.op, IrOp::BufferLoad { .. }))
            .count();
        let barrier_count = opt
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter(|i| {
                matches!(
                    i.op,
                    IrOp::Barrier {
                        execution: None,
                        memory: MemoryScope::Device,
                    }
                )
            })
            .count();
        assert_eq!(load_count, 2, "{name} must preserve both buffer loads");
        assert_eq!(barrier_count, 1, "{name} must preserve device barrier");

        let Ok(spv) = emitter.emit(&opt, &target) else {
            panic!("{name} shader must emit SPIR-V");
        };
        assert_eq!(
            count_spirv_opcode(&spv.words, SPIRV_OP_MEMORY_BARRIER),
            1,
            "{name} must emit OpMemoryBarrier"
        );
        validate_spirv_vulkan13(&spv.words);
    }
}
