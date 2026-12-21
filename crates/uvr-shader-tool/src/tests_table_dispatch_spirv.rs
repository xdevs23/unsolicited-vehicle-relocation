// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    DESCRIPTOR_BINDING_PARAM_STRIDE, DecodedContainer, IsaLifterSlot, RegisterContract,
    ResourceKind, RootArgumentKind, RootArgumentLayout, ShaderStage, SpirvEmitterSlot,
    UserSgprContent, UserSgprLayout, UserSgprSlot, WaveSize, decode_resource_binding,
};

use crate::tests_spirv_support::{
    SMEM_SOFFSET_NULL, SOP1_OP_MOV_B32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
    default_target, exp_mrt, smem_soff, sop1, sop2, sopp, validate_spirv, words_to_bytes,
};

const SOP2_OP_AND_B32: u8 = 0x0E;

fn mimg_op(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from((srsrc / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn mimg_sample_op(
    op: u8,
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let [w0, w1] = mimg_op(op, dmask, dim, vdata, vaddr, srsrc);
    [w0, w1 | (u32::from((ssamp / 4) & 0x1F) << 21)]
}

fn emit_and_validate(
    words: &[u32],
    user_sgpr_count: u8,
    user_sgpr_layout: UserSgprLayout,
    root_layout: Option<&RootArgumentLayout>,
) -> BTreeSet<u32> {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
        },
        user_sgpr_layout,
        content_digest: [0x55; 32],
    };
    let Ok(module) = lifter.lift(&container, root_layout) else {
        panic!("multi-candidate shader must lift");
    };
    let Ok(spv) = emitter.emit(&module, &default_target()) else {
        panic!("multi-candidate shader must emit SPIR-V");
    };
    validate_spirv(&spv.words);
    module.bindings.iter().map(|b| b.binding).collect()
}

#[test]
fn validates_if_else_image_store_and_three_way_image_load_multi_table_dispatch_spirv() {
    let layout = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 28,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 40,
            },
        }],
        spilled_slots: Vec::new(),
    };

    let mut if_else_store = vec![
        sop1(SOP1_OP_MOV_B32, 29, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    if_else_store.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x40));
    if_else_store.push(sopp(SOPP_OP_BRANCH, 2));
    if_else_store.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x60));
    if_else_store.extend_from_slice(&mimg_op(0x08, 0xF, 1, 0, 0, 0));
    if_else_store.push(sopp(SOPP_OP_ENDPGM, 0));
    let minimal_rs = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(1),
        is_sampler: false,
    }]);
    assert_eq!(
        emit_and_validate(&if_else_store, 30, layout.clone(), Some(&minimal_rs)),
        BTreeSet::from([
            2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
            3 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ])
    );

    let mut three_way_load = vec![
        sop1(SOP1_OP_MOV_B32, 29, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    three_way_load.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x20));
    three_way_load.push(sopp(SOPP_OP_BRANCH, 6));
    three_way_load.push(sopp(SOPP_OP_CBRANCH_SCC0, 3));
    three_way_load.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x40));
    three_way_load.push(sopp(SOPP_OP_BRANCH, 2));
    three_way_load.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x60));
    three_way_load.push(sop2(SOP2_OP_AND_B32, 3, 3, 0x80 + 15));
    three_way_load.extend_from_slice(&mimg_op(0x00, 0xF, 1, 0, 0, 0));
    three_way_load.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    three_way_load.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(
        emit_and_validate(&three_way_load, 30, layout, None),
        BTreeSet::from([
            DESCRIPTOR_BINDING_PARAM_STRIDE,
            2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
            3 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ])
    );
}

#[test]
fn validates_reused_resource_heap_sgpr_across_mixed_image_dims_and_rw_modes_spirv() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 12,
                },
            },
            UserSgprSlot {
                first_sgpr: 6,
                content: UserSgprContent::ResourceHeapBase,
            },
        ],
        spilled_slots: Vec::new(),
    };
    let root_layout = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(4),
        is_sampler: true,
    }]);

    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sop1(SOP1_OP_MOV_B32, 20, 6),
        sop1(SOP1_OP_MOV_B32, 21, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x02, 32, 18, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x03, 24, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&mimg_sample_op(0x27, 0x1, 1, 8, 0, 24, 32));
    words.extend_from_slice(&mimg_sample_op(0x2F, 0x1, 1, 9, 0, 24, 32));
    words.extend_from_slice(&mimg_sample_op(0x27, 0x1, 5, 10, 0, 24, 32));
    words.extend_from_slice(&mimg_sample_op(0x2F, 0x1, 5, 11, 0, 24, 32));
    words.extend_from_slice(&mimg_op(0x08, 0xF, 1, 8, 0, 24));
    words.extend_from_slice(&mimg_op(0x00, 0x1, 1, 12, 0, 24));
    words.extend_from_slice(&mimg_op(0x0E, 0x1, 1, 13, 0, 24));
    words.extend_from_slice(&mimg_op(0x08, 0xF, 1, 12, 0, 24));
    words.extend_from_slice(&mimg_op(0x11, 0x1, 1, 12, 0, 24));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 8,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [8, 8, 1],
            workgroup_id_enables: [true, true, false],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
        },
        user_sgpr_layout: user_layout,
        content_digest: [0x66; 32],
    };
    let Ok(module) = lifter.lift(&container, Some(&root_layout)) else {
        panic!("compute shader with reused resource heap SGPR must lift");
    };
    let Ok(spv) = emitter.emit(&module, &default_target()) else {
        panic!("compute shader with reused resource heap SGPR must emit SPIR-V");
    };
    validate_spirv(&spv.words);

    let sampled_bindings: BTreeSet<u32> = module
        .bindings
        .iter()
        .filter(|b| b.kind == ResourceKind::SampledTexture)
        .map(|b| b.binding)
        .collect();
    let storage_bindings: BTreeSet<u32> = module
        .bindings
        .iter()
        .filter(|b| b.kind == ResourceKind::StorageTexture)
        .map(|b| b.binding)
        .collect();
    assert_eq!(sampled_bindings.len(), 2);
    assert_eq!(storage_bindings.len(), 1);
    assert!(sampled_bindings.is_disjoint(&storage_bindings));
    for binding in sampled_bindings.union(&storage_bindings) {
        assert_eq!(decode_resource_binding(*binding), None);
    }
}
