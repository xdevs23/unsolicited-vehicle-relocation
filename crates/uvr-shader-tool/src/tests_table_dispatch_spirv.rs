// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    DESCRIPTOR_BINDING_PARAM_STRIDE, DecodedContainer, IsaLifterSlot, RegisterContract,
    RootArgumentKind, RootArgumentLayout, ShaderStage, SpirvEmitterSlot, UserSgprContent,
    UserSgprLayout, UserSgprSlot, WaveSize,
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
