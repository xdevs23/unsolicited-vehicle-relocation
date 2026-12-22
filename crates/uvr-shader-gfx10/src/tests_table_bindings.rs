// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    DESCRIPTOR_BINDING_PARAM_STRIDE, IndexUniformity, IrErrorKind, IrOp, ResourceKind, ResourceRef,
    RootArgumentKind, RootArgumentLayout, SamplerRef, ShaderError, UserSgprContent, UserSgprLayout,
    UserSgprSlot,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, sop1, sopp};
use crate::tests_sampler_heap::{smem_soff, try_lift_fragment, v_mov_b32_sgpr};

fn buffer_load_bindings(module: &uvr_shader_core::IrModule) -> BTreeSet<u32> {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding_index),
                ..
            } => Some(binding_index),
            _ => None,
        })
        .collect()
}

#[test]
fn lifts_two_descriptor_tables_to_disjoint_bindings_with_explicit_and_synthesized_layouts() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 1568,
                },
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 1,
                    max_dword_offset: 40,
                },
            },
        ],
        spilled_slots: Vec::new(),
    };

    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 48, 5),
        sop1(SOP1_OP_MOV_B32, 49, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x02, 24, 16, SMEM_SOFFSET_NULL, 86 * 32));
    words.extend_from_slice(&smem_soff(0x02, 28, 48, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x02, 32, 48, SMEM_SOFFSET_NULL, 5 * 32));
    words.extend_from_slice(&smem_soff(0x08, 40, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 41, 24, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 42, 28, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 43, 32, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 40));
    words.push(v_mov_b32_sgpr(1, 41));
    words.push(v_mov_b32_sgpr(2, 42));
    words.push(v_mov_b32_sgpr(3, 43));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(synth_module) = try_lift_fragment(&words, 6, user_layout.clone(), None) else {
        panic!("two-table shader with synthesized root layout must lift");
    };
    assert_eq!(
        buffer_load_bindings(&synth_module),
        BTreeSet::from([
            0,
            1,
            5 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1,
            86 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ])
    );

    let explicit_layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
    ]);
    let Ok(explicit_module) = try_lift_fragment(&words, 6, user_layout, Some(&explicit_layout))
    else {
        panic!("two-table shader with minimal explicit root layout must lift");
    };
    assert_eq!(
        buffer_load_bindings(&explicit_module),
        BTreeSet::from([
            0,
            1,
            5 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1,
            86 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ])
    );
}

#[test]
fn lifts_root_descriptor_direct_smem_and_vsharp_to_root_descriptor_binding() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 56,
                },
            },
            UserSgprSlot {
                first_sgpr: 6,
                content: UserSgprContent::RootDescriptor { parameter: 1 },
            },
            UserSgprSlot {
                first_sgpr: 8,
                content: UserSgprContent::RootDescriptor { parameter: 2 },
            },
        ],
        spilled_slots: Vec::new(),
    };
    let root_layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(8),
            is_sampler: false,
        },
        RootArgumentKind::RootCbv,
        RootArgumentKind::RootSrv,
    ]);

    let mut words = vec![
        sop1(SOP1_OP_MOV_B64, 16, 6),
        sop1(SOP1_OP_MOV_B64, 20, 8),
        sop1(SOP1_OP_MOV_B32, 22, 0x80 + 64),
        sop1(SOP1_OP_MOV_B32, 23, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x00, 24, 16, SMEM_SOFFSET_NULL, 16));
    words.extend_from_slice(&smem_soff(0x08, 25, 20, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 24));
    words.push(v_mov_b32_sgpr(1, 25));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 0, 1], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 10, user_layout, Some(&root_layout)) else {
        panic!("root descriptor shader must lift");
    };
    assert_eq!(buffer_load_bindings(&module), BTreeSet::from([1, 2]));
}

#[test]
fn lifts_sampler_table_with_16_byte_stride_and_offsets_resource_heap_past_bounded_tables() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 72,
                },
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 1,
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
    let root_layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(10),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: true,
        },
    ]);

    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sop1(SOP1_OP_MOV_B32, 20, 6),
        sop1(SOP1_OP_MOV_B32, 21, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x03, 24, 16, SMEM_SOFFSET_NULL, 3 * 32));
    words.extend_from_slice(&smem_soff(0x02, 32, 18, SMEM_SOFFSET_NULL, 2 * 16));
    words.extend_from_slice(&smem_soff(0x02, 36, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    words.extend_from_slice(&smem_soff(0x08, 40, 36, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 40));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout, Some(&root_layout)) else {
        panic!("sampler table + resource heap shader must lift");
    };
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            texture: ResourceRef::Binding(texture_binding),
            sampler: SamplerRef::Binding(sampler_binding),
            ..
        } if texture_binding == 3 * DESCRIPTOR_BINDING_PARAM_STRIDE
            && sampler_binding == 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1
    )));
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::BufferLoad {
            buffer: ResourceRef::Heap {
                uniformity: IndexUniformity::DrawUniform,
                ..
            },
            ..
        }
    )));
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::ResourceHeapBuffers)
    );
}

#[test]
fn dispatches_multi_table_sources_and_rejects_mixed_origin_oob_and_unaligned_offset() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 24,
                },
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 1,
                    max_dword_offset: 24,
                },
            },
            UserSgprSlot {
                first_sgpr: 6,
                content: UserSgprContent::ResourceHeapBase,
            },
        ],
        spilled_slots: Vec::new(),
    };

    let mut multi_table = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    multi_table.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 0));
    multi_table.push(sopp(SOPP_OP_BRANCH, 2));
    multi_table.extend_from_slice(&smem_soff(0x02, 20, 18, SMEM_SOFFSET_NULL, 0));
    multi_table.extend_from_slice(&smem_soff(0x08, 24, 20, SMEM_SOFFSET_NULL, 0));
    multi_table.push(v_mov_b32_sgpr(0, 24));
    multi_table.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    multi_table.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(dispatched) = try_lift_fragment(&multi_table, 8, user_layout.clone(), None) else {
        panic!("multi-candidate table descriptor must lift via CFG dispatch");
    };
    assert_eq!(buffer_load_bindings(&dispatched), BTreeSet::from([0, 1]));

    let mut conflict = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 6),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    conflict.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 0));
    conflict.push(sopp(SOPP_OP_BRANCH, 2));
    conflict.extend_from_slice(&smem_soff(0x02, 20, 18, SMEM_SOFFSET_NULL, 0));
    conflict.extend_from_slice(&smem_soff(0x08, 24, 20, SMEM_SOFFSET_NULL, 0));
    conflict.push(v_mov_b32_sgpr(0, 24));
    conflict.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    conflict.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&conflict, 8, user_layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 20, .. },
            ..
        })
    ));

    let mut beyond_declared = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    beyond_declared.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 4 * 32));
    beyond_declared.extend_from_slice(&smem_soff(0x08, 24, 20, SMEM_SOFFSET_NULL, 0));
    beyond_declared.push(v_mov_b32_sgpr(0, 24));
    beyond_declared.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    beyond_declared.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(beyond_module) = try_lift_fragment(&beyond_declared, 8, user_layout.clone(), None)
    else {
        panic!("slot beyond declared descriptor count must lift with interleaved binding");
    };
    assert_eq!(
        buffer_load_bindings(&beyond_module),
        BTreeSet::from([4 * DESCRIPTOR_BINDING_PARAM_STRIDE])
    );

    let mut unaligned = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    unaligned.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 16));
    unaligned.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&unaligned, 8, user_layout, None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidDescriptorTableOffset { offset: 16 },
            ..
        })
    ));
}

#[test]
fn rejects_mismatched_descriptor_table_and_root_descriptor_layouts() {
    let table_user = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 4,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 24,
            },
        }],
        spilled_slots: Vec::new(),
    };
    let mismatched_table_layout = RootArgumentLayout::new(vec![RootArgumentKind::RootCbv]);
    let trivial = [sopp(SOPP_OP_ENDPGM, 0)];
    assert!(matches!(
        try_lift_fragment(&trivial, 6, table_user, Some(&mismatched_table_layout)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidDescriptorTableParameter { parameter: 0 },
            ..
        })
    ));

    let root_desc_user = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 4,
            content: UserSgprContent::RootDescriptor { parameter: 0 },
        }],
        spilled_slots: Vec::new(),
    };
    let mismatched_root_desc_layout =
        RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        }]);
    assert!(matches!(
        try_lift_fragment(
            &trivial,
            6,
            root_desc_user,
            Some(&mismatched_root_desc_layout),
        ),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidRootDescriptorParameter { parameter: 0 },
            ..
        })
    ));
}

#[test]
fn maps_legacy_non_fssm_table_slots_through_first_resource_table_when_root_layout_given() {
    let mut words = Vec::new();
    words.extend_from_slice(&smem_soff(0x02, 4, 8, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x02, 0, 8, SMEM_SOFFSET_NULL, 2 * 32));
    words.extend_from_slice(&smem_soff(0x08, 12, 4, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 13, 0, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 12));
    words.push(v_mov_b32_sgpr(1, 13));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 0, 1], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let root_with_table = RootArgumentLayout::new(vec![
        RootArgumentKind::RootConstants {
            num_32bit_values: 4,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        },
    ]);
    let Ok(mapped) = try_lift_fragment(
        &words,
        10,
        UserSgprLayout::default(),
        Some(&root_with_table),
    ) else {
        panic!("legacy shader with explicit root layout must lift");
    };
    assert_eq!(
        buffer_load_bindings(&mapped),
        BTreeSet::from([1, 2 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1])
    );

    let root_without_res_table = RootArgumentLayout::new(vec![RootArgumentKind::RootCbv]);
    let Ok(no_table) = try_lift_fragment(
        &words,
        10,
        UserSgprLayout::default(),
        Some(&root_without_res_table),
    ) else {
        panic!("legacy shader without resource table must lift");
    };
    assert_eq!(buffer_load_bindings(&no_table), BTreeSet::from([0, 2]));

    let Ok(unmapped) = try_lift_fragment(&words, 10, UserSgprLayout::default(), None) else {
        panic!("legacy shader without root layout must lift");
    };
    assert_eq!(buffer_load_bindings(&unmapped), BTreeSet::from([0, 2]));
}
