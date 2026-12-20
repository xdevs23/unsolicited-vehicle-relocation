// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    D3D12_MAX_ROOT_COST, DESCRIPTOR_BINDING_PARAM_STRIDE, IrErrorKind, IrOp, RootArgumentKind,
    RootArgumentLayout, SamplerRef, ShaderError, UserSgprContent, UserSgprLayout, UserSgprSlot,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_AND_B32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, sop1, sopp};
use crate::tests_sampler_heap::{smem_soff, sop2, try_lift_fragment, v_mov_b32_sgpr};

fn mimg_op(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from((srsrc / 4) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

#[test]
fn dispatches_if_else_image_store_table_descriptors_to_both_bindings() {
    let user_layout = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 28,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 32,
            },
        }],
        spilled_slots: Vec::new(),
    };

    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 29, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    words.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x40));
    words.push(sopp(SOPP_OP_BRANCH, 2));
    words.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x60));
    words.extend_from_slice(&mimg_op(0x08, 0xF, 1, 0, 0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 30, user_layout, None) else {
        panic!("if/else multi-candidate image_store must lift");
    };
    let store_bindings: BTreeSet<u32> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::ImageStore {
                texture_binding, ..
            } => Some(texture_binding),
            _ => None,
        })
        .collect();
    assert_eq!(
        store_bindings,
        BTreeSet::from([
            2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
            3 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ])
    );
    assert!(
        module
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(i.op, IrOp::Phi { .. }))
    );
    assert!(
        module
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| matches!(
                i.op,
                IrOp::BranchConditional {
                    merge_block: Some(_),
                    ..
                }
            ))
    );
}

#[test]
fn dispatches_three_way_image_load_and_merges_result_via_phi() {
    let user_layout = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 28,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 40,
            },
        }],
        spilled_slots: Vec::new(),
    };

    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 29, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    words.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x20));
    words.push(sopp(SOPP_OP_BRANCH, 6));
    words.push(sopp(SOPP_OP_CBRANCH_SCC0, 3));
    words.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x40));
    words.push(sopp(SOPP_OP_BRANCH, 2));
    words.extend_from_slice(&smem_soff(0x03, 0, 28, SMEM_SOFFSET_NULL, 0x60));
    words.extend_from_slice(&mimg_op(0x00, 0xF, 1, 0, 0, 0));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 30, user_layout, None) else {
        panic!("3-way multi-candidate image_load must lift");
    };
    let load_bindings: BTreeSet<u32> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::ImageLoad {
                texture_binding, ..
            } => Some(texture_binding),
            _ => None,
        })
        .collect();
    assert_eq!(
        load_bindings,
        BTreeSet::from([
            DESCRIPTOR_BINDING_PARAM_STRIDE,
            2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
            3 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ])
    );
    let phi_count = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|i| matches!(i.op, IrOp::Phi { .. }))
        .count();
    assert!(phi_count >= 2);
}

#[test]
fn accepts_partly_patched_4_and_8_dword_descriptors_and_rejects_disjoint_upper_half() {
    let user_layout = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 4,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 32,
            },
        }],
        spilled_slots: Vec::new(),
    };

    let mut patched_x8 = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    patched_x8.extend_from_slice(&smem_soff(0x03, 20, 16, SMEM_SOFFSET_NULL, 2 * 32));
    patched_x8.push(sop2(SOP2_OP_AND_B32, 23, 23, 0x80 + 15));
    patched_x8.extend_from_slice(&mimg_op(0x00, 0xF, 1, 0, 0, 20));
    patched_x8.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    patched_x8.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(m8) = try_lift_fragment(&patched_x8, 6, user_layout.clone(), None) else {
        panic!("partly patched 8-dword descriptor must lift");
    };
    assert!(m8.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageLoad {
            texture_binding,
            ..
        } if texture_binding == 2 * DESCRIPTOR_BINDING_PARAM_STRIDE
    )));

    let mut patched_x4 = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    patched_x4.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 3 * 32));
    patched_x4.push(sop2(SOP2_OP_AND_B32, 23, 23, 0x80 + 15));
    patched_x4.extend_from_slice(&smem_soff(0x08, 24, 20, SMEM_SOFFSET_NULL, 0));
    patched_x4.push(v_mov_b32_sgpr(0, 24));
    patched_x4.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    patched_x4.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(m4) = try_lift_fragment(&patched_x4, 6, user_layout.clone(), None) else {
        panic!("partly patched 4-dword descriptor must lift");
    };
    assert!(m4.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::BufferLoad {
            binding_index,
            ..
        } if binding_index == 3 * DESCRIPTOR_BINDING_PARAM_STRIDE
    )));

    let mut disjoint_upper = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    disjoint_upper.extend_from_slice(&smem_soff(0x03, 20, 16, SMEM_SOFFSET_NULL, 0));
    disjoint_upper.extend_from_slice(&smem_soff(0x02, 24, 16, SMEM_SOFFSET_NULL, 32));
    disjoint_upper.extend_from_slice(&mimg_op(0x00, 0xF, 1, 0, 0, 20));
    disjoint_upper.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    disjoint_upper.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&disjoint_upper, 6, user_layout, None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 20, .. },
            ..
        })
    ));
}

#[test]
fn accepts_masked_root_descriptor_high_half_and_rejects_swapped_halves() {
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
                first_sgpr: 6,
                content: UserSgprContent::RootDescriptor { parameter: 1 },
            },
        ],
        spilled_slots: Vec::new(),
    };
    let root_layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        },
        RootArgumentKind::RootCbv,
    ]);

    let mut masked = vec![
        sop1(SOP1_OP_MOV_B32, 16, 6),
        sop2(SOP2_OP_AND_B32, 17, 7, 0x80 + 15),
        sop1(SOP1_OP_MOV_B32, 20, 6),
        sop2(SOP2_OP_AND_B32, 21, 7, 0x80 + 15),
        sop1(SOP1_OP_MOV_B32, 22, 0x80 + 64),
        sop1(SOP1_OP_MOV_B32, 23, 0x80),
    ];
    masked.extend_from_slice(&smem_soff(0x00, 24, 16, SMEM_SOFFSET_NULL, 0));
    masked.extend_from_slice(&smem_soff(0x08, 25, 20, SMEM_SOFFSET_NULL, 0));
    masked.push(v_mov_b32_sgpr(0, 24));
    masked.push(v_mov_b32_sgpr(1, 25));
    masked.extend_from_slice(&exp_mrt(0, [0, 1, 0, 1], true));
    masked.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(module) = try_lift_fragment(&masked, 8, user_layout.clone(), Some(&root_layout)) else {
        panic!("root descriptor with masked high half must lift for 2-dword and 4-dword loads");
    };
    let bindings: BTreeSet<u32> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad { binding_index, .. } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(bindings, BTreeSet::from([1]));

    let mut swapped = vec![sop1(SOP1_OP_MOV_B32, 16, 7), sop1(SOP1_OP_MOV_B32, 17, 6)];
    swapped.extend_from_slice(&smem_soff(0x00, 24, 16, SMEM_SOFFSET_NULL, 0));
    swapped.push(v_mov_b32_sgpr(0, 24));
    swapped.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    swapped.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&swapped, 8, user_layout.clone(), Some(&root_layout)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 16, .. },
            ..
        })
    ));

    let mut hi_only = vec![
        sop2(SOP2_OP_AND_B32, 16, 6, 0x80 + 15),
        sop1(SOP1_OP_MOV_B32, 17, 7),
    ];
    hi_only.extend_from_slice(&smem_soff(0x00, 24, 16, SMEM_SOFFSET_NULL, 0));
    hi_only.push(v_mov_b32_sgpr(0, 24));
    hi_only.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    hi_only.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&hi_only, 8, user_layout, Some(&root_layout)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 16, .. },
            ..
        })
    ));
}

#[test]
fn synthesizes_standalone_sampler_tables_without_root_layout() {
    let standalone_sampler_user = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 16,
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
                content: UserSgprContent::DescriptorTable {
                    parameter: 2,
                    max_dword_offset: 0,
                },
            },
        ],
        spilled_slots: Vec::new(),
    };
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sop1(SOP1_OP_MOV_B32, 20, 6),
        sop1(SOP1_OP_MOV_B32, 21, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x03, 24, 16, SMEM_SOFFSET_NULL, 32));
    words.extend_from_slice(&smem_soff(0x02, 32, 18, SMEM_SOFFSET_NULL, 3 * 16));
    words.extend_from_slice(&smem_soff(0x02, 36, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 36));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, standalone_sampler_user, None) else {
        panic!("standalone sampler table synthesis must lift");
    };
    assert_eq!(module.root_argument_layout.table_is_sampler(0), Some(false));
    assert_eq!(module.root_argument_layout.table_is_sampler(1), Some(true));
    assert_eq!(module.root_argument_layout.table_is_sampler(2), Some(true));
    let samplers: BTreeSet<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::ImageSample {
                sampler: SamplerRef::Binding(s),
                ..
            } => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(
        samplers,
        BTreeSet::from([2, 3 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1])
    );
}

#[test]
fn guards_unbounded_resource_heap_fallback_and_binding_overflow() {
    let unbounded_user = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 0,
                },
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::ResourceHeapBase,
            },
        ],
        spilled_slots: Vec::new(),
    };
    let unbounded_layout = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: None,
        is_sampler: false,
    }]);
    let mut unbounded_words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
    ];
    unbounded_words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 20 * 32));
    unbounded_words.extend_from_slice(&smem_soff(0x02, 24, 18, SMEM_SOFFSET_NULL, 0));
    unbounded_words.extend_from_slice(&smem_soff(0x08, 28, 20, SMEM_SOFFSET_NULL, 0));
    unbounded_words.extend_from_slice(&smem_soff(0x08, 29, 24, SMEM_SOFFSET_NULL, 0));
    unbounded_words.push(v_mov_b32_sgpr(0, 28));
    unbounded_words.push(v_mov_b32_sgpr(1, 29));
    unbounded_words.extend_from_slice(&exp_mrt(0, [0, 1, 0, 1], true));
    unbounded_words.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(unbounded_mod) = try_lift_fragment(
        &unbounded_words,
        8,
        unbounded_user.clone(),
        Some(&unbounded_layout),
    ) else {
        panic!("unbounded table + resource heap fallback must lift");
    };
    let unbounded_bindings: BTreeSet<u32> = unbounded_mod.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad { binding_index, .. } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(
        unbounded_bindings,
        BTreeSet::from([
            20 * DESCRIPTOR_BINDING_PARAM_STRIDE,
            D3D12_MAX_ROOT_COST + (24 / 4),
        ])
    );
}

#[test]
fn rejects_sampler_table_binding_overflow_past_static_sampler_slot_end() {
    let sampler_overflow_user = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 0,
                },
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::DescriptorTable {
                    parameter: 1,
                    max_dword_offset: 0,
                },
            },
        ],
        spilled_slots: Vec::new(),
    };
    let sampler_overflow_layout = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: true,
        },
    ])
    .with_static_sampler_slot_end(u32::MAX);
    let mut overflow_words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
    ];
    overflow_words.extend_from_slice(&smem_soff(0x03, 20, 16, SMEM_SOFFSET_NULL, 0));
    overflow_words.extend_from_slice(&smem_soff(0x02, 28, 18, SMEM_SOFFSET_NULL, 0));
    overflow_words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 28));
    overflow_words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    overflow_words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(
            &overflow_words,
            8,
            sampler_overflow_user,
            Some(&sampler_overflow_layout)
        ),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidDescriptorTableSlot {
                parameter: 1,
                slot: 0,
            },
            ..
        })
    ));
}
