// SPDX-License-Identifier: MIT

use uvr_gfx10_desc::encode_gfx10_sampler_descriptor;
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, DecodedContainer, IndexUniformity, IrErrorKind, IrModule, IrOp, IsaLifterSlot,
    RegisterContract, ResourceBinding, ResourceKind, RootArgumentKind, RootArgumentLayout,
    SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, SamplerRef, ShaderError, ShaderStage,
    UserSgprContent, UserSgprLayout, UserSgprSlot, WaveSize,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_ADD_I32, SOP2_OP_ADD_U32, SOP2_OP_LSHL_B32, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;
use crate::tests_inline_samplers::{
    clamp_sampler_desc, exp_mrt, mimg_sample, push_inline_sampler_movs, smem, sop1, sopp,
    words_to_bytes,
};

const SOP2_OP_OR_B32: u8 = 0x10;
const SOPC_OP_CMP_EQ_U32: u8 = 0x06;

pub(crate) fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(src1) << 8)
        | u32::from(src0)
}

pub(crate) fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    (0x17Eu32 << 23) | (u32::from(op) << 16) | (u32::from(src1) << 8) | u32::from(src0)
}

pub(crate) fn smem_soff(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    [w0, (u32::from(soffset) << 25) | (offset & 0x001F_FFFF)]
}

pub(crate) fn v_readfirstlane_b32(sdst: u8, vsrc: u8) -> u32 {
    0x7E00_0400 | (u32::from(sdst & 0x7F) << 17) | (0x100 | u32::from(vsrc))
}

pub(crate) fn v_mov_b32_sgpr(vdst: u8, sgpr: u8) -> u32 {
    0x7E00_0200 | (u32::from(vdst) << 17) | u32::from(sgpr)
}

pub(crate) fn try_lift_fragment(
    words: &[u32],
    user_sgpr_count: u8,
    user_sgpr_layout: UserSgprLayout,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<IrModule, ShaderError> {
    let container = DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count,
            input_vgpr_count: 2,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout,
        content_digest: [0x55; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must be registered");
    };
    lifter.lift(&container, root_layout)
}

pub(crate) fn sampler_heap_user_layout() -> (u8, UserSgprLayout) {
    (
        12,
        UserSgprLayout {
            slots: vec![
                UserSgprSlot {
                    first_sgpr: 8,
                    content: UserSgprContent::DescriptorTable {
                        parameter: 0,
                        max_dword_offset: 8,
                    },
                },
                UserSgprSlot {
                    first_sgpr: 9,
                    content: UserSgprContent::RootConstants {
                        parameter: 1,
                        dword_offset: 0,
                        count_dwords: 2,
                    },
                },
                UserSgprSlot {
                    first_sgpr: 11,
                    content: UserSgprContent::SamplerHeapBase,
                },
            ],
            spilled_slots: Vec::new(),
        },
    )
}

#[test]
fn lifts_draw_uniform_dynamic_sampler_heap_backed_by_root_constant() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 2, 9),
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 14, 2, 0x84),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, 14, 0));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("draw-uniform sampler heap shader must lift");
    };
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::LoadRootConstant {
            parameter: 1,
            dword: 0
        }
    )));
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            sampler: SamplerRef::Heap {
                uniformity: IndexUniformity::DrawUniform,
                ..
            },
            ..
        }
    )));
    assert!(module.bindings.contains(&ResourceBinding::new(
        SAMPLER_HEAP_DESCRIPTOR_SET,
        SAMPLER_HEAP_BINDING,
        ResourceKind::SamplerHeap,
        BindingCount::Unbounded,
    )));
    assert!(!module.bindings.iter().any(|b| b.kind.is_sampler()));
    assert_eq!(
        module.root_argument_layout,
        RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: false,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 2
            },
        ])
    );
}

#[test]
fn lifts_non_uniform_sampler_heap_index_from_readfirstlane() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        v_readfirstlane_b32(2, 0),
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 14, 2, 0x84),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, 14, 0));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("non-uniform sampler heap shader must lift");
    };
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::ImageSample {
            sampler: SamplerRef::Heap {
                uniformity: IndexUniformity::NonUniform,
                ..
            },
            ..
        }
    )));
}

#[test]
fn lifts_phi_merged_sampler_heap_index_across_uniform_branches() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.push(sopp(SOPP_OP_CBRANCH_SCC0, 3));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    words.push(sopp(SOPP_OP_BRANCH, 2));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x20));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("phi-merged sampler heap shader must lift");
    };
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
                IrOp::ImageSample {
                    sampler: SamplerRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                    ..
                }
            ))
    );
}

#[test]
fn lifts_root_constant_with_nonzero_dword_offset_feeding_s_buffer_load() {
    let layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 0,
                },
            },
            UserSgprSlot {
                first_sgpr: 6,
                content: UserSgprContent::RootConstants {
                    parameter: 2,
                    dword_offset: 3,
                    count_dwords: 4,
                },
            },
        ],
        spilled_slots: Vec::new(),
    };
    let mut words = vec![
        sop2(SOP2_OP_ADD_I32, 6, 6, 0x80 + 49),
        sop2(SOP2_OP_LSHL_B32, 4, 6, 0x84),
        sop2(SOP2_OP_OR_B32, 4, 4, 0x88),
    ];
    words.extend_from_slice(&smem_soff(0x08, 12, 0, 4, 0));
    words.push(v_mov_b32_sgpr(0, 12));
    words.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 10, layout.clone(), None) else {
        panic!("root constant arithmetic shader must lift");
    };
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::LoadRootConstant {
            parameter: 2,
            dword: 3
        }
    )));
    assert_eq!(module.root_argument_layout.constant_count(2), Some(7));
    assert_eq!(module.root_argument_layout.push_offset_dwords(2), Some(0));

    let too_small = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(0),
            is_sampler: false,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 6,
        },
    ]);
    assert!(matches!(
        try_lift_fragment(&words, 10, layout, Some(&too_small)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidRootConstantParameter { parameter: 2 },
            ..
        })
    ));
}

#[test]
fn rejects_conflicting_sampler_sources_unaligned_offset_scalar_read_and_invalid_root_param() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let clamp_words = encode_gfx10_sampler_descriptor(clamp_sampler_desc());
    let mut branch_inline = Vec::new();
    push_inline_sampler_movs(&mut branch_inline, 0, clamp_words);

    let mut conflict = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    conflict.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    conflict.push(sopp(SOPP_OP_CBRANCH_SCC0, 3));
    conflict.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    let Ok(inline_len) = i16::try_from(branch_inline.len()) else {
        panic!("branch length must fit in i16");
    };
    conflict.push(sopp(SOPP_OP_BRANCH, inline_len));
    conflict.extend_from_slice(&branch_inline);
    conflict.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    conflict.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    conflict.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&conflict, user_sgprs, layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { .. },
            ..
        })
    ));

    let mut unaligned = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    unaligned.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    unaligned.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x08));
    unaligned.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    unaligned.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    unaligned.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&unaligned, user_sgprs, layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidSamplerHeapOffset { offset: 8 },
            ..
        })
    ));

    let mut scalar_read = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    scalar_read.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    scalar_read.push(sop2(SOP2_OP_ADD_U32, 24, 0, 0x81));
    scalar_read.push(v_mov_b32_sgpr(0, 24));
    scalar_read.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    scalar_read.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&scalar_read, user_sgprs, layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ScalarReadOfDescriptorHandle,
            ..
        })
    ));

    let bad_root = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(2),
            is_sampler: false,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 1,
        },
    ]);
    let trivial = [sopp(SOPP_OP_ENDPGM, 0)];
    assert!(matches!(
        try_lift_fragment(&trivial, user_sgprs, layout, Some(&bad_root)),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidRootConstantParameter { parameter: 1 },
            ..
        })
    ));
}
