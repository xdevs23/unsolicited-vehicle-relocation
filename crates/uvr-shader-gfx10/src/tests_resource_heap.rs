// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    BinaryOp, BindingCount, DESCRIPTOR_BINDING_PARAM_STRIDE, GLOBAL_VA_TABLE_DESCRIPTOR_SET,
    IndexUniformity, IrErrorKind, IrModule, IrOp, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind,
    ResourceRef, RootArgumentKind, RootArgumentLayout, SamplerRef, ShaderError, UserSgprContent,
    UserSgprLayout, UserSgprSlot, ValueId, verify_module,
};

use crate::opcodes::{SOP1_OP_MOV_B32, SOP2_OP_LSHL_B32, SOPP_OP_ENDPGM};
use crate::operand::{SMEM_SOFFSET_M0, SMEM_SOFFSET_NULL};
use crate::tests_buffer_idxen::{BufferEnc, SOFFSET_INLINE_ZERO, mubuf};
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, sop1, sopp};
use crate::tests_sampler_heap::{
    sampler_heap_user_layout, smem_soff, sop2, try_lift_fragment, v_mov_b32_sgpr,
    v_readfirstlane_b32,
};

pub(crate) fn resource_heap_layout(
    with_root_const: bool,
) -> (UserSgprLayout, Option<RootArgumentLayout>) {
    let mut slots = vec![UserSgprSlot {
        first_sgpr: 4,
        content: UserSgprContent::ResourceHeapBase,
    }];
    let root_layout = if with_root_const {
        slots.push(UserSgprSlot {
            first_sgpr: 5,
            content: UserSgprContent::RootConstants {
                parameter: 0,
                dword_offset: 0,
                count_dwords: 1,
            },
        });
        Some(RootArgumentLayout::new(vec![
            RootArgumentKind::RootConstants {
                num_32bit_values: 1,
            },
        ]))
    } else {
        None
    };
    (
        UserSgprLayout {
            slots,
            spilled_slots: Vec::new(),
        },
        root_layout,
    )
}

fn find_op(module: &IrModule, id: ValueId) -> Option<&IrOp> {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find(|i| i.result == Some(id))
        .map(|i| &i.op)
}

fn eval_const_u32(module: &IrModule, id: ValueId) -> Option<u64> {
    match find_op(module, id)? {
        IrOp::Const { bits } => Some(*bits),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
        } => Some(eval_const_u32(module, *lhs)? & eval_const_u32(module, *rhs)?),
        _ => None,
    }
}

#[test]
fn lifts_resource_heap_fetches_for_4_8_and_16_dwords_with_constant_and_m0_offsets() {
    let (user_layout, root_layout) = resource_heap_layout(true);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 18, 5, 0x80 + 5),
        sop1(SOP1_OP_MOV_B32, 124, 18),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 3 * 32));
    words.extend_from_slice(&smem_soff(0x04, 24, 16, SMEM_SOFFSET_NULL, 5 * 32));
    words.extend_from_slice(&smem_soff(0x02, 40, 16, SMEM_SOFFSET_M0, 32));
    words.extend_from_slice(&smem_soff(0x08, 44, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 45, 24, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 46, 32, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 47, 40, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 44));
    words.push(v_mov_b32_sgpr(1, 45));
    words.push(v_mov_b32_sgpr(2, 46));
    words.push(v_mov_b32_sgpr(3, 47));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout, root_layout.as_ref()) else {
        panic!("resource heap 4/8/16-dword + M0 fetch shader must lift");
    };
    assert_eq!(verify_module(&module), Ok(()));

    let heap_loads: Vec<(ValueId, IndexUniformity)> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Heap { index, uniformity },
                ..
            } => Some((index, uniformity)),
            _ => None,
        })
        .collect();
    assert_eq!(heap_loads.len(), 4);
    assert_eq!(eval_const_u32(&module, heap_loads[0].0), Some(3));
    assert_eq!(heap_loads[0].1, IndexUniformity::DrawUniform);
    assert_eq!(eval_const_u32(&module, heap_loads[1].0), Some(5));
    assert_eq!(heap_loads[1].1, IndexUniformity::DrawUniform);
    assert_eq!(eval_const_u32(&module, heap_loads[2].0), Some(6));
    assert_eq!(heap_loads[2].1, IndexUniformity::DrawUniform);
    assert_eq!(heap_loads[3].1, IndexUniformity::DrawUniform);
    let Some(IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: byte_off,
        rhs: shift5,
    }) = find_op(&module, heap_loads[3].0)
    else {
        panic!("M0 resource heap index must be ShrLogical(byte_off, 5)");
    };
    assert_eq!(eval_const_u32(&module, *shift5), Some(5));
    let Some(IrOp::Binary {
        op: BinaryOp::Add,
        lhs: m0_val,
        rhs: imm32,
    }) = find_op(&module, *byte_off)
    else {
        panic!("M0 byte offset must add M0 and immediate 32");
    };
    assert_eq!(eval_const_u32(&module, *imm32), Some(32));
    let Some(IrOp::Binary {
        op: BinaryOp::Shl,
        lhs: root_val,
        rhs: lshl5,
    }) = find_op(&module, *m0_val)
    else {
        panic!("M0 must hold root_const << 5");
    };
    assert_eq!(eval_const_u32(&module, *lshl5), Some(5));
    assert_eq!(
        find_op(&module, *root_val),
        Some(&IrOp::LoadRootConstant {
            parameter: 0,
            dword: 0,
        })
    );
    assert!(module.bindings.contains(&ResourceBinding::new(
        RESOURCE_HEAP_STORAGE_BUFFER_SET,
        RESOURCE_HEAP_BINDING,
        ResourceKind::ResourceHeapBuffers,
        BindingCount::Unbounded,
    )));
    assert!(module.bindings.contains(&ResourceBinding::new(
        GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        RESOURCE_HEAP_STRIDE_BINDING,
        ResourceKind::ResourceHeapStrideTable,
        BindingCount::Fixed(1),
    )));
}

#[test]
fn lifts_m0_indexed_sampler_heap_fetch_via_shared_heap_helper() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop2(SOP2_OP_LSHL_B32, 18, 9, 0x80 + 4),
        sop1(SOP1_OP_MOV_B32, 124, 18),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_M0, 16));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 0, 20));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("M0-indexed sampler heap fetch must lift");
    };
    assert_eq!(verify_module(&module), Ok(()));
    let Some((samp_idx, uniformity)) =
        module.blocks[0]
            .instructions
            .iter()
            .find_map(|inst| match inst.op {
                IrOp::ImageSample {
                    sampler: SamplerRef::Heap { index, uniformity },
                    ..
                } => Some((index, uniformity)),
                _ => None,
            })
    else {
        panic!("expected ImageSample using SamplerRef::Heap");
    };
    assert_eq!(uniformity, IndexUniformity::DrawUniform);
    let Some(IrOp::Binary {
        op: BinaryOp::ShrLogical,
        lhs: byte_off,
        rhs: shift4,
    }) = find_op(&module, samp_idx)
    else {
        panic!("M0 sampler heap index must be ShrLogical(byte_off, 4)");
    };
    assert_eq!(eval_const_u32(&module, *shift4), Some(4));
    let Some(IrOp::Binary {
        op: BinaryOp::Add,
        lhs: m0_val,
        rhs: imm16,
    }) = find_op(&module, *byte_off)
    else {
        panic!("M0 sampler byte offset must add M0 and immediate 16");
    };
    assert_eq!(eval_const_u32(&module, *imm16), Some(16));
    let Some(IrOp::Binary {
        op: BinaryOp::Shl,
        lhs: root_val,
        rhs: lshl4,
    }) = find_op(&module, *m0_val)
    else {
        panic!("M0 must hold root_const << 4");
    };
    assert_eq!(eval_const_u32(&module, *lshl4), Some(4));
    assert_eq!(
        find_op(&module, *root_val),
        Some(&IrOp::LoadRootConstant {
            parameter: 1,
            dword: 0,
        })
    );
}

#[test]
fn lifts_resource_heap_buffer_idxen_stride_table_and_divergent_non_uniform_index() {
    let (user_layout, _) = resource_heap_layout(false);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        v_readfirstlane_b32(18, 0),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, 18, 0));
    words.extend_from_slice(&mubuf(BufferEnc {
        op: 0x0C,
        vdata: 1,
        vaddr: 0,
        srsrc: 20,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: false,
        idxen: true,
    }));
    words.extend_from_slice(&exp_mrt(0, [1, 1, 1, 1], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout, None) else {
        panic!("resource heap idxen shader with divergent index must lift");
    };
    assert_eq!(verify_module(&module), Ok(()));
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::BufferStride {
            buffer: ResourceRef::Heap {
                uniformity: IndexUniformity::NonUniform,
                ..
            },
            fallback_stride: 4,
        }
    )));
    assert!(module.blocks[0].instructions.iter().any(|i| matches!(
        i.op,
        IrOp::BufferLoad {
            buffer: ResourceRef::Heap {
                uniformity: IndexUniformity::NonUniform,
                ..
            },
            ..
        }
    )));
    assert!(module.bindings.contains(&ResourceBinding::new(
        GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        RESOURCE_HEAP_STRIDE_BINDING,
        ResourceKind::ResourceHeapStrideTable,
        BindingCount::Fixed(1),
    )));
}

#[test]
fn rejects_unaligned_and_negative_resource_heap_offsets() {
    let (user_layout, _) = resource_heap_layout(false);
    let mut unaligned = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    unaligned.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 16));
    unaligned.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&unaligned, 8, user_layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidResourceHeapOffset { offset: 16 },
            ..
        })
    ));

    let mut negative = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    let neg_32 = u32::from_ne_bytes((-32i32).to_ne_bytes()) & 0x001F_FFFF;
    negative.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, neg_32));
    negative.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&negative, 8, user_layout, None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidResourceHeapOffset { offset: -32 },
            ..
        })
    ));
}

#[test]
fn binds_sampled_and_storage_image_heaps_separately_for_resource_heap_textures() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 4,
                content: UserSgprContent::ResourceHeapBase,
            },
            UserSgprSlot {
                first_sgpr: 5,
                content: UserSgprContent::SamplerHeapBase,
            },
        ],
        spilled_slots: Vec::new(),
    };
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x03, 24, 16, SMEM_SOFFSET_NULL, 32));
    words.extend_from_slice(&smem_soff(0x02, 32, 18, SMEM_SOFFSET_NULL, 16));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    let w0_store = (0x3Cu32 << 26) | (0x08u32 << 18) | (0xFu32 << 8) | (1u32 << 3);
    let w1_store = u32::from(24u8 / 4) << 16;
    words.extend_from_slice(&[w0_store, w1_store]);
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout, None) else {
        panic!("resource heap sampled + storage image shader must lift");
    };
    assert_eq!(verify_module(&module), Ok(()));
    assert!(module.bindings.contains(&ResourceBinding::new(
        RESOURCE_HEAP_SAMPLED_IMAGE_SET,
        RESOURCE_HEAP_BINDING,
        ResourceKind::ResourceHeapSampledImages,
        BindingCount::Unbounded,
    )));
    assert!(module.bindings.contains(&ResourceBinding::new(
        RESOURCE_HEAP_STORAGE_IMAGE_SET,
        RESOURCE_HEAP_BINDING,
        ResourceKind::ResourceHeapStorageImages,
        BindingCount::Unbounded,
    )));
}

#[test]
fn coexists_with_unbounded_descriptor_table_without_fallback_binding() {
    let user = UserSgprLayout {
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
    let layout = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: None,
        is_sampler: false,
    }]);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sop1(SOP1_OP_MOV_B32, 18, 5),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 20 * 32));
    words.extend_from_slice(&smem_soff(0x02, 24, 18, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 28, 20, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x08, 29, 24, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 28));
    words.push(v_mov_b32_sgpr(1, 29));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 0, 1], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let Ok(module) = try_lift_fragment(&words, 8, user, Some(&layout)) else {
        panic!("unbounded table + resource heap must lift");
    };
    let bindings: BTreeSet<u32> = module.blocks[0]
        .instructions
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding_index),
                ..
            } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(
        bindings,
        BTreeSet::from([20 * DESCRIPTOR_BINDING_PARAM_STRIDE])
    );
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
