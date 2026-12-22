// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BindingCount, IndexUniformity, IrErrorKind, IrOp, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, ResourceBinding,
    ResourceKind, ResourceRef, ShaderError, verify_module,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_VCCZ,
    SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, sop1, sopp};
use crate::tests_resource_heap::resource_heap_layout;
use crate::tests_sampler_heap::{
    smem_soff, sop2, try_lift_fragment, v_mov_b32_sgpr, v_readfirstlane_b32,
};

fn vopc_cmp_eq_u32(src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (0xC2u32 << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

#[test]
fn marks_vgpr_divergent_phi_and_loop_resource_heap_indices_non_uniform() {
    let (user_layout, _) = resource_heap_layout(false);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        vopc_cmp_eq_u32(0x80, 0),
        sopp(SOPP_OP_CBRANCH_VCCZ, 3),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 32));
    words.push(sopp(SOPP_OP_BRANCH, 2));
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 64));
    words.extend_from_slice(&smem_soff(0x08, 28, 20, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 28));
    words.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout.clone(), None) else {
        panic!("divergent phi resource heap index must lift");
    };
    assert_eq!(verify_module(&module), Ok(()));
    let loads: Vec<IndexUniformity> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Heap { uniformity, .. },
                ..
            } => Some(uniformity),
            _ => None,
        })
        .collect();
    assert_eq!(loads, vec![IndexUniformity::NonUniform]);

    let mut loop_words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        v_readfirstlane_b32(18, 0),
        sop1(SOP1_OP_MOV_B32, 19, 0x80),
        sop1(SOP1_OP_MOV_B32, 28, 0x80),
    ];
    let loop_head = loop_words.len();
    loop_words.push(vopc_cmp_eq_u32(0x80, 0));
    loop_words.push(sopp(SOPP_OP_CBRANCH_VCCZ, 6));
    loop_words.extend_from_slice(&smem_soff(0x02, 20, 16, 19, 0));
    loop_words.extend_from_slice(&smem_soff(0x08, 28, 20, SMEM_SOFFSET_NULL, 0));
    loop_words.push(sop2(SOP2_OP_ADD_U32, 19, 19, 18));
    let back_rel = i16::try_from(
        isize::try_from(loop_head).unwrap_or(0)
            - isize::try_from(loop_words.len() + 1).unwrap_or(0),
    )
    .unwrap_or(-1);
    loop_words.push(sopp(SOPP_OP_BRANCH, back_rel));
    loop_words.push(v_mov_b32_sgpr(0, 28));
    loop_words.extend_from_slice(&exp_mrt(0, [0, 0, 0, 0], true));
    loop_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(loop_mod) = try_lift_fragment(&loop_words, 8, user_layout, None) else {
        panic!("loop-divergent resource heap index must lift");
    };
    assert_eq!(verify_module(&loop_mod), Ok(()));
    assert!(
        loop_mod
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|inst| matches!(
                inst.op,
                IrOp::BufferLoad {
                    buffer: ResourceRef::Heap {
                        uniformity: IndexUniformity::NonUniform,
                        ..
                    },
                    ..
                }
            ))
    );
}

#[test]
fn rejects_phi_merging_resource_heap_descriptor_with_non_heap_origin() {
    let (user_layout, _) = resource_heap_layout(false);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 32));
    words.push(sopp(SOPP_OP_BRANCH, 4));
    words.push(sop1(SOP1_OP_MOV_B32, 20, 0x80));
    words.push(sop1(SOP1_OP_MOV_B32, 21, 0x80));
    words.push(sop1(SOP1_OP_MOV_B32, 22, 0x80));
    words.push(sop1(SOP1_OP_MOV_B32, 23, 0x80));
    words.extend_from_slice(&smem_soff(0x08, 28, 20, SMEM_SOFFSET_NULL, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let res = try_lift_fragment(&words, 8, user_layout, None);
    assert!(matches!(
        res,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 20, .. },
            ..
        })
    ));
}

#[test]
fn rejects_patched_lane0_of_resource_heap_descriptor() {
    let (user_layout, _) = resource_heap_layout(false);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x02, 20, 16, SMEM_SOFFSET_NULL, 32));
    words.push(sop2(SOP2_OP_ADD_U32, 20, 20, 0x84));
    words.extend_from_slice(&smem_soff(0x08, 28, 20, SMEM_SOFFSET_NULL, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let res = try_lift_fragment(&words, 8, user_layout, None);
    assert!(matches!(
        res,
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 20, .. },
            ..
        })
    ));
}

#[test]
fn rejects_partial_smem_and_buffer_loads_from_resource_heap_base() {
    let (user_layout, _) = resource_heap_layout(false);
    for bad_op in [0x00u8, 0x01u8, 0x0Au8] {
        let mut words = vec![
            sop1(SOP1_OP_MOV_B32, 16, 4),
            sop1(SOP1_OP_MOV_B32, 17, 0x80),
        ];
        words.extend_from_slice(&smem_soff(bad_op, 20, 16, SMEM_SOFFSET_NULL, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let res = try_lift_fragment(&words, 8, user_layout.clone(), None);
        assert!(
            matches!(
                res,
                Err(ShaderError::InvalidIr {
                    reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 16, .. },
                    ..
                })
            ),
            "expected ConflictingDescriptorSource for SMEM op 0x{bad_op:02X}, got {res:?}"
        );
    }
}

#[test]
fn omits_sampled_image_heap_binding_for_uav_only_image_load_and_store() {
    let (user_layout, _) = resource_heap_layout(false);
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 4),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    words.extend_from_slice(&smem_soff(0x03, 24, 16, SMEM_SOFFSET_NULL, 64));
    let w0_load = (0x3Cu32 << 26) | (0xFu32 << 8) | (1u32 << 3);
    let w1_load = u32::from(24u8 / 4) << 16;
    let w0_store = (0x3Cu32 << 26) | (0x08u32 << 18) | (0xFu32 << 8) | (1u32 << 3);
    let w1_store = u32::from(24u8 / 4) << 16;
    words.extend_from_slice(&[w0_load, w1_load, w0_store, w1_store]);
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, 8, user_layout, None) else {
        panic!("UAV-only resource heap image load+store shader must lift");
    };
    assert_eq!(verify_module(&module), Ok(()));
    assert!(module.bindings.contains(&ResourceBinding::new(
        RESOURCE_HEAP_STORAGE_IMAGE_SET,
        RESOURCE_HEAP_BINDING,
        ResourceKind::ResourceHeapStorageImages,
        BindingCount::Unbounded,
    )));
    assert!(!module.bindings.iter().any(|b| {
        b.set == RESOURCE_HEAP_SAMPLED_IMAGE_SET
            && b.kind == ResourceKind::ResourceHeapSampledImages
    }));
}
