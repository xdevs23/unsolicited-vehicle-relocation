// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use uvr_shader_core::{
    DecodedContainer, IndexUniformity, IrErrorKind, IrOp, RegisterContract, SamplerRef,
    ShaderError, ShaderStage, UserSgprContent, UserSgprLayout, WaveSize,
};

use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_flow_exec::{ActiveVgprs, ExecFrame, ExecVgprState};
use crate::descriptor_flow_exec_facts::LiveMask;
use crate::descriptor_flow_lattice::{ConflictSources, SgprOrigin, build_entry_state, meet_origin};
use crate::descriptor_flow_vgpr::{DescriptorFlowState, meet_descriptor_flow_states};
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_VCCZ, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, smem, sop1, sopp};
use crate::tests_sampler_heap::{sampler_heap_user_layout, smem_soff, try_lift_fragment};

const VOPC_OP_CMP_EQ_U32: u8 = 0xC2;

fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

#[test]
fn lifts_x8_sampler_heap_fetch_and_s_mov_b64_handle_copy() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    words.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x03, 0, 16, SMEM_SOFFSET_NULL, 0x20));
    words.push(sop1(SOP1_OP_MOV_B64, 32, 4));
    words.push(sop1(SOP1_OP_MOV_B64, 34, 6));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 0));
    words.extend_from_slice(&mimg_sample(0xF, 1, 4, 0, 24, 32));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], false));
    words.extend_from_slice(&exp_mrt(1, [4, 5, 6, 7], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("x8 sampler heap fetch + s_mov_b64 copy must lift");
    };
    let heap_samples: Vec<_> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|i| {
            matches!(
                i.op,
                IrOp::ImageSample {
                    sampler: SamplerRef::Heap {
                        uniformity: IndexUniformity::DrawUniform,
                        ..
                    },
                    ..
                }
            )
        })
        .collect();
    assert_eq!(heap_samples.len(), 2);
}

#[test]
fn classifies_vcc_divergent_diamond_phi_sampler_heap_index_as_non_uniform() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    words.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    words.push(vopc(VOPC_OP_CMP_EQ_U32, 0x80, 0));
    words.push(sopp(SOPP_OP_CBRANCH_VCCZ, 3));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x00));
    words.push(sopp(SOPP_OP_BRANCH, 2));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("vcc-divergent phi sampler heap shader must lift");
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
                        uniformity: IndexUniformity::NonUniform,
                        ..
                    },
                    ..
                }
            ))
    );
}

#[test]
fn rejects_non_zero_heap_high_sgpr_bad_width_negative_null_offset_and_srsrc_overlap() {
    let (user_sgprs, layout) = sampler_heap_user_layout();

    let mut bad_hi = vec![sop1(SOP1_OP_MOV_B32, 16, 11), sop1(SOP1_OP_MOV_B32, 17, 9)];
    bad_hi.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    bad_hi.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    bad_hi.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    bad_hi.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    bad_hi.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&bad_hi, user_sgprs, layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { .. },
            ..
        })
    ));

    let mut bad_width = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    bad_width.extend_from_slice(&smem_soff(0x00, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    bad_width.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&bad_width, user_sgprs, layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { .. },
            ..
        })
    ));

    let neg16_21bit = u32::from_ne_bytes((-16i32).to_ne_bytes()) & 0x001F_FFFF;
    let mut neg_off = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    neg_off.extend_from_slice(&smem(0x03, 20, 8, 0x20));
    neg_off.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, neg16_21bit));
    neg_off.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 0));
    neg_off.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    neg_off.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&neg_off, user_sgprs, layout.clone(), None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::InvalidSamplerHeapOffset { offset: -16 },
            ..
        })
    ));

    let mut partial_srsrc = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    partial_srsrc.extend_from_slice(&smem_soff(0x02, 24, 16, SMEM_SOFFSET_NULL, 0x10));
    partial_srsrc.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 20, 24));
    partial_srsrc.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    partial_srsrc.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_fragment(&partial_srsrc, user_sgprs, layout, None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { .. },
            ..
        })
    ));
}

#[test]
fn meet_origin_is_commutative_associative_and_idempotent() {
    use std::collections::BTreeSet;
    let samples = [
        SgprOrigin::Const(0),
        SgprOrigin::Const(7),
        SgprOrigin::UserBase(UserSgprContent::SamplerHeapBase),
        SgprOrigin::UserBase(UserSgprContent::DescriptorTable {
            parameter: 0,
            max_dword_offset: 8,
        }),
        SgprOrigin::RootDescriptorLo { parameter: 1 },
        SgprOrigin::RootDescriptorHi { parameter: 1 },
        SgprOrigin::TableFetch {
            parameter: 0,
            slot: 1,
        },
        SgprOrigin::TableFetch {
            parameter: 0,
            slot: 2,
        },
        SgprOrigin::TableSet {
            entries: BTreeSet::from([(0, 1), (0, 3)]),
            has_unknown: false,
        },
        SgprOrigin::TableSet {
            entries: BTreeSet::from([(0, 1)]),
            has_unknown: true,
        },
        SgprOrigin::HeapFetch {
            heap: DescriptorHeapKind::Sampler,
            lane: 0,
        },
        SgprOrigin::Unknown,
        SgprOrigin::Conflict(ConflictSources::CONST),
        SgprOrigin::Conflict(ConflictSources::SAMPLER_HEAP_BASE.union(ConflictSources::UNKNOWN)),
    ];
    for a in &samples {
        assert_eq!(meet_origin(a, a), *a);
        for b in &samples {
            assert_eq!(meet_origin(a, b), meet_origin(b, a));
            for c in &samples {
                assert_eq!(
                    meet_origin(&meet_origin(a, b), c),
                    meet_origin(a, &meet_origin(b, c))
                );
            }
        }
    }
}

fn make_exec_frame(
    v4: SgprOrigin,
    exec_may_be_zero: bool,
    covers_live_mask: bool,
    enclosing: &[u8],
) -> ExecFrame {
    ExecFrame {
        inactive_vgprs: ActiveVgprs::Active(BTreeMap::from([(4, v4)])),
        exec_may_be_zero,
        covers_live_mask,
        enclosing: enclosing.iter().copied().collect(),
    }
}

fn make_live_mask(subset_of_exec: bool, scc_is_nonzero: bool, wqm: &[u8]) -> LiveMask {
    LiveMask {
        reg: 92,
        nonzero: true,
        subset_of_exec,
        scc_is_nonzero,
        wqm_regs: wqm.iter().copied().collect(),
    }
}

fn empty_fragment_container() -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        bytecode: Vec::new(),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 0,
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
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0; 32],
    }
}

#[test]
fn descriptor_flow_state_meet_is_commutative_associative_and_idempotent() {
    let base_sgprs = build_entry_state(&empty_fragment_container());
    let const_vgprs = BTreeSet::from([5u8]);
    let h0 = SgprOrigin::HeapFetch {
        heap: DescriptorHeapKind::Sampler,
        lane: 0,
    };
    let t1 = SgprOrigin::TableFetch {
        parameter: 0,
        slot: 1,
    };
    let t2 = SgprOrigin::TableFetch {
        parameter: 0,
        slot: 2,
    };
    let samples = [
        DescriptorFlowState::from_sgprs(base_sgprs.clone()),
        DescriptorFlowState {
            sgprs: Arc::new(base_sgprs.clone()),
            exec: ExecVgprState {
                active: ActiveVgprs::Active(BTreeMap::from([
                    (4, h0.clone()),
                    (5, SgprOrigin::Const(0)),
                ])),
                saved: BTreeMap::from([(40, make_exec_frame(t1.clone(), false, true, &[]))]),
                top_save: Some(40),
                untracked: ActiveVgprs::Empty,
                has_entry_inactive_lanes: false,
                exec_may_be_zero: false,
                live_mask: Some(make_live_mask(true, false, &[1, 2])),
            },
            spill_lanes: BTreeMap::from([((31, 0), SgprOrigin::Const(0))]),
        },
        DescriptorFlowState {
            sgprs: Arc::new(base_sgprs.clone()),
            exec: ExecVgprState {
                active: ActiveVgprs::Empty,
                saved: BTreeMap::from([
                    (40, make_exec_frame(h0.clone(), true, true, &[])),
                    (42, make_exec_frame(t2.clone(), false, false, &[40])),
                ]),
                top_save: Some(42),
                untracked: ActiveVgprs::Empty,
                has_entry_inactive_lanes: true,
                exec_may_be_zero: true,
                live_mask: Some(make_live_mask(false, true, &[2, 3])),
            },
            spill_lanes: BTreeMap::from([((31, 0), h0.clone())]),
        },
        DescriptorFlowState {
            sgprs: Arc::new(base_sgprs),
            exec: ExecVgprState {
                active: ActiveVgprs::Active(BTreeMap::from([(4, t2)])),
                saved: BTreeMap::from([
                    (28, make_exec_frame(t1.clone(), false, false, &[])),
                    (40, make_exec_frame(t1, false, false, &[28])),
                ]),
                top_save: Some(40),
                untracked: ActiveVgprs::Active(BTreeMap::from([(4, h0)])),
                has_entry_inactive_lanes: false,
                exec_may_be_zero: false,
                live_mask: None,
            },
            spill_lanes: BTreeMap::from([((31, 1), SgprOrigin::Const(7))]),
        },
    ];
    for a in &samples {
        assert_eq!(meet_descriptor_flow_states(a, a, &const_vgprs), *a);
        for b in &samples {
            assert_eq!(
                meet_descriptor_flow_states(a, b, &const_vgprs),
                meet_descriptor_flow_states(b, a, &const_vgprs)
            );
            for c in &samples {
                assert_eq!(
                    meet_descriptor_flow_states(
                        &meet_descriptor_flow_states(a, b, &const_vgprs),
                        c,
                        &const_vgprs,
                    ),
                    meet_descriptor_flow_states(
                        a,
                        &meet_descriptor_flow_states(b, c, &const_vgprs),
                        &const_vgprs,
                    )
                );
            }
        }
    }
}
