// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IndexUniformity, IrErrorKind, IrOp, IsaLifterSlot, MeshContract,
    MeshOutputTopology, RegisterContract, SamplerRef, ShaderError, ShaderStage, UserSgprContent,
    UserSgprLayout, UserSgprSlot, WaveSize,
};

use crate::descriptor_flow::DescriptorHeapKind;
use crate::descriptor_flow_lattice::{SgprOrigin, build_entry_state};
use crate::descriptor_flow_vgpr::{DescriptorFlowState, meet_descriptor_flow_states};
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32,
    SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_EXECNZ,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP_MOV_B32, VOP3_READLANE_B32,
    VOP3_WRITELANE_B32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, smem, sop1, sopp, words_to_bytes};
use crate::tests_sampler_heap::{
    sampler_heap_user_layout, smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr,
    v_readfirstlane_b32,
};

const SOPC_OP_CMP_EQ_U32: u8 = 0x06;
const VOPC_OP_CMP_EQ_U64: u8 = 0xE2;
const SOP2_OP_XOR_B32: u8 = 0x12;

fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, neg_bits: u8) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(neg_bits & 7) << 29)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn v_writelane_b32(vdst: u8, src0: u16, lane: u8) -> [u32; 2] {
    vop3(VOP3_WRITELANE_B32, vdst, src0, 0x80 + u16::from(lane), 0, 0)
}

fn v_readlane_b32(sdst: u8, vsrc: u8, lane: u8) -> [u32; 2] {
    vop3(
        VOP3_READLANE_B32,
        sdst & 0x7F,
        0x100 | u16::from(vsrc),
        0x80 + u16::from(lane),
        0,
        0,
    )
}

fn v_add_nc_u32_imm(vdst: u8, vsrc1: u8, imm: u8) -> u32 {
    let op = u32::from(VOP_ADD_NC_U32 - 0x100);
    (op << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(0x80 + imm)
}

fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn smem_cache(op: u8) -> [u32; 2] {
    [(0x3Du32 << 26) | (u32::from(op) << 18), 0]
}

fn mubuf_cache(op: u8) -> [u32; 2] {
    [(0x38u32 << 26) | (u32::from(op & 0x7F) << 18), 0]
}

fn flat_load_dword_zero_saddr(vdst: u8, vaddr: u8) -> [u32; 2] {
    let w0 = (0x37u32 << 26) | (0x0Cu32 << 18);
    let w1 = (u32::from(vdst) << 24) | u32::from(vaddr);
    [w0, w1]
}

fn has_heap_sample(
    module: &uvr_shader_core::IrModule,
    uniformity: Option<IndexUniformity>,
) -> bool {
    module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|i| match i.op {
            IrOp::ImageSample {
                sampler: SamplerRef::Heap { uniformity: u, .. },
                ..
            } => uniformity.is_none_or(|want| u == want),
            _ => false,
        })
}

#[test]
fn lifts_cselect_and_cmov_between_sampler_heap_handles() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut cselect_words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80),
    ];
    cselect_words.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    cselect_words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    cselect_words.extend_from_slice(&smem_soff(0x02, 4, 16, SMEM_SOFFSET_NULL, 0x20));
    cselect_words.push(sop2(SOP2_OP_CSELECT_B64, 32, 0, 4));
    cselect_words.push(sop2(SOP2_OP_CSELECT_B32, 34, 2, 6));
    cselect_words.push(sop2(SOP2_OP_CSELECT_B32, 35, 3, 7));
    cselect_words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    cselect_words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    cselect_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&cselect_words, user_sgprs, layout.clone(), None) else {
        panic!("cselect between sampler heap handles must lift");
    };
    assert!(has_heap_sample(&module, Some(IndexUniformity::DrawUniform)));

    let mut cmov_words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80),
    ];
    cmov_words.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    cmov_words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    cmov_words.extend_from_slice(&smem_soff(0x02, 4, 16, SMEM_SOFFSET_NULL, 0x20));
    cmov_words.push(sop1(SOP1_OP_CMOV_B64, 0, 4));
    cmov_words.push(sop1(SOP1_OP_CMOV_B32, 2, 6));
    cmov_words.push(sop1(SOP1_OP_CMOV_B32, 3, 7));
    cmov_words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 0));
    cmov_words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    cmov_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(cmov_mod) = try_lift_fragment(&cmov_words, user_sgprs, layout, None) else {
        panic!("cmov between sampler heap handles must lift");
    };
    assert!(has_heap_sample(&cmov_mod, None));
}

#[test]
fn lifts_vgpr_spilled_sampler_heap_handle_in_fragment_and_mesh_stages() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    words.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x30));
    words.extend_from_slice(&v_writelane_b32(31, 9, 0));
    for lane in 0..4u8 {
        words.extend_from_slice(&v_writelane_b32(31, u16::from(lane), lane + 4));
    }
    words.push(sop1(SOP1_OP_MOV_B32, 0, 0x81));
    words.push(sop1(SOP1_OP_MOV_B32, 1, 0x82));
    words.push(sop2(SOP2_OP_ADD_U32, 2, 0, 1));
    for lane in 0..4u8 {
        words.extend_from_slice(&v_readlane_b32(32 + lane, 31, lane + 4));
    }
    words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    words.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(module) = try_lift_fragment(&words, user_sgprs, layout, None) else {
        panic!("vgpr-spilled sampler heap handle must lift in fragment stage");
    };
    assert!(has_heap_sample(&module, None));

    let mut mesh_words = vec![
        sop1(SOP1_OP_MOV_B32, 16, 10),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    mesh_words.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    mesh_words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    for lane in 0..4u8 {
        mesh_words.extend_from_slice(&v_writelane_b32(20, u16::from(lane), lane));
    }
    mesh_words.push(sop1(SOP1_OP_MOV_B32, 0, 0x81));
    for lane in 0..4u8 {
        mesh_words.extend_from_slice(&v_readlane_b32(32 + lane, 20, lane));
    }
    mesh_words.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    mesh_words.extend_from_slice(&exp_mrt(12, [0, 1, 2, 3], true));
    mesh_words.push(sopp(SOPP_OP_ENDPGM, 0));

    let mesh_container = DecodedContainer {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        bytecode: words_to_bytes(&mesh_words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 11,
            input_vgpr_count: 6,
            wave_size: WaveSize::Wave32,
            workgroup_size: [32, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: Some(MeshContract {
                threads: 32,
                max_vertices: 32,
                max_primitives: 16,
                topology: MeshOutputTopology::Triangles,
                lds_bytes: 0,
                mesh_stride: 32,
                outputs: Vec::new(),
            }),
        },
        user_sgpr_layout: UserSgprLayout {
            slots: vec![
                UserSgprSlot {
                    first_sgpr: 8,
                    content: UserSgprContent::DescriptorTable {
                        parameter: 0,
                        max_dword_offset: 8,
                    },
                },
                UserSgprSlot {
                    first_sgpr: 10,
                    content: UserSgprContent::SamplerHeapBase,
                },
            ],
            spilled_slots: Vec::new(),
        },
        content_digest: [0x66; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("lifter must register");
    };
    let Ok(mesh_mod) = lifter.lift(&mesh_container, None) else {
        panic!("vgpr-spilled sampler heap handle must lift in mesh stage");
    };
    assert!(has_heap_sample(&mesh_mod, None));
}

#[test]
fn lifts_waterfall_vgpr_sampler_handle_and_ignores_cache_and_flat_saddr_false_positives() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut waterfall = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
        sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80),
    ];
    waterfall.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    waterfall.push(sopp(SOPP_OP_CBRANCH_SCC0, 7));
    waterfall.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    for i in 0..4u8 {
        waterfall.push(v_mov_b32_sgpr(10 + i, i));
    }
    waterfall.push(sopp(SOPP_OP_BRANCH, 6));
    waterfall.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x20));
    for i in 0..4u8 {
        waterfall.push(v_mov_b32_sgpr(10 + i, i));
    }
    let loop_start = waterfall.len();
    for i in 0..4u8 {
        waterfall.push(v_readfirstlane_b32(32 + i, 10 + i));
    }
    waterfall.push(vopc(VOPC_OP_CMP_EQ_U64, 32, 10));
    waterfall.push(sop1(SOP1_OP_AND_SAVEEXEC_B32, 40, 0x6A));
    waterfall.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 32));
    waterfall.push(sop2(SOP2_OP_XOR_B32, 0x7E, 0x7E, 40));
    let Ok(back_delta) = i16::try_from(
        isize::try_from(loop_start).unwrap_or(0)
            - isize::try_from(waterfall.len() + 1).unwrap_or(0),
    ) else {
        panic!("loop delta must fit in i16");
    };
    waterfall.push(sopp(SOPP_OP_CBRANCH_EXECNZ, back_delta));
    waterfall.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    waterfall.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(wf_mod) = try_lift_fragment(&waterfall, user_sgprs, layout.clone(), None) else {
        panic!("waterfall VGPR sampler handle loop must lift");
    };
    assert!(has_heap_sample(&wf_mod, Some(IndexUniformity::NonUniform)));

    let mut cache_and_flat = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    cache_and_flat.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    cache_and_flat.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    cache_and_flat.extend_from_slice(&smem_cache(0x1F));
    cache_and_flat.extend_from_slice(&smem_cache(0x20));
    cache_and_flat.extend_from_slice(&mubuf_cache(0x71));
    cache_and_flat.extend_from_slice(&mubuf_cache(0x72));
    cache_and_flat.extend_from_slice(&flat_load_dword_zero_saddr(8, 0));
    cache_and_flat.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, 0));
    cache_and_flat.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
    cache_and_flat.push(sopp(SOPP_OP_ENDPGM, 0));

    let Ok(cf_mod) = try_lift_fragment(&cache_and_flat, user_sgprs, layout, None) else {
        panic!("cache ops and flat loads with live s0 sampler handle must lift");
    };
    assert!(has_heap_sample(&cf_mod, None));
}

fn sampler_fetch_shader(tail: &[u32]) -> Vec<u32> {
    let mut w = vec![
        sop1(SOP1_OP_MOV_B32, 16, 11),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    w.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    w.extend_from_slice(tail);
    w.push(sopp(SOPP_OP_ENDPGM, 0));
    w
}

#[test]
fn still_rejects_arithmetic_export_mixed_select_and_modified_reads_of_sampler_handles() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let exp4 = exp_mrt(0, [4, 4, 4, 4], true);
    let exp5 = exp_mrt(0, [5, 5, 5, 5], true);
    let wl = v_writelane_b32(31, 0, 2);
    let rl = v_readlane_b32(20, 31, 2);
    let neg_mov = vop3(VOP_MOV_B32, 4, 0, 0, 0, 1);
    let cases: [(&str, Vec<u32>); 7] = [
        (
            "vgpr_export",
            sampler_fetch_shader(&[v_mov_b32_sgpr(4, 0), exp4[0], exp4[1]]),
        ),
        (
            "vgpr_arith",
            sampler_fetch_shader(&[
                v_mov_b32_sgpr(4, 0),
                v_add_nc_u32_imm(5, 4, 1),
                exp5[0],
                exp5[1],
            ]),
        ),
        (
            "spill_vgpr_arith",
            sampler_fetch_shader(&[wl[0], wl[1], v_add_nc_u32_imm(5, 31, 1), exp5[0], exp5[1]]),
        ),
        (
            "spill_reload_arith",
            sampler_fetch_shader(&[
                wl[0],
                wl[1],
                rl[0],
                rl[1],
                sop2(SOP2_OP_ADD_U32, 21, 20, 0x81),
            ]),
        ),
        (
            "mixed_cselect",
            sampler_fetch_shader(&[sop2(SOP2_OP_CSELECT_B32, 20, 0, 0x80)]),
        ),
        (
            "cmp_against_const",
            sampler_fetch_shader(&[sopc(SOPC_OP_CMP_EQ_U32, 0, 0x80)]),
        ),
        (
            "v_mov_with_neg_modifier",
            sampler_fetch_shader(&[neg_mov[0], neg_mov[1]]),
        ),
    ];
    for (name, words) in cases {
        assert!(
            matches!(
                try_lift_fragment(&words, user_sgprs, layout.clone(), None),
                Err(ShaderError::InvalidIr {
                    reason: IrErrorKind::ScalarReadOfDescriptorHandle,
                    ..
                })
            ),
            "case {name} must fail with ScalarReadOfDescriptorHandle"
        );
    }
}

#[test]
fn descriptor_flow_state_meet_is_commutative_associative_and_idempotent() {
    let empty_container = DecodedContainer {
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
        },
        user_sgpr_layout: UserSgprLayout::default(),
        content_digest: [0; 32],
    };
    let base_sgprs = build_entry_state(&empty_container);
    let samples = [
        DescriptorFlowState::from_sgprs(base_sgprs.clone()),
        DescriptorFlowState {
            sgprs: base_sgprs.clone(),
            vgprs: BTreeMap::from([(
                4,
                SgprOrigin::HeapFetch {
                    heap: DescriptorHeapKind::Sampler,
                    lane: 0,
                },
            )]),
            spill_lanes: BTreeMap::from([((31, 0), SgprOrigin::Const(0))]),
        },
        DescriptorFlowState {
            sgprs: base_sgprs.clone(),
            vgprs: BTreeMap::from([(
                4,
                SgprOrigin::TableFetch {
                    parameter: 0,
                    slot: 1,
                },
            )]),
            spill_lanes: BTreeMap::from([(
                (31, 0),
                SgprOrigin::HeapFetch {
                    heap: DescriptorHeapKind::Sampler,
                    lane: 0,
                },
            )]),
        },
        DescriptorFlowState {
            sgprs: base_sgprs,
            vgprs: BTreeMap::from([(
                4,
                SgprOrigin::TableFetch {
                    parameter: 0,
                    slot: 2,
                },
            )]),
            spill_lanes: BTreeMap::from([((31, 1), SgprOrigin::Const(7))]),
        },
    ];
    for a in &samples {
        assert_eq!(meet_descriptor_flow_states(a, a), *a);
        for b in &samples {
            assert_eq!(
                meet_descriptor_flow_states(a, b),
                meet_descriptor_flow_states(b, a)
            );
            for c in &samples {
                assert_eq!(
                    meet_descriptor_flow_states(&meet_descriptor_flow_states(a, b), c),
                    meet_descriptor_flow_states(a, &meet_descriptor_flow_states(b, c))
                );
            }
        }
    }
}
