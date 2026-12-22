// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IndexUniformity, IrErrorKind, IrOp, IsaLifterSlot, MeshContract,
    MeshOutputTopology, RegisterContract, SamplerRef, ShaderError, ShaderStage, UserSgprContent,
    UserSgprLayout, UserSgprSlot, WaveSize,
};

use crate::lift_ds_sub_dword::FLAT_OP_LOAD_SHORT_D16_HI;
use crate::opcodes::{
    MUBUF_OP_GL0_INV, MUBUF_OP_GL1_INV, SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_CMOV_B32,
    SOP1_OP_CMOV_B64, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64,
    SOPC_OP_CMP_EQ_U32, SOPC_OP_CMP_EQ_U64, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_EXECNZ,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP_MOV_B32, VOP3_INTERP_P2_F16,
    VOP3_MIN3_F16, VOP3_READLANE_B32, VOP3_WRITELANE_B32, VOP3P_FMA_MIXHI_F16,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;
use crate::tests_inline_samplers::{exp_mrt, mimg_sample, smem, sop1, sopp, words_to_bytes};
use crate::tests_sampler_heap::{
    sampler_heap_user_layout, smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr,
    v_readfirstlane_b32,
};

const VOPC_OP_CMP_EQ_U32: u8 = 0xC2;
const VOPC_OP_CMP_LT_U64: u8 = 0xE1;
const VOPC_OP_CMP_EQ_U64: u8 = 0xE2;
const SOP2_OP_XOR_B32: u8 = 0x12;

fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, opsel: u8, neg_bits: u8) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(opsel & 0xF) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(neg_bits & 7) << 29)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn v_writelane_b32(vdst: u8, src0: u16, lane_src1: u16) -> [u32; 2] {
    vop3(VOP3_WRITELANE_B32, vdst, src0, lane_src1, 0, 0, 0)
}

fn v_readlane_b32(sdst: u8, vsrc: u8, lane: u8) -> [u32; 2] {
    vop3(
        VOP3_READLANE_B32,
        sdst & 0x7F,
        0x100 | u16::from(vsrc),
        0x80 + u16::from(lane),
        0,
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

fn mubuf_load(op: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (u32::from(op & 0x7F) << 18);
    let w1 = (0x80u32 << 24) | (u32::from(srsrc >> 2) << 16) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn flat_load_dword_zero_saddr(vdst: u8, vaddr: u8) -> [u32; 2] {
    let w0 = (0x37u32 << 26) | (0x0Cu32 << 18);
    let w1 = (u32::from(vdst) << 24) | u32::from(vaddr);
    [w0, w1]
}

fn v_mov_sdwa_preserve_word0(vdst: u8, vsrc: u8) -> [u32; 2] {
    let w0 = 0x7E00_02F9u32 | (u32::from(vdst) << 17);
    let w1 = (6u32 << 16) | (2u32 << 11) | (4u32 << 8) | u32::from(vsrc);
    [w0, w1]
}

fn vop3p_fma_mixhi_f16(vdst: u8, vsrc0: u8, vsrc1: u8, vsrc2: u8) -> [u32; 2] {
    let w0 = (0x33u32 << 26) | (u32::from(VOP3P_FMA_MIXHI_F16) << 16) | u32::from(vdst);
    let w1 = ((0x100 | u32::from(vsrc2)) << 18)
        | ((0x100 | u32::from(vsrc1)) << 9)
        | (0x100 | u32::from(vsrc0));
    [w0, w1]
}

fn vintrp_p2_f16_hi(vdst: u8) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (u32::from(VOP3_INTERP_P2_F16) << 16) | (1 << 14) | u32::from(vdst);
    [w0, 0]
}

fn exp_compr_mrt0(en: u8, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26) | (1 << 11) | (1 << 10) | u32::from(en & 0xF);
    [w0, u32::from_le_bytes(vsrc)]
}

fn mimg_sample_d16(vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let [w0, w1] = mimg_sample(0xF, 1, vdata, vaddr, srsrc, ssamp);
    [w0, w1 | (1 << 31)]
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

fn sampler_preamble(base_sgpr: u8) -> Vec<u32> {
    let mut w = vec![
        sop1(SOP1_OP_MOV_B32, 16, base_sgpr),
        sop1(SOP1_OP_MOV_B32, 17, 0x80),
    ];
    w.extend_from_slice(&smem(0x03, 24, 8, 0x20));
    w
}

#[test]
fn lifts_cselect_and_cmov_between_sampler_heap_handles() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    for (name, sel_ops, ssamp, want_u) in [
        (
            "cselect",
            [
                sop2(SOP2_OP_CSELECT_B64, 32, 0, 4),
                sop2(SOP2_OP_CSELECT_B32, 34, 2, 6),
                sop2(SOP2_OP_CSELECT_B32, 35, 3, 7),
            ],
            32u8,
            Some(IndexUniformity::DrawUniform),
        ),
        (
            "cmov",
            [
                sop1(SOP1_OP_CMOV_B64, 0, 4),
                sop1(SOP1_OP_CMOV_B32, 2, 6),
                sop1(SOP1_OP_CMOV_B32, 3, 7),
            ],
            0u8,
            None,
        ),
    ] {
        let mut w = sampler_preamble(11);
        w.push(sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80));
        w.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
        w.extend_from_slice(&smem_soff(0x02, 4, 16, SMEM_SOFFSET_NULL, 0x20));
        w.extend_from_slice(&sel_ops);
        w.extend_from_slice(&mimg_sample(0xF, 1, 0, 0, 24, ssamp));
        w.extend_from_slice(&exp_mrt(0, [0, 1, 2, 3], true));
        w.push(sopp(SOPP_OP_ENDPGM, 0));
        let Ok(module) = try_lift_fragment(&w, user_sgprs, layout.clone(), None) else {
            panic!("{name} between sampler heap handles must lift");
        };
        assert!(has_heap_sample(&module, want_u));
    }
}

#[test]
fn lifts_vgpr_spilled_sampler_heap_handle_in_fragment_and_mesh_stages() {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    let mut words = sampler_preamble(11);
    words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x30));
    words.extend_from_slice(&v_writelane_b32(31, 9, 0x80));
    for lane in 0..4u8 {
        words.extend_from_slice(&v_writelane_b32(
            31,
            u16::from(lane),
            0x84 + u16::from(lane),
        ));
    }
    words.extend_from_slice(&[
        sop1(SOP1_OP_MOV_B32, 0, 0x81),
        sop1(SOP1_OP_MOV_B32, 1, 0x82),
        sop2(SOP2_OP_ADD_U32, 2, 0, 1),
    ]);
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

    let mut mesh_words = sampler_preamble(10);
    mesh_words.extend_from_slice(&smem_soff(0x02, 0, 16, SMEM_SOFFSET_NULL, 0x10));
    for lane in 0..4u8 {
        mesh_words.extend_from_slice(&v_writelane_b32(
            20,
            u16::from(lane),
            0x80 + u16::from(lane),
        ));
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
            ps_stage: None,
            vs_stage: None,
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
    let mut waterfall = sampler_preamble(11);
    waterfall.extend_from_slice(&[
        sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80),
        sopp(SOPP_OP_CBRANCH_SCC0, 7),
    ]);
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
    cache_and_flat.extend_from_slice(&mubuf_load(MUBUF_OP_GL0_INV, 0, 0));
    cache_and_flat.extend_from_slice(&mubuf_load(MUBUF_OP_GL1_INV, 0, 0));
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
    w.extend_from_slice(&smem_soff(0x02, 4, 16, SMEM_SOFFSET_NULL, 0x20));
    w.extend_from_slice(tail);
    w.push(sopp(SOPP_OP_ENDPGM, 0));
    w
}

fn assert_rejects_handle_reads(cases: &[(&str, &[u32])]) {
    let (user_sgprs, layout) = sampler_heap_user_layout();
    for &(name, tail) in cases {
        let words = sampler_fetch_shader(tail);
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
fn rejects_unsafe_scalar_vgpr_spill_and_conflict_reads_of_sampler_handles() {
    let exp4 = exp_mrt(0, [4, 4, 4, 4], true);
    let exp5 = exp_mrt(0, [5, 5, 5, 5], true);
    let wl = v_writelane_b32(31, 0, 0x82);
    let dyn_wl = v_writelane_b32(31, 9, 10);
    let whole_wl = v_writelane_b32(4, 9, 0x80);
    let rl = v_readlane_b32(20, 31, 2);
    let neg_mov = vop3(VOP_MOV_B32, 4, 0, 0, 0, 0, 1);
    let mv4 = v_mov_b32_sgpr(4, 0);
    let add54 = v_add_nc_u32_imm(5, 4, 1);
    assert_rejects_handle_reads(&[
        ("vgpr_export", &[mv4, exp4[0], exp4[1]]),
        ("vgpr_arith", &[mv4, add54, exp5[0], exp5[1]]),
        (
            "spill_vgpr_arith",
            &[wl[0], wl[1], v_add_nc_u32_imm(5, 31, 1), exp5[0], exp5[1]],
        ),
        (
            "spill_reload_arith",
            &[
                wl[0],
                wl[1],
                rl[0],
                rl[1],
                sop2(SOP2_OP_ADD_U32, 21, 20, 0x81),
            ],
        ),
        ("mixed_cselect", &[sop2(SOP2_OP_CSELECT_B32, 20, 0, 0x80)]),
        ("cmp_against_const", &[sopc(SOPC_OP_CMP_EQ_U32, 0, 0x80)]),
        ("v_mov_with_neg_modifier", &[neg_mov[0], neg_mov[1]]),
        (
            "branch_merged_conflict_launder",
            &[
                sopc(SOPC_OP_CMP_EQ_U32, 9, 0x80),
                sopp(SOPP_OP_CBRANCH_SCC0, 1),
                sop1(SOP1_OP_MOV_B32, 0, 9),
                sop2(SOP2_OP_ADD_U32, 20, 0, 0x81),
            ],
        ),
        (
            "writelane_on_whole_vgpr_handle",
            &[mv4, whole_wl[0], whole_wl[1], add54],
        ),
        (
            "dynamic_lane_writelane_on_spill",
            &[wl[0], wl[1], dyn_wl[0], dyn_wl[1]],
        ),
    ]);
}

#[test]
fn rejects_exec_partial_write_width_and_lane_compare_bypasses() {
    let sdwa_pres = v_mov_sdwa_preserve_word0(4, 1);
    let opsel_hi = vop3(VOP3_MIN3_F16, 4, 0x101, 0x102, 0x103, 0x8, 0);
    let d16_buf = mubuf_load(FLAT_OP_LOAD_SHORT_D16_HI, 4, 8);
    let vintrp_hi = vintrp_p2_f16_hi(4);
    let mix_hi = vop3p_fma_mixhi_f16(4, 1, 2, 3);
    let compr_exp = exp_compr_mrt0(0b0100, [0, 4, 0, 0]);
    let mimg_d16 = mimg_sample_d16(4, 0, 24, 0);
    let tex_load = smem(0x03, 24, 8, 0x20);
    let mv4 = v_mov_b32_sgpr(4, 0);
    let add54 = v_add_nc_u32_imm(5, 4, 1);
    assert_rejects_handle_reads(&[
        (
            "exec_masked_overwrite",
            &[
                mv4,
                sop1(SOP1_OP_AND_SAVEEXEC_B32, 40, 0x6A),
                v_mov_b32_sgpr(4, 0x80),
                sop1(SOP1_OP_MOV_B32, 0x7E, 0xC1),
                add54,
            ],
        ),
        (
            "sdwa_preserve_overwrite",
            &[mv4, sdwa_pres[0], sdwa_pres[1]],
        ),
        ("vop3_opsel_hi_overwrite", &[mv4, opsel_hi[0], opsel_hi[1]]),
        (
            "d16_mubuf_partial_overwrite",
            &[mv4, d16_buf[0], d16_buf[1]],
        ),
        (
            "vintrp_f16_hi_partial_overwrite",
            &[mv4, vintrp_hi[0], vintrp_hi[1]],
        ),
        (
            "vop3p_fma_mixhi_partial_overwrite",
            &[mv4, mix_hi[0], mix_hi[1]],
        ),
        (
            "compressed_exp_pair1_read",
            &[mv4, compr_exp[0], compr_exp[1]],
        ),
        (
            "sgpr_64bit_high_half_read",
            &[
                sop1(SOP1_OP_MOV_B32, 2, 0x80),
                vopc(VOPC_OP_CMP_LT_U64, 2, 0),
            ],
        ),
        ("scalar_lane2_3_cmp64", &[sopc(SOPC_OP_CMP_EQ_U64, 2, 6)]),
        ("scalar_lane2_cmp32", &[sopc(SOPC_OP_CMP_EQ_U32, 2, 6)]),
        (
            "vgpr_lane2_cmp32",
            &[v_mov_b32_sgpr(12, 6), vopc(VOPC_OP_CMP_EQ_U32, 2, 12)],
        ),
        (
            "vgpr_lane2_3_cmp64",
            &[
                v_mov_b32_sgpr(12, 6),
                v_mov_b32_sgpr(13, 7),
                vopc(VOPC_OP_CMP_EQ_U64, 2, 12),
            ],
        ),
        (
            "d16_mimg_does_not_clear_vdata_plus_2",
            &[
                tex_load[0],
                tex_load[1],
                v_mov_b32_sgpr(6, 0),
                mimg_d16[0],
                mimg_d16[1],
                v_add_nc_u32_imm(7, 6, 1),
            ],
        ),
    ]);
}
