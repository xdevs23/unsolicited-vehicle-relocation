// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    DecodedContainer, IsaLifterSlot, OptimizationProfile, RegisterContract, ShaderStage,
    SpirvEmitterSlot, UserSgprLayout, WaveSize, optimize_module, verify_module,
};

use crate::tests_spirv_support::{
    SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_EXECZ, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP,
    default_target, mubuf_store_dword, sop1, sopp, validate_spirv, words_to_bytes,
};

const SRC_VCC_LO: u8 = 106;
const SRC_EXEC_LO: u8 = 126;
const SRC_INLINE_1: u8 = 129;
const SPIRV_OP_SELECTION_MERGE: u32 = 247;

fn vop2_add_nc_u32(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (0x25u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn compute_container(words: &[u32]) -> DecodedContainer {
    DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 0,
            input_vgpr_count: 1,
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
        content_digest: [0u8; 32],
    }
}

fn count_selection_merges(spv_words: &[u32]) -> usize {
    assert!(spv_words.len() >= 5);
    let mut idx = 5;
    let mut count = 0;
    while idx < spv_words.len() {
        let word = spv_words[idx];
        let Ok(len) = usize::try_from(word >> 16) else {
            panic!("SPIR-V instruction word count must fit in usize");
        };
        assert!(len >= 1 && idx + len <= spv_words.len());
        if (word & 0xFFFF) == SPIRV_OP_SELECTION_MERGE {
            count += 1;
        }
        idx += len;
    }
    count
}

fn lift_emit_validated(words: &[u32]) -> Vec<u32> {
    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("ISA lifter must be registered in shader registry");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("SPIR-V emitter must be registered in shader registry");
    };
    let container = compute_container(words);
    let module = match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("GFX10 shader must lift to structured IR: {err}"),
    };
    let spv = match emitter.emit(&module, &default_target()) {
        Ok(spv) => spv,
        Err(err) => panic!("structured IR must emit valid SPIR-V: {err}"),
    };
    validate_spirv(&spv.words);
    spv.words
}

fn lift_emit_and_validate(words: &[u32]) {
    assert!(lift_emit_validated(words).len() >= 5);
}

#[test]
fn validates_spirv_for_two_entry_and_three_entry_irreducible_cycles() {
    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_CBRANCH_SCC1, -4),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_CBRANCH_SCC1, -3),
        sopp(SOPP_OP_CBRANCH_SCC0, -3),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
}

#[test]
fn validates_spirv_for_shared_tails_and_multi_exit_or_multi_level_loops() {
    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_ENDPGM, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 4),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_CBRANCH_SCC0, -2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -5),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
}

#[test]
fn validates_spirv_for_zero_exit_loops_with_interior_selections() {
    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_BRANCH, -6),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -5),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 6),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_BRANCH, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, -1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
}

#[test]
fn validates_spirv_for_multiple_disjoint_shared_tail_regions() {
    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_BRANCH, 4),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 3),
        sopp(SOPP_OP_BRANCH, 4),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
}

#[test]
fn validates_spirv_for_four_exit_overlapping_shared_tail_dag() {
    lift_emit_and_validate(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 7),
        sopp(SOPP_OP_BRANCH, 7),
        sopp(SOPP_OP_CBRANCH_SCC0, 7),
        sopp(SOPP_OP_BRANCH, 7),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_BRANCH, 3),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
}

#[test]
fn validates_spirv_for_nested_multi_exit_loops_and_in_loop_join_breaks() {
    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 6),
        sopp(SOPP_OP_CBRANCH_SCC1, 5),
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, -3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, -6),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 4),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 7),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_BRANCH, 1),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -8),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 6),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 1),
        sopp(SOPP_OP_BRANCH, 3),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, -7),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);

    lift_emit_and_validate(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 8),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_BRANCH, 4),
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, -2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -9),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
}

#[test]
fn validates_spirv_for_200_cascading_shared_tail_stages() {
    let stages = 200i16;
    let stage_words = 5i16;
    let end_pc = stages * stage_words;
    let Ok(capacity) = usize::try_from(end_pc + 1) else {
        panic!("cascading stage word count must fit in usize");
    };
    let mut words = Vec::with_capacity(capacity);
    for stage in 0..stages {
        let base = stage * stage_words;
        let next_join = base + stage_words;
        let skip_target = if stage + 2 <= stages {
            base + 2 * stage_words
        } else {
            end_pc
        };
        let off = |pc: i16, target: i16| target - pc - 1;
        words.push(sopp(SOPP_OP_CBRANCH_SCC0, off(base, base + 3)));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, off(base + 1, skip_target)));
        words.push(sopp(SOPP_OP_BRANCH, off(base + 2, next_join)));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, off(base + 3, end_pc)));
        words.push(sopp(SOPP_OP_BRANCH, off(base + 4, next_join)));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_emit_and_validate(&words);
}

#[test]
fn validates_spirv_for_folded_execz_compute_shaders() {
    let mut flat = vec![
        sop1(SOP1_OP_MOV_B32, 0, SRC_EXEC_LO),
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_INLINE_1),
        sopp(SOPP_OP_CBRANCH_EXECZ, 3),
        vop2_add_nc_u32(0, 0, 256),
    ];
    flat.extend_from_slice(&mubuf_store_dword(0, 0));
    flat.push(sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, 0));
    flat.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_emit_and_validate(&flat);

    let mut nested = vec![
        sop1(SOP1_OP_MOV_B64, 0, SRC_EXEC_LO),
        sopp(SOPP_OP_CBRANCH_EXECZ, 6),
        sop1(SOP1_OP_AND_SAVEEXEC_B64, 2, SRC_VCC_LO),
        sopp(SOPP_OP_CBRANCH_EXECZ, 3),
        vop2_add_nc_u32(0, 0, 256),
    ];
    nested.extend_from_slice(&mubuf_store_dword(0, 0));
    nested.push(sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 2));
    nested.push(sop1(SOP1_OP_MOV_B64, SRC_EXEC_LO, 0));
    nested.push(sopp(SOPP_OP_ENDPGM, 0));
    lift_emit_and_validate(&nested);
}

#[test]
fn validates_spirv_for_elided_nested_selection_exits_and_cascading_chains() {
    let spv = lift_emit_validated(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 2),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(count_selection_merges(&spv), 1);

    let spv = lift_emit_validated(&[
        sopp(SOPP_OP_CBRANCH_SCC0, 5),
        sopp(SOPP_OP_CBRANCH_SCC1, 2),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sopp(SOPP_OP_BRANCH, 2),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(count_selection_merges(&spv), 2);

    let depth = 64i16;
    let Ok(capacity) = usize::try_from(depth + 2) else {
        panic!("chain depth must fit in usize");
    };
    let mut chain = Vec::with_capacity(capacity);
    for idx in 0..depth {
        chain.push(sopp(SOPP_OP_CBRANCH_SCC0, depth - idx));
    }
    chain.push(sopp(SOPP_OP_NOP, 0));
    chain.push(sopp(SOPP_OP_ENDPGM, 0));
    assert_eq!(count_selection_merges(&lift_emit_validated(&chain)), 1);
}

#[test]
fn validates_spirv_for_elided_loop_break_and_continue_exits() {
    let spv = lift_emit_validated(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC0, 3),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -6),
        sopp(SOPP_OP_ENDPGM, 0),
    ]);
    assert_eq!(count_selection_merges(&spv), 0);

    let spv = lift_emit_validated(&[
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, 0),
        sopp(SOPP_OP_CBRANCH_SCC1, 1),
        sopp(SOPP_OP_NOP, 0),
        sopp(SOPP_OP_BRANCH, -5),
    ]);
    assert_eq!(count_selection_merges(&spv), 0);
}

fn sop2_add_u32(sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (2u32 << 30) | (u32::from(sdst) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
}

#[test]
fn verifies_optimizes_tier2_and_validates_spirv_for_single_block_self_loop() {
    let mut words = vec![
        sopp(SOPP_OP_NOP, 0),
        vop2_add_nc_u32(0, 0, u16::from(SRC_INLINE_1)),
        sop2_add_u32(0, 0, SRC_INLINE_1),
        sopp(SOPP_OP_CBRANCH_SCC1, -3),
    ];
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let store = uvr_shader_registry::build_store();
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("ISA lifter must be registered in shader registry");
    };
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("SPIR-V emitter must be registered in shader registry");
    };
    let ir_module = match lifter.lift(&compute_container(&words), None) {
        Ok(module) => module,
        Err(err) => panic!("single-block self-loop must lift: {err}"),
    };
    if let Err(err) = verify_module(&ir_module) {
        panic!("lifted single-block self-loop must pass verify_module: {err}");
    }
    let optimized = match optimize_module(&ir_module, OptimizationProfile::Tier2HotThroughput) {
        Ok(module) => module,
        Err(err) => panic!("Tier2HotThroughput optimization must succeed: {err}"),
    };
    if let Err(err) = verify_module(&optimized) {
        panic!("optimized single-block self-loop must pass verify_module: {err}");
    }
    let spv = match emitter.emit(&optimized, &default_target()) {
        Ok(spv) => spv,
        Err(err) => panic!("optimized single-block self-loop must emit SPIR-V: {err}"),
    };
    validate_spirv(&spv.words);
}
