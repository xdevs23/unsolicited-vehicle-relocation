// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::io::{self, Write};
use std::process::{Command, Stdio};

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{
    DecodedContainer, IsaLifterSlot, LoweringFeatureFlags, LoweringTarget, RegisterContract,
    ShaderStage, SpirvEmitterSlot, WaveSize,
};

const SOPP_OP_NOP: u8 = 0x00;
const SOPP_OP_ENDPGM: u8 = 0x01;
const SOPP_OP_BRANCH: u8 = 0x02;
const SOPP_OP_CBRANCH_SCC0: u8 = 0x04;
const SOPP_OP_CBRANCH_SCC1: u8 = 0x05;
const SOPP_OP_CBRANCH_EXECZ: u8 = 0x08;
const SOP1_OP_MOV_B32: u8 = 0x03;
const SOP1_OP_MOV_B64: u8 = 0x04;
const SOP1_OP_AND_SAVEEXEC_B64: u8 = 0x24;
const SRC_VCC_LO: u8 = 106;
const SRC_EXEC_LO: u8 = 126;
const SRC_INLINE_1: u8 = 129;
const SPIRV_OP_SELECTION_MERGE: u32 = 247;

fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

fn vop2_add_nc_u32(vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (0x25u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn mubuf_store_dword(vdata: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0x0FFF);
    let w1 = (128u32 << 24) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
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
        },
        content_digest: [0u8; 32],
    }
}

fn default_target() -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(32),
        subgroup_max_size: Some(64),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 65536,
        max_uniform_buffer_bytes: 65536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

fn validate_spirv(words: &[u32]) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) if explicit_bin.is_none() && err.kind() == io::ErrorKind::NotFound => return,
        Err(err) => panic!(
            "failed spawning spirv-val ({}): {err}",
            program.to_string_lossy()
        ),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let bytes = words_to_bytes(words);
        if let Err(err) = stdin.write_all(&bytes) {
            panic!("failed writing SPIR-V to spirv-val: {err}");
        }
    }
    match child.wait_with_output() {
        Ok(out) => assert!(
            out.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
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
    let module = match lifter.lift(&container) {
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
