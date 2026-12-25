// SPDX-License-Identifier: MIT

use std::ffi::OsStr;
use std::io::{self, Write};
use std::process::{Command, Stdio};

use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_shader_core::{LoweringFeatureFlags, LoweringTarget};

pub const SOPP_OP_NOP: u8 = 0x00;
pub const SOPP_OP_ENDPGM: u8 = 0x01;
pub const SOPP_OP_BRANCH: u8 = 0x02;
pub const SOPP_OP_CBRANCH_SCC0: u8 = 0x04;
pub const SOPP_OP_CBRANCH_SCC1: u8 = 0x05;
pub const SOPP_OP_CBRANCH_VCCZ: u8 = 0x06;
pub const SOPP_OP_CBRANCH_EXECZ: u8 = 0x08;
pub const SOP1_OP_MOV_B32: u8 = 0x03;
pub const SOP1_OP_MOV_B64: u8 = 0x04;
pub const SOP1_OP_AND_SAVEEXEC_B64: u8 = 0x24;
pub const SOP2_OP_ADD_I32: u8 = 0x02;
pub const SOP2_OP_OR_B32: u8 = 0x10;
pub const SOP2_OP_LSHL_B32: u8 = 0x1E;
pub const VOPC_OP_CMP_EQ_U32: u8 = 0xC2;
pub const SMEM_SOFFSET_NULL: u8 = 0x7D;

const SPIRV_OP_DECORATE: u32 = 71;
const SPIRV_DECORATION_DESCRIPTOR_SET: u32 = 34;
const SPIRV_DECORATION_NON_UNIFORM: u32 = 5300;

pub const SPIRV_OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
pub const SPIRV_OP_IMAGE_QUERY_SIZE: u32 = 104;
pub const SPIRV_OP_IMAGE_QUERY_LEVELS: u32 = 106;
pub const SPIRV_OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
pub const SPIRV_OP_IMAGE_GATHER: u32 = 96;
pub const SPIRV_OP_SELECT: u32 = 169;
pub const SPIRV_OP_ARRAY_LENGTH: u32 = 68;
pub const SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
pub const SPIRV_OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
pub const SPIRV_OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
pub const SPIRV_OP_MEMORY_BARRIER: u32 = 225;

pub fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

pub fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    (0x17Du32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(src0)
}

pub fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(src1) << 8)
        | u32::from(src0)
}

pub fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

pub fn smem_soff(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase / 2) & 0x3F);
    [w0, (u32::from(soffset) << 25) | (offset & 0x001F_FFFF)]
}

pub fn mimg_sample(dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (0x20u32 << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from((ssamp / 4) & 0x1F) << 21)
        | (u32::from((srsrc / 4) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

pub fn exp_mrt(target: u8, vsrc: [u8; 4], done: bool) -> [u32; 2] {
    let done_bit = if done { 1u32 << 11 } else { 0 };
    [
        (0x3Eu32 << 26) | done_bit | (u32::from(target & 0x3F) << 4) | 0xF,
        u32::from_le_bytes(vsrc),
    ]
}

pub fn v_readfirstlane_b32(sdst: u8, vsrc: u8) -> u32 {
    0x7E00_0400 | (u32::from(sdst & 0x7F) << 17) | (0x100 | u32::from(vsrc))
}

pub fn v_mov_b32_sgpr(vdst: u8, sgpr: u8) -> u32 {
    0x7E00_0200 | (u32::from(vdst) << 17) | u32::from(sgpr)
}

pub fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
}

pub fn mubuf_store_dword(vdata: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0x0FFF);
    let w1 = (0x80u32 << 24) | (u32::from(vdata) << 8);
    [w0, w1]
}

pub fn target_with_features(features: LoweringFeatureFlags) -> LoweringTarget {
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
        features,
    }
}

pub fn default_target() -> LoweringTarget {
    target_with_features(LoweringFeatureFlags::all())
}

pub fn targets_with_and_without_16bit() -> [LoweringTarget; 2] {
    [
        default_target(),
        target_with_features(
            LoweringFeatureFlags::all()
                - (LoweringFeatureFlags::INT16 | LoweringFeatureFlags::FLOAT16),
        ),
    ]
}

pub fn validate_spirv(words: &[u32]) {
    validate_spirv_env(words, "vulkan1.2");
}

pub fn validate_spirv_vulkan13(words: &[u32]) {
    validate_spirv_env(words, "vulkan1.3");
}

fn validate_spirv_env(words: &[u32], target_env: &str) {
    let explicit_bin = std::env::var_os("SPIRV_VAL_BIN");
    let program = explicit_bin
        .as_deref()
        .unwrap_or_else(|| OsStr::new("spirv-val"));
    let mut child = match Command::new(program)
        .args(["--target-env", target_env, "-"])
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
            "spirv-val ({target_env}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ),
        Err(err) => panic!("failed waiting on spirv-val: {err}"),
    }
}

pub fn count_non_uniform_decorations(spv_words: &[u32]) -> usize {
    assert!(spv_words.len() >= 5);
    let mut idx = 5;
    let mut count = 0;
    while idx < spv_words.len() {
        let word = spv_words[idx];
        let Ok(len) = usize::try_from(word >> 16) else {
            panic!("SPIR-V instruction word count must fit in usize");
        };
        assert!(len >= 1 && idx + len <= spv_words.len());
        if (word & 0xFFFF) == SPIRV_OP_DECORATE
            && len >= 3
            && spv_words[idx + 2] == SPIRV_DECORATION_NON_UNIFORM
        {
            count += 1;
        }
        idx += len;
    }
    count
}

pub fn count_spirv_opcode(spv_words: &[u32], opcode: u32) -> usize {
    assert!(spv_words.len() >= 5);
    let mut idx = 5;
    let mut count = 0;
    while idx < spv_words.len() {
        let word = spv_words[idx];
        let Ok(len) = usize::try_from(word >> 16) else {
            panic!("SPIR-V instruction word count must fit in usize");
        };
        assert!(len >= 1 && idx + len <= spv_words.len());
        if (word & 0xFFFF) == opcode {
            count += 1;
        }
        idx += len;
    }
    count
}

pub fn decorated_descriptor_sets(spv_words: &[u32]) -> std::collections::BTreeSet<u32> {
    assert!(spv_words.len() >= 5);
    let mut sets = std::collections::BTreeSet::new();
    let mut idx = 5;
    while idx < spv_words.len() {
        let word = spv_words[idx];
        let Ok(len) = usize::try_from(word >> 16) else {
            panic!("SPIR-V instruction word count must fit in usize");
        };
        assert!(len >= 1 && idx + len <= spv_words.len());
        if (word & 0xFFFF) == SPIRV_OP_DECORATE
            && len >= 4
            && spv_words[idx + 2] == SPIRV_DECORATION_DESCRIPTOR_SET
        {
            sets.extend([spv_words[idx + 3]]);
        }
        idx += len;
    }
    sets
}
