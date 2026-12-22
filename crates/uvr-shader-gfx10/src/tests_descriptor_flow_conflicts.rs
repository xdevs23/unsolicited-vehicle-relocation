// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_gfx10_desc::encode_gfx10_sampler_descriptor;
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    DecodedContainer, IndexUniformity, IrErrorKind, IrOp, IsaLifterSlot, RegisterContract,
    ResourceKind, ResourceRef, RootArgumentKind, RootArgumentLayout, ShaderError, ShaderStage,
    UserSgprContent, UserSgprLayout, UserSgprSlot, WaveSize,
};

use crate::cfg::{BranchCondKind, CfgTerminator, build_cfg};
use crate::decoder::decode_program;
use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_AND_B32, SOP2_OP_OR_B32, SOPP_OP_BRANCH, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, SOPP_OP_NOP, VOP_MOV_B32,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::register;
use crate::tests_exec_waterfall::vop1;
use crate::tests_inline_samplers::{
    clamp_sampler_desc, exp_mrt, mimg_sample, push_inline_sampler_movs, sop1, sop1_lit, sopp,
    words_to_bytes,
};
use crate::tests_sampler_heap::{smem_soff, sop2, try_lift_fragment, v_readfirstlane_b32};

const SRC_EXEC_LO: u8 = 0x7E;
const SRC_INLINE_0: u8 = 0x80;
const SRC_INLINE_NEG1: u8 = 0xC1;

struct WordAsm {
    words: Vec<u32>,
    labels: BTreeMap<&'static str, usize>,
    fixups: Vec<(usize, u8, &'static str)>,
}

impl WordAsm {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            labels: BTreeMap::new(),
            fixups: Vec::new(),
        }
    }

    fn label(&mut self, name: &'static str) {
        self.labels.extend([(name, self.words.len())]);
    }

    fn push(&mut self, word: u32) {
        self.words.push(word);
    }

    fn extend(&mut self, slice: &[u32]) {
        self.words.extend_from_slice(slice);
    }

    fn branch(&mut self, op: u8, target: &'static str) {
        let idx = self.words.len();
        self.words.push(0);
        self.fixups.push((idx, op, target));
    }

    fn finish(mut self) -> Vec<u32> {
        for (idx, op, target) in self.fixups {
            let Some(&dst) = self.labels.get(target) else {
                panic!("missing label {target}");
            };
            let delta = isize::try_from(dst)
                .ok()
                .zip(isize::try_from(idx + 1).ok())
                .and_then(|(d, src_next)| i16::try_from(d - src_next).ok());
            let Some(simm16) = delta else {
                panic!("branch delta to {target} must fit in i16");
            };
            self.words[idx] = sopp(op, simm16);
        }
        self.words
    }
}

fn mubuf_load_dword(vdata: u8, srsrc: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x0Cu32 << 18) | u32::from(offset & 0xFFF);
    let w1 = (0x80u32 << 24) | (u32::from(srsrc >> 2) << 16) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn mubuf_store_dword(vdata: u8, srsrc: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | u32::from(offset & 0xFFF);
    let w1 = (0x80u32 << 24) | (u32::from(srsrc >> 2) << 16) | (u32::from(vdata) << 8);
    [w0, w1]
}

fn has_cfg_route_guard(words: &[u32]) -> bool {
    let bytes = words_to_bytes(words);
    let Ok(program) = decode_program(&bytes, WaveSize::Wave32) else {
        panic!("synthetic program must decode");
    };
    let Ok(cfg) = build_cfg(&program) else {
        panic!("synthetic program CFG must build");
    };
    cfg.blocks.iter().any(|block| {
        matches!(
            block.terminator,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::CfgRouteEq { .. },
                ..
            }
        )
    })
}

fn build_spilled_root_descriptor_guard_ladder_program() -> Vec<u32> {
    let mut asm = WordAsm::new();
    asm.push(sop2(SOP2_OP_AND_B32, 3, 1, 255));
    asm.push(0xFF);
    asm.push(sop1(SOP1_OP_MOV_B32, 2, 0));
    asm.extend(&smem_soff(0x02, 16, 2, SMEM_SOFFSET_NULL, 0));
    asm.push(sop1(SOP1_OP_MOV_B32, 2, SRC_INLINE_NEG1));
    asm.extend(&sop1_lit(SOP1_OP_MOV_B32, 3, 0x1101_4FAC));
    asm.push(sop2(SOP2_OP_OR_B32, 1, 17, 255));
    asm.push(0x10000);
    asm.push(sop1(SOP1_OP_MOV_B32, 0, 16));
    asm.push(sop1(SOP1_OP_MOV_B32, 6, SRC_INLINE_NEG1));
    asm.extend(&sop1_lit(SOP1_OP_MOV_B32, 7, 0x1101_4FAC));
    asm.push(sop2(SOP2_OP_OR_B32, 5, 19, 255));
    asm.push(0x10000);
    asm.push(sop1(SOP1_OP_MOV_B32, 4, 18));

    asm.branch(SOPP_OP_CBRANCH_SCC0, "arm_b");
    asm.branch(SOPP_OP_CBRANCH_SCC1, "clobber_a");
    asm.branch(SOPP_OP_CBRANCH_SCC0, "tail_use_s0");
    asm.branch(SOPP_OP_BRANCH, "tail_mid");

    asm.label("clobber_a");
    asm.push(sop1(SOP1_OP_MOV_B32, 0, SRC_EXEC_LO));
    asm.push(sop1(SOP1_OP_MOV_B32, 1, SRC_EXEC_LO));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("arm_b");
    asm.branch(SOPP_OP_CBRANCH_SCC1, "clobber_b");
    asm.branch(SOPP_OP_CBRANCH_SCC0, "tail_mid");
    asm.branch(SOPP_OP_BRANCH, "tail_use_s0");

    asm.label("clobber_b");
    asm.push(sop1(SOP1_OP_MOV_B32, 0, SRC_EXEC_LO));
    asm.push(sop1(SOP1_OP_MOV_B32, 1, SRC_EXEC_LO));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_use_s0");
    asm.extend(&mubuf_load_dword(2, 0, 0));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_mid");
    asm.push(vop1(VOP_MOV_B32, 2, 0x81));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_exit");
    asm.extend(&mubuf_store_dword(2, 4, 0));
    asm.push(sopp(SOPP_OP_ENDPGM, 0));
    asm.finish()
}

#[test]
fn preserves_spilled_root_descriptor_across_guard_ladder_with_clobbered_sibling_branch() {
    let words = build_spilled_root_descriptor_guard_ladder_program();
    assert!(has_cfg_route_guard(&words));

    let layout =
        RootArgumentLayout::new(vec![RootArgumentKind::RootSrv, RootArgumentKind::RootUav]);
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(&words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 2,
            input_vgpr_count: 1,
            wave_size: WaveSize::Wave32,
            workgroup_size: [32, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: UserSgprLayout {
            slots: Vec::new(),
            spilled_slots: vec![
                UserSgprSlot {
                    first_sgpr: 16,
                    content: UserSgprContent::RootDescriptor { parameter: 0 },
                },
                UserSgprSlot {
                    first_sgpr: 18,
                    content: UserSgprContent::RootDescriptor { parameter: 1 },
                },
            ],
        },
        content_digest: [0x61; 32],
    };

    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    let module = match lifter.lift(&container, Some(&layout)) {
        Ok(m) => m,
        Err(err) => panic!("routed root descriptor must lift without conflict, got {err}"),
    };
    let load_bindings: BTreeSet<u32> = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding_index),
                ..
            } => Some(binding_index),
            _ => None,
        })
        .collect();
    assert_eq!(load_bindings, BTreeSet::from([0]));
}

fn build_heap_vs_table_guard_ladder_program(mix_same_target: bool) -> Vec<u32> {
    let clamp_words = encode_gfx10_sampler_descriptor(clamp_sampler_desc());
    let mut asm = WordAsm::new();
    asm.push(sop1(SOP1_OP_MOV_B32, 9, SRC_INLINE_0));
    asm.push(sop1(SOP1_OP_MOV_B32, 11, SRC_INLINE_0));

    asm.branch(SOPP_OP_CBRANCH_SCC0, "arm_b");
    asm.branch(SOPP_OP_CBRANCH_SCC1, "table_a");
    asm.extend(&smem_soff(0x03, 16, 10, SMEM_SOFFSET_NULL, 0));
    asm.branch(SOPP_OP_BRANCH, "tail_sample_s16");

    asm.label("table_a");
    asm.extend(&smem_soff(0x02, 16, 8, SMEM_SOFFSET_NULL, 0));
    asm.branch(
        SOPP_OP_BRANCH,
        if mix_same_target {
            "tail_sample_s16"
        } else {
            "tail_mid"
        },
    );

    asm.label("arm_b");
    asm.branch(SOPP_OP_CBRANCH_SCC1, "table_b");
    asm.extend(&smem_soff(0x03, 16, 10, SMEM_SOFFSET_NULL, 32));
    asm.branch(SOPP_OP_BRANCH, "tail_sample_s16");

    asm.label("table_b");
    asm.extend(&smem_soff(0x02, 16, 8, SMEM_SOFFSET_NULL, 32));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_sample_s16");
    push_inline_sampler_movs(&mut asm.words, 44, clamp_words);
    asm.extend(&mimg_sample(0xF, 1, 0, 0, 16, 44));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_mid");
    asm.push(sopp(SOPP_OP_NOP, 0));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_exit");
    asm.extend(&exp_mrt(0, [0, 1, 2, 3], true));
    asm.push(sopp(SOPP_OP_ENDPGM, 0));
    asm.finish()
}

#[test]
fn separates_resource_heap_from_table_across_guard_ladder_and_still_rejects_same_route_conflict() {
    let user_layout = UserSgprLayout {
        slots: vec![
            UserSgprSlot {
                first_sgpr: 8,
                content: UserSgprContent::DescriptorTable {
                    parameter: 0,
                    max_dword_offset: 64,
                },
            },
            UserSgprSlot {
                first_sgpr: 10,
                content: UserSgprContent::ResourceHeapBase,
            },
        ],
        spilled_slots: Vec::new(),
    };

    let clean_words = build_heap_vs_table_guard_ladder_program(false);
    assert!(has_cfg_route_guard(&clean_words));
    let Ok(module) = try_lift_fragment(&clean_words, 11, user_layout.clone(), None) else {
        panic!("resource-heap path guarded by CfgRouteEq must lift cleanly");
    };
    assert!(module.blocks.iter().flat_map(|b| &b.instructions).any(|i| {
        matches!(
            i.op,
            IrOp::ImageSample {
                texture: ResourceRef::Heap {
                    uniformity: IndexUniformity::DrawUniform,
                    ..
                },
                ..
            }
        )
    }));

    let conflict_words = build_heap_vs_table_guard_ladder_program(true);
    assert!(has_cfg_route_guard(&conflict_words));
    assert!(matches!(
        try_lift_fragment(&conflict_words, 11, user_layout, None),
        Err(ShaderError::InvalidIr {
            reason: IrErrorKind::ConflictingDescriptorSource { base_sgpr: 16, .. },
            ..
        })
    ));
}

#[test]
fn preserves_inline_sampler_constants_across_guard_ladder_with_clobbered_sibling_branch() {
    let clamp_desc = clamp_sampler_desc();
    let clamp_words = encode_gfx10_sampler_descriptor(clamp_desc);
    let mut asm = WordAsm::new();
    asm.push(sop1(SOP1_OP_MOV_B32, 9, SRC_INLINE_0));
    asm.extend(&smem_soff(0x03, 24, 8, SMEM_SOFFSET_NULL, 0));

    asm.branch(SOPP_OP_CBRANCH_SCC0, "arm_b");
    asm.branch(SOPP_OP_CBRANCH_SCC1, "clobber_a");
    push_inline_sampler_movs(&mut asm.words, 44, clamp_words);
    asm.branch(SOPP_OP_BRANCH, "tail_sample");

    asm.label("clobber_a");
    asm.push(v_readfirstlane_b32(44, 0));
    asm.branch(SOPP_OP_BRANCH, "tail_mid");

    asm.label("arm_b");
    asm.branch(SOPP_OP_CBRANCH_SCC1, "clobber_b");
    push_inline_sampler_movs(&mut asm.words, 44, clamp_words);
    asm.branch(SOPP_OP_BRANCH, "tail_sample");

    asm.label("clobber_b");
    asm.push(v_readfirstlane_b32(44, 0));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_sample");
    asm.extend(&mimg_sample(0xF, 1, 0, 0, 24, 44));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_mid");
    asm.push(sopp(SOPP_OP_NOP, 0));
    asm.branch(SOPP_OP_BRANCH, "tail_exit");

    asm.label("tail_exit");
    asm.extend(&exp_mrt(0, [0, 1, 2, 3], true));
    asm.push(sopp(SOPP_OP_ENDPGM, 0));
    let words = asm.finish();
    assert!(has_cfg_route_guard(&words));

    let user_layout = UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: 8,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 32,
            },
        }],
        spilled_slots: Vec::new(),
    };
    let Ok(module) = try_lift_fragment(&words, 10, user_layout, None) else {
        panic!("routed inline sampler constants must lift cleanly");
    };
    assert!(
        module
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::InlineSampler(clamp_desc))
    );
}
