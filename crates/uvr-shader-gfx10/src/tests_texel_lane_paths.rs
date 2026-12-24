// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_shader_core::{
    BlockId, ComparePredicate, IrBlock, IrInst, IrModule, IrOp, IrType, ScalarType, ShaderStage,
    SubgroupOp, ValueId, WaveSize, verify_module,
};

use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64,
    SOPP_OP_CBRANCH_EXECZ, SOPP_OP_CBRANCH_SCC1, SOPP_OP_ENDPGM, VOP_ADD_NC_U32, VOP_CVT_U32_F32,
    VOP_MOV_B32, VOP_MUL_F32, VOP3_LSHL_OR_B32,
};
use crate::ssa_graph::SsaGraph;
use crate::tests_exec_waterfall::{lift_compute, sop1, sop2, sopp, vop1};
use crate::tests_inline_samplers::smem;
use crate::tests_ir_eval::vop1_mov_lit;
use crate::tests_sampler_heap::{v_mov_b32_sgpr, v_readfirstlane_b32};
use crate::tests_texel_writes::{
    V2, V3, VALUE, inline, mubuf_load_dword, store_dword, stored_scalar,
};
use crate::tests_vop3_ops::vop3;
use crate::texel_lane_paths::{LaneLogicCache, TexelWrite, ValueOrigin, WrittenLanePaths};

const SOP2_OP_ANDN2_B32: u8 = 0x14;
const VCC: u8 = 106;
const VCC_HI: u8 = 107;
const EXEC: u8 = 126;
const EXEC_HI: u8 = 127;
const LITERAL: u8 = 255;
const VOPC_GT_U32: u32 = 0xC4;
const SAVED: u8 = 20;
const OUTER: u8 = 22;
const UNUSED: u8 = 24;
const S_BUFFER_LOAD_DWORD: u8 = 0x08;
const NO_INDEX: u32 = 0xFFFF;

fn compare_above(threshold: u16, vgpr: u32) -> u32 {
    (0x3E << 25) | (VOPC_GT_U32 << 17) | (vgpr << 9) | u32::from(inline(threshold))
}

fn float_value() -> Vec<u32> {
    vop3(VOP_MUL_F32, VALUE, [V2, V3, 0], 0, 0).to_vec()
}

fn enter_if(saved: u8, condition: u32) -> [u32; 2] {
    [condition, sop1(SOP1_OP_AND_SAVEEXEC_B32, saved, VCC)]
}

fn skippable(body: &[u32]) -> Vec<u32> {
    let Ok(length) = i16::try_from(body.len()) else {
        panic!("branch body too long");
    };
    let mut words = vec![sopp(SOPP_OP_CBRANCH_EXECZ, length)];
    words.extend_from_slice(body);
    words
}

fn otherwise(saved: u8, body: &[u32]) -> Vec<u32> {
    let mut words = vec![sop2(SOP2_OP_ANDN2_B32, EXEC, saved, EXEC)];
    words.extend_from_slice(body);
    words
}

fn restore(saved: u8) -> u32 {
    sop1(SOP1_OP_MOV_B32, EXEC, saved)
}

fn index_or_none(then: &[u32]) -> Vec<u32> {
    let mut words = float_value();
    words.extend(enter_if(SAVED, compare_above(4, 0)));
    words.extend(skippable(then));
    words.extend(otherwise(SAVED, &vop1_mov_lit(VALUE, NO_INDEX)));
    words.push(restore(SAVED));
    words
}

#[test]
fn stale_float_on_the_skip_edge_of_a_complete_if_else_does_not_type_the_image() {
    let producer = index_or_none(&mubuf_load_dword(VALUE));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::U32);
}

#[test]
fn stale_float_is_ignored_inside_an_enclosing_branch() {
    let mut producer = enter_if(OUTER, compare_above(9, 1)).to_vec();
    producer.extend(skippable(&index_or_none(&mubuf_load_dword(VALUE))));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::U32);
}

fn with_scalar_load(body: &[u32]) -> Vec<u32> {
    let mut words = body.to_vec();
    words.extend(smem(S_BUFFER_LOAD_DWORD, UNUSED, 0, 0));
    skippable(&words)
}

#[test]
fn integers_joined_from_real_branches_beat_a_float_no_storing_lane_keeps() {
    let packed = vop3(VOP3_LSHL_OR_B32, VALUE, [V2, inline(8), V3], 0, 0);
    let mut producer = float_value();
    producer.extend(enter_if(SAVED, compare_above(4, 0)));
    producer.extend(with_scalar_load(&packed));
    producer.extend(otherwise(
        SAVED,
        &with_scalar_load(&[vop1(VOP_CVT_U32_F32, VALUE, V2)]),
    ));
    producer.push(restore(SAVED));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::U32);
}

#[test]
fn float_reaching_the_store_past_a_lone_if_keeps_the_image_float() {
    let mut producer = float_value();
    producer.extend(enter_if(SAVED, compare_above(4, 0)));
    producer.extend(skippable(&vop1_mov_lit(VALUE, NO_INDEX)));
    producer.push(restore(SAVED));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::F32);
}

#[test]
fn float_kept_by_lanes_the_else_mask_misses_keeps_the_image_float() {
    let mut producer = float_value();
    producer.extend(enter_if(SAVED, compare_above(4, 0)));
    producer.extend(skippable(&mubuf_load_dword(VALUE)));
    producer.push(restore(SAVED));
    producer.extend(enter_if(SAVED, compare_above(9, 1)));
    producer.extend(vop1_mov_lit(VALUE, NO_INDEX));
    producer.push(restore(SAVED));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::F32);
}

#[test]
fn averaged_mip_texels_under_a_bounds_check_stay_float() {
    let level_index = vop3(VOP_ADD_NC_U32, VALUE, [V2, inline(1), 0], 0, 0);
    let mut producer = level_index.to_vec();
    producer.extend(enter_if(SAVED, compare_above(4, 0)));
    producer.extend(skippable(&float_value()));
    producer.extend(otherwise(SAVED, &[vop1(VOP_MOV_B32, VALUE, inline(0))]));
    producer.push(restore(SAVED));
    assert_eq!(stored_scalar(&producer, store_dword()), ScalarType::F32);
}

fn stored_scalar_for_wave(producer: &[u32], store: [u32; 2], wave_size: WaveSize) -> ScalarType {
    let mut words = producer.to_vec();
    words.extend(store);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_compute(&words, wave_size);
    assert_eq!(verify_module(&module), Ok(()));
    let instructions = || module.blocks.iter().flat_map(|block| &block.instructions);
    let stored = instructions().find_map(|inst| match inst.op {
        uvr_shader_core::IrOp::ImageStore { value, .. } => Some(value),
        _ => None,
    });
    let ty = instructions()
        .find(|inst| inst.result.is_some() && inst.result == stored)
        .map(|inst| inst.result_type);
    let Some(uvr_shader_core::IrType::Vector { lanes: 4, scalar }) = ty else {
        panic!("expected a four-lane image store, got {ty:?}");
    };
    scalar
}

#[test]
fn broadcast_first_with_zero_active_mask_falls_back_to_lane_zero_float() {
    let mut producer = float_value();
    producer.extend(enter_if(SAVED, compare_above(4, 0)));
    producer.extend(vop1_mov_lit(VALUE, NO_INDEX));
    producer.push(v_readfirstlane_b32(UNUSED, VALUE));
    producer.push(restore(SAVED));
    producer.push(v_mov_b32_sgpr(VALUE, UNUSED));
    assert_eq!(
        stored_scalar_for_wave(&producer, store_dword(), WaveSize::Wave32),
        ScalarType::F32
    );
}

#[test]
fn wave64_broadcast_first_from_low_half_reaches_high_half_store() {
    let mut producer = float_value();
    producer.extend([sop1(SOP1_OP_MOV_B32, EXEC, LITERAL), 0]);
    producer.extend(vop1_mov_lit(VALUE, NO_INDEX));
    producer.extend([sop1(SOP1_OP_MOV_B32, EXEC, LITERAL), u32::MAX]);
    producer.push(v_readfirstlane_b32(UNUSED, VALUE));
    producer.extend([sop1(SOP1_OP_MOV_B32, EXEC, LITERAL), 0]);
    producer.extend([sop1(SOP1_OP_MOV_B32, EXEC_HI, LITERAL), 1]);
    producer.push(v_mov_b32_sgpr(VALUE, UNUSED));
    assert_eq!(
        stored_scalar_for_wave(&producer, store_dword(), WaveSize::Wave64),
        ScalarType::F32
    );
}

#[test]
fn lane_paths_stay_fast_across_200_nested_levels_and_200_stores() {
    let levels = 200usize;
    let mut words = float_value();
    words.extend(vop1_mov_lit(VALUE, NO_INDEX));
    let mut bodies: Vec<Vec<u32>> = Vec::with_capacity(levels);
    for idx in 0..levels {
        let mut inner = Vec::new();
        inner.extend(vop1_mov_lit(VALUE, u32::try_from(idx + 1).unwrap_or(1)));
        inner.extend(store_dword());
        bodies.push(inner);
    }
    let mut nested = Vec::new();
    for inner in bodies.into_iter().rev() {
        let mut level = enter_if(SAVED, compare_above(4, 0)).to_vec();
        let mut body = inner;
        body.extend(nested);
        level.extend(skippable(&body));
        level.push(restore(SAVED));
        nested = level;
    }
    words.extend(nested);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let start = Instant::now();
    let module = lift_compute(&words, WaveSize::Wave32);
    let elapsed = start.elapsed();
    assert_eq!(verify_module(&module), Ok(()));
    assert!(
        elapsed.as_millis() < 2000,
        "200-level 200-store lift took {elapsed:?}"
    );
}

#[test]
fn wave64_low_half_ballot_empty_does_not_prune_high_half_select_arm() {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let u64_ty = IrType::Scalar(ScalarType::U64);
    let bool_ty = IrType::Scalar(ScalarType::Bool);
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let inst = |id: Option<u32>, result_type: IrType, op: IrOp| IrInst {
        result: id.map(ValueId),
        result_type,
        op,
    };
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    u32_ty,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                inst(Some(1), u32_ty, IrOp::Const { bits: 32 }),
                inst(
                    Some(2),
                    bool_ty,
                    IrOp::Compare {
                        predicate: ComparePredicate::Ge,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                inst(
                    Some(3),
                    u64_ty,
                    IrOp::Subgroup {
                        op: SubgroupOp::Ballot,
                        args: vec![ValueId(2)],
                    },
                ),
                inst(Some(4), u32_ty, IrOp::Convert { value: ValueId(3) }),
                inst(Some(5), u32_ty, IrOp::Const { bits: 0 }),
                inst(
                    Some(6),
                    bool_ty,
                    IrOp::Compare {
                        predicate: ComparePredicate::Eq,
                        lhs: ValueId(4),
                        rhs: ValueId(5),
                    },
                ),
                inst(
                    Some(7),
                    f32_ty,
                    IrOp::Const {
                        bits: u64::from(1.0f32.to_bits()),
                    },
                ),
                inst(Some(8), f32_ty, IrOp::Const { bits: 0 }),
                inst(
                    Some(9),
                    f32_ty,
                    IrOp::Select {
                        cond: ValueId(2),
                        if_true: ValueId(7),
                        if_false: ValueId(8),
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }],
    };
    assert_eq!(verify_module(&module), Ok(()));
    let graph = match SsaGraph::build(&module.blocks) {
        Ok(graph) => graph,
        Err(err) => panic!("SsaGraph::build failed: {err}"),
    };
    let mut cache = LaneLogicCache::new(&graph, WaveSize::Wave64);
    let paths = WrittenLanePaths::of_write(
        &mut cache,
        TexelWrite {
            block: BlockId(0),
            texel: ValueId(9),
            predicate: Some(ValueId(6)),
        },
    );
    assert!(paths.may_come_from(ValueOrigin::SelectArm {
        select: ValueId(9),
        taken: true,
    }));
}

#[test]
fn wave64_single_half_andn2_guard_keeps_other_half_float_store() {
    for (name, exec_half, vcc_half) in [
        ("low half guard", EXEC, VCC),
        ("high half guard", EXEC_HI, VCC_HI),
    ] {
        let mut words = float_value();
        words.push(compare_above(4, 0));
        words.push(sop1(SOP1_OP_AND_SAVEEXEC_B64, SAVED, VCC));
        words.extend(vop1_mov_lit(VALUE, NO_INDEX));
        words.push(sop1(SOP1_OP_MOV_B64, EXEC, SAVED));
        words.push(sop2(SOP2_OP_ANDN2_B32, UNUSED, exec_half, vcc_half));
        words.push(sopp(SOPP_OP_CBRANCH_SCC1, 2));
        words.extend(store_dword());
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        let module = lift_compute(&words, WaveSize::Wave64);
        assert_eq!(verify_module(&module), Ok(()), "{name}");
        let instructions = || module.blocks.iter().flat_map(|block| &block.instructions);
        let stored = instructions().find_map(|inst| match inst.op {
            IrOp::ImageStore { value, .. } => Some(value),
            _ => None,
        });
        let ty = instructions()
            .find(|inst| inst.result.is_some() && inst.result == stored)
            .map(|inst| inst.result_type);
        assert_eq!(
            ty,
            Some(IrType::Vector {
                lanes: 4,
                scalar: ScalarType::F32,
            }),
            "{name} must keep image store float"
        );
    }
}
