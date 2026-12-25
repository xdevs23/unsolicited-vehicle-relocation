// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, DecodedContainer, IrModule, IrOp, IsaLifterSlot, RegisterContract, RootArgumentKind,
    RootArgumentLayout, ShaderStage, UserSgprContent, UserSgprLayout, UserSgprSlot, ValueId,
    WaveSize,
};

use crate::opcodes::{
    SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOP2_OP_OR_B32, SOPC_OP_CMP_LG_U32, SOPP_OP_CBRANCH_SCC1,
    SOPP_OP_ENDPGM,
};
use crate::register;
use crate::tests_buffer_idxen::{BufferEnc, SOFFSET_INLINE_ZERO, mtbuf, mubuf, sopp};
use crate::tests_bvh_support::words_to_bytes;
use crate::tests_exec_waterfall::{sop1, sop2};
use crate::tests_sampler_heap::{smem_soff, sopc};

pub(crate) const DESCRIPTOR_SGPR: u8 = 4;
const DESCRIPTOR_WORD1_SGPR: u8 = 5;
const LOOP_COUNTER_SGPR: u8 = 12;
const LITERAL: u8 = 255;
const INLINE_MINUS_ONE: u8 = 193;
const INLINE_ZERO: u8 = 0x80;
const INLINE_ONE: u8 = 0x81;
const INLINE_FOUR: u8 = 0x84;
const SMEM_SOFFSET_NULL: u8 = 0x7D;
const IMMEDIATE_OFFSET: u16 = 20;
const BUF_FMT_32_UINT: u8 = 20;

pub(crate) fn lift_with_user_data(
    words: &[u32],
    content: UserSgprContent,
    argument: RootArgumentKind,
) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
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
            slots: vec![UserSgprSlot {
                first_sgpr: 0,
                content,
            }],
            spilled_slots: Vec::new(),
        },
        content_digest: [0x5C; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, Some(&RootArgumentLayout::new(vec![argument]))) {
        Ok(module) => module,
        Err(err) => panic!("root argument buffer shader must lift: {err}"),
    }
}

pub(crate) fn lift_root_uav(words: &[u32]) -> IrModule {
    lift_with_user_data(
        words,
        UserSgprContent::RootDescriptor { parameter: 0 },
        RootArgumentKind::RootUav,
    )
}

fn or_stride_into_word1(stride: u32) -> [u32; 2] {
    [
        sop2(SOP2_OP_OR_B32, DESCRIPTOR_WORD1_SGPR, 1, LITERAL),
        stride << 16,
    ]
}

pub(crate) fn inline_descriptor(stride: u32) -> Vec<u32> {
    let mut words = vec![sop1(SOP1_OP_MOV_B32, DESCRIPTOR_SGPR, 0)];
    words.extend_from_slice(&or_stride_into_word1(stride));
    words.push(sop1(SOP1_OP_MOV_B32, 6, INLINE_MINUS_ONE));
    words.push(sop1(SOP1_OP_MOV_B32, 7, LITERAL));
    words.push(0x1101_4FAC);
    words
}

pub(crate) const fn indexed_access(op: u8) -> BufferEnc {
    BufferEnc {
        op,
        vdata: 1,
        vaddr: 0,
        srsrc: DESCRIPTOR_SGPR,
        soffset: SOFFSET_INLINE_ZERO,
        offset: IMMEDIATE_OFFSET,
        offen: false,
        idxen: true,
    }
}

pub(crate) fn keep_register_alive(vdata: u8) -> [u32; 2] {
    let ds_write_b32 = (0x36u32 << 26) | (0x0D << 18);
    [ds_write_b32, u32::from(vdata) << 8]
}

fn terminate(mut words: Vec<u32>) -> Vec<u32> {
    words.extend_from_slice(&keep_register_alive(1));
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    words
}

fn ops(module: &IrModule) -> impl Iterator<Item = &IrOp> {
    module
        .blocks
        .iter()
        .flat_map(|block| block.instructions.iter().map(|inst| &inst.op))
}

fn evaluate_offset(module: &IrModule, offset: ValueId, vindex: u32) -> u32 {
    let defs: BTreeMap<ValueId, &IrOp> = module
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| inst.result.map(|id| (id, &inst.op)))
        .collect();
    evaluate(&defs, offset, vindex)
}

fn evaluate(defs: &BTreeMap<ValueId, &IrOp>, id: ValueId, vindex: u32) -> u32 {
    let Some(&op) = defs.get(&id) else {
        panic!("offset operand {id:?} has no definition");
    };
    match op {
        IrOp::Const { bits } => {
            u32::try_from(*bits).unwrap_or_else(|_| panic!("constant exceeds 32 bits: {bits}"))
        }
        IrOp::Extract { .. } => vindex,
        IrOp::Phi { incoming } => {
            let values: Vec<u32> = incoming
                .iter()
                .map(|&(_, source)| evaluate(defs, source, vindex))
                .collect();
            assert!(values.windows(2).all(|pair| pair[0] == pair[1]));
            values[0]
        }
        &IrOp::Binary { op, lhs, rhs } => {
            let (lhs, rhs) = (evaluate(defs, lhs, vindex), evaluate(defs, rhs, vindex));
            match op {
                BinaryOp::Add => lhs.wrapping_add(rhs),
                BinaryOp::Mul => lhs.wrapping_mul(rhs),
                BinaryOp::BitAnd => lhs & rhs,
                BinaryOp::BitOr => lhs | rhs,
                BinaryOp::ShrLogical => lhs >> rhs,
                other => panic!("unexpected operator in buffer offset: {other:?}"),
            }
        }
        other => panic!("unexpected operation in buffer offset: {other:?}"),
    }
}

fn first_accessed_offset(module: &IrModule) -> ValueId {
    let Some(offset) = ops(module).find_map(|op| match *op {
        IrOp::BufferLoad { byte_offset, .. }
        | IrOp::BufferStore { byte_offset, .. }
        | IrOp::BufferMaskedStore { byte_offset, .. }
        | IrOp::BufferFormatLoad { byte_offset, .. }
        | IrOp::BufferFormatStore { byte_offset, .. }
        | IrOp::BufferAtomic { byte_offset, .. } => Some(byte_offset),
        _ => None,
    }) else {
        panic!("shader must access the buffer");
    };
    offset
}

fn assert_indexes_by(module: &IrModule, stride: u32) {
    assert!(!ops(module).any(|op| matches!(op, IrOp::BufferStride { .. })));
    let offset = first_accessed_offset(module);
    for vindex in [0, 1, 7, 31] {
        assert_eq!(
            evaluate_offset(module, offset, vindex),
            u32::from(IMMEDIATE_OFFSET) + vindex * stride
        );
    }
}

#[test]
fn indexed_root_descriptor_accesses_scale_by_the_stride_in_the_inline_descriptor() {
    let accesses: [(&str, [u32; 2]); 9] = [
        ("load dword", mubuf(indexed_access(0x0C))),
        ("load dwordx4", mubuf(indexed_access(0x0E))),
        ("load ubyte", mubuf(indexed_access(0x08))),
        ("store dwordx3", mubuf(indexed_access(0x1F))),
        ("store byte", mubuf(indexed_access(0x18))),
        ("load format xyzw", mubuf(indexed_access(0x03))),
        ("store format x", mubuf(indexed_access(0x04))),
        ("typed load x", mtbuf(indexed_access(0), BUF_FMT_32_UINT)),
        ("atomic add", mubuf(indexed_access(0x32))),
    ];
    for stride in [4, 8, 24, 40, 64, 0x3FFC] {
        for (name, access) in accesses {
            let mut words = inline_descriptor(stride);
            words.extend_from_slice(&access);
            eprintln!("{name} with stride {stride}");
            assert_indexes_by(&lift_root_uav(&terminate(words)), stride);
        }
    }
}

#[test]
fn zero_stride_in_the_inline_descriptor_leaves_the_index_without_effect() {
    for access in [
        mubuf(indexed_access(0x0C)),
        mubuf(indexed_access(0x03)),
        mtbuf(indexed_access(0), BUF_FMT_32_UINT),
    ] {
        let mut words = inline_descriptor(0);
        words.extend_from_slice(&access);
        assert_indexes_by(&lift_root_uav(&terminate(words)), 0);
    }
}

#[test]
fn stride_ignores_descriptor_bits_outside_the_stride_field() {
    let mut words = inline_descriptor(40);
    words[2] |= 0xC000_0000;
    words.extend_from_slice(&mubuf(indexed_access(0x0C)));
    assert_indexes_by(&lift_root_uav(&terminate(words)), 40);
}

#[test]
fn stride_survives_a_loop_that_rebuilds_the_descriptor_word_each_iteration() {
    for stride in [8, 24, 40, 64] {
        let mut words = inline_descriptor(stride);
        words.push(sop1(SOP1_OP_MOV_B32, LOOP_COUNTER_SGPR, INLINE_ZERO));
        let mut body = Vec::new();
        body.extend_from_slice(&mubuf(indexed_access(0x0C)));
        body.push(sop1(SOP1_OP_MOV_B32, DESCRIPTOR_WORD1_SGPR, INLINE_ZERO));
        body.extend_from_slice(&or_stride_into_word1(stride));
        body.push(sop2(
            SOP2_OP_ADD_U32,
            LOOP_COUNTER_SGPR,
            LOOP_COUNTER_SGPR,
            INLINE_ONE,
        ));
        body.push(sopc(SOPC_OP_CMP_LG_U32, LOOP_COUNTER_SGPR, INLINE_FOUR));
        let Ok(body_dwords) = i16::try_from(body.len()) else {
            panic!("loop body must fit a branch offset");
        };
        body.push(sopp(SOPP_OP_CBRANCH_SCC1, -(body_dwords + 1)));
        words.extend(body);

        let module = lift_root_uav(&terminate(words));
        assert!(ops(&module).any(|op| matches!(op, IrOp::LoopMerge { .. })));
        let loop_phis = ops(&module)
            .filter(|op| matches!(op, IrOp::Phi { .. }))
            .count();
        assert!(loop_phis >= 2);
        assert_indexes_by(&module, stride);
    }
}

#[test]
fn table_descriptors_keep_the_stride_of_the_bound_view() {
    let mut words = vec![sop1(SOP1_OP_MOV_B32, 1, INLINE_ZERO)];
    words.extend_from_slice(&smem_soff(0x02, DESCRIPTOR_SGPR, 0, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&mubuf(indexed_access(0x0C)));
    let module = lift_with_user_data(
        &terminate(words),
        UserSgprContent::DescriptorTable {
            parameter: 0,
            max_dword_offset: 0,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        },
    );
    assert!(ops(&module).any(|op| matches!(
        op,
        IrOp::BufferStride {
            fallback_stride: 4,
            ..
        }
    )));
}
