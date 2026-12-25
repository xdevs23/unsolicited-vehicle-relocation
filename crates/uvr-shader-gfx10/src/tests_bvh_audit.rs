// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rustc_hash::FxHashSet;
use uvr_shader_core::{
    BlockId, ComparePredicate, IndexUniformity, IrBlock, IrInst, IrModule, IrOp, IrType,
    ResourceRef, ScalarType, UserSgprContent, UserSgprLayout, UserSgprSlot, ValueId, verify_module,
};

use crate::dense_val::DenseValSet;
use crate::descriptor_index_uses::restore_index_uses;
use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, SOP1_OP_MOV_B32, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32,
    SOP2_OP_CSELECT_B32, SOP2_OP_LSHR_B64, SOPC_OP_CMP_LG_U32, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_bvh_support::{encode_bvh_nsa, sopp};
use crate::tests_inline_samplers::{exp_mrt, sop1};
use crate::tests_resource_heap::resource_heap_layout;
use crate::tests_sampler_heap::{smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr};

const LOAD_DWORDS_4: u8 = 0x02;
const BUFFER_LOAD_DWORD: u8 = 0x08;
const BUFFER_LOAD_DWORDX2: u8 = 0x09;
const TABLE: u8 = 28;
const VIEW: u8 = 8;
const OTHER_VIEW: u8 = 12;
const LOADED_ADDR: u8 = 16;
const MERGED: u8 = 24;
const BASE_UNITS: u8 = 20;
const INLINE: u8 = 4;
const LITERAL: u8 = 255;
const INLINE_ZERO: u8 = 0x80;
const INLINE_EIGHT: u8 = 0x88;
const INLINE_NEG_ONE: u8 = 0xC1;
const BOX_SORT_WORD: u32 = 0x8000_0000;
const BVH_TYPE_WORD: u32 = 0x8900_03FF;
const VADDRS: [u8; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

pub(crate) fn table_layout() -> UserSgprLayout {
    UserSgprLayout {
        slots: vec![UserSgprSlot {
            first_sgpr: TABLE,
            content: UserSgprContent::DescriptorTable {
                parameter: 0,
                max_dword_offset: 64,
            },
        }],
        spilled_slots: Vec::new(),
    }
}

fn lift_fragment_with(
    prefix: &[u32],
    body: &[u32],
    user_sgprs: u8,
    layout: UserSgprLayout,
) -> IrModule {
    let mut words = prefix.to_vec();
    words.extend_from_slice(body);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = match try_lift_fragment(&words, user_sgprs, layout, None) {
        Ok(module) => module,
        Err(err) => panic!("shader must lift cleanly, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

pub(crate) fn lift_table(body: &[u32]) -> IrModule {
    let prefix = [sop1(SOP1_OP_MOV_B32, TABLE + 1, INLINE_ZERO)];
    lift_fragment_with(&prefix, body, 30, table_layout())
}

fn lift_heap(body: &[u32]) -> IrModule {
    let prefix = [
        sop1(SOP1_OP_MOV_B32, TABLE, 4),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, INLINE_ZERO),
    ];
    lift_fragment_with(&prefix, body, 8, resource_heap_layout(false).0)
}

pub(crate) fn fetch_view(first_sgpr: u8, slot: u32) -> [u32; 2] {
    smem_soff(
        LOAD_DWORDS_4,
        first_sgpr,
        TABLE,
        SMEM_SOFFSET_NULL,
        slot * 32,
    )
}

fn trace_from_pair(pair_sgpr: u8) -> Vec<u32> {
    let mut words = vec![
        sop2(SOP2_OP_LSHR_B64, BASE_UNITS, pair_sgpr, INLINE_EIGHT),
        sop1(SOP1_OP_MOV_B32, INLINE, BASE_UNITS),
        sop1(SOP1_OP_MOV_B32, INLINE + 1, LITERAL),
        BOX_SORT_WORD,
        sop1(SOP1_OP_MOV_B32, INLINE + 2, INLINE_NEG_ONE),
        sop1(SOP1_OP_MOV_B32, INLINE + 3, LITERAL),
        BVH_TYPE_WORD,
    ];
    words.extend(encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        INLINE,
        &VADDRS,
        true,
        false,
    ));
    words.extend(exp_mrt(0, [12, 13, 14, 15], true));
    words
}

fn instructions(module: &IrModule) -> impl Iterator<Item = &IrInst> {
    module.blocks.iter().flat_map(|block| &block.instructions)
}

fn guest_address_reads(module: &IrModule) -> Vec<ResourceRef> {
    instructions(module)
        .filter_map(|inst| match inst.op {
            IrOp::BufferGuestAddress { buffer } => Some(buffer),
            _ => None,
        })
        .collect()
}

#[test]
fn cselect_merging_view_with_loaded_address_emits_guest_address_for_table_and_heap() {
    let mut body = fetch_view(VIEW, 3).to_vec();
    body.extend(fetch_view(OTHER_VIEW, 5));
    body.extend(smem_soff(
        BUFFER_LOAD_DWORDX2,
        LOADED_ADDR,
        OTHER_VIEW,
        SMEM_SOFFSET_NULL,
        0,
    ));
    body.push(sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO));
    body.push(sop2(SOP2_OP_CSELECT_B32, MERGED, VIEW, LOADED_ADDR));
    body.push(sop2(
        SOP2_OP_CSELECT_B32,
        MERGED + 1,
        VIEW + 1,
        LOADED_ADDR + 1,
    ));
    body.extend(trace_from_pair(MERGED));

    let table_mod = lift_table(&body);
    assert!(
        guest_address_reads(&table_mod)
            .iter()
            .any(|read| matches!(read, ResourceRef::Binding(_)))
    );

    let heap_mod = lift_heap(&body);
    assert!(
        guest_address_reads(&heap_mod)
            .iter()
            .any(|read| matches!(read, ResourceRef::Heap { .. }))
    );
}

#[test]
fn cfg_phi_merging_view_with_loaded_address_emits_guest_address_for_table_and_heap() {
    let mut branch1 = fetch_view(VIEW, 3).to_vec();
    branch1.push(sop1(SOP1_OP_MOV_B32, MERGED, VIEW));
    branch1.push(sop1(SOP1_OP_MOV_B32, MERGED + 1, VIEW + 1));
    let branch2 = [
        fetch_view(OTHER_VIEW, 5).to_vec(),
        smem_soff(
            BUFFER_LOAD_DWORDX2,
            MERGED,
            OTHER_VIEW,
            SMEM_SOFFSET_NULL,
            0,
        )
        .to_vec(),
    ]
    .concat();
    let Ok(skip_branch2) = i16::try_from(branch2.len()) else {
        panic!("branch2 offset overflow");
    };
    branch1.push(sopp(SOPP_OP_BRANCH, skip_branch2));
    let Ok(skip_branch1) = i16::try_from(branch1.len()) else {
        panic!("branch1 offset overflow");
    };
    let mut body = vec![
        sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO),
        sopp(SOPP_OP_CBRANCH_SCC0, skip_branch1),
    ];
    body.extend(branch1);
    body.extend(branch2);
    body.extend(trace_from_pair(MERGED));

    let table_mod = lift_table(&body);
    assert!(
        guest_address_reads(&table_mod)
            .iter()
            .any(|read| matches!(read, ResourceRef::Binding(_)))
    );

    let heap_mod = lift_heap(&body);
    assert!(
        guest_address_reads(&heap_mod)
            .iter()
            .any(|read| matches!(read, ResourceRef::Heap { .. }))
    );
}

#[test]
fn loop_carried_phi_advancing_view_address_emits_guest_address() {
    let mut body = fetch_view(VIEW, 3).to_vec();
    body.push(sop1(SOP1_OP_MOV_B32, MERGED, VIEW));
    body.push(sop1(SOP1_OP_MOV_B32, MERGED + 1, VIEW + 1));
    let loop_start = body.len();
    body.push(sop2(SOP2_OP_LSHR_B64, BASE_UNITS, MERGED, INLINE_EIGHT));
    body.push(sop1(SOP1_OP_MOV_B32, INLINE, BASE_UNITS));
    body.push(sop1(SOP1_OP_MOV_B32, INLINE + 1, LITERAL));
    body.push(BOX_SORT_WORD);
    body.push(sop1(SOP1_OP_MOV_B32, INLINE + 2, INLINE_NEG_ONE));
    body.push(sop1(SOP1_OP_MOV_B32, INLINE + 3, LITERAL));
    body.push(BVH_TYPE_WORD);
    body.extend(encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY,
        0xF,
        12,
        INLINE,
        &VADDRS,
        true,
        false,
    ));
    body.push(sop2(SOP2_OP_ADD_U32, MERGED, MERGED, LITERAL));
    body.push(64);
    body.push(sop2(SOP2_OP_ADDC_U32, MERGED + 1, MERGED + 1, INLINE_ZERO));
    body.push(sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO));
    let Ok(back) = i16::try_from(body.len() + 1 - loop_start) else {
        panic!("loop offset overflow");
    };
    body.push(sopp(SOPP_OP_CBRANCH_SCC0, -back));
    body.extend(exp_mrt(0, [12, 13, 14, 15], true));

    let module = lift_table(&body);
    assert!(
        guest_address_reads(&module)
            .iter()
            .any(|read| matches!(read, ResourceRef::Binding(_)))
    );
}

#[test]
fn binding_selector_compare_stays_on_binding_ids_when_view_reads_guest_address() {
    let mut body = fetch_view(VIEW, 1).to_vec();
    body.extend(fetch_view(OTHER_VIEW, 2));
    body.push(sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO));
    for word in 0..4u8 {
        body.push(sop2(
            SOP2_OP_CSELECT_B32,
            MERGED + word,
            VIEW + word,
            OTHER_VIEW + word,
        ));
    }
    body.extend(smem_soff(
        BUFFER_LOAD_DWORD,
        26,
        MERGED,
        SMEM_SOFFSET_NULL,
        0,
    ));
    body.push(v_mov_b32_sgpr(16, 26));
    body.extend(exp_mrt(1, [16; 4], false));
    body.extend(trace_from_pair(VIEW));
    let module = lift_table(&body);
    assert_ne!(guest_address_reads(&module), Vec::new());

    let guest_addr_defs: FxHashSet<ValueId> = instructions(&module)
        .filter(|inst| matches!(inst.op, IrOp::BufferGuestAddress { .. }))
        .filter_map(|inst| inst.result)
        .collect();
    let uses_guest_addr = |root: ValueId| -> bool {
        let mut stack = vec![root];
        let mut seen = FxHashSet::default();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if guest_addr_defs.contains(&v) {
                return true;
            }
            if let Some(def) = instructions(&module).find(|inst| inst.result == Some(v)) {
                def.op.visit_uses(&mut |u| stack.push(u));
            }
        }
        false
    };
    let selector_compares: Vec<_> = instructions(&module)
        .filter_map(|inst| match inst.op {
            IrOp::Compare {
                predicate: ComparePredicate::Eq,
                lhs,
                rhs,
            } => Some((lhs, rhs)),
            _ => None,
        })
        .collect();
    assert_ne!(selector_compares, Vec::new());
    assert!(
        selector_compares
            .iter()
            .any(|&(lhs, rhs)| !uses_guest_addr(lhs) && !uses_guest_addr(rhs))
    );
}

#[test]
fn restore_index_uses_copies_masked_write_flag_to_cloned_index_carriers() {
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let bool_ty = IrType::Scalar(ScalarType::Bool);
    let mut blocks = vec![IrBlock {
        id: BlockId(0),
        instructions: vec![
            IrInst {
                result: Some(ValueId(0)),
                result_type: u32_ty,
                op: IrOp::Const { bits: 7 },
            },
            IrInst {
                result: Some(ValueId(1)),
                result_type: u32_ty,
                op: IrOp::Const { bits: 9 },
            },
            IrInst {
                result: Some(ValueId(2)),
                result_type: bool_ty,
                op: IrOp::Const { bits: 1 },
            },
            IrInst {
                result: Some(ValueId(3)),
                result_type: u32_ty,
                op: IrOp::BufferByteLength {
                    buffer: ResourceRef::Heap {
                        index: ValueId(0),
                        uniformity: IndexUniformity::DrawUniform,
                    },
                },
            },
            IrInst {
                result: Some(ValueId(4)),
                result_type: u32_ty,
                op: IrOp::Select {
                    cond: ValueId(2),
                    if_true: ValueId(3),
                    if_false: ValueId(1),
                },
            },
            IrInst {
                result: Some(ValueId(5)),
                result_type: u32_ty,
                op: IrOp::BufferLoad {
                    buffer: ResourceRef::Heap {
                        index: ValueId(4),
                        uniformity: IndexUniformity::NonUniform,
                    },
                    byte_offset: ValueId(0),
                    coherent: false,
                },
            },
            IrInst {
                result: None,
                result_type: IrType::Void,
                op: IrOp::Return,
            },
        ],
    }];
    let index_of_base_word = BTreeMap::from([(ValueId(3), ValueId(0))]);
    let mut masked_writes = DenseValSet::default();
    masked_writes.insert(ValueId(4));
    let mapped = restore_index_uses(
        &mut blocks,
        &index_of_base_word,
        &FxHashSet::default(),
        &mut masked_writes,
    );
    let Some(&cloned_select) = mapped.get(&ValueId(4)) else {
        panic!("select carrier must be cloned");
    };
    assert_ne!(cloned_select, ValueId(4));
    assert!(masked_writes.contains(cloned_select));
}
