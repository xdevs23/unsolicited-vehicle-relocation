// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    IrInst, IrModule, IrOp, ResourceBinding, ResourceKind, ResourceRef, ScalarType,
    UserSgprContent, UserSgprLayout, UserSgprSlot, ValueId, verify_module,
};

use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, SOP1_OP_MOV_B32,
    SOP2_OP_AND_B32, SOP2_OP_CSELECT_B32, SOP2_OP_LSHR_B64, SOPC_OP_CMP_LG_U32, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_SCC0, SOPP_OP_ENDPGM,
};
use crate::operand::SMEM_SOFFSET_NULL;
use crate::tests_bvh_support::encode_bvh_nsa;
use crate::tests_inline_samplers::{exp_mrt, sop1, sopp};
use crate::tests_ir_eval_ops::{eval_binary, eval_convert, scalar_of};
use crate::tests_resource_heap::resource_heap_layout;
use crate::tests_sampler_heap::{smem_soff, sop2, sopc, try_lift_fragment, v_mov_b32_sgpr};

const LOAD_DWORDS_4: u8 = 0x02;
const BUFFER_LOAD_DWORD: u8 = 0x08;
const TABLE: u8 = 28;
const VIEW: u8 = 8;
const OTHER_VIEW: u8 = 12;
const BASE_UNITS: u8 = 20;
const INLINE: u8 = 4;
const LITERAL: u8 = 255;
const INLINE_ZERO: u8 = 0x80;
const INLINE_EIGHT: u8 = 0x88;
const INLINE_NEG_ONE: u8 = 0xC1;
const BOX_SORT_WORD: u32 = 0x8000_0000;
const BVH_TYPE_WORD: u32 = 0x8900_03FF;
const VADDRS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

fn table_layout() -> UserSgprLayout {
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

fn lift_with(prefix: &[u32], body: &[u32], user_sgprs: u8, layout: UserSgprLayout) -> IrModule {
    let mut words = prefix.to_vec();
    words.extend_from_slice(body);
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = match try_lift_fragment(&words, user_sgprs, layout, None) {
        Ok(module) => module,
        Err(err) => panic!("acceleration structure shader must lift, got {err}"),
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

fn lift_table(body: &[u32]) -> IrModule {
    let prefix = [sop1(SOP1_OP_MOV_B32, TABLE + 1, INLINE_ZERO)];
    lift_with(&prefix, body, 30, table_layout())
}

fn lift_heap(body: &[u32]) -> IrModule {
    let prefix = [
        sop1(SOP1_OP_MOV_B32, TABLE, 4),
        sop1(SOP1_OP_MOV_B32, TABLE + 1, INLINE_ZERO),
    ];
    lift_with(&prefix, body, 8, resource_heap_layout(false).0)
}

fn fetch_view(first_sgpr: u8, slot: u32) -> [u32; 2] {
    smem_soff(
        LOAD_DWORDS_4,
        first_sgpr,
        TABLE,
        SMEM_SOFFSET_NULL,
        slot * 32,
    )
}

fn bvh32_from_base_units(base_units_sgpr: u8) -> Vec<u32> {
    let mut words = vec![
        sop1(SOP1_OP_MOV_B32, INLINE, base_units_sgpr),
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
        &VADDRS[..11],
        true,
        false,
    ));
    words.extend(exp_mrt(0, [12, 13, 14, 15], true));
    words
}

fn trace_view(view_sgpr: u8) -> Vec<u32> {
    let mut words = vec![sop2(SOP2_OP_LSHR_B64, BASE_UNITS, view_sgpr, INLINE_EIGHT)];
    words.extend(bvh32_from_base_units(BASE_UNITS));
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

fn count(module: &IrModule, matches: impl Fn(&IrOp) -> bool) -> usize {
    instructions(module)
        .filter(|inst| matches(&inst.op))
        .count()
}

fn has_kind(module: &IrModule, matches: impl Fn(ResourceKind) -> bool) -> bool {
    let is_match = |binding: &ResourceBinding| matches(binding.kind);
    module.bindings.iter().any(is_match)
}

fn evaluate(module: &IrModule, id: ValueId, addresses: &BTreeMap<u32, u64>) -> u64 {
    let find = |id: ValueId| {
        let Some(inst) = instructions(module).find(|inst| inst.result == Some(id)) else {
            panic!("{id:?} must be defined");
        };
        inst
    };
    let inst = find(id);
    let scalar = scalar_of(inst.result_type);
    match inst.op {
        IrOp::Const { bits } => bits,
        IrOp::Bitcast { value } => evaluate(module, value, addresses),
        IrOp::Convert { value } => eval_convert(
            scalar_of(find(value).result_type),
            scalar,
            evaluate(module, value, addresses),
        ),
        IrOp::Binary { op, lhs, rhs } => eval_binary(
            op,
            scalar,
            evaluate(module, lhs, addresses),
            evaluate(module, rhs, addresses),
        ),
        IrOp::BufferGuestAddress {
            buffer: ResourceRef::Binding(binding),
        } => addresses.get(&binding).copied().unwrap_or(0),
        IrOp::LoadInput { .. } | IrOp::LoadBuiltIn(_) => 0,
        ref other => panic!("unexpected {other:?} in a node address"),
    }
}

#[test]
fn table_view_base_address_becomes_the_node_address() {
    let mut body = fetch_view(VIEW, 3).to_vec();
    body.extend(trace_view(VIEW));
    let module = lift_table(&body);

    let reads = guest_address_reads(&module);
    let [ResourceRef::Binding(binding)] = reads[..] else {
        panic!("one bound view must be read, got {reads:?}");
    };
    assert_eq!(
        count(&module, |op| matches!(op, IrOp::BufferLoad { .. })),
        0
    );
    assert_eq!(
        count(&module, |op| matches!(op, IrOp::GlobalLoad { .. })),
        60
    );
    assert!(has_kind(&module, ResourceKind::is_global_va_table));
    assert!(has_kind(&module, ResourceKind::is_buffer_stride_table));

    let view_base = 0x0012_3456_7800u64;
    let addresses = BTreeMap::from([(binding, view_base)]);
    let node_addresses: Vec<u64> = instructions(&module)
        .filter_map(|inst| match inst.op {
            IrOp::GlobalLoad { addr, .. } => Some(evaluate(&module, addr, &addresses)),
            _ => None,
        })
        .collect();
    assert_eq!(node_addresses.iter().min(), Some(&view_base));
    assert_eq!(node_addresses.iter().max(), Some(&(view_base + 108)));
}

#[test]
fn heap_view_base_address_is_read_through_its_heap_slot() {
    let mut body = fetch_view(VIEW, 7).to_vec();
    body.extend(trace_view(VIEW));
    let module = lift_heap(&body);

    let reads = guest_address_reads(&module);
    let [ResourceRef::Heap { index, .. }] = reads[..] else {
        panic!("one heap view must be read, got {reads:?}");
    };
    assert_eq!(evaluate(&module, index, &BTreeMap::new()), 7);
    assert!(has_kind(&module, ResourceKind::is_global_va_table));
    assert_eq!(
        count(&module, |op| matches!(op, IrOp::BufferLoad { .. })),
        0
    );
}

#[test]
fn selecting_between_two_views_reads_both_base_addresses() {
    let mut body = fetch_view(VIEW, 1).to_vec();
    body.extend(fetch_view(OTHER_VIEW, 2));
    body.push(sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO));
    body.push(sop2(SOP2_OP_CSELECT_B32, 24, VIEW, OTHER_VIEW));
    body.push(sop2(SOP2_OP_CSELECT_B32, 25, VIEW + 1, OTHER_VIEW + 1));
    body.extend(trace_view(24));
    let module = lift_table(&body);
    let mut bindings: Vec<u32> = guest_address_reads(&module)
        .into_iter()
        .filter_map(|read| match read {
            ResourceRef::Binding(binding) => Some(binding),
            ResourceRef::Heap { .. } => None,
        })
        .collect();
    bindings.sort_unstable();
    bindings.dedup();
    assert_eq!(bindings.len(), 2);
}

#[test]
fn view_that_is_loaded_from_and_traced_keeps_its_binding_for_the_load() {
    let mut body = fetch_view(VIEW, 3).to_vec();
    body.extend(smem_soff(
        BUFFER_LOAD_DWORD,
        24,
        VIEW,
        SMEM_SOFFSET_NULL,
        16,
    ));
    body.extend([v_mov_b32_sgpr(16, 24)]);
    body.extend(exp_mrt(1, [16; 4], false));
    body.extend(trace_view(VIEW));
    let module = lift_table(&body);
    let loads: Vec<ResourceRef> = instructions(&module)
        .filter_map(|inst| match inst.op {
            IrOp::BufferLoad { buffer, .. } => Some(buffer),
            _ => None,
        })
        .collect();
    assert_eq!(loads, guest_address_reads(&module));
}

#[test]
fn views_used_only_as_buffers_read_no_guest_address() {
    let mut load = fetch_view(VIEW, 7).to_vec();
    load.extend(smem_soff(
        BUFFER_LOAD_DWORD,
        24,
        VIEW,
        SMEM_SOFFSET_NULL,
        16,
    ));
    load.extend([v_mov_b32_sgpr(16, 24)]);
    load.extend(exp_mrt(0, [16; 4], true));
    for module in [lift_table(&load), lift_heap(&load)] {
        assert_eq!(guest_address_reads(&module), []);
        assert!(!has_kind(&module, ResourceKind::is_global_va_table));
        assert!(!has_kind(&module, ResourceKind::is_buffer_stride_table));
    }
}

#[test]
fn register_reuse_across_branches_is_not_a_guest_address_read() {
    let view_path = [
        fetch_view(VIEW, 3).to_vec(),
        smem_soff(BUFFER_LOAD_DWORD, 24, VIEW, SMEM_SOFFSET_NULL, 16).to_vec(),
        vec![sopp(SOPP_OP_BRANCH, 2)],
    ]
    .concat();
    let Ok(skip) = i16::try_from(view_path.len()) else {
        panic!("branch offset overflow");
    };
    let mut body = vec![
        sopc(SOPC_OP_CMP_LG_U32, 0, INLINE_ZERO),
        sopp(SOPP_OP_CBRANCH_SCC0, skip),
    ];
    body.extend(view_path);
    body.push(sop1(SOP1_OP_MOV_B32, VIEW, INLINE_ZERO + 2));
    body.push(sop1(SOP1_OP_MOV_B32, 24, INLINE_ZERO + 3));
    body.push(sop2(SOP2_OP_AND_B32, 25, VIEW, INLINE_EIGHT));
    body.extend([v_mov_b32_sgpr(16, 24), v_mov_b32_sgpr(17, 25)]);
    body.extend(exp_mrt(0, [16, 17, 16, 17], true));
    let module = lift_table(&body);
    assert_eq!(guest_address_reads(&module), []);
    assert!(!has_kind(&module, ResourceKind::is_global_va_table));
}

#[test]
fn node_loads_use_the_high_half_of_a_64_bit_node_pointer() {
    let zero_base = [
        sop1(SOP1_OP_MOV_B32, INLINE, INLINE_ZERO),
        sop1(SOP1_OP_MOV_B32, INLINE + 1, LITERAL),
        BOX_SORT_WORD,
        sop1(SOP1_OP_MOV_B32, INLINE + 2, INLINE_NEG_ONE),
        sop1(SOP1_OP_MOV_B32, INLINE + 3, LITERAL),
        BVH_TYPE_WORD,
    ];
    let mut body = zero_base.to_vec();
    body.extend(crate::tests_ir_eval::vop1_mov_lit(0, 0x2468_AF05));
    body.extend(crate::tests_ir_eval::vop1_mov_lit(1, 0x0000_0002));
    body.extend(encode_bvh_nsa(
        MIMG_OP_IMAGE_BVH64_INTERSECT_RAY,
        0xF,
        12,
        INLINE,
        &VADDRS,
        true,
        false,
    ));
    body.extend(exp_mrt(0, [12, 13, 14, 15], true));
    let module = lift_table(&body);
    let lowest = instructions(&module)
        .filter_map(|inst| match inst.op {
            IrOp::GlobalLoad { addr, .. } => Some(evaluate(&module, addr, &BTreeMap::new())),
            _ => None,
        })
        .min();
    assert_eq!(lowest, Some(0x0000_0002_2468_AF00 << 3));
    assert!(instructions(&module).all(|inst| {
        match inst.op {
            IrOp::GlobalLoad { addr, .. } => instructions(&module).any(|def| {
                def.result == Some(addr) && scalar_of(def.result_type) == ScalarType::U64
            }),
            _ => true,
        }
    }));
}
