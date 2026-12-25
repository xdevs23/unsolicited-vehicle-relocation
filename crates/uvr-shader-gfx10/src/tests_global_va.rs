// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BinaryOp, BindingCount, DecodedContainer, GLOBAL_VA_TABLE_BINDING,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, IrInst, IrModule, IrOp, IrType, IsaLifterSlot,
    RegisterContract, ResourceBinding, ResourceKind, RootArgumentKind, RootArgumentLayout,
    ScalarType, ShaderError, ShaderStage, UserSgprContent, UserSgprLayout, UserSgprSlot, ValueId,
    WaveSize,
};

use crate::lift_ds_sub_dword::{FLAT_OP_STORE_BYTE, FLAT_OP_STORE_SHORT};
use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::operand::{FLAT_SADDR_OFF, FLAT_SADDR_OFF_LEGACY, SMEM_SOFFSET_M0, SMEM_SOFFSET_NULL};
use crate::register;
use crate::tests_exec_waterfall::{mubuf_store_dword, sop1, sopp};
use crate::tests_ir_eval::{eval_module_with_global_mem, vop1_mov_lit};
use crate::tests_sampler_heap::{smem_soff, v_mov_b32_sgpr};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn flat_segment_saddr(
    segment: u8,
    op: u8,
    vdst: u8,
    addr: u8,
    data: u8,
    saddr: u8,
    offset: i16,
) -> [u32; 2] {
    let off_bits = u32::from(u16::from_ne_bytes(offset.to_ne_bytes())) & 0x0FFF;
    let w0 = (0x37u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(segment & 0x3) << 14)
        | off_bits;
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(saddr & 0x7F) << 16)
        | (u32::from(data) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn global_inst_saddr(op: u8, vdst: u8, addr: u8, data: u8, saddr: u8, offset: i16) -> [u32; 2] {
    flat_segment_saddr(2, op, vdst, addr, data, saddr, offset)
}

fn try_lift_compute_with_root_constants(
    words: &[u32],
    root_constant_dwords: u32,
    first_sgpr: u8,
) -> Result<IrModule, ShaderError> {
    let Ok(rc_u8) = u8::try_from(root_constant_dwords) else {
        panic!("root constant dword count {root_constant_dwords} exceeds u8");
    };
    let (root_layout, user_sgpr_layout) = if root_constant_dwords > 0 {
        (
            Some(RootArgumentLayout::new(vec![
                RootArgumentKind::RootConstants {
                    num_32bit_values: root_constant_dwords,
                },
            ])),
            UserSgprLayout {
                slots: vec![UserSgprSlot {
                    first_sgpr,
                    content: UserSgprContent::RootConstants {
                        parameter: 0,
                        dword_offset: 0,
                        count_dwords: root_constant_dwords,
                    },
                }],
                spilled_slots: Vec::new(),
            },
        )
    } else {
        (None, UserSgprLayout::default())
    };
    let container = DecodedContainer {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: first_sgpr.saturating_add(rc_u8),
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout,
        content_digest: [0x91; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    lifter.lift(&container, root_layout.as_ref())
}

fn lift_compute_with_root_constants(
    words: &[u32],
    root_constant_dwords: u32,
    first_sgpr: u8,
) -> IrModule {
    match try_lift_compute_with_root_constants(words, root_constant_dwords, first_sgpr) {
        Ok(module) => module,
        Err(err) => panic!("expected compute shader to lift cleanly, got {err}"),
    }
}

fn eval_u64_expr(
    id: ValueId,
    defs: &BTreeMap<ValueId, &IrInst>,
    root_consts: &BTreeMap<(u32, u32), u32>,
) -> u64 {
    let inst = defs[&id];
    match inst.op {
        IrOp::Const { bits } => bits,
        IrOp::LoadRootConstant { parameter, dword } => u64::from(root_consts[&(parameter, dword)]),
        IrOp::Convert { value } => {
            let src = eval_u64_expr(value, defs, root_consts);
            match inst.result_type {
                IrType::Scalar(ScalarType::U64 | ScalarType::U32) => src & 0xFFFF_FFFF,
                other => panic!("unexpected convert type {other:?}"),
            }
        }
        IrOp::Binary { op, lhs, rhs } => {
            let l = eval_u64_expr(lhs, defs, root_consts);
            let r = eval_u64_expr(rhs, defs, root_consts);
            match op {
                BinaryOp::Add => l.wrapping_add(r),
                BinaryOp::BitAnd => l & r,
                BinaryOp::BitOr => l | r,
                BinaryOp::Shl => {
                    let Ok(shift) = u32::try_from(r & 63) else {
                        panic!("shift mask exceeds u32");
                    };
                    l.wrapping_shl(shift)
                }
                other => panic!("unexpected binary op {other:?}"),
            }
        }
        ref other => panic!("unexpected expr op {other:?}"),
    }
}

#[test]
fn lifts_global_load_and_store_with_sgpr_saddr_vaddr_carry_and_negative_offset() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0240));
    words.extend_from_slice(&global_inst_saddr(0x0D, 2, 0, 0, 2, -16));
    words.extend_from_slice(&global_inst_saddr(0x1D, 0, 0, 2, 2, 32));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute_with_root_constants(&words, 2, 2);
    assert!(module.bindings.contains(&ResourceBinding::new(
        GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        GLOBAL_VA_TABLE_BINDING,
        ResourceKind::GlobalVaTable,
        BindingCount::Fixed(1),
    )));

    let ops = &module.blocks[0].instructions;
    let defs: BTreeMap<ValueId, &IrInst> = ops
        .iter()
        .filter_map(|inst| inst.result.map(|id| (id, inst)))
        .collect();
    let root_consts = BTreeMap::from([((0u32, 0u32), 0xFFFF_FF00u32), ((0, 1), 0x0000_0005)]);

    let load_addrs: Vec<u64> = ops
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::GlobalLoad { addr, .. } => Some(eval_u64_expr(addr, &defs, &root_consts)),
            _ => None,
        })
        .collect();
    let store_addrs: Vec<u64> = ops
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::GlobalStore { addr, .. } => Some(eval_u64_expr(addr, &defs, &root_consts)),
            _ => None,
        })
        .collect();

    assert_eq!(
        load_addrs,
        vec![0x0000_0006_0000_0130, 0x0000_0006_0000_0134]
    );
    assert_eq!(
        store_addrs,
        vec![0x0000_0006_0000_0160, 0x0000_0006_0000_0164]
    );
}

#[test]
fn lifts_global_load_with_null_saddr_64bit_vgpr_pair_and_negative_offset() {
    for null_saddr in [FLAT_SADDR_OFF, FLAT_SADDR_OFF_LEGACY] {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0008));
        words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0003));
        words.extend_from_slice(&global_inst_saddr(0x0C, 2, 0, 0, null_saddr, -16));
        words.extend_from_slice(&mubuf_store_dword(2, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));

        let module = lift_compute_with_root_constants(&words, 0, 0);
        let ops = &module.blocks[0].instructions;
        let defs: BTreeMap<ValueId, &IrInst> = ops
            .iter()
            .filter_map(|inst| inst.result.map(|id| (id, inst)))
            .collect();
        let empty = BTreeMap::new();
        let load_addrs: Vec<u64> = ops
            .iter()
            .filter_map(|inst| match inst.op {
                IrOp::GlobalLoad { addr, .. } => Some(eval_u64_expr(addr, &defs, &empty)),
                _ => None,
            })
            .collect();
        assert_eq!(
            load_addrs,
            vec![0x0000_0002_FFFF_FFF8],
            "saddr={null_saddr:#04x} must wrap across 32-bit boundary in 64-bit math"
        );
    }
}

#[test]
fn rejects_scratch_segment_and_unsupported_special_saddr_values() {
    let mut scratch_words = Vec::new();
    scratch_words.extend_from_slice(&vop1_mov_lit(0, 0x100));
    scratch_words.extend_from_slice(&flat_segment_saddr(1, 0x0C, 2, 0, 0, FLAT_SADDR_OFF, 0));
    scratch_words.push(sopp(SOPP_OP_ENDPGM, 0));
    assert!(matches!(
        try_lift_compute_with_root_constants(&scratch_words, 0, 0),
        Err(ShaderError::UnsupportedInstruction { opcode: 0x0C, .. })
    ));

    for bad_saddr in [1u8, 3, 5, 103, 105, 106, 107, 108, 123, 124, 126] {
        let mut words = Vec::new();
        words.extend_from_slice(&vop1_mov_lit(0, 0x40));
        words.extend_from_slice(&global_inst_saddr(0x0C, 2, 0, 0, bad_saddr, 0));
        words.push(sopp(SOPP_OP_ENDPGM, 0));
        assert!(
            matches!(
                try_lift_compute_with_root_constants(&words, 0, 0),
                Err(ShaderError::UnsupportedInstruction { opcode: 0x0C, .. })
            ),
            "saddr={bad_saddr} must be rejected"
        );
    }
}

#[test]
fn global_sub_dword_store_uses_cas_rmw_on_64bit_address_without_corrupting_neighbors() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0100));
    words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0005));
    words.extend_from_slice(&vop1_mov_lit(2, 0x1234_56AB));
    words.extend_from_slice(&global_inst_saddr(
        FLAT_OP_STORE_BYTE,
        0,
        0,
        2,
        FLAT_SADDR_OFF,
        1,
    ));
    words.extend_from_slice(&global_inst_saddr(
        FLAT_OP_STORE_SHORT,
        0,
        0,
        2,
        FLAT_SADDR_OFF,
        2,
    ));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute_with_root_constants(&words, 0, 0);
    assert!(module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::GlobalAtomicCompareExchange { .. }))
    }));
    assert!(!module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::GlobalAtomic { .. }))
    }));

    let target_addr = 0x0000_0005_0000_0100u64;
    let initial = BTreeMap::from([(target_addr, 0xDDCC_BBAAu32)]);
    let (_, global_mem) = eval_module_with_global_mem(&module, initial);
    assert_eq!(global_mem.get(&target_addr), Some(&0x56AB_ABAA));
}

fn eval_global_load_addrs(module: &IrModule, root_consts: &BTreeMap<(u32, u32), u32>) -> Vec<u64> {
    let ops = &module.blocks[0].instructions;
    let defs: BTreeMap<ValueId, &IrInst> = ops
        .iter()
        .filter_map(|inst| inst.result.map(|id| (id, inst)))
        .collect();
    ops.iter()
        .filter_map(|inst| match inst.op {
            IrOp::GlobalLoad { addr, .. } => Some(eval_u64_expr(addr, &defs, root_consts)),
            _ => None,
        })
        .collect()
}

#[test]
fn lifts_2sgpr_smem_load_from_root_constant_64bit_va_to_global_load() {
    let mut words = Vec::new();
    words.extend_from_slice(&smem_soff(0x01, 6, 2, 4, 0x10));
    words.push(v_mov_b32_sgpr(0, 6));
    words.push(v_mov_b32_sgpr(1, 7));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.extend_from_slice(&mubuf_store_dword(1, 4));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute_with_root_constants(&words, 3, 2);
    assert!(module.bindings.contains(&ResourceBinding::new(
        GLOBAL_VA_TABLE_DESCRIPTOR_SET,
        GLOBAL_VA_TABLE_BINDING,
        ResourceKind::GlobalVaTable,
        BindingCount::Fixed(1),
    )));

    let root_consts = BTreeMap::from([
        ((0u32, 0u32), 0xFFFF_FFF0u32),
        ((0, 1), 0x0000_0002),
        ((0, 2), 0x0000_0020),
    ]);
    assert_eq!(
        eval_global_load_addrs(&module, &root_consts),
        vec![0x0000_0003_0000_0020, 0x0000_0003_0000_0024]
    );
}

#[test]
fn lifts_2sgpr_smem_load_with_null_soffset_and_negative_offset() {
    let neg_12_21bit = u32::from_ne_bytes((-12i32).to_ne_bytes()) & 0x001F_FFFF;
    let mut words = Vec::new();
    words.extend_from_slice(&smem_soff(0x00, 6, 2, SMEM_SOFFSET_NULL, neg_12_21bit));
    words.push(v_mov_b32_sgpr(0, 6));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute_with_root_constants(&words, 2, 2);
    let root_consts = BTreeMap::from([((0u32, 0u32), 0x0000_0004u32), ((0, 1), 0x0000_0001)]);
    assert_eq!(
        eval_global_load_addrs(&module, &root_consts),
        vec![0x0000_0000_FFFF_FFF8]
    );
}

fn lift_stage_words(
    stage: ShaderStage,
    words: &[u32],
    user_sgpr_layout: UserSgprLayout,
    digest: u8,
) -> IrModule {
    let container = DecodedContainer {
        stage,
        hw_stage: stage,
        bytecode: words_to_bytes(words),
        bindings: Vec::new(),
        register_contract: RegisterContract {
            user_sgpr_count: 2,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: if stage == ShaderStage::Compute {
                [64, 1, 1]
            } else {
                [1, 1, 1]
            },
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout,
        content_digest: [digest; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(m) => m,
        Err(err) => panic!("expected {stage:?} shader to lift cleanly, got {err}"),
    }
}

#[test]
fn does_not_steal_resource_heap_smem_load_into_global_load() {
    let mut words = Vec::new();
    words.push(sop1(SOP1_OP_MOV_B32, 1, 0x80));
    words.extend_from_slice(&smem_soff(0x02, 4, 0, SMEM_SOFFSET_NULL, 0));
    words.extend_from_slice(&smem_soff(0x00, 8, 4, SMEM_SOFFSET_NULL, 0));
    words.push(v_mov_b32_sgpr(0, 8));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_stage_words(
        ShaderStage::Compute,
        &words,
        UserSgprLayout {
            slots: vec![UserSgprSlot {
                first_sgpr: 0,
                content: UserSgprContent::ResourceHeapBase,
            }],
            spilled_slots: Vec::new(),
        },
        0x92,
    );
    assert!(!module.blocks.iter().any(|b| {
        b.instructions
            .iter()
            .any(|i| matches!(i.op, IrOp::GlobalLoad { .. }))
    }));
}

#[test]
fn lifts_2sgpr_smem_load_with_m0_soffset() {
    let mut words = Vec::new();
    words.push(sop1(SOP1_OP_MOV_B32, SMEM_SOFFSET_M0, 0x80 + 0x20));
    words.extend_from_slice(&smem_soff(0x00, 6, 2, SMEM_SOFFSET_M0, 0x10));
    words.push(v_mov_b32_sgpr(0, 6));
    words.extend_from_slice(&mubuf_store_dword(0, 0));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_compute_with_root_constants(&words, 2, 2);
    let root_consts = BTreeMap::from([((0u32, 0u32), 0x0000_1000u32), ((0, 1), 0x0000_0004)]);
    assert_eq!(
        eval_global_load_addrs(&module, &root_consts),
        vec![0x0000_0004_0000_1030]
    );
}

#[test]
fn fragment_sub_dword_global_store_guards_cas_loop_with_helper_invocation() {
    let mut words = Vec::new();
    words.extend_from_slice(&vop1_mov_lit(0, 0x0000_0100));
    words.extend_from_slice(&vop1_mov_lit(1, 0x0000_0005));
    words.extend_from_slice(&vop1_mov_lit(2, 0x0000_00AB));
    words.extend_from_slice(&global_inst_saddr(
        FLAT_OP_STORE_BYTE,
        0,
        0,
        2,
        FLAT_SADDR_OFF,
        1,
    ));
    words.push(sopp(SOPP_OP_ENDPGM, 0));

    let module = lift_stage_words(
        ShaderStage::Fragment,
        &words,
        UserSgprLayout::default(),
        0x93,
    );
    let has_op = |pred: fn(&IrOp) -> bool| {
        module
            .blocks
            .iter()
            .any(|b| b.instructions.iter().any(|i| pred(&i.op)))
    };
    assert!(has_op(|op| matches!(op, IrOp::IsHelperInvocation)));
    assert!(has_op(|op| matches!(
        op,
        IrOp::GlobalAtomicCompareExchange { .. }
    )));
}
