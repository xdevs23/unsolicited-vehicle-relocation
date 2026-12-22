// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BufferFormatAccess, IrInst, IrModule, IrOp, IrType, ResourceKind, ResourceRef, ScalarType,
    ValueId, verify_module,
};

use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::tests_buffer_idxen::{
    BufferEnc, SOFFSET_INLINE_ZERO, find_inst, fixed_binding, has_stride_table_binding,
    lift_vertex, mubuf, sopp,
};
use crate::tests_exec_waterfall::{mubuf_store_dword, sop1};

const SRC_EXEC_LO: u8 = 126;
const SRC_LITERAL: u8 = 255;
const VIEW: ResourceRef = ResourceRef::Binding(0);

const fn typed_access(op: u8, idxen: bool) -> BufferEnc {
    BufferEnc {
        op,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: !idxen,
        idxen,
    }
}

fn assert_verified(module: &IrModule) {
    if let Err(err) = verify_module(module) {
        panic!("lifted module failed IR verification: {err:?}");
    }
}

fn lift_store(op: u8, idxen: bool) -> IrModule {
    let store = mubuf(typed_access(op, idxen));
    let words = [store[0], store[1], sopp(SOPP_OP_ENDPGM, 0)];
    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    assert_verified(&module);
    module
}

fn lift_load(op: u8, idxen: bool, registers: u8, kind: ResourceKind) -> IrModule {
    let mut words = mubuf(typed_access(op, idxen)).to_vec();
    for register in 0..registers {
        words.extend(mubuf_store_dword(4 + register, u16::from(register) * 4));
    }
    words.push(sopp(SOPP_OP_ENDPGM, 0));
    let module = lift_vertex(&words, vec![fixed_binding(0, kind)]);
    assert_verified(&module);
    module
}

fn format_loads(module: &IrModule) -> Vec<(ResourceRef, BufferFormatAccess, IrType)> {
    module.blocks[0]
        .instructions
        .iter()
        .filter_map(|inst| match inst.op {
            IrOp::BufferFormatLoad { buffer, access, .. } => {
                Some((buffer, access, inst.result_type))
            }
            _ => None,
        })
        .collect()
}

fn count_raw_loads(module: &IrModule) -> usize {
    module.blocks[0]
        .instructions
        .iter()
        .filter(|inst| matches!(inst.op, IrOp::BufferLoad { .. }))
        .count()
}

struct FormatStore {
    access: BufferFormatAccess,
    value: ValueId,
    predicate: Option<ValueId>,
}

fn format_stores(ops: &[IrInst]) -> Vec<FormatStore> {
    ops.iter()
        .filter_map(|inst| match inst.op {
            IrOp::BufferFormatStore {
                buffer,
                access,
                value,
                predicate,
                ..
            } => {
                assert_eq!(buffer, VIEW);
                Some(FormatStore {
                    access,
                    value,
                    predicate,
                })
            }
            _ => None,
        })
        .collect()
}

#[test]
fn mubuf_format_loads_defer_decoding_to_the_bound_view() {
    for idxen in [false, true] {
        for components in 1..=4u8 {
            let module = lift_load(
                components - 1,
                idxen,
                components,
                ResourceKind::StorageBuffer,
            );
            let access = BufferFormatAccess::dwords(components);
            assert_eq!(
                format_loads(&module),
                vec![(VIEW, access, access.value_type())]
            );
            assert_eq!(count_raw_loads(&module), 0);
            assert!(has_stride_table_binding(&module));
        }
    }
}

#[test]
fn mubuf_dword_loads_ignore_the_view_format() {
    for (op, dwords) in [(0x0C, 1), (0x0D, 2), (0x0F, 3), (0x0E, 4)] {
        let module = lift_load(op, false, dwords, ResourceKind::StorageBuffer);
        assert_eq!(format_loads(&module), Vec::new());
        assert_eq!(count_raw_loads(&module), usize::from(dwords));
        assert!(!has_stride_table_binding(&module));
    }
}

#[test]
fn mubuf_d16_format_loads_pack_two_components_per_register() {
    for (op, components, registers) in [(0x80, 1, 1), (0x81, 2, 1), (0x82, 3, 2), (0x83, 4, 2)] {
        let module = lift_load(op, true, registers, ResourceKind::StorageBuffer);
        let access = BufferFormatAccess::halves(components);
        assert_eq!(access.register_dwords(), registers);
        assert_eq!(
            format_loads(&module),
            vec![(VIEW, access, access.value_type())]
        );
    }
}

#[test]
fn constant_buffer_format_loads_read_whole_float_components() {
    let module = lift_load(0x03, true, 4, ResourceKind::UniformBuffer);
    assert_eq!(format_loads(&module), Vec::new());
    assert_eq!(count_raw_loads(&module), 4);
    assert!(!has_stride_table_binding(&module));
}

#[test]
fn mubuf_format_stores_pass_all_components_to_one_typed_store() {
    for idxen in [false, true] {
        for (op, access) in [
            (0x04, BufferFormatAccess::dwords(1)),
            (0x05, BufferFormatAccess::dwords(2)),
            (0x06, BufferFormatAccess::dwords(3)),
            (0x07, BufferFormatAccess::dwords(4)),
            (0x84, BufferFormatAccess::halves(1)),
            (0x87, BufferFormatAccess::halves(4)),
        ] {
            let module = lift_store(op, idxen);
            assert!(has_stride_table_binding(&module));
            let ops = &module.blocks[0].instructions;
            let stores = format_stores(ops);
            assert_eq!(stores.len(), 1);
            assert_eq!(stores[0].access, access);
            assert_eq!(stores[0].predicate, None);
            assert_eq!(
                find_inst(ops, stores[0].value).result_type,
                access.value_type()
            );
        }
    }
}

#[test]
fn mubuf_format_store_is_predicated_on_the_active_lane() {
    let store = mubuf(typed_access(0x07, true));
    let words = [
        sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
        0x0000_000F,
        store[0],
        store[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];
    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    assert_verified(&module);
    let ops = &module.blocks[0].instructions;
    let stores = format_stores(ops);
    assert_eq!(stores.len(), 1);
    let Some(predicate) = stores[0].predicate else {
        panic!("expected the active lane predicate");
    };
    assert_eq!(
        find_inst(ops, predicate).result_type,
        IrType::Scalar(ScalarType::Bool)
    );
}

#[test]
fn mubuf_dword_stores_write_every_dword_unconditionally() {
    for idxen in [false, true] {
        let module = lift_store(0x1E, idxen);
        assert_eq!(has_stride_table_binding(&module), idxen);
        let ops = &module.blocks[0].instructions;
        assert!(format_stores(ops).is_empty());
        let predicates: Vec<Option<ValueId>> = ops
            .iter()
            .filter_map(|inst| match inst.op {
                IrOp::BufferStore { predicate, .. } => Some(predicate),
                _ => None,
            })
            .collect();
        assert_eq!(predicates, vec![None; 4]);
    }
}
