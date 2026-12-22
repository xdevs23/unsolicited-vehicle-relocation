// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, ComparePredicate, IrInst, IrModule, IrOp, IrType, ResourceKind, ResourceRef,
    ScalarType, ValueId, verify_module,
};

use crate::opcodes::{SOP1_OP_MOV_B32, SOPP_OP_ENDPGM};
use crate::tests_buffer_idxen::{
    BufferEnc, SOFFSET_INLINE_ZERO, find_inst, fixed_binding, has_stride_table_binding,
    lift_vertex, mtbuf, mubuf, sopp,
};
use crate::tests_exec_waterfall::sop1;

const SRC_EXEC_LO: u8 = 126;
const SRC_LITERAL: u8 = 255;

struct BufferStoreRec {
    binding_index: u32,
    byte_offset: ValueId,
    predicate: Option<ValueId>,
}

fn buffer_stores(ops: &[IrInst]) -> Vec<BufferStoreRec> {
    ops.iter()
        .filter_map(|i| match i.op {
            IrOp::BufferStore {
                buffer: ResourceRef::Binding(binding_index),
                byte_offset,
                predicate,
                ..
            } => Some(BufferStoreRec {
                binding_index,
                byte_offset,
                predicate,
            }),
            _ => None,
        })
        .collect()
}

fn stride_insts(ops: &[IrInst]) -> Vec<(ValueId, u32, u32)> {
    ops.iter()
        .filter_map(|i| match (i.result, &i.op) {
            (
                Some(id),
                IrOp::BufferStride {
                    buffer: ResourceRef::Binding(binding_index),
                    fallback_stride,
                },
            ) => Some((id, *binding_index, *fallback_stride)),
            _ => None,
        })
        .collect()
}

fn assert_verified(module: &IrModule) {
    if let Err(err) = verify_module(module) {
        panic!("lifted module failed IR verification: {err:?}");
    }
}

fn assert_stride_ge_const(ops: &[IrInst], cmp_id: ValueId, stride_id: ValueId, min_bytes: u64) {
    let cmp_inst = find_inst(ops, cmp_id);
    assert_eq!(cmp_inst.result_type, IrType::Scalar(ScalarType::Bool));
    let IrOp::Compare {
        predicate: ComparePredicate::Ge,
        lhs,
        rhs,
    } = cmp_inst.op
    else {
        panic!("expected Compare(Ge), got {:?}", cmp_inst.op);
    };
    assert_eq!(lhs, stride_id);
    let rhs_inst = find_inst(ops, rhs);
    assert_eq!(rhs_inst.result_type, IrType::Scalar(ScalarType::U32));
    assert_eq!(rhs_inst.op, IrOp::Const { bits: min_bytes });
}

fn offset_uses_stride(ops: &[IrInst], id: ValueId, stride_id: ValueId) -> bool {
    if id == stride_id {
        return true;
    }
    match find_inst(ops, id).op {
        IrOp::Binary { lhs, rhs, .. } => {
            offset_uses_stride(ops, lhs, stride_id) || offset_uses_stride(ops, rhs, stride_id)
        }
        _ => false,
    }
}

#[test]
fn mubuf_store_format_xyzw_idxen_predicates_upper_lanes_on_shared_stride() {
    let store = mubuf(BufferEnc {
        op: 0x07,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: false,
        idxen: true,
    });
    let words = [store[0], store[1], sopp(SOPP_OP_ENDPGM, 0)];

    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    assert_verified(&module);
    assert!(has_stride_table_binding(&module));

    let ops = &module.blocks[0].instructions;
    let strides = stride_insts(ops);
    assert_eq!(strides.len(), 1);
    let (stride_id, binding, fallback) = strides[0];
    assert_eq!((binding, fallback), (0, 16));

    let stores = buffer_stores(ops);
    assert_eq!(stores.len(), 4);
    assert_eq!(stores[0].binding_index, 0);
    assert!(offset_uses_stride(ops, stores[0].byte_offset, stride_id));
    assert_eq!(stores[0].predicate, None);

    for (lane, min_bytes) in [(1usize, 8u64), (2, 12), (3, 16)] {
        assert_eq!(stores[lane].binding_index, 0);
        let Some(pred_id) = stores[lane].predicate else {
            panic!("expected stride predicate on formatted store lane {lane}");
        };
        assert_stride_ge_const(ops, pred_id, stride_id, min_bytes);
    }
}

#[test]
fn mubuf_store_format_xyzw_without_idxen_emits_stride_and_predicates_upper_lanes() {
    let store = mubuf(BufferEnc {
        op: 0x07,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: true,
        idxen: false,
    });
    let words = [store[0], store[1], sopp(SOPP_OP_ENDPGM, 0)];

    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    assert_verified(&module);
    assert!(has_stride_table_binding(&module));

    let ops = &module.blocks[0].instructions;
    let strides = stride_insts(ops);
    assert_eq!(strides.len(), 1);
    let (stride_id, binding, fallback) = strides[0];
    assert_eq!((binding, fallback), (0, 16));

    let stores = buffer_stores(ops);
    assert_eq!(stores.len(), 4);
    assert!(!offset_uses_stride(ops, stores[0].byte_offset, stride_id));
    assert_eq!(stores[0].predicate, None);

    for (lane, min_bytes) in [(1usize, 8u64), (2, 12), (3, 16)] {
        let Some(pred_id) = stores[lane].predicate else {
            panic!("expected stride predicate on formatted store lane {lane}");
        };
        assert_stride_ge_const(ops, pred_id, stride_id, min_bytes);
    }
}

#[test]
fn mubuf_store_format_xyzw_combines_stride_predicate_with_active_lane_exec() {
    for idxen in [true, false] {
        let store = mubuf(BufferEnc {
            op: 0x07,
            vdata: 4,
            vaddr: 0,
            srsrc: 0,
            soffset: SOFFSET_INLINE_ZERO,
            offset: 0,
            offen: !idxen,
            idxen,
        });
        let words = [
            sop1(SOP1_OP_MOV_B32, SRC_EXEC_LO, SRC_LITERAL),
            0x0000_000Fu32,
            store[0],
            store[1],
            sopp(SOPP_OP_ENDPGM, 0),
        ];

        let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
        assert_verified(&module);
        assert!(has_stride_table_binding(&module));

        let ops = &module.blocks[0].instructions;
        let strides = stride_insts(ops);
        assert_eq!(strides.len(), 1);
        let (stride_id, binding, fallback) = strides[0];
        assert_eq!((binding, fallback), (0, 16));

        let stores = buffer_stores(ops);
        assert_eq!(stores.len(), 4);
        let Some(exec_pred) = stores[0].predicate else {
            panic!("expected EXEC predicate on lane 0 (idxen={idxen})");
        };

        for (lane, min_bytes) in [(1usize, 8u64), (2, 12), (3, 16)] {
            let Some(pred_id) = stores[lane].predicate else {
                panic!("expected combined predicate on lane {lane} (idxen={idxen})");
            };
            let and_inst = find_inst(ops, pred_id);
            assert_eq!(and_inst.result_type, IrType::Scalar(ScalarType::Bool));
            let IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
            } = and_inst.op
            else {
                panic!("expected BinaryOp::BitAnd predicate, got {:?}", and_inst.op);
            };
            assert_eq!(lhs, exec_pred);
            assert_stride_ge_const(ops, rhs, stride_id, min_bytes);
        }
    }
}

#[test]
fn mubuf_store_dwordx4_does_not_add_stride_predicates_to_upper_lanes() {
    for idxen in [false, true] {
        let store = mubuf(BufferEnc {
            op: 0x1E,
            vdata: 4,
            vaddr: 0,
            srsrc: 0,
            soffset: SOFFSET_INLINE_ZERO,
            offset: 0,
            offen: !idxen,
            idxen,
        });
        let words = [store[0], store[1], sopp(SOPP_OP_ENDPGM, 0)];

        let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
        assert_verified(&module);
        assert_eq!(has_stride_table_binding(&module), idxen);

        let ops = &module.blocks[0].instructions;
        assert_eq!(stride_insts(ops).len(), usize::from(idxen));

        let stores = buffer_stores(ops);
        assert_eq!(stores.len(), 4);
        for store_rec in &stores {
            assert_eq!(store_rec.predicate, None);
        }
    }
}

#[test]
fn mtbuf_store_format_xyzw_predicates_upper_lanes_on_stride() {
    for (op, idxen) in [(7u8, true), (7u8, false), (15u8, true)] {
        let store = mtbuf(
            BufferEnc {
                op,
                vdata: 4,
                vaddr: 0,
                srsrc: 0,
                soffset: SOFFSET_INLINE_ZERO,
                offset: 0,
                offen: !idxen,
                idxen,
            },
            0x14,
        );
        let words = [store[0], store[1], sopp(SOPP_OP_ENDPGM, 0)];

        let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
        assert_verified(&module);
        assert!(has_stride_table_binding(&module));

        let ops = &module.blocks[0].instructions;
        let strides = stride_insts(ops);
        assert_eq!(strides.len(), 1);
        let (stride_id, binding, fallback) = strides[0];
        assert_eq!((binding, fallback), (0, 16));

        let stores = buffer_stores(ops);
        assert_eq!(stores.len(), 4);
        assert_eq!(stores[0].predicate, None);
        for (lane, min_bytes) in [(1usize, 8u64), (2, 12), (3, 16)] {
            let Some(pred_id) = stores[lane].predicate else {
                panic!("expected stride predicate on MTBUF lane {lane} (op={op}, idxen={idxen})");
            };
            assert_stride_ge_const(ops, pred_id, stride_id, min_bytes);
        }
    }
}

#[test]
fn mubuf_store_format_x_without_idxen_skips_stride_lookup() {
    let store = mubuf(BufferEnc {
        op: 0x04,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: true,
        idxen: false,
    });
    let words = [store[0], store[1], sopp(SOPP_OP_ENDPGM, 0)];

    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    assert_verified(&module);
    assert!(!has_stride_table_binding(&module));

    let ops = &module.blocks[0].instructions;
    assert_eq!(stride_insts(ops), Vec::new());
    let stores = buffer_stores(ops);
    assert_eq!(stores.len(), 1);
    assert_eq!(stores[0].predicate, None);
}
