// SPDX-License-Identifier: MIT

use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BinaryOp, BindingCount,
    BuiltInKind, DecodedContainer, IrInst, IrModule, IrOp, IrType, IsaLifterSlot, RegisterContract,
    ResourceBinding, ResourceKind, ResourceRef, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::opcodes::SOPP_OP_ENDPGM;
use crate::register;

pub(crate) const SOFFSET_INLINE_ZERO: u8 = 0x80;
const BUF_FMT_32_UINT: u8 = 20;
const BUF_FMT_32_32_UINT: u8 = 62;

#[derive(Clone, Copy)]
pub(crate) struct BufferEnc {
    pub(crate) op: u8,
    pub(crate) vdata: u8,
    pub(crate) vaddr: u8,
    pub(crate) srsrc: u8,
    pub(crate) soffset: u8,
    pub(crate) offset: u16,
    pub(crate) offen: bool,
    pub(crate) idxen: bool,
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn sopp(op: u8, simm16: i16) -> u32 {
    (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(u16::from_ne_bytes(simm16.to_ne_bytes()))
}

fn exp_out(target: u8, en: u8, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26) | (u32::from(target & 0x3F) << 4) | u32::from(en & 0xF);
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

pub(crate) fn mubuf(enc: BufferEnc) -> [u32; 2] {
    let w0 = (0x38u32 << 26)
        | (u32::from(enc.op) << 18)
        | (u32::from(enc.idxen) << 13)
        | (u32::from(enc.offen) << 12)
        | u32::from(enc.offset & 0x0FFF);
    let w1 = (u32::from(enc.soffset) << 24)
        | (u32::from((enc.srsrc / 4) & 0x1F) << 16)
        | (u32::from(enc.vdata) << 8)
        | u32::from(enc.vaddr);
    [w0, w1]
}

pub(crate) fn mtbuf(enc: BufferEnc, format: u8) -> [u32; 2] {
    let w0 = (0x3Au32 << 26)
        | (u32::from(format & 0x7F) << 19)
        | (u32::from(enc.op & 0x7) << 16)
        | (u32::from(enc.idxen) << 13)
        | (u32::from(enc.offen) << 12)
        | u32::from(enc.offset & 0x0FFF);
    let w1 = (u32::from(enc.soffset) << 24)
        | (u32::from((enc.op >> 3) & 1) << 21)
        | (u32::from((enc.srsrc / 4) & 0x1F) << 16)
        | (u32::from(enc.vdata) << 8)
        | u32::from(enc.vaddr);
    [w0, w1]
}

pub(crate) fn fixed_binding(binding: u32, kind: ResourceKind) -> ResourceBinding {
    ResourceBinding::new(0, binding, kind, BindingCount::Fixed(1))
}

fn vop1_mov_v(vdst: u8, vsrc: u8) -> u32 {
    (0x3Fu32 << 25) | (u32::from(vdst) << 17) | (1u32 << 9) | (256u32 + u32::from(vsrc))
}

pub(crate) fn lift_vertex(words: &[u32], bindings: Vec<ResourceBinding>) -> IrModule {
    let container = DecodedContainer {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        bytecode: words_to_bytes(words),
        bindings,
        register_contract: RegisterContract {
            user_sgpr_count: 16,
            input_vgpr_count: 4,
            wave_size: WaveSize::Wave32,
            workgroup_size: [1, 1, 1],
            workgroup_id_enables: [false; 3],
            interpolants: Vec::new(),
            vertex_inputs: Vec::new(),
            fragment_attr_locations: Vec::new(),
            mesh: None,
            ps_stage: None,
            vs_stage: None,
        },
        user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
        content_digest: [13u8; 32],
    };
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(lifter) = store.one::<IsaLifterSlot>() else {
        panic!("gfx10 lifter must be registered");
    };
    match lifter.lift(&container, None) {
        Ok(module) => module,
        Err(err) => panic!("expected buffer idxen shader to lift cleanly, got {err}"),
    }
}

pub(crate) fn find_inst(ops: &[IrInst], id: ValueId) -> &IrInst {
    let Some(inst) = ops.iter().find(|i| i.result == Some(id)) else {
        panic!("missing IR instruction for {id:?}");
    };
    inst
}

pub(crate) fn has_stride_table_binding(module: &IrModule) -> bool {
    module.bindings.iter().any(|b| {
        b.set == BUFFER_STRIDE_TABLE_DESCRIPTOR_SET
            && b.binding == BUFFER_STRIDE_TABLE_BINDING
            && b.kind == ResourceKind::BufferStrideTable
            && b.count == BindingCount::Fixed(1)
    })
}

fn buffer_loads(ops: &[IrInst]) -> Vec<(u32, ValueId)> {
    ops.iter()
        .filter_map(|i| match i.op {
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(binding_index),
                byte_offset,
                ..
            } => Some((binding_index, byte_offset)),
            _ => None,
        })
        .collect()
}

fn eval_u32_expr(ops: &[IrInst], id: ValueId, vertex_id: u32, instance_id: u32) -> u32 {
    let inst = find_inst(ops, id);
    assert_eq!(inst.result_type, IrType::Scalar(ScalarType::U32));
    let rec = |v| eval_u32_expr(ops, v, vertex_id, instance_id);
    match inst.op {
        IrOp::Const { bits } => {
            u32::try_from(bits).unwrap_or_else(|_| panic!("u32 constant out of range: {bits}"))
        }
        IrOp::BufferStride {
            fallback_stride, ..
        } => fallback_stride,
        IrOp::LoadBuiltIn(BuiltInKind::VertexId) => vertex_id,
        IrOp::LoadBuiltIn(BuiltInKind::InstanceId) => instance_id,
        IrOp::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => rec(lhs).wrapping_add(rec(rhs)),
        IrOp::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } => rec(lhs).wrapping_mul(rec(rhs)),
        ref other => panic!("unexpected op in buffer offset expression: {other:?}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrideExpr {
    Const(u64),
    Dynamic(u32, u32),
}

fn collect_mul_strides(ops: &[IrInst], id: ValueId, out: &mut Vec<StrideExpr>) {
    if let IrOp::Binary { op, lhs, rhs } = find_inst(ops, id).op {
        if op == BinaryOp::Mul {
            match find_inst(ops, rhs).op {
                IrOp::Const { bits } => out.push(StrideExpr::Const(bits)),
                IrOp::BufferStride {
                    buffer: ResourceRef::Binding(binding_index),
                    fallback_stride,
                } => out.push(StrideExpr::Dynamic(binding_index, fallback_stride)),
                _ => {}
            }
        }
        collect_mul_strides(ops, lhs, out);
        collect_mul_strides(ops, rhs, out);
    }
}

#[test]
fn mubuf_load_dwordx4_and_format_xyzw_idxen_scales_vindex_by_16_bytes() {
    let load_dwordx4 = mubuf(BufferEnc {
        op: 0x0E,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: false,
        idxen: true,
    });
    let load_format_xyzw = mubuf(BufferEnc {
        op: 0x03,
        vdata: 8,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: false,
        idxen: true,
    });
    let exp0 = exp_out(12, 0xF, [4, 5, 6, 7]);
    let exp1 = exp_out(32, 0xF, [8, 9, 10, 11]);
    let words = [
        load_dwordx4[0],
        load_dwordx4[1],
        load_format_xyzw[0],
        load_format_xyzw[1],
        exp0[0],
        exp0[1],
        exp1[0],
        exp1[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];

    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::UniformBuffer)]);
    assert!(!has_stride_table_binding(&module));
    let ops = &module.blocks[0].instructions;
    let loads = buffer_loads(ops);
    assert_eq!(loads.len(), 8);

    for &(binding, off) in &loads {
        assert_eq!(binding, 0);
        assert!(!matches!(find_inst(ops, off).op, IrOp::Const { .. }));
        let mut strides = Vec::new();
        collect_mul_strides(ops, off, &mut strides);
        assert_eq!(strides, vec![StrideExpr::Const(16)]);
    }

    for vertex_id in [0u32, 3, 7] {
        let offsets: Vec<u32> = loads
            .iter()
            .map(|&(_, off)| eval_u32_expr(ops, off, vertex_id, 99))
            .collect();
        let base = vertex_id * 16;
        assert_eq!(
            offsets,
            vec![
                base,
                base + 4,
                base + 8,
                base + 12,
                base,
                base + 4,
                base + 8,
                base + 12,
            ]
        );
    }
}

#[test]
fn mubuf_load_dword_idxen_uses_16_byte_stride_for_cbv_and_4_byte_for_storage_buffer() {
    let cbv_load = mubuf(BufferEnc {
        op: 0x0C,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: false,
        idxen: true,
    });
    let ssbo_load = mubuf(BufferEnc {
        op: 0x0C,
        vdata: 5,
        vaddr: 0,
        srsrc: 4,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 0,
        offen: false,
        idxen: true,
    });
    let exp0 = exp_out(12, 0x3, [4, 5, 0, 0]);
    let words = [
        cbv_load[0],
        cbv_load[1],
        ssbo_load[0],
        ssbo_load[1],
        exp0[0],
        exp0[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];

    let module = lift_vertex(
        &words,
        vec![
            fixed_binding(0, ResourceKind::UniformBuffer),
            fixed_binding(1, ResourceKind::StorageBuffer),
        ],
    );
    assert!(has_stride_table_binding(&module));
    let ops = &module.blocks[0].instructions;
    let loads = buffer_loads(ops);
    assert_eq!(loads.len(), 2);
    assert_eq!(loads[0].0, 0);
    assert_eq!(loads[1].0, 1);

    let mut cbv_strides = Vec::new();
    collect_mul_strides(ops, loads[0].1, &mut cbv_strides);
    assert_eq!(cbv_strides, vec![StrideExpr::Const(16)]);

    let mut ssbo_strides = Vec::new();
    collect_mul_strides(ops, loads[1].1, &mut ssbo_strides);
    assert_eq!(ssbo_strides, vec![StrideExpr::Dynamic(1, 4)]);

    for vertex_id in [1u32, 5, 11] {
        assert_eq!(eval_u32_expr(ops, loads[0].1, vertex_id, 0), vertex_id * 16);
        assert_eq!(eval_u32_expr(ops, loads[1].1, vertex_id, 0), vertex_id * 4);
    }
}

#[test]
fn mubuf_idxen_and_offen_reads_vindex_voffset_pair_with_imm_and_soffset() {
    let load_x2 = mubuf(BufferEnc {
        op: 0x0D,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO + 32,
        offset: 24,
        offen: true,
        idxen: true,
    });
    let exp0 = exp_out(12, 0x3, [4, 5, 0, 0]);
    let words = [
        vop1_mov_v(1, 3),
        load_x2[0],
        load_x2[1],
        exp0[0],
        exp0[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];

    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::StorageBuffer)]);
    assert!(has_stride_table_binding(&module));
    let ops = &module.blocks[0].instructions;
    let loads = buffer_loads(ops);
    assert_eq!(loads.len(), 2);

    let mut strides = Vec::new();
    collect_mul_strides(ops, loads[0].1, &mut strides);
    assert_eq!(strides, vec![StrideExpr::Dynamic(0, 8)]);

    for (vertex_id, instance_id) in [(2u32, 100u32), (5, 12)] {
        let base = 24 + vertex_id * 8 + instance_id + 32;
        assert_eq!(eval_u32_expr(ops, loads[0].1, vertex_id, instance_id), base);
        assert_eq!(
            eval_u32_expr(ops, loads[1].1, vertex_id, instance_id),
            base + 4
        );
    }
}

#[test]
fn mtbuf_idxen_and_offen_combines_vindex_voffset_imm_and_soffset() {
    let load_cbv = mtbuf(
        BufferEnc {
            op: 0,
            vdata: 4,
            vaddr: 0,
            srsrc: 0,
            soffset: SOFFSET_INLINE_ZERO + 4,
            offset: 12,
            offen: true,
            idxen: true,
        },
        BUF_FMT_32_UINT,
    );
    let store_ssbo = mtbuf(
        BufferEnc {
            op: 5,
            vdata: 4,
            vaddr: 0,
            srsrc: 4,
            soffset: SOFFSET_INLINE_ZERO + 16,
            offset: 8,
            offen: true,
            idxen: true,
        },
        BUF_FMT_32_32_UINT,
    );
    let words = [
        vop1_mov_v(1, 3),
        load_cbv[0],
        load_cbv[1],
        store_ssbo[0],
        store_ssbo[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];

    let module = lift_vertex(
        &words,
        vec![
            fixed_binding(0, ResourceKind::UniformBuffer),
            fixed_binding(1, ResourceKind::StorageBuffer),
        ],
    );
    assert!(has_stride_table_binding(&module));
    let ops = &module.blocks[0].instructions;
    let loads = buffer_loads(ops);
    let stores: Vec<(u32, ValueId)> = ops
        .iter()
        .filter_map(|i| match i.op {
            IrOp::BufferStore {
                buffer: ResourceRef::Binding(binding_index),
                byte_offset,
                ..
            } => Some((binding_index, byte_offset)),
            _ => None,
        })
        .collect();
    assert_eq!(loads.len(), 1);
    assert_eq!(stores.len(), 2);
    assert_eq!(loads[0].0, 0);
    assert_eq!(stores[0].0, 1);
    assert_eq!(stores[1].0, 1);

    for (vertex_id, instance_id) in [(3u32, 40u32), (6, 20)] {
        assert_eq!(
            eval_u32_expr(ops, loads[0].1, vertex_id, instance_id),
            12 + vertex_id * 16 + instance_id + 4
        );
        let store_base = 8 + vertex_id * 8 + instance_id + 16;
        assert_eq!(
            eval_u32_expr(ops, stores[0].1, vertex_id, instance_id),
            store_base
        );
        assert_eq!(
            eval_u32_expr(ops, stores[1].1, vertex_id, instance_id),
            store_base + 4
        );
    }
}

#[test]
fn mubuf_offen_only_without_idxen_reads_unscaled_voffset_from_vaddr() {
    let load_offen = mubuf(BufferEnc {
        op: 0x0C,
        vdata: 4,
        vaddr: 0,
        srsrc: 0,
        soffset: SOFFSET_INLINE_ZERO,
        offset: 16,
        offen: true,
        idxen: false,
    });
    let exp0 = exp_out(12, 0x1, [4, 0, 0, 0]);
    let words = [
        load_offen[0],
        load_offen[1],
        exp0[0],
        exp0[1],
        sopp(SOPP_OP_ENDPGM, 0),
    ];

    let module = lift_vertex(&words, vec![fixed_binding(0, ResourceKind::UniformBuffer)]);
    assert!(!has_stride_table_binding(&module));
    let ops = &module.blocks[0].instructions;
    let loads = buffer_loads(ops);
    assert_eq!(loads.len(), 1);

    let mut strides = Vec::new();
    collect_mul_strides(ops, loads[0].1, &mut strides);
    assert_eq!(strides, Vec::<StrideExpr>::new());

    for vertex_id in [0u32, 12, 64] {
        assert_eq!(
            eval_u32_expr(ops, loads[0].1, vertex_id, 999),
            16 + vertex_id
        );
    }
}
