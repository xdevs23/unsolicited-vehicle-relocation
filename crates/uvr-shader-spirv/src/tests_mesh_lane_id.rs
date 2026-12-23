// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{BuiltIn, Decoration, Op};
use uvr_shader_core::{
    BlockId, BuiltInKind, IrBlock, IrInst, IrModule, IrOp, IrType, MeshContract,
    MeshOutputTopology, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;

const U32_T: IrType = IrType::Scalar(ScalarType::U32);

fn count_body_op(words: &[u32], op: Op) -> usize {
    let spv = decode_spirv_module(words);
    spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|inst| inst.class.opcode == op)
        .count()
}

fn blk(id: u32, instructions: Vec<IrInst>) -> IrBlock {
    IrBlock {
        id: BlockId(id),
        instructions,
    }
}

fn mesh_module(wave_size: WaveSize, blocks: Vec<IrBlock>) -> IrModule {
    IrModule {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        wave_size,
        workgroup_size: [128, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: Some(MeshContract {
            threads: 128,
            max_vertices: 64,
            max_primitives: 32,
            topology: MeshOutputTopology::Triangles,
            lds_bytes: 256,
            mesh_stride: 64,
            outputs: Vec::new(),
        }),
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks,
    }
}

fn find_builtin_var(spv: &rspirv::dr::Module, builtin: BuiltIn) -> Option<u32> {
    spv.annotations.iter().find_map(|ann| {
        if ann.class.opcode == Op::Decorate
            && ann.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && ann.operands.get(2) == Some(&Operand::BuiltIn(builtin))
        {
            ann.operands[0].id_ref_any()
        } else {
            None
        }
    })
}

#[test]
fn wave64_mesh_narrowed_to_wave32_computes_subgroup_lane_from_local_index_and_63() {
    let module = mesh_module(
        WaveSize::Wave64,
        vec![blk(
            0,
            vec![
                val(
                    0,
                    U32_T,
                    IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId),
                ),
                val(1, U32_T, IrOp::Const { bits: 0 }),
                void_op(IrOp::SharedStore {
                    byte_offset: ValueId(1),
                    value: ValueId(0),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        )],
    );

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("wave64 mesh narrowed to wave32 must emit");
    };
    validate_spirv(&bin.words);

    let spv = decode_spirv_module(&bin.words);
    let local_idx_var = find_builtin_var(&spv, BuiltIn::LocalInvocationIndex);
    assert!(local_idx_var.is_some());
    assert!(find_builtin_var(&spv, BuiltIn::SubgroupLocalInvocationId).is_none());

    let const_63_ids: Vec<u32> = spv
        .types_global_values
        .iter()
        .filter_map(|inst| {
            (inst.class.opcode == Op::Constant
                && inst.operands.first() == Some(&Operand::LiteralBit32(63)))
            .then_some(inst.result_id)
            .flatten()
        })
        .collect();
    let body_insts: Vec<_> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .collect();
    let loaded_local_idx_ids: Vec<u32> = body_insts
        .iter()
        .filter_map(|inst| {
            (inst.class.opcode == Op::Load
                && inst.operands.first().and_then(Operand::id_ref_any) == local_idx_var)
                .then_some(inst.result_id)
                .flatten()
        })
        .collect();
    assert!(body_insts.iter().any(|inst| {
        inst.class.opcode == Op::BitwiseAnd
            && inst
                .operands
                .first()
                .and_then(Operand::id_ref_any)
                .is_some_and(|id| loaded_local_idx_ids.contains(&id))
            && inst
                .operands
                .get(1)
                .and_then(Operand::id_ref_any)
                .is_some_and(|id| const_63_ids.contains(&id))
    }));
}

#[test]
fn wave64_mesh_on_native_wave64_target_keeps_subgroup_local_invocation_id() {
    let mut wave64_target = target_wave32_max();
    wave64_target.subgroup_size = 64;
    wave64_target.subgroup_min_size = Some(32);
    wave64_target.subgroup_max_size = Some(64);

    let module = mesh_module(
        WaveSize::Wave64,
        vec![blk(
            0,
            vec![
                val(
                    0,
                    U32_T,
                    IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId),
                ),
                val(1, U32_T, IrOp::Const { bits: 0 }),
                void_op(IrOp::SharedStore {
                    byte_offset: ValueId(1),
                    value: ValueId(0),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        )],
    );

    let Ok(bin) = emit_via_registry(&module, &wave64_target) else {
        panic!("wave64 mesh on native wave64 target must emit");
    };
    validate_spirv(&bin.words);

    let spv = decode_spirv_module(&bin.words);
    assert!(find_builtin_var(&spv, BuiltIn::SubgroupLocalInvocationId).is_some());
    assert_eq!(count_body_op(&bin.words, Op::BitwiseAnd), 0);
}
