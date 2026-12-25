// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, Op};
use uvr_shader_core::{
    BindingCount, BlockId, BuiltInKind, ComparePredicate, EmissionErrorKind, IrBlock, IrInst,
    IrModule, IrOp, IrType, LoweringFeatureFlags, MemoryScope, MeshContract, MeshOutputParam,
    MeshOutputTopology, ResourceBinding, ResourceKind, ResourceRef, RootArgumentKind,
    RootArgumentLayout, ScalarType, ShaderError, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::validate_spirv;

const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const F32_T: IrType = IrType::Scalar(ScalarType::F32);
const BOOL_T: IrType = IrType::Scalar(ScalarType::Bool);
const VEC4_F32: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::F32,
};

fn mesh_contract(topology: MeshOutputTopology) -> MeshContract {
    MeshContract {
        threads: 32,
        max_vertices: 64,
        max_primitives: 32,
        topology,
        lds_bytes: 512,
        mesh_stride: 64,
        outputs: vec![
            MeshOutputParam {
                param: 0,
                row: 0,
                per_primitive: false,
            },
            MeshOutputParam {
                param: 1,
                row: 1,
                per_primitive: true,
            },
        ],
    }
}

fn build_triangle_mesh_setup_insts() -> Vec<IrInst> {
    vec![
        val(
            0,
            U32_T,
            IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
        ),
        val(1, U32_T, IrOp::Const { bits: 0 }),
        val(2, U32_T, IrOp::Const { bits: 3 }),
        val(3, U32_T, IrOp::Const { bits: 1 }),
        val(
            4,
            U32_T,
            IrOp::LoadRootConstant {
                parameter: 0,
                dword: 0,
            },
        ),
        val(
            5,
            U32_T,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(0),
                byte_offset: ValueId(1),
                coherent: false,
            },
        ),
        void_op(IrOp::SharedStore {
            byte_offset: ValueId(1),
            value: ValueId(4),
            predicate: None,
        }),
        void_op(IrOp::Barrier {
            execution: Some(MemoryScope::Workgroup),
            memory: MemoryScope::Workgroup,
        }),
        val(
            6,
            U32_T,
            IrOp::SharedLoad {
                byte_offset: ValueId(1),
            },
        ),
        void_op(IrOp::SetMeshOutputs {
            vertex_count: ValueId(2),
            primitive_count: ValueId(3),
        }),
    ]
}

fn build_triangle_mesh_body_insts() -> Vec<IrInst> {
    let mut insts = build_triangle_mesh_setup_insts();
    insts.extend([
        val(7, F32_T, IrOp::Convert { value: ValueId(6) }),
        val(8, F32_T, IrOp::Convert { value: ValueId(5) }),
        val(
            9,
            F32_T,
            IrOp::Const {
                bits: u64::from(1.0_f32.to_bits()),
            },
        ),
        val(
            10,
            VEC4_F32,
            IrOp::Construct {
                elements: vec![ValueId(7), ValueId(8), ValueId(7), ValueId(9)],
            },
        ),
        val(
            11,
            BOOL_T,
            IrOp::Compare {
                predicate: ComparePredicate::Lt,
                lhs: ValueId(0),
                rhs: ValueId(2),
            },
        ),
        void_op(IrOp::StoreMeshPosition {
            value: ValueId(10),
            predicate: Some(ValueId(11)),
        }),
        void_op(IrOp::StoreMeshOutput {
            location: 0,
            per_primitive: false,
            value: ValueId(10),
            predicate: Some(ValueId(11)),
        }),
        void_op(IrOp::StoreMeshOutput {
            location: 1,
            per_primitive: true,
            value: ValueId(10),
            predicate: None,
        }),
        val(
            12,
            U32_T,
            IrOp::Const {
                bits: (2 << 20) | (1 << 10),
            },
        ),
        void_op(IrOp::StoreMeshPrimitive {
            packed_indices: ValueId(12),
            predicate: Some(ValueId(11)),
        }),
        void_op(IrOp::Return),
    ]);
    insts
}

#[test]
fn emits_and_validates_full_triangle_mesh_shader_with_lds_and_per_primitive_outputs() {
    let module = IrModule {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        root_argument_layout: RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
            num_32bit_values: 1,
        }]),
        mesh: Some(mesh_contract(MeshOutputTopology::Triangles)),
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: build_triangle_mesh_body_insts(),
        }],
    };

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("full mesh shader must emit cleanly");
    };
    validate_spirv(&bin.words);

    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::MeshShadingEXT));
    assert!(
        spv.extensions
            .iter()
            .any(|e| e.operands == [Operand::LiteralString(String::from("SPV_EXT_mesh_shader"))])
    );
    assert!(spv.entry_points.iter().any(|ep| {
        ep.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::MeshEXT))
    }));
    assert!(spv.execution_modes.iter().any(|m| {
        m.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::OutputVertices))
            && m.operands.get(2) == Some(&Operand::LiteralBit32(64))
    }));
    assert!(spv.execution_modes.iter().any(|m| {
        m.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::OutputPrimitivesEXT))
            && m.operands.get(2) == Some(&Operand::LiteralBit32(32))
    }));
    assert!(spv.execution_modes.iter().any(|m| {
        m.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::OutputTrianglesEXT))
    }));
    assert!(spv.annotations.iter().any(|a| {
        a.class.opcode == Op::Decorate
            && a.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && a.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::PrimitiveTriangleIndicesEXT))
    }));
    assert!(spv.annotations.iter().any(|a| {
        a.class.opcode == Op::Decorate
            && a.operands.get(1) == Some(&Operand::Decoration(Decoration::PerPrimitiveEXT))
    }));
    assert!(
        spv.functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .any(|i| i.class.opcode == Op::SetMeshOutputsEXT)
    );
}

fn build_divergent_mesh_blocks() -> Vec<IrBlock> {
    vec![
        IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    U32_T,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                ),
                val(1, U32_T, IrOp::Const { bits: 0 }),
                val(
                    2,
                    BOOL_T,
                    IrOp::Compare {
                        predicate: ComparePredicate::Eq,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                ),
                void_op(IrOp::BranchConditional {
                    cond: ValueId(2),
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                    merge_block: Some(BlockId(3)),
                }),
            ],
        },
        IrBlock {
            id: BlockId(1),
            instructions: vec![
                val(3, U32_T, IrOp::Const { bits: 3 }),
                val(4, U32_T, IrOp::Const { bits: 1 }),
                void_op(IrOp::SetMeshOutputs {
                    vertex_count: ValueId(3),
                    primitive_count: ValueId(4),
                }),
                void_op(IrOp::Branch { target: BlockId(3) }),
            ],
        },
        IrBlock {
            id: BlockId(2),
            instructions: vec![void_op(IrOp::Return)],
        },
        IrBlock {
            id: BlockId(3),
            instructions: vec![
                val(5, F32_T, IrOp::Const { bits: 0 }),
                val(
                    6,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(5), ValueId(5), ValueId(5), ValueId(5)],
                    },
                ),
                void_op(IrOp::StoreMeshPosition {
                    value: ValueId(6),
                    predicate: None,
                }),
                val(
                    7,
                    U32_T,
                    IrOp::Const {
                        bits: (2 << 20) | (1 << 10),
                    },
                ),
                void_op(IrOp::StoreMeshPrimitive {
                    packed_indices: ValueId(7),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        },
    ]
}

#[test]
fn emits_and_validates_divergent_early_return_mesh_shader() {
    let module = IrModule {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: Some(MeshContract {
            threads: 64,
            max_vertices: 64,
            max_primitives: 32,
            topology: MeshOutputTopology::Triangles,
            lds_bytes: 0,
            mesh_stride: 64,
            outputs: Vec::new(),
        }),
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: build_divergent_mesh_blocks(),
    };

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("divergent early-return mesh shader must emit cleanly");
    };
    validate_spirv(&bin.words);
}

#[test]
fn emits_and_validates_lines_topology_and_no_set_mesh_outputs_mesh_shader() {
    let module = IrModule {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: Some(mesh_contract(MeshOutputTopology::Lines)),
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, F32_T, IrOp::Const { bits: 0 }),
                val(
                    1,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0), ValueId(0), ValueId(0)],
                    },
                ),
                void_op(IrOp::StoreMeshPosition {
                    value: ValueId(1),
                    predicate: None,
                }),
                val(2, U32_T, IrOp::Const { bits: 1 << 10 }),
                void_op(IrOp::StoreMeshPrimitive {
                    packed_indices: ValueId(2),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("lines mesh shader must emit cleanly");
    };
    validate_spirv(&bin.words);

    let spv = decode_spirv_module(&bin.words);
    assert!(spv.execution_modes.iter().any(|m| {
        m.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::OutputLinesEXT))
    }));
    assert!(spv.annotations.iter().any(|a| {
        a.class.opcode == Op::Decorate
            && a.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && a.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::PrimitiveLineIndicesEXT))
    }));
}

#[test]
fn rejects_mesh_shader_when_feature_disabled_or_contract_invalid() {
    let mut no_mesh_target = target_wave32_max();
    no_mesh_target
        .features
        .remove(LoweringFeatureFlags::MESH_SHADERS);

    let valid_mesh_mod = IrModule {
        stage: ShaderStage::Mesh,
        hw_stage: ShaderStage::Mesh,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: Some(mesh_contract(MeshOutputTopology::Triangles)),
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![void_op(IrOp::Return)],
        }],
    };
    assert_eq!(
        emit_via_registry(&valid_mesh_mod, &no_mesh_target),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Mesh,
            reason: EmissionErrorKind::UnsupportedStage,
        })
    );

    let mut zero_verts_mod = valid_mesh_mod;
    if let Some(m) = zero_verts_mod.mesh.as_mut() {
        m.max_vertices = 0;
    }
    assert_eq!(
        emit_via_registry(&zero_verts_mod, &target_wave32_max()),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Mesh,
            reason: EmissionErrorKind::UnsupportedOperation,
        })
    );
}
