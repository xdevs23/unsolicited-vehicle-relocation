// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use rspirv::binary::parse_words;
use rspirv::dr::{Loader, Operand};
use spirv::{Decoration, Op, StorageClass, Word};
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BinaryOp, BindingCount,
    BlockId, BuiltInKind, IrBlock, IrErrorKind, IrInst, IrModule, IrOp, IrType,
    LoweringFeatureFlags, LoweringTarget, ResourceBinding, ResourceKind, ResourceRef,
    RootArgumentLayout, ScalarType, ShaderError, ShaderStage, SpirvEmitterSlot, ValueId, WaveSize,
};

use crate::register;
use crate::tests_compute_audit::validate_spirv;

fn target_with_max_sg(max_sg: u32) -> LoweringTarget {
    LoweringTarget {
        subgroup_size: 32,
        subgroup_min_size: Some(32),
        subgroup_max_size: Some(max_sg),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 32768,
        max_uniform_buffer_bytes: 65536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features: LoweringFeatureFlags::all(),
    }
}

fn emit_words(module: &IrModule, target: &LoweringTarget) -> Result<Vec<u32>, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    emitter.emit(module, target).map(|spv| spv.words)
}

fn stride_table_vars(spv: &rspirv::dr::Module) -> (Vec<Word>, HashSet<Word>) {
    let mut set_decor: HashMap<Word, u32> = HashMap::new();
    let mut binding_decor: HashMap<Word, u32> = HashMap::new();
    let mut non_writable: HashSet<Word> = HashSet::new();
    for inst in &spv.annotations {
        if inst.class.opcode != Op::Decorate || inst.operands.len() < 2 {
            continue;
        }
        let Operand::IdRef(target) = inst.operands[0] else {
            continue;
        };
        match inst.operands[1] {
            Operand::Decoration(Decoration::DescriptorSet) => {
                if let Some(Operand::LiteralBit32(val)) = inst.operands.get(2) {
                    set_decor.extend([(target, *val)]);
                }
            }
            Operand::Decoration(Decoration::Binding) => {
                if let Some(Operand::LiteralBit32(val)) = inst.operands.get(2) {
                    binding_decor.extend([(target, *val)]);
                }
            }
            Operand::Decoration(Decoration::NonWritable) => {
                non_writable.extend([target]);
            }
            _ => {}
        }
    }
    let vars = spv
        .types_global_values
        .iter()
        .filter_map(|inst| {
            if inst.class.opcode == Op::Variable
                && matches!(
                    inst.operands.first(),
                    Some(Operand::StorageClass(StorageClass::StorageBuffer))
                )
            {
                let id = inst.result_id?;
                (set_decor.get(&id) == Some(&BUFFER_STRIDE_TABLE_DESCRIPTOR_SET)
                    && binding_decor.get(&id) == Some(&BUFFER_STRIDE_TABLE_BINDING))
                .then_some(id)
            } else {
                None
            }
        })
        .collect();
    (vars, non_writable)
}

fn compute_stride_module(wave_size: WaveSize, workgroup_size: [u32; 3]) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size,
        entry_block: BlockId(0),
        bindings: vec![
            ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(0, 1, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(
                BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                BUFFER_STRIDE_TABLE_BINDING,
                ResourceKind::BufferStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::BufferStride {
                        buffer: ResourceRef::Binding(0),
                        fallback_stride: 4,
                    },
                },
                IrInst {
                    result: Some(ValueId(2)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                },
                IrInst {
                    result: Some(ValueId(3)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(2),
                        coherent: false,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::BufferStore {
                        buffer: ResourceRef::Binding(1),
                        byte_offset: ValueId(2),
                        value: ValueId(3),
                        predicate: None,
                        coherent: false,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    }
}

fn vertex_stride_module() -> IrModule {
    IrModule {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(
                BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                BUFFER_STRIDE_TABLE_BINDING,
                ResourceKind::BufferStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::LoadBuiltIn(BuiltInKind::VertexId),
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::BufferStride {
                        buffer: ResourceRef::Binding(0),
                        fallback_stride: 4,
                    },
                },
                IrInst {
                    result: Some(ValueId(2)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: ValueId(0),
                        rhs: ValueId(1),
                    },
                },
                IrInst {
                    result: Some(ValueId(3)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
                        byte_offset: ValueId(2),
                        coherent: false,
                    },
                },
                IrInst {
                    result: Some(ValueId(4)),
                    result_type: IrType::Scalar(ScalarType::F32),
                    op: IrOp::Bitcast { value: ValueId(3) },
                },
                IrInst {
                    result: Some(ValueId(5)),
                    result_type: IrType::Vector {
                        lanes: 4,
                        scalar: ScalarType::F32,
                    },
                    op: IrOp::Construct {
                        elements: vec![ValueId(4), ValueId(4), ValueId(4), ValueId(4)],
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::StoreBuiltIn {
                        kind: BuiltInKind::Position,
                        value: ValueId(5),
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    }
}

#[test]
fn emits_valid_buffer_stride_table_for_compute_and_graphics_across_wave_modes() {
    let cases = [
        (compute_stride_module(WaveSize::Wave32, [64, 1, 1]), 64u32),
        (compute_stride_module(WaveSize::Wave64, [64, 1, 1]), 64u32),
        (compute_stride_module(WaveSize::Wave64, [64, 1, 1]), 32u32),
        (compute_stride_module(WaveSize::Wave64, [48, 1, 1]), 32u32),
        (vertex_stride_module(), 32u32),
    ];
    for (module, max_sg) in cases {
        let Ok(words) = emit_words(&module, &target_with_max_sg(max_sg)) else {
            panic!("buffer stride shader must emit cleanly");
        };
        validate_spirv(&words);

        let mut loader = Loader::new();
        assert!(parse_words(&words, &mut loader).is_ok());
        let spv = loader.module();
        let (vars, non_writable) = stride_table_vars(&spv);
        assert_eq!(vars.len(), 1);
        assert!(non_writable.contains(&vars[0]));

        assert_eq!(spv.functions.len(), 1);
        let main_fn = &spv.functions[0];
        let mut saw_loop = false;
        let mut saw_call = false;
        let mut saw_select = false;
        for blk in &main_fn.blocks {
            for inst in &blk.instructions {
                match inst.class.opcode {
                    Op::LoopMerge => saw_loop = true,
                    Op::FunctionCall => saw_call = true,
                    Op::Select => saw_select = true,
                    _ => {}
                }
            }
        }
        assert!(!saw_loop);
        assert!(!saw_call);
        assert!(saw_select);
    }
}

#[test]
fn omits_buffer_stride_table_when_shader_has_no_buffer_stride_ops() {
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::Const { bits: 0 },
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::BufferLoad {
                        buffer: ResourceRef::Binding(0),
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
        }],
    };
    let Ok(words) = emit_words(&module, &target_with_max_sg(64)) else {
        panic!("plain storage buffer shader must emit cleanly");
    };
    validate_spirv(&words);
    let mut loader = Loader::new();
    assert!(parse_words(&words, &mut loader).is_ok());
    let spv = loader.module();
    let (vars, _) = stride_table_vars(&spv);
    assert_eq!(vars, [] as [u32; 0]);
    assert_eq!(spv.functions.len(), 1);
}

#[test]
fn rejects_non_u32_buffer_stride_result_type() {
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                IrInst {
                    result: Some(ValueId(0)),
                    result_type: IrType::Scalar(ScalarType::U64),
                    op: IrOp::BufferStride {
                        buffer: ResourceRef::Binding(0),
                        fallback_stride: 4,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    };
    let err = emit_words(&module, &target_with_max_sg(64));
    assert_eq!(
        err,
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::TypeMismatch,
        })
    );
}
