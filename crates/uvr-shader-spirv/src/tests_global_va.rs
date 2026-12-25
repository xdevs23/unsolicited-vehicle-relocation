// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use rspirv::binary::parse_words;
use rspirv::dr::{Loader, Operand};
use spirv::{AddressingModel, BuiltIn, Capability, Decoration, Op, StorageClass, Word};
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BindingCount, BlockId, EmissionErrorKind, GLOBAL_VA_TABLE_BINDING,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, IrBlock, IrErrorKind, IrInst, IrModule, IrOp, IrType,
    LoweringFeatureFlags, LoweringTarget, ResourceBinding, ResourceKind, RootArgumentLayout,
    ScalarType, ShaderError, ShaderStage, SpirvEmitterSlot, ValueId, WaveSize,
};

use crate::register;

fn target_with_features(features: LoweringFeatureFlags, max_sg: u32) -> LoweringTarget {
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
        features,
    }
}

fn emit_module(module: &IrModule, target: &LoweringTarget) -> Result<Vec<u32>, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("emitter must be registered");
    };
    emitter.emit(module, target).map(|spv| spv.words)
}

fn global_memory_module(wave_size: WaveSize, workgroup_size: [u32; 3]) -> IrModule {
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size,
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            ResourceKind::GlobalVaTable,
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
                    result_type: IrType::Scalar(ScalarType::U64),
                    op: IrOp::Const {
                        bits: 0x0000_0004_0000_1000,
                    },
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::GlobalLoad {
                        addr: ValueId(0),
                        coherent: false,
                    },
                },
                IrInst {
                    result: Some(ValueId(2)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::Const { bits: 7 },
                },
                IrInst {
                    result: Some(ValueId(3)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::GlobalAtomic {
                        op: AtomicOp::Add,
                        addr: ValueId(0),
                        value: ValueId(2),
                        predicate: None,
                    },
                },
                IrInst {
                    result: Some(ValueId(4)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::GlobalAtomicCompareExchange {
                        addr: ValueId(0),
                        expected: ValueId(1),
                        desired: ValueId(3),
                        predicate: None,
                    },
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::GlobalStore {
                        addr: ValueId(0),
                        value: ValueId(4),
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

#[test]
fn rejects_global_memory_when_target_lacks_buffer_device_address() {
    let module = global_memory_module(WaveSize::Wave32, [64, 1, 1]);
    let mut features = LoweringFeatureFlags::all();
    features.remove(LoweringFeatureFlags::BUFFER_DEVICE_ADDRESS);
    let err = emit_module(&module, &target_with_features(features, 64));
    assert_eq!(
        err,
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Compute,
            reason: EmissionErrorKind::UnsupportedGlobalMemory,
        })
    );
}

fn assert_va_table_ssbo(spv: &rspirv::dr::Module) {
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
    let va_table_vars: Vec<Word> = spv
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
                (set_decor.get(&id) == Some(&GLOBAL_VA_TABLE_DESCRIPTOR_SET)
                    && binding_decor.get(&id) == Some(&GLOBAL_VA_TABLE_BINDING))
                .then_some(id)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(va_table_vars.len(), 1);
    assert!(non_writable.contains(&va_table_vars[0]));
}

#[test]
fn emits_physical_storage_buffer64_va_table_and_helper_function() {
    for (wave_size, workgroup_size, max_sg) in [
        (WaveSize::Wave32, [64, 1, 1], 64),
        (WaveSize::Wave64, [64, 1, 1], 64),
        (WaveSize::Wave64, [64, 1, 1], 32),
        (WaveSize::Wave64, [48, 1, 1], 32),
    ] {
        let module = global_memory_module(wave_size, workgroup_size);
        let Ok(words) = emit_module(
            &module,
            &target_with_features(LoweringFeatureFlags::all(), max_sg),
        ) else {
            panic!("global memory shader must emit for {wave_size:?} wg={workgroup_size:?}");
        };

        let mut loader = Loader::new();
        assert!(parse_words(&words, &mut loader).is_ok());
        let spv = loader.module();

        let caps: HashSet<Capability> = spv
            .capabilities
            .iter()
            .filter_map(|inst| match inst.operands.first() {
                Some(Operand::Capability(cap)) => Some(*cap),
                _ => None,
            })
            .collect();
        assert!(caps.contains(&Capability::Int64));
        assert!(caps.contains(&Capability::PhysicalStorageBufferAddresses));

        let Some(mem_model) = &spv.memory_model else {
            panic!("SPIR-V must declare memory model");
        };
        assert_eq!(
            mem_model.operands.first(),
            Some(&Operand::AddressingModel(
                AddressingModel::PhysicalStorageBuffer64
            ))
        );
        assert_va_table_ssbo(&spv);

        assert_eq!(spv.functions.len(), 2);
        let helper_fn = &spv.functions[0];
        let mut saw_array_len = false;
        let mut saw_udiv = false;
        let mut saw_bit_and = false;
        for blk in &helper_fn.blocks {
            for inst in &blk.instructions {
                match inst.class.opcode {
                    Op::ArrayLength => saw_array_len = true,
                    Op::UDiv => saw_udiv = true,
                    Op::BitwiseAnd => saw_bit_and = true,
                    _ => {}
                }
            }
        }
        assert!(saw_array_len);
        assert!(saw_udiv);
        assert!(saw_bit_and);

        let main_fn = &spv.functions[1];
        let mut saw_call = false;
        let mut saw_u_to_ptr = false;
        let mut saw_atomic_add = false;
        let mut saw_cas = false;
        for blk in &main_fn.blocks {
            for inst in &blk.instructions {
                match inst.class.opcode {
                    Op::FunctionCall => saw_call = true,
                    Op::ConvertUToPtr => saw_u_to_ptr = true,
                    Op::AtomicIAdd => saw_atomic_add = true,
                    Op::AtomicCompareExchange => saw_cas = true,
                    _ => {}
                }
            }
        }
        assert!(saw_call);
        assert!(saw_u_to_ptr);
        assert!(saw_atomic_add);
        assert!(saw_cas);
    }
}

#[test]
fn rejects_non_u64_global_address_with_type_mismatch() {
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            ResourceKind::GlobalVaTable,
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
                    op: IrOp::Const { bits: 0x1000 },
                },
                IrInst {
                    result: Some(ValueId(1)),
                    result_type: IrType::Scalar(ScalarType::U32),
                    op: IrOp::GlobalLoad {
                        addr: ValueId(0),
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
    let err = emit_module(
        &module,
        &target_with_features(LoweringFeatureFlags::all(), 64),
    );
    assert_eq!(
        err,
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::TypeMismatch,
        })
    );
}

#[test]
fn emits_fragment_helper_invocation_builtin_in_entry_point_interface() {
    let module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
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
                    result_type: IrType::Scalar(ScalarType::Bool),
                    op: IrOp::IsHelperInvocation,
                },
                IrInst {
                    result: None,
                    result_type: IrType::Void,
                    op: IrOp::Return,
                },
            ],
        }],
    };
    let Ok(words) = emit_module(
        &module,
        &target_with_features(LoweringFeatureFlags::all(), 64),
    ) else {
        panic!("fragment IsHelperInvocation must emit cleanly");
    };
    let mut loader = Loader::new();
    assert!(parse_words(&words, &mut loader).is_ok());
    let spv = loader.module();
    let helper_var = spv.annotations.iter().find_map(|inst| {
        if inst.class.opcode == Op::Decorate
            && matches!(
                inst.operands.get(1),
                Some(Operand::Decoration(Decoration::BuiltIn))
            )
            && matches!(
                inst.operands.get(2),
                Some(Operand::BuiltIn(BuiltIn::HelperInvocation))
            )
            && let Some(Operand::IdRef(id)) = inst.operands.first()
        {
            Some(*id)
        } else {
            None
        }
    });
    let Some(helper_var) = helper_var else {
        panic!("expected BuiltIn::HelperInvocation decoration");
    };
    assert!(spv.entry_points.iter().any(|ep| {
        ep.operands
            .iter()
            .any(|op| matches!(op, Operand::IdRef(id) if *id == helper_var))
    }));
}
