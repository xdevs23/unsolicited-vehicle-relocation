// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::Operand;
use spirv::{Op, Word};
use uvr_shader_core::{
    BinaryOp, BindingCount, BlockId, FragmentExecutionControl, GLOBAL_VA_TABLE_DESCRIPTOR_SET,
    IndexUniformity, IrBlock, IrModule, IrOp, IrType, LoweringFeatureFlags, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind,
    ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize, verify_module,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_spirv_interp::run_single_invocation;

const U32: IrType = IrType::Scalar(ScalarType::U32);
const U64: IrType = IrType::Scalar(ScalarType::U64);
const I64: IrType = IrType::Scalar(ScalarType::I64);
const CTRL_BINDING: u32 = 0;
const SRC_BINDING: u32 = 1;

#[derive(Clone, Copy)]
enum OffsetBufferKind {
    StorageBuffer,
    UniformBuffer,
    HeapUniform,
    HeapNonUniform,
}

fn u64_offset_bindings(kind: OffsetBufferKind) -> Vec<ResourceBinding> {
    let mut bindings = vec![ResourceBinding::new(
        0,
        CTRL_BINDING,
        ResourceKind::StorageBuffer,
        BindingCount::Fixed(1),
    )];
    match kind {
        OffsetBufferKind::StorageBuffer => bindings.push(ResourceBinding::new(
            0,
            SRC_BINDING,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        )),
        OffsetBufferKind::UniformBuffer => bindings.push(ResourceBinding::new(
            0,
            SRC_BINDING,
            ResourceKind::UniformBuffer,
            BindingCount::Fixed(1),
        )),
        OffsetBufferKind::HeapUniform | OffsetBufferKind::HeapNonUniform => {
            bindings.push(ResourceBinding::new(
                RESOURCE_HEAP_STORAGE_BUFFER_SET,
                RESOURCE_HEAP_BINDING,
                ResourceKind::ResourceHeapBuffers,
                BindingCount::Unbounded,
            ));
            bindings.push(ResourceBinding::new(
                GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                RESOURCE_HEAP_STRIDE_BINDING,
                ResourceKind::ResourceHeapStrideTable,
                BindingCount::Fixed(1),
            ));
        }
    }
    bindings
}

impl OffsetBufferKind {
    const fn resource(self) -> ResourceRef {
        match self {
            Self::StorageBuffer | Self::UniformBuffer => ResourceRef::Binding(SRC_BINDING),
            Self::HeapUniform => ResourceRef::Heap {
                index: ValueId(10),
                uniformity: IndexUniformity::DrawUniform,
            },
            Self::HeapNonUniform => ResourceRef::Heap {
                index: ValueId(10),
                uniformity: IndexUniformity::NonUniform,
            },
        }
    }
}

fn build_u64_offset_module(
    kind: OffsetBufferKind,
    offset_ty: IrType,
    wave_size: WaveSize,
) -> IrModule {
    let buffer = kind.resource();
    let mut insts = vec![
        val(0, U32, IrOp::Const { bits: 0 }),
        val(1, U32, IrOp::Const { bits: 4 }),
        val(2, U32, IrOp::Const { bits: 8 }),
        val(3, U64, IrOp::Const { bits: 32 }),
        val(
            4,
            U32,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(CTRL_BINDING),
                byte_offset: ValueId(0),
                coherent: false,
            },
        ),
        val(
            5,
            U32,
            IrOp::BufferLoad {
                buffer: ResourceRef::Binding(CTRL_BINDING),
                byte_offset: ValueId(1),
                coherent: false,
            },
        ),
        val(6, U64, IrOp::Convert { value: ValueId(4) }),
        val(7, U64, IrOp::Convert { value: ValueId(5) }),
        val(
            8,
            U64,
            IrOp::Binary {
                op: BinaryOp::Shl,
                lhs: ValueId(7),
                rhs: ValueId(3),
            },
        ),
        val(
            9,
            U64,
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs: ValueId(6),
                rhs: ValueId(8),
            },
        ),
        val(10, U32, IrOp::Const { bits: 0 }),
    ];
    let offset_id = if offset_ty == I64 {
        insts.push(val(11, I64, IrOp::Bitcast { value: ValueId(9) }));
        ValueId(11)
    } else {
        ValueId(9)
    };
    insts.extend([
        val(
            12,
            U32,
            IrOp::BufferLoad {
                buffer,
                byte_offset: offset_id,
                coherent: false,
            },
        ),
        void_op(IrOp::BufferStore {
            buffer: ResourceRef::Binding(CTRL_BINDING),
            byte_offset: ValueId(2),
            value: ValueId(12),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::Return),
    ]);

    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: u64_offset_bindings(kind),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: insts,
        }],
    };
    assert_eq!(verify_module(&module), Ok(()));
    module
}

fn assert_all_access_chain_indices_are_32bit(words: &[u32]) {
    let spv = decode_spirv_module(words);
    let int64_types: BTreeSet<Word> = spv
        .types_global_values
        .iter()
        .filter(|i| {
            i.class.opcode == Op::TypeInt && i.operands.first() == Some(&Operand::LiteralBit32(64))
        })
        .filter_map(|i| i.result_id)
        .collect();
    let mut val_types = std::collections::BTreeMap::new();
    for inst in &spv.types_global_values {
        if let (Some(id), Some(ty)) = (inst.result_id, inst.result_type) {
            val_types.extend([(id, ty)]);
        }
    }
    for inst in spv
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
    {
        if let (Some(id), Some(ty)) = (inst.result_id, inst.result_type) {
            val_types.extend([(id, ty)]);
        }
        if inst.class.opcode == Op::AccessChain {
            for op in inst.operands.iter().skip(1) {
                if let Operand::IdRef(idx_id) = op
                    && let Some(ty) = val_types.get(idx_id)
                {
                    assert!(
                        !int64_types.contains(ty),
                        "OpAccessChain index {idx_id} must be narrowed to 32-bit after bounds check"
                    );
                }
            }
        }
    }
}

#[test]
fn u64_buffer_offset_all_32_variants_validate_and_narrow_indices() {
    let mut no_16bit = target_wave32_max();
    no_16bit.features -= LoweringFeatureFlags::FLOAT16 | LoweringFeatureFlags::INT16;
    let kinds = [
        OffsetBufferKind::StorageBuffer,
        OffsetBufferKind::UniformBuffer,
        OffsetBufferKind::HeapUniform,
        OffsetBufferKind::HeapNonUniform,
    ];
    let mut validated = 0usize;
    for kind in kinds {
        for offset_ty in [U64, I64] {
            for wave_size in [WaveSize::Wave32, WaveSize::Wave64] {
                let module = build_u64_offset_module(kind, offset_ty, wave_size);
                for target in [target_wave32_max(), no_16bit] {
                    let binary = match emit_via_registry(&module, &target) {
                        Ok(binary) => binary,
                        Err(err) => panic!("u64 offset variant must emit, got {err}"),
                    };
                    validate_spirv(&binary.words);
                    assert_all_access_chain_indices_are_32bit(&binary.words);
                    validated += 1;
                }
            }
        }
    }
    assert_eq!(validated, 32);
}

#[test]
fn u64_buffer_offset_out_of_bounds_returns_zero_instead_of_aliasing() {
    let module = build_u64_offset_module(OffsetBufferKind::StorageBuffer, U64, WaveSize::Wave32);
    let binary = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(binary) => binary,
        Err(err) => panic!("storage u64 offset module must emit, got {err}"),
    };
    validate_spirv(&binary.words);

    let mut src = vec![0u32; 16];
    src[5] = 0xDEAD_BEEF;
    src[15] = 0xCAFE_BABE;

    let run = |offset: u64| -> u32 {
        let lo = u32::try_from(offset & u64::from(u32::MAX)).unwrap_or(0);
        let hi = u32::try_from(offset >> 32).unwrap_or(0);
        let mem = run_single_invocation(
            &binary.words,
            [
                ((0, CTRL_BINDING), vec![lo, hi, 0xAAAA_AAAA]),
                ((0, SRC_BINDING), src.clone()),
            ]
            .into(),
        );
        mem[&(0, CTRL_BINDING)][2]
    };

    assert_eq!(run(0x14), 0xDEAD_BEEF);
    assert_eq!(run(0x3C), 0xCAFE_BABE);
    assert_eq!(run(0x40), 0);
    assert_eq!(run(0x1_0000_0014), 0);
    assert_eq!(run(0x4_0000_0014), 0);
    assert_eq!(run(u64::MAX), 0);
}
