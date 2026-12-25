// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::{Instruction, Module, Operand};
use spirv::{Decoration, MemorySemantics, Op, Scope, StorageClass, Word};
use uvr_shader_core::{
    AtomicOp, BlockId, BufferFormatAccess, ImageDim, IndexUniformity, IrBlock, IrInst, IrModule,
    IrOp, IrType, LoweringFeatureFlags, LoweringTarget, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, ResourceBinding,
    ResourceKind, ResourceRef, RootArgumentLayout, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_coherent_atomics::assert_atomic;
use crate::tests_compute_audit::{fixed_binding, validate_spirv};
use crate::tests_stage_abi::validate_spirv_vulkan13;

pub(crate) const U32_T: IrType = IrType::Scalar(ScalarType::U32);
pub(crate) const OFFSET: ValueId = ValueId(0);
pub(crate) const VALUE: ValueId = ValueId(1);
pub(crate) const ADDRESS: ValueId = ValueId(2);
const COORDS: ValueId = ValueId(3);
const TEXEL: ValueId = ValueId(4);
pub(crate) const FIRST_FREE: u32 = 5;
const HEAP_SLOT: ResourceRef = ResourceRef::Heap {
    index: OFFSET,
    uniformity: IndexUniformity::NonUniform,
};

fn compute_module(bindings: Vec<ResourceBinding>, body: Vec<IrInst>) -> IrModule {
    let uvec2 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::U32,
    };
    let uvec4 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    let mut instructions = vec![
        val(0, U32_T, IrOp::Const { bits: 16 }),
        val(1, U32_T, IrOp::Const { bits: 1 }),
        val(
            2,
            IrType::Scalar(ScalarType::U64),
            IrOp::Const {
                bits: 0x4_0000_1000,
            },
        ),
        val(
            3,
            uvec2,
            IrOp::Construct {
                elements: vec![VALUE; 2],
            },
        ),
        val(
            4,
            uvec4,
            IrOp::Construct {
                elements: vec![VALUE; 4],
            },
        ),
    ];
    instructions.extend(body);
    instructions.push(void_op(IrOp::Return));
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

pub(crate) fn emit(bindings: Vec<ResourceBinding>, body: Vec<IrInst>) -> Module {
    let module = compute_module(bindings, body);
    let without_16bit = LoweringTarget {
        features: LoweringFeatureFlags::all()
            - LoweringFeatureFlags::FLOAT16
            - LoweringFeatureFlags::INT16,
        ..target_wave32_max()
    };
    let words = [target_wave32_max(), without_16bit].map(|target| {
        match emit_via_registry(&module, &target) {
            Ok(binary) => {
                validate_spirv(&binary.words);
                validate_spirv_vulkan13(&binary.words);
                binary.words
            }
            Err(err) => panic!("memory module must emit: {err}"),
        }
    });
    decode_spirv_module(&words[0])
}

pub(crate) fn storage_buffers(count: u32) -> Vec<ResourceBinding> {
    (0..count)
        .map(|binding| fixed_binding(0, binding, ResourceKind::StorageBuffer))
        .collect()
}

fn buffer_load(id: u32, buffer: ResourceRef, coherent: bool) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::BufferLoad {
            buffer,
            byte_offset: OFFSET,
            coherent,
        },
    )
}

fn buffer_store(buffer: ResourceRef, value: ValueId, coherent: bool) -> IrInst {
    void_op(IrOp::BufferStore {
        buffer,
        byte_offset: OFFSET,
        value,
        predicate: None,
        coherent,
    })
}

pub(crate) fn buffer_atomic(id: u32, op: AtomicOp, buffer: ResourceRef) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::BufferAtomic {
            op,
            buffer,
            byte_offset: OFFSET,
            value: VALUE,
            predicate: None,
        },
    )
}

fn image_atomic(id: u32, texture: ResourceRef) -> IrInst {
    val(
        id,
        U32_T,
        IrOp::ImageAtomic {
            op: AtomicOp::Add,
            texture,
            dim: ImageDim::D2,
            coords: COORDS,
            sample: None,
            value: VALUE,
            predicate: None,
        },
    )
}

pub(crate) fn image_store(texture: ResourceRef, coherent: bool) -> IrInst {
    void_op(IrOp::ImageStore {
        texture,
        dim: ImageDim::D2,
        coords: COORDS,
        sample: None,
        value: TEXEL,
        predicate: None,
        coherent,
    })
}

fn decorated_ids(spv: &Module, decoration: Decoration) -> BTreeSet<Word> {
    spv.annotations
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Decorate
                && inst.operands.get(1) == Some(&Operand::Decoration(decoration))
        })
        .filter_map(|inst| inst.operands.first()?.id_ref_any())
        .collect()
}

fn literal_decoration(spv: &Module, id: Word, decoration: Decoration) -> Option<u32> {
    spv.annotations
        .iter()
        .find_map(|inst| match (inst.operands.as_slice(), inst.class.opcode) {
            (
                [
                    Operand::IdRef(target),
                    Operand::Decoration(kind),
                    Operand::LiteralBit32(literal),
                ],
                Op::Decorate,
            ) if *target == id && *kind == decoration => Some(*literal),
            _ => None,
        })
}

fn coherent_variables(spv: &Module) -> BTreeSet<(u32, u32)> {
    decorated_ids(spv, Decoration::Coherent)
        .into_iter()
        .filter_map(|id| {
            Some((
                literal_decoration(spv, id, Decoration::DescriptorSet)?,
                literal_decoration(spv, id, Decoration::Binding)?,
            ))
        })
        .collect()
}

pub(crate) fn instructions(spv: &Module, opcode: Op) -> Vec<&Instruction> {
    spv.all_inst_iter()
        .filter(|inst| inst.class.opcode == opcode)
        .collect()
}

#[test]
fn only_buffers_with_coherent_or_atomic_accesses_are_coherent() {
    let buffer = ResourceRef::Binding;
    let id = FIRST_FREE;
    let format = BufferFormatAccess::dwords(1);
    let spv = emit(
        storage_buffers(8),
        vec![
            buffer_load(id, buffer(0), false),
            buffer_store(buffer(1), ValueId(id), false),
            buffer_load(id + 1, buffer(2), true),
            buffer_store(buffer(3), ValueId(id + 1), true),
            buffer_atomic(id + 2, AtomicOp::Add, buffer(4)),
            void_op(IrOp::BufferMaskedStore {
                buffer: buffer(5),
                byte_offset: OFFSET,
                clear_mask: VALUE,
                value: VALUE,
                predicate: None,
                coherent: true,
            }),
            val(
                id + 3,
                format.value_type(),
                IrOp::BufferFormatLoad {
                    buffer: buffer(6),
                    byte_offset: OFFSET,
                    access: format,
                    coherent: true,
                },
            ),
            void_op(IrOp::BufferFormatStore {
                buffer: buffer(7),
                byte_offset: OFFSET,
                access: format,
                value: ValueId(id + 3),
                predicate: None,
                coherent: true,
            }),
        ],
    );
    assert_eq!(
        coherent_variables(&spv),
        BTreeSet::from([(0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7)])
    );
}

#[test]
fn coherently_read_constant_buffer_stays_uniform_without_coherent_decoration() {
    let bindings = || vec![fixed_binding(0, 0, ResourceKind::UniformBuffer)];
    let uniform_variables = |spv: &Module| {
        instructions(spv, Op::Variable)
            .iter()
            .filter(|inst| {
                inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Uniform))
            })
            .count()
    };
    let load = |coherent| vec![buffer_load(FIRST_FREE, ResourceRef::Binding(0), coherent)];
    let incoherent = emit(bindings(), load(false));
    assert_eq!(uniform_variables(&incoherent), 1);
    assert!(coherent_variables(&incoherent).is_empty());
    let coherent = emit(bindings(), load(true));
    assert_eq!(uniform_variables(&coherent), 1);
    assert!(coherent_variables(&coherent).is_empty());
}

#[test]
fn global_accesses_use_a_coherent_block_member_only_when_coherent() {
    let accesses = |coherent| {
        vec![
            val(
                FIRST_FREE,
                U32_T,
                IrOp::GlobalLoad {
                    addr: ADDRESS,
                    coherent,
                },
            ),
            void_op(IrOp::GlobalStore {
                addr: ADDRESS,
                value: ValueId(FIRST_FREE),
                predicate: None,
                coherent,
            }),
        ]
    };
    let coherent_members = |spv: &Module| {
        spv.annotations
            .iter()
            .filter(|inst| {
                inst.class.opcode == Op::MemberDecorate
                    && inst.operands.get(2) == Some(&Operand::Decoration(Decoration::Coherent))
            })
            .count()
    };
    let physical_member_pointers = |spv: &Module| {
        let physical: BTreeSet<Word> = instructions(spv, Op::TypePointer)
            .iter()
            .filter(|inst| {
                inst.operands.first()
                    == Some(&Operand::StorageClass(StorageClass::PhysicalStorageBuffer))
            })
            .filter_map(|inst| inst.result_id)
            .collect();
        instructions(spv, Op::AccessChain)
            .iter()
            .filter(|inst| inst.result_type.is_some_and(|ty| physical.contains(&ty)))
            .count()
    };
    let incoherent = emit(Vec::new(), accesses(false));
    assert_eq!(coherent_members(&incoherent), 0);
    assert_eq!(physical_member_pointers(&incoherent), 0);
    let coherent = emit(Vec::new(), accesses(true));
    assert_eq!(coherent_members(&coherent), 1);
    assert_eq!(physical_member_pointers(&coherent), 2);
}

#[test]
fn resource_heap_buffers_are_coherent_only_with_coherent_or_atomic_accesses() {
    let heap = (RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_BINDING);
    let coherence = |body| coherent_variables(&emit(Vec::new(), body));
    assert_eq!(
        coherence(vec![buffer_store(HEAP_SLOT, VALUE, false)]),
        BTreeSet::new()
    );
    assert_eq!(
        coherence(vec![buffer_store(HEAP_SLOT, VALUE, true)]),
        BTreeSet::from([heap])
    );
    assert_eq!(
        coherence(vec![buffer_atomic(FIRST_FREE, AtomicOp::Add, HEAP_SLOT)]),
        BTreeSet::from([heap])
    );
}

#[test]
fn storage_images_are_coherent_only_with_coherent_or_atomic_accesses() {
    let bindings = || {
        (0..3)
            .map(|binding| fixed_binding(3, binding, ResourceKind::StorageTexture))
            .collect()
    };
    let spv = emit(
        bindings(),
        vec![
            image_store(ResourceRef::Binding(0), false),
            image_store(ResourceRef::Binding(1), true),
            image_atomic(FIRST_FREE, ResourceRef::Binding(2)),
        ],
    );
    assert_eq!(coherent_variables(&spv), BTreeSet::from([(3, 1), (3, 2)]));
    assert_atomic(
        &spv,
        Op::AtomicIAdd,
        Scope::Device,
        &[MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::IMAGE_MEMORY],
    );

    let heap = (RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_BINDING);
    let coherence = |body| coherent_variables(&emit(Vec::new(), body));
    assert_eq!(
        coherence(vec![image_store(HEAP_SLOT, false)]),
        BTreeSet::new()
    );
    assert_eq!(
        coherence(vec![image_store(HEAP_SLOT, true)]),
        BTreeSet::from([heap])
    );
    assert_eq!(
        coherence(vec![image_atomic(FIRST_FREE, HEAP_SLOT)]),
        BTreeSet::from([heap])
    );
}
