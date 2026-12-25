// SPDX-License-Identifier: MIT

use rspirv::dr::{Module, Operand};
use spirv::{MemorySemantics, Op, Scope};
use uvr_shader_core::{AtomicOp, IrOp, MemoryScope, ResourceKind, ResourceRef};

use crate::tests::{val, void_op};
use crate::tests_compute_audit::fixed_binding;

use crate::tests_coherent_memory::{
    ADDRESS, FIRST_FREE, OFFSET, U32_T, VALUE, buffer_atomic, emit, image_store, instructions,
    storage_buffers,
};

const ACQUIRE_RELEASE_BUFFERS: MemorySemantics =
    MemorySemantics::ACQUIRE_RELEASE.union(MemorySemantics::UNIFORM_MEMORY);
const ACQUIRE_BUFFERS: MemorySemantics =
    MemorySemantics::ACQUIRE.union(MemorySemantics::UNIFORM_MEMORY);

fn constant(spv: &Module, operand: &Operand) -> u32 {
    let id = operand.id_ref_any();
    let Some(Operand::LiteralBit32(bits)) = spv
        .types_global_values
        .iter()
        .find(|inst| inst.class.opcode == Op::Constant && inst.result_id == id)
        .and_then(|inst| inst.operands.first())
    else {
        panic!("operand {operand:?} must be a 32-bit constant");
    };
    *bits
}

pub(crate) fn assert_atomic(spv: &Module, opcode: Op, scope: Scope, semantics: &[MemorySemantics]) {
    let atomics = instructions(spv, opcode);
    assert!(!atomics.is_empty(), "{opcode:?} must be emitted");
    for inst in atomics {
        assert_eq!(constant(spv, &inst.operands[1]), scope as u32);
        for (operand, expected) in inst.operands[2..].iter().zip(semantics) {
            assert_eq!(constant(spv, operand), expected.bits(), "{opcode:?}");
        }
    }
}

#[test]
fn buffer_atomics_acquire_and_release_device_memory() {
    let buffer = ResourceRef::Binding(0);
    let spv = emit(
        storage_buffers(1),
        vec![
            buffer_atomic(FIRST_FREE, AtomicOp::Add, buffer),
            val(
                FIRST_FREE + 1,
                U32_T,
                IrOp::BufferAtomicCompareExchange {
                    buffer,
                    byte_offset: OFFSET,
                    comparator: VALUE,
                    value: OFFSET,
                    predicate: None,
                },
            ),
        ],
    );
    assert_atomic(
        &spv,
        Op::AtomicIAdd,
        Scope::Device,
        &[ACQUIRE_RELEASE_BUFFERS],
    );
    assert_atomic(
        &spv,
        Op::AtomicCompareExchange,
        Scope::Device,
        &[ACQUIRE_RELEASE_BUFFERS, ACQUIRE_BUFFERS],
    );
}

#[test]
fn atomics_emulated_by_exchange_loops_acquire_and_release_device_memory() {
    let spv = emit(
        storage_buffers(1),
        vec![buffer_atomic(
            FIRST_FREE,
            AtomicOp::IncWrap,
            ResourceRef::Binding(0),
        )],
    );
    assert_atomic(
        &spv,
        Op::AtomicLoad,
        Scope::Device,
        &[MemorySemantics::RELAXED],
    );
    assert_atomic(
        &spv,
        Op::AtomicCompareExchange,
        Scope::Device,
        &[ACQUIRE_RELEASE_BUFFERS, ACQUIRE_BUFFERS],
    );
}

#[test]
fn workgroup_atomics_stay_relaxed_beside_device_atomics() {
    let spv = emit(
        storage_buffers(1),
        vec![
            buffer_atomic(FIRST_FREE, AtomicOp::Add, ResourceRef::Binding(0)),
            val(
                FIRST_FREE + 1,
                U32_T,
                IrOp::SharedAtomic {
                    op: AtomicOp::Or,
                    byte_offset: OFFSET,
                    value: VALUE,
                    predicate: None,
                },
            ),
        ],
    );
    assert_atomic(
        &spv,
        Op::AtomicOr,
        Scope::Workgroup,
        &[MemorySemantics::RELAXED],
    );
}

#[test]
fn global_atomics_acquire_and_release_device_memory() {
    let spv = emit(
        Vec::new(),
        vec![val(
            FIRST_FREE,
            U32_T,
            IrOp::GlobalAtomic {
                op: AtomicOp::Sub,
                addr: ADDRESS,
                value: VALUE,
                predicate: None,
            },
        )],
    );
    assert_atomic(
        &spv,
        Op::AtomicISub,
        Scope::Device,
        &[ACQUIRE_RELEASE_BUFFERS],
    );
}

#[test]
fn device_synchronization_covers_every_coherent_storage_class() {
    let both = ACQUIRE_RELEASE_BUFFERS | MemorySemantics::IMAGE_MEMORY;
    let spv = emit(
        vec![
            fixed_binding(0, 0, ResourceKind::StorageBuffer),
            fixed_binding(3, 0, ResourceKind::StorageTexture),
        ],
        vec![
            image_store(ResourceRef::Binding(0), true),
            buffer_atomic(FIRST_FREE, AtomicOp::Add, ResourceRef::Binding(0)),
            void_op(IrOp::Barrier {
                execution: None,
                memory: MemoryScope::Device,
            }),
        ],
    );
    assert_atomic(&spv, Op::AtomicIAdd, Scope::Device, &[both]);
    let [barrier] = instructions(&spv, Op::MemoryBarrier)[..] else {
        panic!("one memory barrier must be emitted");
    };
    assert_eq!(constant(&spv, &barrier.operands[1]), both.bits());
}
