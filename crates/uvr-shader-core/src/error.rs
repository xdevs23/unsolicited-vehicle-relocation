// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use crate::ir::BlockId;
use crate::stage::ShaderStage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerErrorKind {
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion { version: u32 },
    ChecksumMismatch,
    UnsupportedChunk,
    MalformedHeader,
    InvalidMetadata,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeErrorKind {
    EmptyProgram,
    TruncatedInstruction,
    InvalidBranchOffset { target_pc: i64 },
    UnresolvedBranchTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeDataErrorKind {
    Write,
    AmbiguousAddress,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrErrorKind {
    MissingTerminator,
    UndefinedValue {
        value_id: u32,
    },
    TypeMismatch,
    InvalidBranchTarget {
        target_block: BlockId,
    },
    IrreducibleControlFlow,
    UnsupportedWaveSize {
        requested: u32,
        min_supported: u32,
        max_supported: u32,
    },
    ConflictingDescriptorSource {
        pc: usize,
        base_sgpr: u8,
    },
    UnresolvedBvhDescriptor {
        pc: usize,
        base_sgpr: u8,
    },
    UnsupportedBvhBoxGrow {
        pc: usize,
        base_sgpr: u8,
    },
    DescriptorBindingOverflow,
    InvalidRootConstantParameter {
        parameter: u32,
    },
    InvalidDescriptorTableParameter {
        parameter: u32,
    },
    InvalidRootDescriptorParameter {
        parameter: u32,
    },
    InvalidDescriptorTableSlot {
        parameter: u32,
        slot: u32,
    },
    InvalidDescriptorTableOffset {
        offset: i32,
    },
    InvalidSamplerHeapOffset {
        offset: i32,
    },
    InvalidResourceHeapOffset {
        offset: i32,
    },
    ScalarReadOfDescriptorHandle,
    CodeData(CodeDataErrorKind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmissionErrorKind {
    EmptyModule,
    MissingEntryBlock,
    UnsupportedOperation,
    UnsupportedWaveLowering,
    UnsupportedPrecision,
    UnsupportedStage,
    UnsupportedSamplerHeapIndexing,
    UnsupportedResourceHeapIndexing,
    UnsupportedMinLod,
    UnsupportedImageInt64Atomics,
    UnsupportedGlobalMemory,
    InvalidBindingIndex { binding_index: u32 },
    InvalidRootConstantBinding { parameter: u32, dword: u32 },
    ConflictingRootConstantBindings,
    InvalidOperandCount,
    InvalidBlockStructure,
    BuilderFailed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderError {
    InvalidContainer {
        offset: usize,
        reason: ContainerErrorKind,
    },
    UnsupportedInstruction {
        opcode: u32,
        offset: usize,
    },
    DecodeFailed {
        offset: usize,
        reason: DecodeErrorKind,
    },
    InvalidIr {
        block: BlockId,
        reason: IrErrorKind,
    },
    EmissionFailed {
        stage: ShaderStage,
        reason: EmissionErrorKind,
    },
}

fn fmt_container_error(
    f: &mut fmt::Formatter<'_>,
    offset: usize,
    reason: ContainerErrorKind,
) -> fmt::Result {
    match reason {
        ContainerErrorKind::TruncatedHeader => {
            write!(f, "truncated shader container header at offset {offset}")
        }
        ContainerErrorKind::InvalidMagic => {
            write!(f, "invalid shader container magic at offset {offset}")
        }
        ContainerErrorKind::UnsupportedVersion { version } => {
            write!(
                f,
                "unsupported shader container version {version} at offset {offset}"
            )
        }
        ContainerErrorKind::ChecksumMismatch => {
            write!(f, "shader container checksum mismatch at offset {offset}")
        }
        ContainerErrorKind::UnsupportedChunk => {
            write!(f, "unsupported shader container chunk at offset {offset}")
        }
        ContainerErrorKind::MalformedHeader => {
            write!(f, "malformed shader container header at offset {offset}")
        }
        ContainerErrorKind::InvalidMetadata => {
            write!(f, "invalid shader container metadata at offset {offset}")
        }
    }
}

fn fmt_decode_error(
    f: &mut fmt::Formatter<'_>,
    offset: usize,
    reason: DecodeErrorKind,
) -> fmt::Result {
    match reason {
        DecodeErrorKind::EmptyProgram => write!(f, "empty shader program at offset {offset}"),
        DecodeErrorKind::TruncatedInstruction => {
            write!(f, "truncated shader instruction at offset {offset}")
        }
        DecodeErrorKind::InvalidBranchOffset { target_pc } => {
            write!(
                f,
                "invalid shader branch target pc {target_pc} at offset {offset}"
            )
        }
        DecodeErrorKind::UnresolvedBranchTarget => {
            write!(f, "unresolved indirect branch target at offset {offset}")
        }
    }
}

fn fmt_code_data_error(
    f: &mut fmt::Formatter<'_>,
    block: BlockId,
    reason: CodeDataErrorKind,
) -> fmt::Result {
    match reason {
        CodeDataErrorKind::Write => {
            write!(f, "write to shader code address in block {}", block.0)
        }
        CodeDataErrorKind::AmbiguousAddress => {
            write!(
                f,
                "address mixes shader code and global memory in block {}",
                block.0
            )
        }
    }
}

fn fmt_ir_error(
    f: &mut fmt::Formatter<'_>,
    BlockId(block): BlockId,
    reason: IrErrorKind,
) -> fmt::Result {
    match reason {
        IrErrorKind::MissingTerminator => write!(f, "IR block {block} is missing a terminator"),
        IrErrorKind::UndefinedValue { value_id } => {
            write!(f, "IR block {block} references undefined value %{value_id}")
        }
        IrErrorKind::TypeMismatch => write!(f, "IR type mismatch in block {block}"),
        IrErrorKind::InvalidBranchTarget { target_block } => {
            write!(
                f,
                "IR block {block} branches to unknown block {}",
                target_block.0
            )
        }
        IrErrorKind::IrreducibleControlFlow => {
            write!(
                f,
                "IR block {block} participates in irreducible control flow"
            )
        }
        IrErrorKind::UnsupportedWaveSize {
            requested,
            min_supported,
            max_supported,
        } => {
            write!(
                f,
                "unsupported wave size {requested} in block {block} (supported {min_supported}..={max_supported})"
            )
        }
        IrErrorKind::ConflictingDescriptorSource { pc, base_sgpr } => {
            write!(
                f,
                "conflicting descriptor source for s{base_sgpr} at pc 0x{pc:x} in block {block}"
            )
        }
        IrErrorKind::UnresolvedBvhDescriptor { pc, base_sgpr } => {
            write!(
                f,
                "s{base_sgpr} at pc 0x{pc:x} holds no resolvable acceleration structure descriptor in block {block}"
            )
        }
        IrErrorKind::UnsupportedBvhBoxGrow { pc, base_sgpr } => {
            write!(
                f,
                "s{base_sgpr} at pc 0x{pc:x} sets unsupported non-zero BVH box_grow_value in block {block}"
            )
        }
        IrErrorKind::DescriptorBindingOverflow => {
            write!(f, "descriptor binding space overflow in block {block}")
        }
        IrErrorKind::InvalidRootConstantParameter { parameter } => {
            write!(
                f,
                "invalid root constant parameter {parameter} in block {block}"
            )
        }
        IrErrorKind::InvalidDescriptorTableParameter { parameter } => {
            write!(
                f,
                "invalid descriptor table parameter {parameter} in block {block}"
            )
        }
        IrErrorKind::InvalidRootDescriptorParameter { parameter } => {
            write!(
                f,
                "invalid root descriptor parameter {parameter} in block {block}"
            )
        }
        IrErrorKind::InvalidDescriptorTableSlot { parameter, slot } => {
            write!(
                f,
                "invalid descriptor table slot {slot} for parameter {parameter} in block {block}"
            )
        }
        IrErrorKind::InvalidDescriptorTableOffset { offset } => {
            write!(
                f,
                "invalid descriptor table offset {offset} in block {block}"
            )
        }
        IrErrorKind::InvalidSamplerHeapOffset { offset } => {
            write!(f, "unaligned sampler heap offset {offset} in block {block}")
        }
        IrErrorKind::InvalidResourceHeapOffset { offset } => {
            write!(
                f,
                "unaligned resource heap offset {offset} in block {block}"
            )
        }
        IrErrorKind::ScalarReadOfDescriptorHandle => {
            write!(f, "scalar read of descriptor handle in block {block}")
        }
        IrErrorKind::CodeData(reason) => fmt_code_data_error(f, BlockId(block), reason),
    }
}

fn fmt_emission_error(
    f: &mut fmt::Formatter<'_>,
    stage: ShaderStage,
    reason: EmissionErrorKind,
) -> fmt::Result {
    match reason {
        EmissionErrorKind::EmptyModule => {
            write!(f, "failed to emit {stage} shader: IR module is empty")
        }
        EmissionErrorKind::MissingEntryBlock => {
            write!(
                f,
                "failed to emit {stage} shader: IR entry block does not exist"
            )
        }
        EmissionErrorKind::UnsupportedOperation => {
            write!(
                f,
                "failed to emit {stage} shader: IR contains unsupported operation"
            )
        }
        EmissionErrorKind::UnsupportedWaveLowering => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU cannot satisfy wave lowering requirements"
            )
        }
        EmissionErrorKind::UnsupportedPrecision => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU lacks required numeric precision support"
            )
        }
        EmissionErrorKind::UnsupportedStage => {
            write!(f, "failed to emit {stage} shader: unsupported shader stage")
        }
        EmissionErrorKind::UnsupportedSamplerHeapIndexing => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU lacks sampler heap indexing support"
            )
        }
        EmissionErrorKind::UnsupportedResourceHeapIndexing => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU lacks resource heap indexing support"
            )
        }
        EmissionErrorKind::UnsupportedMinLod => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU lacks shader resource min lod support"
            )
        }
        EmissionErrorKind::UnsupportedImageInt64Atomics => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU lacks 64-bit storage image atomic support"
            )
        }
        EmissionErrorKind::UnsupportedGlobalMemory => {
            write!(
                f,
                "failed to emit {stage} shader: target GPU lacks buffer device address support for global memory"
            )
        }
        EmissionErrorKind::InvalidBindingIndex { binding_index } => {
            write!(
                f,
                "failed to emit {stage} shader: binding index {binding_index} is missing or incompatible"
            )
        }
        EmissionErrorKind::InvalidRootConstantBinding { parameter, dword } => {
            write!(
                f,
                "failed to emit {stage} shader: root constant parameter {parameter} dword {dword} is invalid"
            )
        }
        EmissionErrorKind::ConflictingRootConstantBindings => {
            write!(
                f,
                "failed to emit {stage} shader: IR mixes legacy root constant buffer binding with root constant loads"
            )
        }
        EmissionErrorKind::InvalidOperandCount => {
            write!(
                f,
                "failed to emit {stage} shader: instruction has invalid operand count"
            )
        }
        EmissionErrorKind::InvalidBlockStructure => {
            write!(
                f,
                "failed to emit {stage} shader: IR block control flow structure is invalid"
            )
        }
        EmissionErrorKind::BuilderFailed => {
            write!(
                f,
                "failed to emit {stage} shader: SPIR-V module builder rejected instruction"
            )
        }
    }
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidContainer { offset, reason } => fmt_container_error(f, offset, reason),
            Self::UnsupportedInstruction { opcode, offset } => {
                write!(
                    f,
                    "unsupported shader instruction opcode 0x{opcode:08x} at offset {offset}"
                )
            }
            Self::DecodeFailed { offset, reason } => fmt_decode_error(f, offset, reason),
            Self::InvalidIr { block, reason } => fmt_ir_error(f, block, reason),
            Self::EmissionFailed { stage, reason } => fmt_emission_error(f, stage, reason),
        }
    }
}

impl Error for ShaderError {}
