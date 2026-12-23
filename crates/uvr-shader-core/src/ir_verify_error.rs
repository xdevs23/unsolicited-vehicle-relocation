// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use crate::ir::{BlockId, IrType, ValueId};
use crate::stage::ShaderStage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrVerifyError {
    EmptyModule,
    MissingEntryBlock {
        entry: BlockId,
    },
    DuplicateBlockId {
        block: BlockId,
    },
    DuplicateValueId {
        block: BlockId,
        value: ValueId,
    },
    MissingTerminator {
        block: BlockId,
    },
    TerminatorNotLast {
        block: BlockId,
        inst_index: usize,
    },
    InvalidBranchTarget {
        block: BlockId,
        target: BlockId,
    },
    BranchToEntryBlock {
        block: BlockId,
    },
    InvalidMergeTarget {
        block: BlockId,
        target: BlockId,
    },
    InvalidStructuredMerge {
        block: BlockId,
    },
    MisplacedPhi {
        block: BlockId,
        inst_index: usize,
    },
    MisplacedLoopMerge {
        block: BlockId,
        inst_index: usize,
    },
    EntryBlockHasPhi {
        block: BlockId,
    },
    InvalidPhiPredecessor {
        block: BlockId,
        pred: BlockId,
        value: ValueId,
    },
    DuplicatePhiPredecessor {
        block: BlockId,
        pred: BlockId,
        value: ValueId,
    },
    MissingPhiPredecessor {
        block: BlockId,
        pred: BlockId,
        value: ValueId,
    },
    UndefinedValue {
        block: BlockId,
        value: ValueId,
    },
    UseNotDominatedByDef {
        block: BlockId,
        value: ValueId,
        def_block: BlockId,
    },
    ResultPresenceMismatch {
        block: BlockId,
        inst_index: usize,
    },
    TypeMismatch {
        block: BlockId,
        inst_index: usize,
        expected: IrType,
        actual: IrType,
    },
    InvalidVectorLanes {
        block: BlockId,
        inst_index: usize,
        lanes: u8,
    },
    InvalidExtractIndex {
        block: BlockId,
        inst_index: usize,
        index: u32,
        lanes: u8,
    },
    InvalidOperandCount {
        block: BlockId,
        inst_index: usize,
    },
    InvalidScalarKind {
        block: BlockId,
        inst_index: usize,
        actual: IrType,
    },
    InvalidStageOp {
        block: BlockId,
        inst_index: usize,
        stage: ShaderStage,
    },
    MissingCodeData {
        block: BlockId,
        inst_index: usize,
    },
}

fn fmt_block_inst(f: &mut fmt::Formatter<'_>, msg: &str, b: BlockId, idx: usize) -> fmt::Result {
    write!(f, "{msg} at instruction {idx} in block {}", b.0)
}

fn fmt_phi_err(
    f: &mut fmt::Formatter<'_>,
    msg: &str,
    b: BlockId,
    pred: BlockId,
    val: ValueId,
) -> fmt::Result {
    write!(f, "phi %{} in block {} {msg} {}", val.0, b.0, pred.0)
}

fn fmt_type_mismatch(
    f: &mut fmt::Formatter<'_>,
    b: BlockId,
    idx: usize,
    exp: IrType,
    act: IrType,
) -> fmt::Result {
    write!(
        f,
        "type mismatch at inst {idx} in block {}: expected {exp:?}, got {act:?}",
        b.0
    )
}

fn fmt_vector_lanes(f: &mut fmt::Formatter<'_>, b: BlockId, idx: usize, lanes: u8) -> fmt::Result {
    write!(
        f,
        "invalid vector lanes {lanes} at inst {idx} in block {}",
        b.0
    )
}

fn fmt_extract_idx(
    f: &mut fmt::Formatter<'_>,
    b: BlockId,
    idx: usize,
    index: u32,
    lanes: u8,
) -> fmt::Result {
    write!(
        f,
        "extract index {index} out of bounds for {lanes} lanes at inst {idx} in block {}",
        b.0
    )
}

impl fmt::Display for IrVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyModule => write!(f, "IR module has no blocks"),
            Self::MissingEntryBlock { entry: b } => write!(f, "missing entry block {}", b.0),
            Self::DuplicateBlockId { block: b } => write!(f, "duplicate IR block {}", b.0),
            Self::DuplicateValueId { block: b, value: v } => {
                write!(f, "duplicate value %{} in block {}", v.0, b.0)
            }
            Self::MissingTerminator { block: b } => write!(f, "block {} missing terminator", b.0),
            Self::TerminatorNotLast {
                block: b,
                inst_index: i,
            } => fmt_block_inst(f, "terminator not last", b, i),
            Self::InvalidBranchTarget {
                block: b,
                target: t,
            } => write!(f, "block {} branches to unknown block {}", b.0, t.0),
            Self::BranchToEntryBlock { block: b } => write!(f, "block {} targets entry", b.0),
            Self::InvalidMergeTarget {
                block: b,
                target: t,
            } => write!(f, "block {} has unknown merge target {}", b.0, t.0),
            Self::InvalidStructuredMerge { block: b } => {
                write!(f, "block {} has invalid structured merge", b.0)
            }
            Self::MisplacedPhi {
                block: b,
                inst_index: i,
            } => fmt_block_inst(f, "misplaced phi", b, i),
            Self::MisplacedLoopMerge {
                block: b,
                inst_index: i,
            } => fmt_block_inst(f, "misplaced loop merge", b, i),
            Self::EntryBlockHasPhi { block: b } => write!(f, "entry block {} has phi", b.0),
            Self::InvalidPhiPredecessor {
                block: b,
                pred: p,
                value: v,
            } => fmt_phi_err(f, "has non-predecessor", b, p, v),
            Self::DuplicatePhiPredecessor {
                block: b,
                pred: p,
                value: v,
            } => fmt_phi_err(f, "has duplicate predecessor", b, p, v),
            Self::MissingPhiPredecessor {
                block: b,
                pred: p,
                value: v,
            } => fmt_phi_err(f, "is missing predecessor", b, p, v),
            Self::UndefinedValue { block: b, value: v } => {
                write!(f, "block {} uses undefined value %{}", b.0, v.0)
            }
            Self::UseNotDominatedByDef {
                block: b,
                value: v,
                def_block: d,
            } => write!(
                f,
                "use of %{} in block {} not dominated by block {}",
                v.0, b.0, d.0
            ),
            Self::ResultPresenceMismatch {
                block: b,
                inst_index: i,
            } => fmt_block_inst(f, "result presence mismatch", b, i),
            Self::TypeMismatch {
                block,
                inst_index,
                expected,
                actual,
            } => fmt_type_mismatch(f, block, inst_index, expected, actual),
            Self::InvalidVectorLanes {
                block,
                inst_index,
                lanes,
            } => fmt_vector_lanes(f, block, inst_index, lanes),
            Self::InvalidExtractIndex {
                block,
                inst_index,
                index,
                lanes,
            } => fmt_extract_idx(f, block, inst_index, index, lanes),
            Self::InvalidOperandCount {
                block: b,
                inst_index: i,
            } => fmt_block_inst(f, "invalid operand count", b, i),
            Self::InvalidScalarKind {
                block: b,
                inst_index: i,
                actual: a,
            } => write!(f, "invalid scalar kind {a:?} at inst {i} in block {}", b.0),
            Self::InvalidStageOp {
                block: b,
                inst_index: i,
                stage: s,
            } => write!(f, "illegal {s} op at inst {i} in block {}", b.0),
            Self::MissingCodeData {
                block: b,
                inst_index: i,
            } => fmt_block_inst(f, "code data load without embedded code data", b, i),
        }
    }
}

impl Error for IrVerifyError {}
