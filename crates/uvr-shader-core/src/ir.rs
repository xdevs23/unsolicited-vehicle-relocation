// SPDX-License-Identifier: MIT

use crate::stage::{InterpolationMode, ResourceBinding, ShaderStage, WaveSize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarType {
    Bool,
    I16,
    U16,
    F16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrType {
    Void,
    Scalar(ScalarType),
    Vector { lanes: u8, scalar: ScalarType },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Not,
    Sqrt,
    Rsq,
    Rcp,
    Exp2,
    Log2,
    Sin,
    Cos,
    Floor,
    Ceil,
    Trunc,
    Fract,
    RoundEven,
    BitCount,
    FindLsb,
    FindMsb,
    Clz,
    BitReverse,
    Saturate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    ShrLogical,
    ShrArith,
    MulLegacy,
    MulHigh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComparePredicate {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    OrderedEq,
    OrderedNe,
    OrderedLt,
    OrderedLe,
    OrderedGt,
    OrderedGe,
    UnorderedEq,
    UnorderedNe,
    UnorderedLt,
    UnorderedLe,
    UnorderedGt,
    UnorderedGe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubgroupOp {
    Ballot,
    Broadcast,
    BroadcastFirst,
    Shuffle,
    QuadSwapX,
    QuadSwapY,
    QuadSwapDiagonal,
    QuadBroadcast,
    Any,
    All,
    LaneId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltInKind {
    Position,
    VertexId,
    InstanceId,
    FragCoord,
    FrontFacing,
    WorkgroupId,
    LocalInvocationId,
    GlobalInvocationId,
    LocalInvocationIndex,
    SubgroupLocalInvocationId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryScope {
    Workgroup,
    Device,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Exchange,
    Add,
    Sub,
    CSub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    IncWrap,
    DecWrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageOffset {
    None,
    Const([i32; 2]),
    Dynamic(ValueId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageSampleLod {
    Implicit,
    Explicit(ValueId),
    Bias(ValueId),
    Grad { dx: ValueId, dy: ValueId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrOp {
    Const {
        bits: u64,
    },
    Unary {
        op: UnaryOp,
        value: ValueId,
    },
    Binary {
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Fma {
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    BitFieldExtract {
        value: ValueId,
        offset: ValueId,
        count: ValueId,
        signed: bool,
    },
    BitFieldInsert {
        base: ValueId,
        insert: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    Compare {
        predicate: ComparePredicate,
        lhs: ValueId,
        rhs: ValueId,
    },
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },
    Convert {
        value: ValueId,
    },
    Bitcast {
        value: ValueId,
    },
    Construct {
        elements: Vec<ValueId>,
    },
    Extract {
        vector: ValueId,
        index: u32,
    },
    Insert {
        vector: ValueId,
        element: ValueId,
        index: u32,
    },
    Phi {
        incoming: Vec<(BlockId, ValueId)>,
    },
    Subgroup {
        op: SubgroupOp,
        args: Vec<ValueId>,
    },
    BufferLoad {
        binding_index: u32,
        byte_offset: ValueId,
    },
    BufferStore {
        binding_index: u32,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    BufferAtomic {
        op: AtomicOp,
        binding_index: u32,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    BufferAtomicCompareExchange {
        binding_index: u32,
        byte_offset: ValueId,
        comparator: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    ImageSample {
        texture_binding: u32,
        sampler_binding: u32,
        coords: ValueId,
        lod: ImageSampleLod,
        dref: Option<ValueId>,
        const_offset: Option<[i32; 2]>,
    },
    ImageGather {
        texture_binding: u32,
        sampler_binding: u32,
        coords: ValueId,
        component: u32,
        dref: Option<ValueId>,
        offset: ImageOffset,
    },
    ImageQuerySize {
        texture_binding: u32,
        lod: ValueId,
        dim_lanes: u8,
    },
    ImageLoad {
        texture_binding: u32,
        coords: ValueId,
    },
    ImageStore {
        texture_binding: u32,
        coords: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    ImageAtomic {
        op: AtomicOp,
        texture_binding: u32,
        coords: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    ImageAtomicCompareExchange {
        texture_binding: u32,
        coords: ValueId,
        comparator: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    SharedLoad {
        byte_offset: ValueId,
    },
    SharedStore {
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    SharedAtomic {
        op: AtomicOp,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    SharedAtomicCompareExchange {
        byte_offset: ValueId,
        comparator: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    LoadInput {
        location: u32,
        interpolation: InterpolationMode,
    },
    StoreOutput {
        location: u32,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    LoadBuiltIn(BuiltInKind),
    StoreBuiltIn {
        kind: BuiltInKind,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    Barrier {
        execution: Option<MemoryScope>,
        memory: MemoryScope,
    },
    LoopMerge {
        merge_block: BlockId,
        continue_block: BlockId,
    },
    Branch {
        target: BlockId,
    },
    BranchConditional {
        cond: ValueId,
        true_target: BlockId,
        false_target: BlockId,
        merge_block: Option<BlockId>,
    },
    Demote {
        predicate: Option<ValueId>,
    },
    Return,
    Unreachable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrInst {
    pub result: Option<ValueId>,
    pub result_type: IrType,
    pub op: IrOp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrBlock {
    pub id: BlockId,
    pub instructions: Vec<IrInst>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrModule {
    pub stage: ShaderStage,
    pub hw_stage: ShaderStage,
    pub wave_size: WaveSize,
    pub workgroup_size: [u32; 3],
    pub entry_block: BlockId,
    pub bindings: Vec<ResourceBinding>,
    pub blocks: Vec<IrBlock>,
}
