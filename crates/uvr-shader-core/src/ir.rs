// SPDX-License-Identifier: MIT

pub use crate::ir_buffer::{BufferFormatAccess, FormatRegisterWidth};
pub use crate::ir_code_data::CodeDataTable;
pub use crate::ir_image::{
    ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IndexUniformity, ResourceRef,
    SamplerRef,
};
pub use crate::ir_subgroup::{SubgroupOp, SubgroupReduceOp};
use crate::stage::{
    FragmentExecutionControl, InterpolationMode, MeshContract, ResourceBinding, ShaderStage,
    WaveSize,
};
use crate::user_data::RootArgumentLayout;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltInKind {
    Position,
    VertexId,
    InstanceId,
    FragCoord,
    FrontFacing,
    FragDepth,
    SampleId,
    SampleMask,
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
    FMin,
    FMax,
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
        buffer: ResourceRef,
        byte_offset: ValueId,
        coherent: bool,
    },
    BufferStride {
        buffer: ResourceRef,
        fallback_stride: u32,
    },
    BufferByteLength {
        buffer: ResourceRef,
    },
    BufferGuestAddress {
        buffer: ResourceRef,
    },
    BufferStore {
        buffer: ResourceRef,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
        coherent: bool,
    },
    BufferMaskedStore {
        buffer: ResourceRef,
        byte_offset: ValueId,
        clear_mask: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
        coherent: bool,
    },
    BufferFormatLoad {
        buffer: ResourceRef,
        byte_offset: ValueId,
        access: BufferFormatAccess,
        coherent: bool,
    },
    BufferFormatStore {
        buffer: ResourceRef,
        byte_offset: ValueId,
        access: BufferFormatAccess,
        value: ValueId,
        predicate: Option<ValueId>,
        coherent: bool,
    },
    BufferAtomic {
        op: AtomicOp,
        buffer: ResourceRef,
        byte_offset: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    BufferAtomicCompareExchange {
        buffer: ResourceRef,
        byte_offset: ValueId,
        comparator: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    GlobalLoad {
        addr: ValueId,
        coherent: bool,
    },
    GlobalStore {
        addr: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
        coherent: bool,
    },
    GlobalAtomic {
        op: AtomicOp,
        addr: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    GlobalAtomicCompareExchange {
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        predicate: Option<ValueId>,
    },
    ImageSample {
        texture: ResourceRef,
        sampler: SamplerRef,
        dim: ImageDim,
        coords: ValueId,
        lod: ImageSampleLod,
        dref: Option<ValueId>,
        const_offset: Option<ImageConstOffset>,
        min_lod: Option<ValueId>,
    },
    ImageGather {
        texture: ResourceRef,
        sampler: SamplerRef,
        dim: ImageDim,
        coords: ValueId,
        component: u32,
        dref: Option<ValueId>,
        offset: ImageOffset,
    },
    ImageQuerySize {
        texture: ResourceRef,
        dim: ImageDim,
        lod: ValueId,
    },
    ImageQueryLod {
        texture: ResourceRef,
        sampler: SamplerRef,
        dim: ImageDim,
        coords: ValueId,
    },
    ImageLoad {
        texture: ResourceRef,
        dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        lod: Option<ValueId>,
        coherent: bool,
    },
    ImageStore {
        texture: ResourceRef,
        dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        value: ValueId,
        predicate: Option<ValueId>,
        coherent: bool,
    },
    ImageAtomic {
        op: AtomicOp,
        texture: ResourceRef,
        dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    ImageAtomicCompareExchange {
        texture: ResourceRef,
        dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        comparator: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    SharedLoad {
        byte_offset: ValueId,
    },
    LoadCodeData {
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
    LoadRootConstant {
        parameter: u32,
        dword: u32,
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
    IsHelperInvocation,
    StoreBuiltIn {
        kind: BuiltInKind,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    SetMeshOutputs {
        vertex_count: ValueId,
        primitive_count: ValueId,
    },
    StoreMeshPosition {
        value: ValueId,
        predicate: Option<ValueId>,
    },
    StoreMeshOutput {
        location: u32,
        per_primitive: bool,
        value: ValueId,
        predicate: Option<ValueId>,
    },
    StoreMeshPrimitive {
        packed_indices: ValueId,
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
    pub root_argument_layout: RootArgumentLayout,
    pub mesh: Option<MeshContract>,
    pub fragment_control: FragmentExecutionControl,
    pub code_data: Option<CodeDataTable>,
    pub blocks: Vec<IrBlock>,
}
