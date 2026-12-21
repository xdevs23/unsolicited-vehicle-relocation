// SPDX-License-Identifier: MIT

use bitflags::bitflags;
use uvr_gfx_core::{PixelFormat, ShaderStage, SubgroupControlFlags};

use crate::target::LoweringTarget;

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct PrecisionFlags: u8 {
        const NATIVE_F16 = 1 << 0;
        const NATIVE_I16 = 1 << 1;
        const PACKED_16BIT_MATH = 1 << 2;
        const STORAGE_16BIT_ACCESS = 1 << 3;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelaxedPrecisionMode {
    Strict,
    FragmentOutputs,
    RegisterPressureAware,
}

impl RelaxedPrecisionMode {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Strict => 0,
            Self::FragmentOutputs => 1,
            Self::RegisterPressureAware => 2,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Strict),
            1 => Some(Self::FragmentOutputs),
            2 => Some(Self::RegisterPressureAware),
            _ => None,
        }
    }
}

#[must_use]
pub const fn is_low_precision_render_target(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::Rgba8Unorm
            | PixelFormat::Rgba8UnormSrgb
            | PixelFormat::Rgba8Snorm
            | PixelFormat::Rg8Unorm
            | PixelFormat::Rg8Snorm
            | PixelFormat::R8Unorm
            | PixelFormat::R8Snorm
            | PixelFormat::Bgra8Unorm
            | PixelFormat::Bgra8UnormSrgb
            | PixelFormat::A8Unorm
            | PixelFormat::B5G6R5Unorm
            | PixelFormat::B5G5R5A1Unorm
            | PixelFormat::B4G4R4A4Unorm
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionPolicy {
    pub flags: PrecisionFlags,
    pub relaxed_precision: RelaxedPrecisionMode,
    pub relaxed_fragment_output_mask: u8,
}

impl PrecisionPolicy {
    #[must_use]
    pub const fn from_target(target: &LoweringTarget) -> Self {
        let mut bits = 0u8;
        if target.supports_float16() {
            bits |= PrecisionFlags::NATIVE_F16.bits();
        }
        if target.supports_int16() {
            bits |= PrecisionFlags::NATIVE_I16.bits();
        }
        if target.supports_float16() && target.supports_int16() {
            bits |= PrecisionFlags::PACKED_16BIT_MATH.bits();
        }
        if target.supports_storage_buffer_16bit_access() {
            bits |= PrecisionFlags::STORAGE_16BIT_ACCESS.bits();
        }
        Self {
            flags: PrecisionFlags::from_bits_truncate(bits),
            relaxed_precision: RelaxedPrecisionMode::Strict,
            relaxed_fragment_output_mask: 0,
        }
    }

    #[must_use]
    pub fn relaxed_mask_from_render_targets(formats: &[PixelFormat]) -> u8 {
        let mut mask = 0u8;
        for (slot, &fmt) in formats.iter().take(8).enumerate() {
            if is_low_precision_render_target(fmt) {
                mask |= 1u8 << slot;
            }
        }
        mask
    }

    #[must_use]
    pub const fn native_f16(&self) -> bool {
        self.flags.contains(PrecisionFlags::NATIVE_F16)
    }

    #[must_use]
    pub const fn native_i16(&self) -> bool {
        self.flags.contains(PrecisionFlags::NATIVE_I16)
    }

    #[must_use]
    pub const fn packed_16bit_math(&self) -> bool {
        self.flags.contains(PrecisionFlags::PACKED_16BIT_MATH)
    }

    #[must_use]
    pub const fn storage_16bit_access(&self) -> bool {
        self.flags.contains(PrecisionFlags::STORAGE_16BIT_ACCESS)
    }

    #[must_use]
    pub const fn sanitized_for(&self, target: &LoweringTarget) -> Self {
        let mut bits = self.flags.bits();
        if !target.supports_float16() {
            bits &= !PrecisionFlags::NATIVE_F16.bits();
        }
        if !target.supports_int16() {
            bits &= !PrecisionFlags::NATIVE_I16.bits();
        }
        if (bits & PrecisionFlags::NATIVE_F16.bits()) == 0
            || (bits & PrecisionFlags::NATIVE_I16.bits()) == 0
        {
            bits &= !PrecisionFlags::PACKED_16BIT_MATH.bits();
        }
        if !target.supports_storage_buffer_16bit_access() {
            bits &= !PrecisionFlags::STORAGE_16BIT_ACCESS.bits();
        }
        Self {
            flags: PrecisionFlags::from_bits_truncate(bits),
            relaxed_precision: self.relaxed_precision,
            relaxed_fragment_output_mask: self.relaxed_fragment_output_mask,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageSubgroupWidth {
    Auto,
    PreferWidth(u32),
}

const fn clamp_stage_width(
    target: &LoweringTarget,
    stage: ShaderStage,
    pref: StageSubgroupWidth,
) -> StageSubgroupWidth {
    match pref {
        StageSubgroupWidth::PreferWidth(w) if target.supports_required_subgroup_size(stage, w) => {
            StageSubgroupWidth::PreferWidth(w)
        }
        StageSubgroupWidth::Auto | StageSubgroupWidth::PreferWidth(_) => StageSubgroupWidth::Auto,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaveNarrowingPolicy {
    NativeFirst,
    PreferNarrowing,
    EmulateOnly,
}

impl WaveNarrowingPolicy {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::NativeFirst => 0,
            Self::PreferNarrowing => 1,
            Self::EmulateOnly => 2,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::NativeFirst),
            1 => Some(Self::PreferNarrowing),
            2 => Some(Self::EmulateOnly),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FullSubgroupPolicy {
    WhenDivisible,
    AvoidUnlessRequired,
}

impl FullSubgroupPolicy {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::WhenDivisible => 0,
            Self::AvoidUnlessRequired => 1,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::WhenDivisible),
            1 => Some(Self::AvoidUnlessRequired),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubgroupPolicy {
    pub vertex_width: StageSubgroupWidth,
    pub fragment_width: StageSubgroupWidth,
    pub compute_width: StageSubgroupWidth,
    pub mesh_width: StageSubgroupWidth,
    pub wave_narrowing: WaveNarrowingPolicy,
    pub full_subgroups: FullSubgroupPolicy,
}

impl SubgroupPolicy {
    #[must_use]
    pub const fn from_target(target: &LoweringTarget) -> Self {
        let wave_narrowing = if target.subgroup_max_bound() < 64 {
            WaveNarrowingPolicy::PreferNarrowing
        } else {
            WaveNarrowingPolicy::NativeFirst
        };
        let full_subgroups = if target
            .subgroup_controls
            .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        {
            FullSubgroupPolicy::WhenDivisible
        } else {
            FullSubgroupPolicy::AvoidUnlessRequired
        };
        Self {
            vertex_width: StageSubgroupWidth::Auto,
            fragment_width: StageSubgroupWidth::Auto,
            compute_width: StageSubgroupWidth::Auto,
            mesh_width: StageSubgroupWidth::Auto,
            wave_narrowing,
            full_subgroups,
        }
    }

    #[must_use]
    pub const fn stage_width(&self, stage: ShaderStage) -> StageSubgroupWidth {
        match stage {
            ShaderStage::Vertex => self.vertex_width,
            ShaderStage::Fragment => self.fragment_width,
            ShaderStage::Compute => self.compute_width,
            ShaderStage::Mesh => self.mesh_width,
            ShaderStage::TessellationControl
            | ShaderStage::TessellationEvaluation
            | ShaderStage::Geometry
            | ShaderStage::Task => StageSubgroupWidth::Auto,
        }
    }

    #[must_use]
    pub const fn with_stage_width(mut self, stage: ShaderStage, width: StageSubgroupWidth) -> Self {
        match stage {
            ShaderStage::Vertex => self.vertex_width = width,
            ShaderStage::Fragment => self.fragment_width = width,
            ShaderStage::Compute => self.compute_width = width,
            ShaderStage::Mesh => self.mesh_width = width,
            ShaderStage::TessellationControl
            | ShaderStage::TessellationEvaluation
            | ShaderStage::Geometry
            | ShaderStage::Task => {}
        }
        self
    }

    #[must_use]
    pub const fn sanitized_for(&self, target: &LoweringTarget) -> Self {
        let full_subgroups = if target
            .subgroup_controls
            .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        {
            self.full_subgroups
        } else {
            FullSubgroupPolicy::AvoidUnlessRequired
        };
        Self {
            vertex_width: clamp_stage_width(target, ShaderStage::Vertex, self.vertex_width),
            fragment_width: clamp_stage_width(target, ShaderStage::Fragment, self.fragment_width),
            compute_width: clamp_stage_width(target, ShaderStage::Compute, self.compute_width),
            mesh_width: clamp_stage_width(target, ShaderStage::Mesh, self.mesh_width),
            wave_narrowing: self.wave_narrowing,
            full_subgroups,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchLoweringPolicy {
    DriverDefault,
    PreferPredicatedSelect,
    PreferStructuredBranch,
}

impl BranchLoweringPolicy {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::DriverDefault => 0,
            Self::PreferPredicatedSelect => 1,
            Self::PreferStructuredBranch => 2,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::DriverDefault),
            1 => Some(Self::PreferPredicatedSelect),
            2 => Some(Self::PreferStructuredBranch),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SelectLoweringPolicy {
    PredicatedSelect,
    StructuredBranch,
}

impl SelectLoweringPolicy {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::PredicatedSelect => 0,
            Self::StructuredBranch => 1,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::PredicatedSelect),
            1 => Some(Self::StructuredBranch),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopControlPolicy {
    DriverDefault,
    DontUnroll,
    PreferUnroll,
}

impl LoopControlPolicy {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::DriverDefault => 0,
            Self::DontUnroll => 1,
            Self::PreferUnroll => 2,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::DriverDefault),
            1 => Some(Self::DontUnroll),
            2 => Some(Self::PreferUnroll),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlFlowPolicy {
    pub branch_lowering: BranchLoweringPolicy,
    pub select_lowering: SelectLoweringPolicy,
    pub loop_control: LoopControlPolicy,
    pub prefer_demote_to_helper: bool,
}

impl ControlFlowPolicy {
    #[must_use]
    pub const fn from_target(target: &LoweringTarget) -> Self {
        Self {
            branch_lowering: BranchLoweringPolicy::DriverDefault,
            select_lowering: SelectLoweringPolicy::PredicatedSelect,
            loop_control: LoopControlPolicy::DriverDefault,
            prefer_demote_to_helper: target.supports_demote_to_helper(),
        }
    }

    #[must_use]
    pub const fn sanitized_for(&self, target: &LoweringTarget) -> Self {
        Self {
            branch_lowering: self.branch_lowering,
            select_lowering: self.select_lowering,
            loop_control: self.loop_control,
            prefer_demote_to_helper: self.prefer_demote_to_helper
                && target.supports_demote_to_helper(),
        }
    }
}
