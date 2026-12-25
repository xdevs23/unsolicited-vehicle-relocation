// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ImageDim, ImageOffset, ImageSampleLod, IrOp, IrType, ResourceRef,
    SamplerDesc, SamplerFilter, SamplerRef, ScalarType, ShaderError, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_bindings::ResourceChoices;
use crate::lift_image::MimgArgs;
use crate::lift_image_sample::{SamplerChoices, dispatch_texture_and_sampler};
use crate::lift_mimg_operands::write_image_vector;
use crate::lift_vop_ext::emit_bin;

const QUERY_LANES: u8 = 4;
const QUERY_LEVELS_LANE: u32 = 3;
const HALF_TEXEL: f32 = 0.5;
const SUBTEXEL_ROUNDING: f32 = 1.0 / 512.0;
const GATHER_TAPS: [[usize; 2]; 4] = [[0, 1], [1, 1], [1, 0], [0, 0]];

#[derive(Clone, Copy)]
pub(crate) struct GatherLevelOperands {
    pub(crate) dim: ImageDim,
    pub(crate) coords: ValueId,
    pub(crate) offset: ImageOffset,
    pub(crate) level: ValueId,
    pub(crate) component: u32,
}

#[derive(Clone, Copy)]
struct SamplerLodParams {
    min_lod: f32,
    max_lod: Option<f32>,
    mip_lod_bias: f32,
    subtexel_rounding: f32,
}

impl SamplerLodParams {
    const DYNAMIC: Self = Self {
        min_lod: 0.0,
        max_lod: None,
        mip_lod_bias: 0.0,
        subtexel_rounding: SUBTEXEL_ROUNDING,
    };

    fn from_inline_desc(desc: SamplerDesc) -> Self {
        let raw_min = f32::from_bits(desc.min_lod_bits);
        let min_lod = if raw_min.is_finite() {
            raw_min.max(0.0)
        } else {
            0.0
        };
        let raw_max = f32::from_bits(desc.max_lod_bits);
        let max_lod = if raw_max.is_finite() {
            Some(raw_max.max(min_lod))
        } else if raw_max.is_infinite() && raw_max.is_sign_positive() {
            None
        } else {
            Some(min_lod)
        };
        let raw_bias = f32::from_bits(desc.mip_lod_bias_bits);
        let mip_lod_bias = if raw_bias.is_finite() { raw_bias } else { 0.0 };
        let uses_linear = matches!(desc.min_filter, SamplerFilter::Linear)
            || matches!(desc.mag_filter, SamplerFilter::Linear);
        Self {
            min_lod,
            max_lod,
            mip_lod_bias,
            subtexel_rounding: if uses_linear { SUBTEXEL_ROUNDING } else { 0.0 },
        }
    }
}

fn resolve_sampler_params(ctx: &LiftContext<'_>, sampler: SamplerRef) -> SamplerLodParams {
    let desc = match sampler {
        SamplerRef::Binding(slot) => ctx
            .inline_samplers
            .bindings_by_slot()
            .get(&slot)
            .copied()
            .or_else(|| {
                ctx.container.bindings.iter().find_map(|b| {
                    (b.binding == slot)
                        .then(|| b.kind.inline_sampler())
                        .flatten()
                })
            }),
        SamplerRef::Heap { .. } => None,
    };
    desc.map_or(
        SamplerLodParams::DYNAMIC,
        SamplerLodParams::from_inline_desc,
    )
}

#[derive(Clone, Copy)]
struct GatherLevelEmitter {
    block: BlockId,
    texture: ResourceRef,
    sampler: SamplerRef,
    sampler_params: SamplerLodParams,
    gather: GatherLevelOperands,
}

impl GatherLevelEmitter {
    fn float_const(ctx: &mut LiftContext<'_>, value: f32) -> ValueId {
        ctx.ssa
            .emit_const(ScalarType::F32, u64::from(value.to_bits()))
    }

    fn float_bin(
        self,
        ctx: &mut LiftContext<'_>,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        emit_bin(ctx, self.block, ScalarType::F32, op, lhs, rhs)
    }

    fn uint_bin(
        self,
        ctx: &mut LiftContext<'_>,
        op: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        emit_bin(ctx, self.block, ScalarType::U32, op, lhs, rhs)
    }

    fn float_unary(self, ctx: &mut LiftContext<'_>, op: UnaryOp, value: ValueId) -> ValueId {
        ctx.ssa.emit(
            self.block,
            IrType::Scalar(ScalarType::F32),
            IrOp::Unary { op, value },
        )
    }

    fn convert(self, ctx: &mut LiftContext<'_>, scalar: ScalarType, value: ValueId) -> ValueId {
        ctx.ssa
            .emit(self.block, IrType::Scalar(scalar), IrOp::Convert { value })
    }

    fn extract(
        self,
        ctx: &mut LiftContext<'_>,
        scalar: ScalarType,
        vector: ValueId,
        index: u32,
    ) -> ValueId {
        ctx.ssa.emit(
            self.block,
            IrType::Scalar(scalar),
            IrOp::Extract { vector, index },
        )
    }

    fn construct(self, ctx: &mut LiftContext<'_>, lanes: u8, elements: Vec<ValueId>) -> ValueId {
        ctx.ssa.emit(
            self.block,
            IrType::Vector {
                lanes,
                scalar: ScalarType::F32,
            },
            IrOp::Construct { elements },
        )
    }

    fn query_size(self, ctx: &mut LiftContext<'_>, lod: ValueId) -> ValueId {
        ctx.ssa.emit(
            self.block,
            IrType::Vector {
                lanes: QUERY_LANES,
                scalar: ScalarType::U32,
            },
            IrOp::ImageQuerySize {
                texture: self.texture,
                dim: self.gather.dim,
                lod,
            },
        )
    }

    fn clamped_mip(self, ctx: &mut LiftContext<'_>) -> ValueId {
        let first_mip = ctx.ssa.emit_const(ScalarType::U32, 0);
        let base_query = self.query_size(ctx, first_mip);
        let levels = self.extract(ctx, ScalarType::U32, base_query, QUERY_LEVELS_LANE);
        let one = ctx.ssa.emit_const(ScalarType::U32, 1);
        let populated_levels = self.uint_bin(ctx, BinaryOp::Max, levels, one);
        let last_mip = self.uint_bin(ctx, BinaryOp::Sub, populated_levels, one);
        let last_mip_float = self.convert(ctx, ScalarType::F32, last_mip);
        let biased = if self.sampler_params.mip_lod_bias == 0.0 {
            self.gather.level
        } else {
            let bias = Self::float_const(ctx, self.sampler_params.mip_lod_bias);
            self.float_bin(ctx, BinaryOp::Add, self.gather.level, bias)
        };
        let min_lod = Self::float_const(ctx, self.sampler_params.min_lod);
        let lower_clamped = self.float_bin(ctx, BinaryOp::Max, biased, min_lod);
        let sampler_clamped = match self.sampler_params.max_lod {
            Some(max_lod) => {
                let max_lod = Self::float_const(ctx, max_lod);
                self.float_bin(ctx, BinaryOp::Min, lower_clamped, max_lod)
            }
            None => lower_clamped,
        };
        let bounded = self.float_bin(ctx, BinaryOp::Min, sampler_clamped, last_mip_float);
        let rounded = self.float_unary(ctx, UnaryOp::RoundEven, bounded);
        let mip = self.convert(ctx, ScalarType::U32, rounded);
        self.uint_bin(ctx, BinaryOp::Min, mip, last_mip)
    }

    fn texel_offset(self, ctx: &mut LiftContext<'_>, axis: u32) -> Option<ValueId> {
        let texels = match self.gather.offset {
            ImageOffset::None => return None,
            ImageOffset::Const([x, y]) => {
                let texels = if axis == 0 { x } else { y };
                ctx.ssa
                    .emit_const(ScalarType::I32, u64::from(texels.cast_unsigned()))
            }
            ImageOffset::Dynamic(texels) => self.extract(ctx, ScalarType::I32, texels, axis),
        };
        Some(self.convert(ctx, ScalarType::F32, texels))
    }

    fn footprint_coords(
        self,
        ctx: &mut LiftContext<'_>,
        mip_size: ValueId,
        axis: u32,
    ) -> [ValueId; 2] {
        let size = self.extract(ctx, ScalarType::U32, mip_size, axis);
        let size = self.convert(ctx, ScalarType::F32, size);
        let coord = self.extract(ctx, ScalarType::F32, self.gather.coords, axis);
        let texel = self.float_bin(ctx, BinaryOp::Mul, coord, size);
        let to_footprint =
            Self::float_const(ctx, self.sampler_params.subtexel_rounding - HALF_TEXEL);
        let shifted = self.float_bin(ctx, BinaryOp::Add, texel, to_footprint);
        let mut base = self.float_unary(ctx, UnaryOp::Floor, shifted);
        if let Some(offset) = self.texel_offset(ctx, axis) {
            base = self.float_bin(ctx, BinaryOp::Add, base, offset);
        }
        [HALF_TEXEL, 1.0 + HALF_TEXEL].map(|to_center| {
            let to_center = Self::float_const(ctx, to_center);
            let center = self.float_bin(ctx, BinaryOp::Add, base, to_center);
            self.float_bin(ctx, BinaryOp::Div, center, size)
        })
    }

    fn sample_component(
        self,
        ctx: &mut LiftContext<'_>,
        coords: Vec<ValueId>,
        mip: ValueId,
    ) -> ValueId {
        let coords = self.construct(ctx, self.gather.dim.coord_lanes(), coords);
        let texel = ctx.ssa.emit(
            self.block,
            IrType::Vector {
                lanes: 4,
                scalar: ScalarType::F32,
            },
            IrOp::ImageSample {
                texture: self.texture,
                sampler: self.sampler,
                dim: self.gather.dim,
                coords,
                lod: ImageSampleLod::Explicit(mip),
                dref: None,
                const_offset: None,
                min_lod: None,
            },
        );
        self.extract(ctx, ScalarType::F32, texel, self.gather.component)
    }

    fn emit(self, ctx: &mut LiftContext<'_>) -> ValueId {
        let mip = self.clamped_mip(ctx);
        let mip_size = self.query_size(ctx, mip);
        let mip_float = self.convert(ctx, ScalarType::F32, mip);
        let explicit_lod = if self.sampler_params.mip_lod_bias == 0.0 {
            mip_float
        } else {
            let bias = Self::float_const(ctx, self.sampler_params.mip_lod_bias);
            self.float_bin(ctx, BinaryOp::Sub, mip_float, bias)
        };
        let columns = self.footprint_coords(ctx, mip_size, 0);
        let rows = self.footprint_coords(ctx, mip_size, 1);
        let slice = (self.gather.dim == ImageDim::D2Array)
            .then(|| self.extract(ctx, ScalarType::F32, self.gather.coords, 2));
        let texels = GATHER_TAPS
            .map(|[column, row]| {
                let coords = [columns[column], rows[row]].into_iter().chain(slice);
                self.sample_component(ctx, coords.collect(), explicit_lod)
            })
            .to_vec();
        self.construct(ctx, 4, texels)
    }
}

pub(crate) fn emit_mimg_gather_level(
    ctx: &mut LiftContext<'_>,
    cur_block: &mut BlockId,
    args: &MimgArgs<'_>,
    texture: &ResourceChoices,
    sampler_choices: &SamplerChoices,
    gather: GatherLevelOperands,
) -> Result<(), ShaderError> {
    dispatch_texture_and_sampler(
        ctx,
        cur_block,
        args,
        texture,
        sampler_choices,
        |ctx, block, texture, sampler| {
            let sampler_params = resolve_sampler_params(ctx, sampler);
            let gathered = GatherLevelEmitter {
                block,
                texture,
                sampler,
                sampler_params,
                gather,
            }
            .emit(ctx);
            write_image_vector(ctx, block, args, gathered, ScalarType::F32);
            Ok(())
        },
    )
}
