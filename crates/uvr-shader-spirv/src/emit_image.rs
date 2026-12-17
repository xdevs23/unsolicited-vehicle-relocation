// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ImageOperands, Word};
use uvr_shader_core::{
    EmissionErrorKind, ImageOffset, ImageSampleLod, IrType, ScalarType, ShaderError, ShaderStage,
    ValueId,
};

use crate::emit_ops::Emitter;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

enum ResolvedSampleLod {
    Implicit,
    Explicit(EmittedValue),
    Bias(EmittedValue),
    Grad(EmittedValue, EmittedValue),
}

impl ResolvedSampleLod {
    const fn is_dual(&self) -> bool {
        match self {
            Self::Implicit => false,
            Self::Explicit(v) | Self::Bias(v) => v.is_dual(),
            Self::Grad(dx, dy) => dx.is_dual() || dy.is_dual(),
        }
    }
}

pub struct ImageSampleArgs {
    pub texture_binding: u32,
    pub sampler_binding: u32,
    pub coords: ValueId,
    pub lod: ImageSampleLod,
    pub dref: Option<ValueId>,
    pub const_offset: Option<[i32; 2]>,
    pub result_type: IrType,
}

#[derive(Clone, Copy)]
struct SampleLaneInputs {
    coord_w: Word,
    lod_words: (Option<Word>, Option<Word>, bool, bool),
    dref_w: Option<Word>,
    off_const: Option<Word>,
}

pub struct ImageGatherArgs {
    pub texture_binding: u32,
    pub sampler_binding: u32,
    pub coords: ValueId,
    pub component: u32,
    pub dref: Option<ValueId>,
    pub offset: ImageOffset,
    pub result_type: IrType,
}

impl Emitter<'_> {
    pub(crate) fn adapt_image_result(
        &mut self,
        sampled_scalar: ScalarType,
        result_type: IrType,
        vec4_word: Word,
    ) -> Result<Word, ShaderError> {
        let src_vec4 = IrType::Vector {
            lanes: 4,
            scalar: sampled_scalar,
        };
        match result_type {
            IrType::Scalar(_) => {
                let comp_ty = self.types.scalar_ty(&mut self.builder, sampled_scalar);
                let comp0 = self
                    .builder
                    .composite_extract(comp_ty, None, vec4_word, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.emit_convert_word(IrType::Scalar(sampled_scalar), result_type, comp0)
            }
            IrType::Vector { lanes: 4, .. } => {
                self.emit_convert_word(src_vec4, result_type, vec4_word)
            }
            IrType::Vector { lanes, .. } if (2..=3).contains(&lanes) => {
                let sub_ty = self
                    .types
                    .vector_ty(&mut self.builder, lanes, sampled_scalar)?;
                let comps: Vec<u32> = (0..u32::from(lanes)).collect();
                let sub_vec = self
                    .builder
                    .vector_shuffle(sub_ty, None, vec4_word, vec4_word, comps)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.emit_convert_word(
                    IrType::Vector {
                        lanes,
                        scalar: sampled_scalar,
                    },
                    result_type,
                    sub_vec,
                )
            }
            IrType::Vector { .. } | IrType::Void => {
                Err(self.err(EmissionErrorKind::UnsupportedOperation))
            }
        }
    }

    fn build_const_offset(
        &mut self,
        dim_lanes: u8,
        const_offset: Option<[i32; 2]>,
    ) -> Result<Option<Word>, ShaderError> {
        let Some([ox, oy]) = const_offset else {
            return Ok(None);
        };
        if dim_lanes != 2 || !(-8..=7).contains(&ox) || !(-8..=7).contains(&oy) {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let cx = self.types.const_scalar(
            &mut self.builder,
            ScalarType::I32,
            u64::from(u32::from_ne_bytes(ox.to_ne_bytes())),
        );
        let cy = self.types.const_scalar(
            &mut self.builder,
            ScalarType::I32,
            u64::from(u32::from_ne_bytes(oy.to_ne_bytes())),
        );
        let ivec2_ty = self
            .types
            .vector_ty(&mut self.builder, 2, ScalarType::I32)?;
        Ok(Some(self.builder.constant_composite(ivec2_ty, [cx, cy])))
    }

    fn load_sampled_image(
        &mut self,
        texture_binding: u32,
        sampler_binding: u32,
    ) -> Result<(Word, SampledTextureVar), ShaderError> {
        let Some(&tex) = self.resources.sampled_textures.get(&texture_binding) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        let Some(&(samp_var, samp_ty)) = self.resources.samplers.get(&sampler_binding) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: sampler_binding,
            }));
        };
        let tex_loaded = self
            .builder
            .load(tex.image_ty, None, tex.var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let samp_loaded = self
            .builder
            .load(samp_ty, None, samp_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let sampled_img = self
            .builder
            .sampled_image(tex.sampled_image_ty, None, tex_loaded, samp_loaded)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        Ok((sampled_img, tex))
    }

    fn emit_sample_lane(
        &mut self,
        sampled_img: Word,
        tex: SampledTextureVar,
        lane: SampleLaneInputs,
        result_type: IrType,
    ) -> Result<Word, ShaderError> {
        let (lod_a, lod_b, is_bias, is_grad) = lane.lod_words;
        let f32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::F32);
        let vec4_ty = self
            .types
            .vector_ty(&mut self.builder, 4, tex.sampled_scalar)?;
        let use_implicit = !is_grad && lod_a.is_none() && self.stage == ShaderStage::Fragment
            || (is_bias && self.stage == ShaderStage::Fragment);
        if is_bias && self.stage != ShaderStage::Fragment {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }

        let mut operands = Vec::with_capacity(3);
        let mut mask = ImageOperands::NONE;
        if is_bias && let Some(b) = lod_a {
            mask |= ImageOperands::BIAS;
            operands.push(Operand::IdRef(b));
        } else if is_grad && let (Some(dx), Some(dy)) = (lod_a, lod_b) {
            mask |= ImageOperands::GRAD;
            operands.push(Operand::IdRef(dx));
            operands.push(Operand::IdRef(dy));
        } else if !use_implicit {
            let lod_val = lod_a.unwrap_or_else(|| self.types.const_f32(&mut self.builder, 0.0));
            mask |= ImageOperands::LOD;
            operands.push(Operand::IdRef(lod_val));
        }
        if let Some(off_id) = lane.off_const {
            mask |= ImageOperands::CONST_OFFSET;
            operands.push(Operand::IdRef(off_id));
        }
        let opt_mask = (!mask.is_empty()).then_some(mask);

        if let Some(dref_val) = lane.dref_w {
            let raw = if use_implicit {
                self.builder
                    .image_sample_dref_implicit_lod(
                        f32_ty,
                        None,
                        sampled_img,
                        lane.coord_w,
                        dref_val,
                        opt_mask,
                        operands,
                    )
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else {
                self.builder
                    .image_sample_dref_explicit_lod(
                        f32_ty,
                        None,
                        sampled_img,
                        lane.coord_w,
                        dref_val,
                        mask,
                        operands,
                    )
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            };
            return self.emit_convert_word(IrType::Scalar(ScalarType::F32), result_type, raw);
        }

        let raw = if use_implicit {
            self.builder
                .image_sample_implicit_lod(
                    vec4_ty,
                    None,
                    sampled_img,
                    lane.coord_w,
                    opt_mask,
                    operands,
                )
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        } else {
            self.builder
                .image_sample_explicit_lod(vec4_ty, None, sampled_img, lane.coord_w, mask, operands)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        };
        self.adapt_image_result(tex.sampled_scalar, result_type, raw)
    }

    pub fn emit_image_sample(
        &mut self,
        args: &ImageSampleArgs,
    ) -> Result<EmittedValue, ShaderError> {
        let (sampled_img, tex) =
            self.load_sampled_image(args.texture_binding, args.sampler_binding)?;
        let off_const = self.build_const_offset(tex.dim_lanes, args.const_offset)?;
        let (_, coord_v) = self.lookup(args.coords)?;
        let resolved_lod = match args.lod {
            ImageSampleLod::Implicit => ResolvedSampleLod::Implicit,
            ImageSampleLod::Explicit(l) => ResolvedSampleLod::Explicit(self.lookup(l)?.1),
            ImageSampleLod::Bias(b) => ResolvedSampleLod::Bias(self.lookup(b)?.1),
            ImageSampleLod::Grad { dx, dy } => {
                ResolvedSampleLod::Grad(self.lookup(dx)?.1, self.lookup(dy)?.1)
            }
        };
        let dref_v = match args.dref {
            Some(d) => Some(self.lookup(d)?.1),
            None => None,
        };
        let lod_pair = |hi: bool| -> (Option<Word>, Option<Word>, bool, bool) {
            let pick = |v: EmittedValue| if hi { v.hi() } else { v.lo() };
            match resolved_lod {
                ResolvedSampleLod::Implicit => (None, None, false, false),
                ResolvedSampleLod::Explicit(v) => (Some(pick(v)), None, false, false),
                ResolvedSampleLod::Bias(v) => (Some(pick(v)), None, true, false),
                ResolvedSampleLod::Grad(dx, dy) => (Some(pick(dx)), Some(pick(dy)), false, true),
            }
        };
        let dual = coord_v.is_dual()
            || resolved_lod.is_dual()
            || dref_v.is_some_and(EmittedValue::is_dual);
        if dual {
            let lo = self.emit_sample_lane(
                sampled_img,
                tex,
                SampleLaneInputs {
                    coord_w: coord_v.lo(),
                    lod_words: lod_pair(false),
                    dref_w: dref_v.map(EmittedValue::lo),
                    off_const,
                },
                args.result_type,
            )?;
            let hi = self.emit_sample_lane(
                sampled_img,
                tex,
                SampleLaneInputs {
                    coord_w: coord_v.hi(),
                    lod_words: lod_pair(true),
                    dref_w: dref_v.map(EmittedValue::hi),
                    off_const,
                },
                args.result_type,
            )?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            let res = self.emit_sample_lane(
                sampled_img,
                tex,
                SampleLaneInputs {
                    coord_w: coord_v.lo(),
                    lod_words: lod_pair(false),
                    dref_w: dref_v.map(EmittedValue::lo),
                    off_const,
                },
                args.result_type,
            )?;
            Ok(EmittedValue::Single(res))
        }
    }

    pub fn emit_image_gather(
        &mut self,
        args: &ImageGatherArgs,
    ) -> Result<EmittedValue, ShaderError> {
        let (sampled_img, tex) =
            self.load_sampled_image(args.texture_binding, args.sampler_binding)?;
        if tex.dim_lanes != 2 {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let (off_mask, off_val) = match args.offset {
            ImageOffset::None => (None, None),
            ImageOffset::Const(c) => (
                Some(ImageOperands::CONST_OFFSET),
                self.build_const_offset(tex.dim_lanes, Some(c))?
                    .map(EmittedValue::Single),
            ),
            ImageOffset::Dynamic(id) => (Some(ImageOperands::OFFSET), Some(self.lookup(id)?.1)),
        };
        let (_, coord_v) = self.lookup(args.coords)?;
        let dref_v = match args.dref {
            Some(d) => Some(self.lookup(d)?.1),
            None => None,
        };
        let vec4_ty = self
            .types
            .vector_ty(&mut self.builder, 4, tex.sampled_scalar)?;
        let comp_id = self
            .types
            .const_u32(&mut self.builder, args.component.min(3));
        let gather_one = |this: &mut Self,
                          c: Word,
                          d: Option<Word>,
                          off: Option<Word>|
         -> Result<Word, ShaderError> {
            let (opt_mask, ops) = match (off_mask, off) {
                (Some(mask), Some(off_id)) => (Some(mask), vec![Operand::IdRef(off_id)]),
                _ => (None, Vec::new()),
            };
            let raw = if let Some(dref_w) = d {
                this.builder
                    .image_dref_gather(vec4_ty, None, sampled_img, c, dref_w, opt_mask, ops)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            } else {
                this.builder
                    .image_gather(vec4_ty, None, sampled_img, c, comp_id, opt_mask, ops)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            };
            this.adapt_image_result(tex.sampled_scalar, args.result_type, raw)
        };
        let dual = coord_v.is_dual()
            || dref_v.is_some_and(EmittedValue::is_dual)
            || off_val.is_some_and(EmittedValue::is_dual);
        let lo = gather_one(
            self,
            coord_v.lo(),
            dref_v.map(EmittedValue::lo),
            off_val.map(EmittedValue::lo),
        )?;
        if dual {
            let hi = gather_one(
                self,
                coord_v.hi(),
                dref_v.map(EmittedValue::hi),
                off_val.map(EmittedValue::hi),
            )?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(lo))
        }
    }

    pub fn emit_image_load(
        &mut self,
        texture_binding: u32,
        coords: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let sampled = self
            .resources
            .sampled_textures
            .get(&texture_binding)
            .copied();
        let storage = self
            .resources
            .storage_textures
            .get(&texture_binding)
            .copied();
        let sampled_scalar = match (sampled, storage) {
            (Some(s), _) => s.sampled_scalar,
            (None, Some(st)) => st.sampled_scalar,
            (None, None) => {
                return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: texture_binding,
                }));
            }
        };
        let (_, coord_v) = self.lookup(coords)?;
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        self.emit_lane_1(coord_v, |this, c| {
            let raw = if let Some(SampledTextureVar { var, image_ty, .. }) = sampled {
                let img = this
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let zero = this.types.const_u32(&mut this.builder, 0);
                this.builder
                    .image_fetch(
                        vec4_ty,
                        None,
                        img,
                        c,
                        Some(ImageOperands::LOD),
                        [Operand::IdRef(zero)],
                    )
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            } else if let Some(StorageTextureVar { var, image_ty, .. }) = storage {
                let img = this
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                this.builder
                    .image_read(vec4_ty, None, img, c, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            } else {
                return Err(this.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: texture_binding,
                }));
            };
            this.adapt_image_result(sampled_scalar, result_type, raw)
        })
    }

    pub fn emit_image_store(
        &mut self,
        texture_binding: u32,
        coords: ValueId,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(&StorageTextureVar { var, image_ty, .. }) =
            self.resources.storage_textures.get(&texture_binding)
        else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        let (_, coord_v) = self.lookup(coords)?;
        let (_, val_v) = self.lookup(value)?;
        let pred_v = match predicate {
            Some(p) => Some(self.lookup(p)?.1),
            None => None,
        };
        let dual =
            coord_v.is_dual() || val_v.is_dual() || pred_v.is_some_and(EmittedValue::is_dual);
        self.emit_predicated(pred_v.map(EmittedValue::lo), |this| {
            let img = this
                .builder
                .load(image_ty, None, var, None, [])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
            this.builder
                .image_write(img, coord_v.lo(), val_v.lo(), None, [])
                .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
        })?;
        if dual {
            self.emit_predicated(pred_v.map(EmittedValue::hi), |this| {
                let img = this
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                this.builder
                    .image_write(img, coord_v.hi(), val_v.hi(), None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))
            })?;
        }
        Ok(())
    }
}
