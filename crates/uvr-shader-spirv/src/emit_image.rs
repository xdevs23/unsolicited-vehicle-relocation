// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ImageOperands, Word};
use uvr_shader_core::{EmissionErrorKind, IrType, ScalarType, ShaderError, ShaderStage, ValueId};

use crate::emit_ops::Emitter;
use crate::resources::TextureVar;
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn adapt_image_result(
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

    pub fn emit_image_sample(
        &mut self,
        texture_binding: u32,
        sampler_binding: u32,
        coords: ValueId,
        lod: Option<ValueId>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(&TextureVar::Sampled {
            var: tex_var,
            image_ty,
            sampled_image_ty,
            sampled_scalar,
        }) = self.resources.textures.get(&texture_binding)
        else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        let Some(&(samp_var, samp_ty)) = self.resources.samplers.get(&sampler_binding) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: sampler_binding,
            }));
        };
        let (_, coord_v) = self.lookup(coords)?;
        let lod_v = match lod {
            Some(l) => Some(self.lookup(l)?.1),
            None => None,
        };
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        let tex_loaded = self
            .builder
            .load(image_ty, None, tex_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let samp_loaded = self
            .builder
            .load(samp_ty, None, samp_var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let sampled_img = self
            .builder
            .sampled_image(sampled_image_ty, None, tex_loaded, samp_loaded)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;

        let sample_one = |this: &mut Self, c: Word, l: Option<Word>| -> Result<Word, ShaderError> {
            let raw = if let Some(lod_w) = l {
                this.builder
                    .image_sample_explicit_lod(
                        vec4_ty,
                        None,
                        sampled_img,
                        c,
                        ImageOperands::LOD,
                        [Operand::IdRef(lod_w)],
                    )
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            } else if this.stage == ShaderStage::Fragment {
                this.builder
                    .image_sample_implicit_lod(vec4_ty, None, sampled_img, c, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            } else {
                let zero_lod = this.types.const_f32(&mut this.builder, 0.0);
                this.builder
                    .image_sample_explicit_lod(
                        vec4_ty,
                        None,
                        sampled_img,
                        c,
                        ImageOperands::LOD,
                        [Operand::IdRef(zero_lod)],
                    )
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            };
            this.adapt_image_result(sampled_scalar, result_type, raw)
        };

        if coord_v.is_dual() || lod_v.is_some_and(EmittedValue::is_dual) {
            let lo = sample_one(self, coord_v.lo(), lod_v.map(EmittedValue::lo))?;
            let hi = sample_one(self, coord_v.hi(), lod_v.map(EmittedValue::hi))?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            Ok(EmittedValue::Single(sample_one(
                self,
                coord_v.lo(),
                lod_v.map(EmittedValue::lo),
            )?))
        }
    }

    pub fn emit_image_load(
        &mut self,
        texture_binding: u32,
        coords: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let Some(&tvar) = self.resources.textures.get(&texture_binding) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        let sampled_scalar = match tvar {
            TextureVar::Sampled { sampled_scalar, .. }
            | TextureVar::Storage { sampled_scalar, .. } => sampled_scalar,
        };
        let (_, coord_v) = self.lookup(coords)?;
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        self.emit_lane_1(coord_v, |this, c| {
            let raw = match tvar {
                TextureVar::Sampled { var, image_ty, .. } => {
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
                }
                TextureVar::Storage { var, image_ty, .. } => {
                    let img = this
                        .builder
                        .load(image_ty, None, var, None, [])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    this.builder
                        .image_read(vec4_ty, None, img, c, None, [])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
                }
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
        let Some(&TextureVar::Storage { var, image_ty, .. }) =
            self.resources.textures.get(&texture_binding)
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
