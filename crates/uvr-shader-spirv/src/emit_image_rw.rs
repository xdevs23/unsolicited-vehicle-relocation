// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ImageOperands, Word};
use uvr_shader_core::{EmissionErrorKind, ImageDim, IrErrorKind, IrType, ShaderError, ValueId};

use crate::emit_ops::Emitter;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

#[derive(Clone, Copy)]
pub(crate) enum TextureTarget {
    Sampled(SampledTextureVar),
    Storage(StorageTextureVar),
}

fn sample_image_operands(sample: Option<Word>) -> (Option<ImageOperands>, Vec<Operand>) {
    match sample {
        Some(sample_w) => (Some(ImageOperands::SAMPLE), vec![Operand::IdRef(sample_w)]),
        None => (None, Vec::new()),
    }
}

impl Emitter<'_> {
    fn lookup_msaa_sample(
        &self,
        dim: ImageDim,
        sample: Option<ValueId>,
    ) -> Result<Option<EmittedValue>, ShaderError> {
        if dim.is_msaa() {
            let Some(sample_id) = sample else {
                return Err(self.err(EmissionErrorKind::UnsupportedOperation));
            };
            Ok(Some(self.lookup(sample_id)?.1))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn resolve_texture_for_dim(
        &self,
        texture_binding: u32,
        dim: ImageDim,
    ) -> Result<TextureTarget, ShaderError> {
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
        if sampled.is_none() && storage.is_none() {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        }
        match (
            sampled.filter(|s| s.dim == dim),
            storage.filter(|st| st.dim == dim),
        ) {
            (Some(s), None) => Ok(TextureTarget::Sampled(s)),
            (None, Some(st)) => Ok(TextureTarget::Storage(st)),
            (Some(_), Some(_)) | (None, None) => Err(ShaderError::InvalidIr {
                block: self.current_block,
                reason: IrErrorKind::TypeMismatch,
            }),
        }
    }

    pub fn emit_image_load(
        &mut self,
        texture_binding: u32,
        op_dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let target = self.resolve_texture_for_dim(texture_binding, op_dim)?;
        let (sampled_scalar, dim) = match target {
            TextureTarget::Sampled(s) => {
                if s.dim == ImageDim::Cube {
                    return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                }
                (s.sampled_scalar, s.dim)
            }
            TextureTarget::Storage(st) => (st.sampled_scalar, st.dim),
        };
        let (_, coord_v) = self.lookup(coords)?;
        let sample_v = self.lookup_msaa_sample(dim, sample)?;
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        let load_one = |this: &mut Self, c: Word, s: Option<Word>| -> Result<Word, ShaderError> {
            let raw = match target {
                TextureTarget::Sampled(SampledTextureVar { var, image_ty, .. }) => {
                    let img = this
                        .builder
                        .load(image_ty, None, var, None, [])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    let (opt_mask, ops) = if s.is_some() {
                        sample_image_operands(s)
                    } else {
                        (
                            Some(ImageOperands::LOD),
                            vec![Operand::IdRef(this.types.const_u32(&mut this.builder, 0))],
                        )
                    };
                    this.builder
                        .image_fetch(vec4_ty, None, img, c, opt_mask, ops)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
                }
                TextureTarget::Storage(StorageTextureVar { var, image_ty, .. }) => {
                    let img = this
                        .builder
                        .load(image_ty, None, var, None, [])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    let (opt_mask, ops) = sample_image_operands(s);
                    this.builder
                        .image_read(vec4_ty, None, img, c, opt_mask, ops)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
                }
            };
            this.adapt_image_result(sampled_scalar, result_type, raw)
        };
        if let Some(sv) = sample_v {
            self.emit_lane_2(coord_v, sv, |this, c, s| load_one(this, c, Some(s)))
        } else {
            self.emit_lane_1(coord_v, |this, c| load_one(this, c, None))
        }
    }

    pub fn emit_image_store(
        &mut self,
        texture_binding: u32,
        coords: ValueId,
        sample: Option<ValueId>,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let Some(&StorageTextureVar {
            var, image_ty, dim, ..
        }) = self.resources.storage_textures.get(&texture_binding)
        else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        let (_, coord_v) = self.lookup(coords)?;
        let sample_v = self.lookup_msaa_sample(dim, sample)?;
        let (_, val_v) = self.lookup(value)?;
        let pred_v = match predicate {
            Some(p) => Some(self.lookup(p)?.1),
            None => None,
        };
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = coord_v.is_dual()
            || val_v.is_dual()
            || sample_v.is_some_and(EmittedValue::is_dual)
            || pred_v.is_some_and(EmittedValue::is_dual);
        let write_one = |this: &mut Self, c: Word, s: Option<Word>, v: Word, p: Option<Word>| {
            this.emit_predicated(p, |inner| {
                let img = inner
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))?;
                let (opt_mask, ops) = sample_image_operands(s);
                inner
                    .builder
                    .image_write(img, c, v, opt_mask, ops)
                    .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))
            })
        };
        write_one(
            self,
            coord_v.lo(),
            sample_v.map(EmittedValue::lo),
            val_v.lo(),
            pred_v.map(EmittedValue::lo),
        )?;
        if dual {
            write_one(
                self,
                coord_v.hi(),
                sample_v.map(EmittedValue::hi),
                val_v.hi(),
                pred_v.map(EmittedValue::hi),
            )?;
        }
        Ok(())
    }
}
