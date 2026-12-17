// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ImageOperands, Word};
use uvr_shader_core::{EmissionErrorKind, ImageDim, IrType, ShaderError, ValueId};

use crate::emit_ops::Emitter;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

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

    pub fn emit_image_load(
        &mut self,
        texture_binding: u32,
        coords: ValueId,
        sample: Option<ValueId>,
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
        let (sampled_scalar, dim) = match (sampled, storage) {
            (Some(s), _) => (s.sampled_scalar, s.dim),
            (None, Some(st)) => (st.sampled_scalar, st.dim),
            (None, None) => {
                return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: texture_binding,
                }));
            }
        };
        if sampled.is_some() && dim == ImageDim::Cube {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let (_, coord_v) = self.lookup(coords)?;
        let sample_v = self.lookup_msaa_sample(dim, sample)?;
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        let load_one = |this: &mut Self, c: Word, s: Option<Word>| -> Result<Word, ShaderError> {
            let raw = if let Some(SampledTextureVar { var, image_ty, .. }) = sampled {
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
            } else if let Some(StorageTextureVar { var, image_ty, .. }) = storage {
                let img = this
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let (opt_mask, ops) = sample_image_operands(s);
                this.builder
                    .image_read(vec4_ty, None, img, c, opt_mask, ops)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
            } else {
                return Err(this.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: texture_binding,
                }));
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
