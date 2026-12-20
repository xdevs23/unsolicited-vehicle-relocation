// SPDX-License-Identifier: MIT

use spirv::{Decoration, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IndexUniformity, IrType, SAMPLER_HEAP_BINDING, SamplerRef, ScalarType,
    ShaderError,
};

use crate::emit_ops::Emitter;
use crate::resources::SampledTextureVar;
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn load_sampled_image_lane(
        &mut self,
        tex: SampledTextureVar,
        tex_loaded: Word,
        sampler: SamplerRef,
        heap_idx: Option<(IrType, Word)>,
    ) -> Result<Word, ShaderError> {
        match sampler {
            SamplerRef::Binding(sampler_binding) => {
                let Some(&(samp_var, samp_ty)) = self.resources.samplers.get(&sampler_binding)
                else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                        binding_index: sampler_binding,
                    }));
                };
                let samp_loaded = self
                    .builder
                    .load(samp_ty, None, samp_var, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                self.builder
                    .sampled_image(tex.sampled_image_ty, None, tex_loaded, samp_loaded)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
            }
            SamplerRef::Heap { uniformity, .. } => {
                let Some((heap_var, samp_ty)) = self.resources.sampler_heap else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                        binding_index: SAMPLER_HEAP_BINDING,
                    }));
                };
                let Some((idx_ty, raw_idx)) = heap_idx else {
                    return Err(self.err(EmissionErrorKind::BuilderFailed));
                };
                let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
                let mut idx_word =
                    self.emit_bitcast_word(idx_ty, IrType::Scalar(ScalarType::U32), raw_idx)?;
                let ptr_ty = self.types.pointer_ty(
                    &mut self.builder,
                    StorageClass::UniformConstant,
                    samp_ty,
                );
                let non_uniform = uniformity == IndexUniformity::NonUniform;
                if non_uniform {
                    idx_word = self
                        .builder
                        .copy_object(u32_ty, None, idx_word)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    self.builder.decorate(idx_word, Decoration::NonUniform, []);
                }
                let ptr = self
                    .builder
                    .access_chain(ptr_ty, None, heap_var, [idx_word])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                if non_uniform {
                    self.builder.decorate(ptr, Decoration::NonUniform, []);
                }
                let samp_loaded = self
                    .builder
                    .load(samp_ty, None, ptr, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                if non_uniform {
                    self.builder
                        .decorate(samp_loaded, Decoration::NonUniform, []);
                }
                let sampled_img = self
                    .builder
                    .sampled_image(tex.sampled_image_ty, None, tex_loaded, samp_loaded)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                if non_uniform {
                    self.builder
                        .decorate(sampled_img, Decoration::NonUniform, []);
                }
                Ok(sampled_img)
            }
        }
    }

    pub(crate) fn load_sampled_image(
        &mut self,
        texture_binding: u32,
        sampler: SamplerRef,
    ) -> Result<(EmittedValue, SampledTextureVar), ShaderError> {
        let Some(&tex) = self.resources.sampled_textures.get(&texture_binding) else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: texture_binding,
            }));
        };
        let tex_loaded = self
            .builder
            .load(tex.image_ty, None, tex.var, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        match sampler {
            SamplerRef::Heap { index, .. } => {
                let (idx_ty, idx_v) = self.lookup(index)?;
                if idx_v.is_dual() {
                    let lo = self.load_sampled_image_lane(
                        tex,
                        tex_loaded,
                        sampler,
                        Some((idx_ty, idx_v.lo())),
                    )?;
                    let hi = self.load_sampled_image_lane(
                        tex,
                        tex_loaded,
                        sampler,
                        Some((idx_ty, idx_v.hi())),
                    )?;
                    Ok((EmittedValue::Dual { lo, hi }, tex))
                } else {
                    let single = self.load_sampled_image_lane(
                        tex,
                        tex_loaded,
                        sampler,
                        Some((idx_ty, idx_v.lo())),
                    )?;
                    Ok((EmittedValue::Single(single), tex))
                }
            }
            SamplerRef::Binding(_) => {
                let single = self.load_sampled_image_lane(tex, tex_loaded, sampler, None)?;
                Ok((EmittedValue::Single(single), tex))
            }
        }
    }
}
