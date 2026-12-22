// SPDX-License-Identifier: MIT

use spirv::{Decoration, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, IndexUniformity, IrType, RESOURCE_HEAP_BINDING, ResourceRef,
    SAMPLER_HEAP_BINDING, SamplerRef, ShaderError,
};

use crate::emit_ops::Emitter;
use crate::policy_scan::ResourceHeapSampledKey;
use crate::resources::SampledTextureVar;
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn load_sampler_lane(
        &mut self,
        sampler: SamplerRef,
        heap_idx: Option<(IrType, Word)>,
    ) -> Result<(Word, bool), ShaderError> {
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
                Ok((samp_loaded, false))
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
                let (idx_word, non_uniform) =
                    self.prepare_heap_index(idx_ty, raw_idx, uniformity)?;
                let ptr_ty = self.types.pointer_ty(
                    &mut self.builder,
                    StorageClass::UniformConstant,
                    samp_ty,
                );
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
                Ok((samp_loaded, non_uniform))
            }
        }
    }

    fn load_sampled_image_lane(
        &mut self,
        tex: SampledTextureVar,
        tex_heap: Option<(IrType, Word, IndexUniformity)>,
        sampler: SamplerRef,
        samp_heap: Option<(IrType, Word)>,
    ) -> Result<Word, ShaderError> {
        let (tex_loaded, tex_non_uniform) = match tex_heap {
            Some((idx_ty, raw_idx, uniformity)) => {
                self.load_resource_heap_image(tex.var, tex.image_ty, idx_ty, raw_idx, uniformity)?
            }
            None => (
                self.builder
                    .load(tex.image_ty, None, tex.var, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?,
                false,
            ),
        };
        let (samp_loaded, samp_non_uniform) = self.load_sampler_lane(sampler, samp_heap)?;
        let sampled_img = self
            .builder
            .sampled_image(tex.sampled_image_ty, None, tex_loaded, samp_loaded)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if tex_non_uniform || samp_non_uniform {
            self.builder
                .decorate(sampled_img, Decoration::NonUniform, []);
        }
        Ok(sampled_img)
    }

    pub(crate) fn load_sampled_image(
        &mut self,
        texture: ResourceRef,
        heap_key: ResourceHeapSampledKey,
        sampler: SamplerRef,
    ) -> Result<(EmittedValue, SampledTextureVar), ShaderError> {
        let (tex, tex_idx) = match texture {
            ResourceRef::Binding(texture_binding) => {
                let Some(&tex) = self.resources.sampled_textures.get(&texture_binding) else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                        binding_index: texture_binding,
                    }));
                };
                (tex, None)
            }
            ResourceRef::Heap { index, uniformity } => {
                let Some(&tex) = self.resources.resource_heap_sampled_images.get(&heap_key) else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                        binding_index: RESOURCE_HEAP_BINDING,
                    }));
                };
                let (idx_ty, idx_v) = self.lookup(index)?;
                (tex, Some((idx_ty, idx_v, uniformity)))
            }
        };
        let samp_idx = match sampler {
            SamplerRef::Heap { index, .. } => Some(self.lookup(index)?),
            SamplerRef::Binding(_) => None,
        };
        let dual = tex_idx.is_some_and(|(_, v, _)| v.is_dual())
            || samp_idx.is_some_and(|(_, v)| v.is_dual());
        let lo = self.load_sampled_image_lane(
            tex,
            tex_idx.map(|(ty, v, u)| (ty, v.lo(), u)),
            sampler,
            samp_idx.map(|(ty, v)| (ty, v.lo())),
        )?;
        if dual {
            let hi = self.load_sampled_image_lane(
                tex,
                tex_idx.map(|(ty, v, u)| (ty, v.hi(), u)),
                sampler,
                samp_idx.map(|(ty, v)| (ty, v.hi())),
            )?;
            Ok((EmittedValue::Dual { lo, hi }, tex))
        } else {
            Ok((EmittedValue::Single(lo), tex))
        }
    }
}
