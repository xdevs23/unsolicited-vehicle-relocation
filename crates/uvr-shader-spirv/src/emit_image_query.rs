// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{EmissionErrorKind, ImageDim, IrType, ScalarType, ShaderError, ValueId};

use crate::emit_ops::Emitter;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

impl Emitter<'_> {
    fn assemble_query_vec4(
        &mut self,
        dim: ImageDim,
        size_word: Word,
        fourth_word: Word,
    ) -> Result<Word, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let uvec4_ty = self
            .types
            .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
        let one = self.types.const_u32(&mut self.builder, 1);
        let (w, h, d) = match dim {
            ImageDim::D1 => (size_word, one, one),
            ImageDim::D2 | ImageDim::Cube | ImageDim::D1Array | ImageDim::D2Msaa => {
                let w = self
                    .builder
                    .composite_extract(u32_ty, None, size_word, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let h = self
                    .builder
                    .composite_extract(u32_ty, None, size_word, [1])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                (w, h, one)
            }
            ImageDim::D3 | ImageDim::D2Array | ImageDim::D2MsaaArray => {
                let w = self
                    .builder
                    .composite_extract(u32_ty, None, size_word, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let h = self
                    .builder
                    .composite_extract(u32_ty, None, size_word, [1])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let d = self
                    .builder
                    .composite_extract(u32_ty, None, size_word, [2])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                (w, h, d)
            }
        };
        self.builder
            .composite_construct(uvec4_ty, None, [w, h, d, fourth_word])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn query_size_type(&mut self, dim: ImageDim) -> Result<Word, ShaderError> {
        match dim {
            ImageDim::D1 => Ok(self.types.scalar_ty(&mut self.builder, ScalarType::U32)),
            ImageDim::D2 | ImageDim::Cube | ImageDim::D1Array | ImageDim::D2Msaa => {
                self.types.vector_ty(&mut self.builder, 2, ScalarType::U32)
            }
            ImageDim::D3 | ImageDim::D2Array | ImageDim::D2MsaaArray => {
                self.types.vector_ty(&mut self.builder, 3, ScalarType::U32)
            }
        }
    }

    pub fn emit_image_query_size(
        &mut self,
        texture_binding: u32,
        lod: ValueId,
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
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        if let Some(SampledTextureVar {
            var, image_ty, dim, ..
        }) = sampled
        {
            let sz_ty = self.query_size_type(dim)?;
            if dim.is_msaa() {
                let img = self
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let sz = self
                    .builder
                    .image_query_size(sz_ty, None, img)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let sample_count = self
                    .builder
                    .image_query_samples(u32_ty, None, img)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                let raw = self.assemble_query_vec4(dim, sz, sample_count)?;
                let adapted = self.adapt_image_result(ScalarType::U32, result_type, raw)?;
                return Ok(EmittedValue::Single(adapted));
            }
            let (_, lod_v) = self.lookup(lod)?;
            return self.emit_lane_1(lod_v, |this, lod_w| {
                let img = this
                    .builder
                    .load(image_ty, None, var, None, [])
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let sz = this
                    .builder
                    .image_query_size_lod(sz_ty, None, img, lod_w)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let levels = this
                    .builder
                    .image_query_levels(u32_ty, None, img)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let raw = this.assemble_query_vec4(dim, sz, levels)?;
                this.adapt_image_result(ScalarType::U32, result_type, raw)
            });
        }
        if let Some(StorageTextureVar {
            var, image_ty, dim, ..
        }) = storage
        {
            let sz_ty = self.query_size_type(dim)?;
            let img = self
                .builder
                .load(image_ty, None, var, None, [])
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let sz = self
                .builder
                .image_query_size(sz_ty, None, img)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
            let fourth = if dim.is_msaa() {
                self.builder
                    .image_query_samples(u32_ty, None, img)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            } else {
                self.types.const_u32(&mut self.builder, 1)
            };
            let raw = self.assemble_query_vec4(dim, sz, fourth)?;
            let adapted = self.adapt_image_result(ScalarType::U32, result_type, raw)?;
            return Ok(EmittedValue::Single(adapted));
        }
        Err(self.err(EmissionErrorKind::InvalidBindingIndex {
            binding_index: texture_binding,
        }))
    }
}
