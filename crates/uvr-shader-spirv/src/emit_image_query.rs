// SPDX-License-Identifier: MIT

use spirv::Word;
use uvr_shader_core::{
    EmissionErrorKind, ImageDim, IndexUniformity, IrType, RESOURCE_HEAP_BINDING, ResourceRef,
    SamplerRef, ScalarType, ShaderError, ShaderStage, ValueId,
};

use crate::emit_image_rw::TextureTarget;
use crate::emit_ops::Emitter;
use crate::policy_scan::ResourceHeapSampledKey;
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

    fn emit_resource_heap_image_query_size(
        &mut self,
        index: ValueId,
        uniformity: IndexUniformity,
        op_dim: ImageDim,
        lod: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let (idx_ty, idx_v) = self.lookup(index)?;
        if let Some(&storage_key) = self
            .plan
            .usage
            .resource_heap_uav_query_keys
            .get(&(index, op_dim))
        {
            let Some(&StorageTextureVar {
                var, image_ty, dim, ..
            }) = self
                .resources
                .resource_heap_storage_images
                .get(&storage_key)
            else {
                return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: RESOURCE_HEAP_BINDING,
                }));
            };
            let sz_ty = self.query_size_type(dim)?;
            return self.emit_lane_1(idx_v, |this, idx_w| {
                let (img, _) =
                    this.load_resource_heap_image(var, image_ty, idx_ty, idx_w, uniformity)?;
                let sz = this
                    .builder
                    .image_query_size(sz_ty, None, img)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let fourth = if dim.is_msaa() {
                    this.builder
                        .image_query_samples(u32_ty, None, img)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?
                } else {
                    this.types.const_u32(&mut this.builder, 1)
                };
                let raw = this.assemble_query_vec4(dim, sz, fourth)?;
                this.adapt_image_result(ScalarType::U32, result_type, raw)
            });
        }
        let Some(&SampledTextureVar {
            var, image_ty, dim, ..
        }) = self
            .resources
            .resource_heap_sampled_images
            .get(&ResourceHeapSampledKey {
                dim: op_dim,
                sampled_scalar: ScalarType::F32,
                uses_dref: false,
            })
        else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            }));
        };
        let sz_ty = self.query_size_type(dim)?;
        if dim.is_msaa() {
            return self.emit_lane_1(idx_v, |this, idx_w| {
                let (img, _) =
                    this.load_resource_heap_image(var, image_ty, idx_ty, idx_w, uniformity)?;
                let sz = this
                    .builder
                    .image_query_size(sz_ty, None, img)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let sample_count = this
                    .builder
                    .image_query_samples(u32_ty, None, img)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                let raw = this.assemble_query_vec4(dim, sz, sample_count)?;
                this.adapt_image_result(ScalarType::U32, result_type, raw)
            });
        }
        let (_, lod_v) = self.lookup(lod)?;
        self.emit_lane_2(idx_v, lod_v, |this, idx_w, lod_w| {
            let (img, _) =
                this.load_resource_heap_image(var, image_ty, idx_ty, idx_w, uniformity)?;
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
        })
    }

    pub fn emit_image_query_size(
        &mut self,
        texture: ResourceRef,
        op_dim: ImageDim,
        lod: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let texture_binding = match texture {
            ResourceRef::Binding(texture_binding) => texture_binding,
            ResourceRef::Heap { index, uniformity } => {
                return self.emit_resource_heap_image_query_size(
                    index,
                    uniformity,
                    op_dim,
                    lod,
                    result_type,
                );
            }
        };
        match self.resolve_query_texture_for_dim(texture_binding, op_dim)? {
            TextureTarget::Sampled(SampledTextureVar {
                var, image_ty, dim, ..
            }) => {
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
                self.emit_lane_1(lod_v, |this, lod_w| {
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
                })
            }
            TextureTarget::Storage(StorageTextureVar {
                var, image_ty, dim, ..
            }) => {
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
                Ok(EmittedValue::Single(adapted))
            }
        }
    }

    pub fn emit_image_query_lod(
        &mut self,
        texture: ResourceRef,
        sampler: SamplerRef,
        op_dim: ImageDim,
        coords: ValueId,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        if self.stage != ShaderStage::Fragment || op_dim.is_msaa() {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let (sampled_img, tex) = self.load_sampled_image(
            texture,
            ResourceHeapSampledKey {
                dim: op_dim,
                sampled_scalar: ScalarType::F32,
                uses_dref: false,
            },
            sampler,
        )?;
        if tex.dim != op_dim {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let (_, coord_v) = self.lookup(coords)?;
        let vec2_f32_ty = self
            .types
            .vector_ty(&mut self.builder, 2, ScalarType::F32)?;
        let src_ty = IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F32,
        };
        let emit_lane =
            |this: &mut Self, img_w: Word, coord_w: Word| -> Result<Word, ShaderError> {
                let raw = this
                    .builder
                    .image_query_lod(vec2_f32_ty, None, img_w, coord_w)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                this.emit_convert_word(src_ty, result_type, raw)
            };
        if sampled_img.is_dual() || coord_v.is_dual() {
            let lo = emit_lane(self, sampled_img.lo(), coord_v.lo())?;
            let hi = emit_lane(self, sampled_img.hi(), coord_v.hi())?;
            Ok(EmittedValue::Dual { lo, hi })
        } else {
            let res = emit_lane(self, sampled_img.lo(), coord_v.lo())?;
            Ok(EmittedValue::Single(res))
        }
    }
}
