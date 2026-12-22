// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Decoration, ImageOperands, StorageClass, Word};
use uvr_shader_core::{
    EmissionErrorKind, ImageDim, IndexUniformity, IrType, RESOURCE_HEAP_BINDING, ScalarType,
    ShaderError, ValueId,
};

use crate::emit_image_rw::sample_image_operands;
use crate::emit_ops::Emitter;
use crate::emit_resource_heap::{HeapImageTexelTarget, HeapIndexRef};
use crate::policy_scan::{ResourceHeapSampledKey, ResourceHeapStorageKey};
use crate::policy_scan_image::sampled_scalar_from_type;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

impl Emitter<'_> {
    pub(crate) fn resource_heap_image_texel_ptr(
        &mut self,
        target: HeapImageTexelTarget,
    ) -> Result<Word, ShaderError> {
        let (img_ptr, non_uniform) = self.resource_heap_image_ptr(
            target.heap_var,
            target.image_ty,
            target.idx.idx_ty,
            target.idx.raw_idx,
            target.idx.uniformity,
        )?;
        let texel_ty = self.types.scalar_ty(&mut self.builder, target.scalar);
        let ptr_ty = self
            .types
            .pointer_ty(&mut self.builder, StorageClass::Image, texel_ty);
        let ptr = self
            .builder
            .image_texel_pointer(ptr_ty, None, img_ptr, target.coord, target.sample)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if non_uniform {
            self.builder.decorate(ptr, Decoration::NonUniform, []);
        }
        Ok(ptr)
    }

    pub(crate) fn resolve_resource_heap_atomic_image(
        &self,
        index: ValueId,
        uniformity: IndexUniformity,
        dim: ImageDim,
        value: ValueId,
    ) -> Result<(StorageTextureVar, HeapIndexRef), ShaderError> {
        let scalar = match self.lookup(value)?.0 {
            IrType::Scalar(ScalarType::U32 | ScalarType::I32) => ScalarType::U32,
            IrType::Scalar(ScalarType::U64 | ScalarType::I64) => ScalarType::U64,
            _ => return Err(self.err(EmissionErrorKind::UnsupportedOperation)),
        };
        let &tex = self
            .resources
            .resource_heap_storage_images
            .get(&ResourceHeapStorageKey {
                dim,
                sampled_scalar: scalar,
                is_atomic: true,
            })
            .ok_or_else(|| {
                self.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: RESOURCE_HEAP_BINDING,
                })
            })?;
        let (idx_ty, idx_v) = self.lookup(index)?;
        Ok((
            tex,
            HeapIndexRef {
                idx_ty,
                idx_v,
                uniformity,
            },
        ))
    }

    pub(crate) fn resource_heap_image_ptr(
        &mut self,
        heap_var: Word,
        image_ty: Word,
        idx_ty: IrType,
        raw_idx: Word,
        uniformity: IndexUniformity,
    ) -> Result<(Word, bool), ShaderError> {
        let (idx_word, non_uniform) = self.prepare_heap_index(idx_ty, raw_idx, uniformity)?;
        let ptr_ty =
            self.types
                .pointer_ty(&mut self.builder, StorageClass::UniformConstant, image_ty);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, heap_var, [idx_word])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if non_uniform {
            self.builder.decorate(ptr, Decoration::NonUniform, []);
        }
        Ok((ptr, non_uniform))
    }

    pub(crate) fn load_resource_heap_image(
        &mut self,
        heap_var: Word,
        image_ty: Word,
        idx_ty: IrType,
        raw_idx: Word,
        uniformity: IndexUniformity,
    ) -> Result<(Word, bool), ShaderError> {
        let (ptr, non_uniform) =
            self.resource_heap_image_ptr(heap_var, image_ty, idx_ty, raw_idx, uniformity)?;
        let img = self
            .builder
            .load(image_ty, None, ptr, None, [])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        if non_uniform {
            self.builder.decorate(img, Decoration::NonUniform, []);
        }
        Ok((img, non_uniform))
    }

    pub(crate) fn emit_resource_heap_image_load(
        &mut self,
        index: ValueId,
        uniformity: IndexUniformity,
        op_dim: ImageDim,
        coord_v: EmittedValue,
        sample_v: Option<EmittedValue>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let sampled_scalar = sampled_scalar_from_type(self.stage, result_type)?;
        let uav_key = self
            .plan
            .usage
            .resource_heap_uav_load_keys
            .get(&(index, op_dim, sampled_scalar))
            .copied();
        let (idx_ty, idx_v) = self.lookup(index)?;
        if let Some(storage_key) = uav_key {
            let Some(&StorageTextureVar {
                var,
                image_ty,
                sampled_scalar: img_scalar,
                ..
            }) = self
                .resources
                .resource_heap_storage_images
                .get(&storage_key)
            else {
                return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                    binding_index: RESOURCE_HEAP_BINDING,
                }));
            };
            let vec4_ty = self.types.vector_ty(&mut self.builder, 4, img_scalar)?;
            let load_uav = |this: &mut Self,
                            idx_w: Word,
                            c: Word,
                            s: Option<Word>|
             -> Result<Word, ShaderError> {
                let (img, _) =
                    this.load_resource_heap_image(var, image_ty, idx_ty, idx_w, uniformity)?;
                let (opt_mask, ops) = sample_image_operands(s);
                let raw = this
                    .builder
                    .image_read(vec4_ty, None, img, c, opt_mask, ops)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                this.adapt_storage_image_read(img_scalar, result_type, raw)
            };
            return if let Some(sv) = sample_v {
                self.emit_lane_3(idx_v, coord_v, sv, |this, idx_w, c, s| {
                    load_uav(this, idx_w, c, Some(s))
                })
            } else {
                self.emit_lane_2(idx_v, coord_v, |this, idx_w, c| {
                    load_uav(this, idx_w, c, None)
                })
            };
        }
        if op_dim == ImageDim::Cube {
            return Err(self.err(EmissionErrorKind::UnsupportedOperation));
        }
        let Some(&SampledTextureVar { var, image_ty, .. }) = self
            .resources
            .resource_heap_sampled_images
            .get(&ResourceHeapSampledKey {
                dim: op_dim,
                sampled_scalar,
                uses_dref: false,
            })
        else {
            return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                binding_index: RESOURCE_HEAP_BINDING,
            }));
        };
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        let load_srv =
            |this: &mut Self, idx_w: Word, c: Word, s: Option<Word>| -> Result<Word, ShaderError> {
                let (img, _) =
                    this.load_resource_heap_image(var, image_ty, idx_ty, idx_w, uniformity)?;
                let (opt_mask, ops) = if s.is_some() {
                    sample_image_operands(s)
                } else {
                    (
                        Some(ImageOperands::LOD),
                        vec![Operand::IdRef(this.types.const_u32(&mut this.builder, 0))],
                    )
                };
                let raw = this
                    .builder
                    .image_fetch(vec4_ty, None, img, c, opt_mask, ops)
                    .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                this.adapt_image_result(sampled_scalar, result_type, raw)
            };
        if let Some(sv) = sample_v {
            self.emit_lane_3(idx_v, coord_v, sv, |this, idx_w, c, s| {
                load_srv(this, idx_w, c, Some(s))
            })
        } else {
            self.emit_lane_2(idx_v, coord_v, |this, idx_w, c| {
                load_srv(this, idx_w, c, None)
            })
        }
    }
}
