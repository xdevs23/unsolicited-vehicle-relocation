// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ImageOperands, Word};
use uvr_shader_core::{
    EmissionErrorKind, ImageDim, IndexUniformity, IrErrorKind, IrType, RESOURCE_HEAP_BINDING,
    ResourceRef, ScalarType, ShaderError, ValueId,
};

use crate::emit_ops::Emitter;
use crate::emit_resource_heap::HeapIndexRef;
use crate::policy_scan::ResourceHeapStorageKey;
use crate::policy_scan_image::sampled_scalar_from_type;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

#[derive(Clone, Copy)]
pub(crate) enum TextureTarget {
    Sampled(SampledTextureVar),
    Storage(StorageTextureVar),
}

pub(crate) fn sample_image_operands(sample: Option<Word>) -> (Option<ImageOperands>, Vec<Operand>) {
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
        texture: ResourceRef,
        op_dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, coord_v) = self.lookup(coords)?;
        let sample_v = self.lookup_msaa_sample(op_dim, sample)?;
        let texture_binding = match texture {
            ResourceRef::Binding(texture_binding) => texture_binding,
            ResourceRef::Heap { index, uniformity } => {
                return self.emit_resource_heap_image_load(
                    index,
                    uniformity,
                    op_dim,
                    coord_v,
                    sample_v,
                    result_type,
                );
            }
        };
        let target = self.resolve_texture_for_dim(texture_binding, op_dim)?;
        let sampled_scalar = match target {
            TextureTarget::Sampled(s) => {
                if s.dim == ImageDim::Cube {
                    return Err(self.err(EmissionErrorKind::UnsupportedOperation));
                }
                s.sampled_scalar
            }
            TextureTarget::Storage(st) => st.sampled_scalar,
        };
        let vec4_ty = self.types.vector_ty(&mut self.builder, 4, sampled_scalar)?;
        let load_one = |this: &mut Self, c: Word, s: Option<Word>| -> Result<Word, ShaderError> {
            match target {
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
                    let raw = this
                        .builder
                        .image_fetch(vec4_ty, None, img, c, opt_mask, ops)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    this.adapt_image_result(sampled_scalar, result_type, raw)
                }
                TextureTarget::Storage(StorageTextureVar { var, image_ty, .. }) => {
                    let img = this
                        .builder
                        .load(image_ty, None, var, None, [])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    let (opt_mask, ops) = sample_image_operands(s);
                    let raw = this
                        .builder
                        .image_read(vec4_ty, None, img, c, opt_mask, ops)
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    this.adapt_storage_image_read(sampled_scalar, result_type, raw)
                }
            }
        };
        if let Some(sv) = sample_v {
            self.emit_lane_2(coord_v, sv, |this, c, s| load_one(this, c, Some(s)))
        } else {
            self.emit_lane_1(coord_v, |this, c| load_one(this, c, None))
        }
    }

    fn unpack_u64_texel_to_uvec4(&mut self, raw_u64vec4: Word) -> Result<Word, ShaderError> {
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
        let uvec4_ty = self
            .types
            .vector_ty(&mut self.builder, 4, ScalarType::U32)?;
        let texel64 = self
            .builder
            .composite_extract(u64_ty, None, raw_u64vec4, [0])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let lo32 = self
            .builder
            .u_convert(u32_ty, None, texel64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let sh32 = self.types.const_u64(&mut self.builder, 32);
        let hi64 = self
            .builder
            .shift_right_logical(u64_ty, None, texel64, sh32)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let hi32 = self
            .builder
            .u_convert(u32_ty, None, hi64)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
        let zero32 = self.types.const_u32(&mut self.builder, 0);
        self.builder
            .composite_construct(uvec4_ty, None, [lo32, hi32, zero32, zero32])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub(crate) fn adapt_storage_image_read(
        &mut self,
        sampled_scalar: ScalarType,
        result_type: IrType,
        raw: Word,
    ) -> Result<Word, ShaderError> {
        if sampled_scalar == ScalarType::U64 {
            if matches!(
                result_type,
                IrType::Scalar(ScalarType::U64 | ScalarType::I64)
            ) {
                let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
                let texel64 = self
                    .builder
                    .composite_extract(u64_ty, None, raw, [0])
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                return self.bitcast_atomic_lane(
                    IrType::Scalar(ScalarType::U64),
                    result_type,
                    texel64,
                );
            }
            let target_scalar = sampled_scalar_from_type(self.stage, result_type)?;
            let uvec4 = self.unpack_u64_texel_to_uvec4(raw)?;
            let word = if target_scalar == ScalarType::U32 {
                uvec4
            } else {
                let dst_vec4_ty = self.types.vector_ty(&mut self.builder, 4, target_scalar)?;
                self.builder
                    .bitcast(dst_vec4_ty, None, uvec4)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            };
            return self.adapt_image_result(target_scalar, result_type, word);
        }
        let target_scalar = sampled_scalar_from_type(self.stage, result_type)?;
        let word = if target_scalar == sampled_scalar {
            raw
        } else {
            let dst_vec4_ty = self.types.vector_ty(&mut self.builder, 4, target_scalar)?;
            self.builder
                .bitcast(dst_vec4_ty, None, raw)
                .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
        };
        self.adapt_image_result(target_scalar, result_type, word)
    }

    fn pack_to_u64_texel(&mut self, val_ty: IrType, word: Word) -> Result<Word, ShaderError> {
        let u64_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U64);
        let u64vec4_ty = self
            .types
            .vector_ty(&mut self.builder, 4, ScalarType::U64)?;
        let zero64 = self.types.const_u64(&mut self.builder, 0);
        let texel64 = if matches!(val_ty, IrType::Scalar(ScalarType::U64 | ScalarType::I64)) {
            self.bitcast_atomic_lane(val_ty, IrType::Scalar(ScalarType::U64), word)?
        } else {
            let u32_ty = self.types.scalar_ty(&mut self.builder, ScalarType::U32);
            let mid_scalar = sampled_scalar_from_type(self.stage, val_ty)?;
            let with_scalar = |scalar: ScalarType| match val_ty {
                IrType::Scalar(_) => IrType::Scalar(scalar),
                IrType::Vector { lanes, .. } => IrType::Vector { lanes, scalar },
                IrType::Void => IrType::Void,
            };
            let widened = self.emit_convert_word(val_ty, with_scalar(mid_scalar), word)?;
            let as_u32 = if mid_scalar == ScalarType::U32 {
                widened
            } else {
                let dst_ty = self
                    .types
                    .ir_type(&mut self.builder, with_scalar(ScalarType::U32))?;
                self.builder
                    .bitcast(dst_ty, None, widened)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
            };
            match val_ty {
                IrType::Scalar(_) => self
                    .builder
                    .u_convert(u64_ty, None, as_u32)
                    .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?,
                IrType::Vector { lanes, .. } if lanes >= 2 => {
                    let lo32 = self
                        .builder
                        .composite_extract(u32_ty, None, as_u32, [0])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let hi32 = self
                        .builder
                        .composite_extract(u32_ty, None, as_u32, [1])
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let lo64 = self
                        .builder
                        .u_convert(u64_ty, None, lo32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let hi64 = self
                        .builder
                        .u_convert(u64_ty, None, hi32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    let sh32 = self.types.const_u64(&mut self.builder, 32);
                    let hi_shifted = self
                        .builder
                        .shift_left_logical(u64_ty, None, hi64, sh32)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?;
                    self.builder
                        .bitwise_or(u64_ty, None, lo64, hi_shifted)
                        .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))?
                }
                _ => return Err(self.err(EmissionErrorKind::UnsupportedOperation)),
            }
        };
        self.builder
            .composite_construct(u64vec4_ty, None, [texel64, zero64, zero64, zero64])
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn adapt_image_store_texel(
        &mut self,
        val_ty: IrType,
        target_scalar: ScalarType,
        word: Word,
    ) -> Result<Word, ShaderError> {
        if target_scalar == ScalarType::U64 {
            return self.pack_to_u64_texel(val_ty, word);
        }
        let mid_scalar = sampled_scalar_from_type(self.stage, val_ty)?;
        let with_scalar = |scalar: ScalarType| match val_ty {
            IrType::Scalar(_) => IrType::Scalar(scalar),
            IrType::Vector { lanes, .. } => IrType::Vector { lanes, scalar },
            IrType::Void => IrType::Void,
        };
        let mid_ty = with_scalar(mid_scalar);
        let widened = self.emit_convert_word(val_ty, mid_ty, word)?;
        if mid_scalar == target_scalar {
            return Ok(widened);
        }
        let dst_ty = self
            .types
            .ir_type(&mut self.builder, with_scalar(target_scalar))?;
        self.builder
            .bitcast(dst_ty, None, widened)
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    fn resolve_image_store_target(
        &self,
        texture: ResourceRef,
        op_dim: ImageDim,
        val_ty: IrType,
    ) -> Result<(StorageTextureVar, Option<HeapIndexRef>), ShaderError> {
        match texture {
            ResourceRef::Binding(texture_binding) => {
                let Some(&tex) = self.resources.storage_textures.get(&texture_binding) else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                        binding_index: texture_binding,
                    }));
                };
                Ok((tex, None))
            }
            ResourceRef::Heap { index, uniformity } => {
                let scalar = sampled_scalar_from_type(self.stage, val_ty)?;
                let Some(&tex) =
                    self.resources
                        .resource_heap_storage_images
                        .get(&ResourceHeapStorageKey {
                            dim: op_dim,
                            sampled_scalar: scalar,
                            is_atomic: false,
                        })
                else {
                    return Err(self.err(EmissionErrorKind::InvalidBindingIndex {
                        binding_index: RESOURCE_HEAP_BINDING,
                    }));
                };
                let (idx_ty, idx_v) = self.lookup(index)?;
                Ok((
                    tex,
                    Some(HeapIndexRef {
                        idx_ty,
                        idx_v,
                        uniformity,
                    }),
                ))
            }
        }
    }

    pub fn emit_image_store(
        &mut self,
        texture: ResourceRef,
        op_dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        value: ValueId,
        predicate: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let (val_ty, val_v) = self.lookup(value)?;
        let (
            StorageTextureVar {
                var,
                image_ty,
                dim,
                sampled_scalar,
            },
            heap_idx,
        ) = self.resolve_image_store_target(texture, op_dim, val_ty)?;
        let (_, coord_v) = self.lookup(coords)?;
        let sample_v = self.lookup_msaa_sample(dim, sample)?;
        let val_v = self.emit_lane_1(val_v, |this, w| {
            this.adapt_image_store_texel(val_ty, sampled_scalar, w)
        })?;
        let pred_v = match predicate {
            Some(p) => Some(self.lookup(p)?.1),
            None => None,
        };
        let pred_v = self.mask_opt_pred_with_padded_active(pred_v)?;
        let dual = heap_idx.is_some_and(|h| h.idx_v.is_dual())
            || coord_v.is_dual()
            || val_v.is_dual()
            || sample_v.is_some_and(EmittedValue::is_dual)
            || pred_v.is_some_and(EmittedValue::is_dual);
        let write_one = |this: &mut Self,
                         idx_opt: Option<(IrType, Word, IndexUniformity)>,
                         c: Word,
                         s: Option<Word>,
                         v: Word,
                         p: Option<Word>| {
            this.emit_predicated(p, |inner| {
                let img = match idx_opt {
                    Some((idx_ty, idx_w, uniformity)) => {
                        inner
                            .load_resource_heap_image(var, image_ty, idx_ty, idx_w, uniformity)?
                            .0
                    }
                    None => inner
                        .builder
                        .load(image_ty, None, var, None, [])
                        .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))?,
                };
                let (opt_mask, ops) = sample_image_operands(s);
                inner
                    .builder
                    .image_write(img, c, v, opt_mask, ops)
                    .map_err(|_| inner.err(EmissionErrorKind::BuilderFailed))
            })
        };
        write_one(
            self,
            heap_idx.map(|h| (h.idx_ty, h.idx_v.lo(), h.uniformity)),
            coord_v.lo(),
            sample_v.map(EmittedValue::lo),
            val_v.lo(),
            pred_v.map(EmittedValue::lo),
        )?;
        if dual {
            write_one(
                self,
                heap_idx.map(|h| (h.idx_ty, h.idx_v.hi(), h.uniformity)),
                coord_v.hi(),
                sample_v.map(EmittedValue::hi),
                val_v.hi(),
                pred_v.map(EmittedValue::hi),
            )?;
        }
        Ok(())
    }
}
