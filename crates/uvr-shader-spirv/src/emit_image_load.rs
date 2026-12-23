// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{ImageOperands, Word};
use uvr_shader_core::{EmissionErrorKind, ImageDim, IrType, ResourceRef, ShaderError, ValueId};

use crate::emit_image_rw::{TextureTarget, sample_image_operands};
use crate::emit_ops::Emitter;
use crate::resources::{SampledTextureVar, StorageTextureVar};
use crate::types::EmittedValue;

#[derive(Clone, Copy)]
pub(crate) enum TexelSelector {
    Sample(EmittedValue),
    MipLevel(EmittedValue),
}

impl TexelSelector {
    pub(crate) const fn value(self) -> EmittedValue {
        match self {
            Self::Sample(value) | Self::MipLevel(value) => value,
        }
    }

    pub(crate) const fn sample(self) -> Option<EmittedValue> {
        match self {
            Self::Sample(value) => Some(value),
            Self::MipLevel(_) => None,
        }
    }

    pub(crate) const fn image_operand(self) -> ImageOperands {
        match self {
            Self::Sample(_) => ImageOperands::SAMPLE,
            Self::MipLevel(_) => ImageOperands::LOD,
        }
    }
}

impl Emitter<'_> {
    fn lookup_texel_selector(
        &self,
        dim: ImageDim,
        sample: Option<ValueId>,
        lod: Option<ValueId>,
    ) -> Result<Option<TexelSelector>, ShaderError> {
        if let Some(sample_v) = self.lookup_msaa_sample(dim, sample)? {
            return Ok(Some(TexelSelector::Sample(sample_v)));
        }
        match lod {
            Some(lod_id) => Ok(Some(TexelSelector::MipLevel(self.lookup(lod_id)?.1))),
            None => Ok(None),
        }
    }

    pub(crate) fn emit_texel_fetch(
        &mut self,
        vec4_ty: Word,
        img: Word,
        coord: Word,
        selector: Option<(ImageOperands, Word)>,
    ) -> Result<Word, ShaderError> {
        let (operand, word) = match selector {
            Some(selector) => selector,
            None => (
                ImageOperands::LOD,
                self.types.const_u32(&mut self.builder, 0),
            ),
        };
        self.builder
            .image_fetch(
                vec4_ty,
                None,
                img,
                coord,
                Some(operand),
                [Operand::IdRef(word)],
            )
            .map_err(|_| self.err(EmissionErrorKind::BuilderFailed))
    }

    pub fn emit_image_load(
        &mut self,
        texture: ResourceRef,
        op_dim: ImageDim,
        coords: ValueId,
        sample: Option<ValueId>,
        lod: Option<ValueId>,
        result_type: IrType,
    ) -> Result<EmittedValue, ShaderError> {
        let (_, coord_v) = self.lookup(coords)?;
        let selector = self.lookup_texel_selector(op_dim, sample, lod)?;
        let texture_binding = match texture {
            ResourceRef::Binding(texture_binding) => texture_binding,
            ResourceRef::Heap { index, uniformity } => {
                return self.emit_resource_heap_image_load(
                    index,
                    uniformity,
                    op_dim,
                    coord_v,
                    selector,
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
        match target {
            TextureTarget::Sampled(SampledTextureVar { var, image_ty, .. }) => {
                let fetch = |this: &mut Self, c: Word, s: Option<(ImageOperands, Word)>| {
                    let img = this
                        .builder
                        .load(image_ty, None, var, None, [])
                        .map_err(|_| this.err(EmissionErrorKind::BuilderFailed))?;
                    let raw = this.emit_texel_fetch(vec4_ty, img, c, s)?;
                    this.adapt_image_result(sampled_scalar, result_type, raw)
                };
                if let Some(selector) = selector {
                    let operand = selector.image_operand();
                    self.emit_lane_2(coord_v, selector.value(), |this, c, s| {
                        fetch(this, c, Some((operand, s)))
                    })
                } else {
                    self.emit_lane_1(coord_v, |this, c| fetch(this, c, None))
                }
            }
            TextureTarget::Storage(StorageTextureVar { var, image_ty, .. }) => {
                let read = |this: &mut Self, c: Word, s: Option<Word>| {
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
                };
                if let Some(sample_v) = selector.and_then(TexelSelector::sample) {
                    self.emit_lane_2(coord_v, sample_v, |this, c, s| read(this, c, Some(s)))
                } else {
                    self.emit_lane_1(coord_v, |this, c| read(this, c, None))
                }
            }
        }
    }
}
