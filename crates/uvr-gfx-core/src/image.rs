// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

use bitflags::bitflags;

use crate::gpl::ImageViewKind;
use crate::pipeline_enums::PixelFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageHandle(NonZeroU64);

impl ImageHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }
}

impl fmt::Display for ImageHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "image#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageDimension {
    Tex1D,
    Tex2D,
    Tex3D,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct ImageUsageFlags: u32 {
        const TRANSFER_SRC = 1 << 0;
        const TRANSFER_DST = 1 << 1;
        const SAMPLED = 1 << 2;
        const STORAGE = 1 << 3;
        const COLOR_ATTACHMENT = 1 << 4;
        const DEPTH_STENCIL_ATTACHMENT = 1 << 5;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ComponentSwizzle {
    #[default]
    Identity,
    Zero,
    One,
    R,
    G,
    B,
    A,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ImageSubresourceRange {
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageViewSpec {
    pub format: PixelFormat,
    pub swizzle: [ComponentSwizzle; 4],
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub view_kind: Option<ImageViewKind>,
}

impl ImageViewSpec {
    #[must_use]
    pub const fn with_identity_swizzle(self) -> Self {
        Self {
            swizzle: [ComponentSwizzle::Identity; 4],
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub dimension: ImageDimension,
    pub width: NonZeroU32,
    pub height: NonZeroU32,
    pub depth_or_layers: NonZeroU32,
    pub mip_levels: NonZeroU32,
    pub format: PixelFormat,
    pub sample_count: NonZeroU32,
    pub usage: ImageUsageFlags,
}
