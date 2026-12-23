// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::NonZeroU64;

use crate::buffer_format::BufferElement;
use crate::image::{ImageHandle, ImageViewSpec};
use crate::memory::BufferHandle;
use crate::sampler::SamplerDesc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplerHeapSetHandle(NonZeroU64);

impl SamplerHeapSetHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for SamplerHeapSetHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sampler_heap_set#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerHeapUpdate {
    pub index: u32,
    pub sampler: SamplerDesc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceHeapSetHandle(NonZeroU64);

impl ResourceHeapSetHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ResourceHeapSetHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "resource_heap_set#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceHeapSlot {
    Empty,
    Buffer {
        buffer: BufferHandle,
        offset: u64,
        range: u64,
        element: BufferElement,
    },
    SampledImage {
        image: ImageHandle,
        view: Option<ImageViewSpec>,
    },
    StorageImage {
        image: ImageHandle,
        view: Option<ImageViewSpec>,
    },
    SampledAndStorageImage {
        image: ImageHandle,
        storage_image: ImageHandle,
        view: Option<ImageViewSpec>,
    },
}

impl ResourceHeapSlot {
    #[must_use]
    pub const fn sampled_image(self) -> Option<ImageHandle> {
        match self {
            Self::SampledImage { image, .. } | Self::SampledAndStorageImage { image, .. } => {
                Some(image)
            }
            Self::Empty | Self::Buffer { .. } | Self::StorageImage { .. } => None,
        }
    }

    #[must_use]
    pub const fn storage_image(self) -> Option<ImageHandle> {
        match self {
            Self::StorageImage { image, .. }
            | Self::SampledAndStorageImage {
                storage_image: image,
                ..
            } => Some(image),
            Self::Empty | Self::Buffer { .. } | Self::SampledImage { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceHeapUpdate {
    pub index: u32,
    pub slot: ResourceHeapSlot,
}

#[cfg(test)]
#[path = "heap_tests.rs"]
mod tests;
