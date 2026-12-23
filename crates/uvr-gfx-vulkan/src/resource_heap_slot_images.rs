// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::ImageHandle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapImageRef {
    pub image: ImageHandle,
    pub sampled: bool,
    pub storage: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct HeapSlotImages {
    pub sampled: Option<ImageHandle>,
    pub storage: Option<ImageHandle>,
}

impl HeapSlotImages {
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.sampled.is_none() && self.storage.is_none()
    }

    pub(crate) fn refs(self) -> impl Iterator<Item = HeapImageRef> {
        let shares_image = self.storage.is_some() && self.sampled == self.storage;
        let sampled = self.sampled.map(|image| HeapImageRef {
            image,
            sampled: true,
            storage: shares_image,
        });
        let storage = self
            .storage
            .filter(|_| !shares_image)
            .map(|image| HeapImageRef {
                image,
                sampled: false,
                storage: true,
            });
        sampled.into_iter().chain(storage)
    }
}
