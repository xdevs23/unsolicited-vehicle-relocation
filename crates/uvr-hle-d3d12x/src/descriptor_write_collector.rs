// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashSet;

use uvr_gfx_core::{
    BufferElement, BufferStrideTableEntry, DescriptorBindingWrite, DescriptorResourceRef,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StrideCollection {
    Skipped,
    Elements,
    ElementsAndGuestAddresses,
}

impl StrideCollection {
    #[must_use]
    pub(crate) const fn for_pipeline(uses_stride_table: bool, uses_global_va_table: bool) -> Self {
        match (uses_stride_table, uses_global_va_table) {
            (false, _) => Self::Skipped,
            (true, false) => Self::Elements,
            (true, true) => Self::ElementsAndGuestAddresses,
        }
    }

    fn entry(self, binding: u32, view: BoundBufferView) -> Option<BufferStrideTableEntry> {
        let guest_address = match self {
            Self::Skipped => return None,
            Self::Elements => 0,
            Self::ElementsAndGuestAddresses => view.guest_address.unwrap_or(0),
        };
        (view.element != BufferElement::UNSPECIFIED || guest_address != 0).then(|| {
            BufferStrideTableEntry::new(binding, view.element).with_guest_address(guest_address)
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundBufferView {
    pub(crate) element: BufferElement,
    pub(crate) guest_address: Option<u64>,
}

impl Default for BoundBufferView {
    fn default() -> Self {
        Self {
            element: BufferElement::UNSPECIFIED,
            guest_address: None,
        }
    }
}

pub(crate) struct WriteCollector {
    pub(crate) writes: Vec<DescriptorBindingWrite>,
    pub(crate) strides: Vec<BufferStrideTableEntry>,
    stride_collection: StrideCollection,
    low_bits: [u64; 4],
    high_keys: HashSet<(u32, u32)>,
}

impl WriteCollector {
    pub(crate) fn with_capacity(cap: usize, stride_collection: StrideCollection) -> Self {
        Self {
            writes: Vec::with_capacity(cap),
            strides: Vec::new(),
            stride_collection,
            low_bits: [0; 4],
            high_keys: HashSet::new(),
        }
    }

    fn bit_slot(set: u32, binding: u32) -> Option<(usize, u64)> {
        let set_idx = usize::try_from(set).ok()?;
        (set_idx < 4 && binding < 64).then(|| (set_idx, 1u64 << binding))
    }

    pub(crate) fn contains(&self, set: u32, binding: u32) -> bool {
        Self::bit_slot(set, binding).map_or_else(
            || self.high_keys.contains(&(set, binding)),
            |(idx, bit)| (self.low_bits[idx] & bit) != 0,
        )
    }

    pub(crate) fn push(&mut self, set: u32, binding: u32, resource: DescriptorResourceRef) {
        self.push_buffer_view(set, binding, resource, BoundBufferView::default());
    }

    pub(crate) fn push_buffer_view(
        &mut self,
        set: u32,
        binding: u32,
        resource: DescriptorResourceRef,
        view: BoundBufferView,
    ) {
        let fresh = if let Some((idx, bit)) = Self::bit_slot(set, binding) {
            let is_new = (self.low_bits[idx] & bit) == 0;
            self.low_bits[idx] |= bit;
            is_new
        } else {
            self.high_keys.insert((set, binding))
        };
        if fresh {
            self.writes.push(DescriptorBindingWrite {
                set,
                binding,
                resource,
            });
            if set == 0 {
                self.strides
                    .extend(self.stride_collection.entry(binding, view));
            }
        }
    }
}
