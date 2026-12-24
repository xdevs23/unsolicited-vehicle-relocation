// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_gfx_core::{GraphicsDevice, ImageHandle};

use crate::abi::D3D12Luid;
use crate::state::{evict_map_key, evict_set_key};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StencilPairState {
    companion: Option<ImageHandle>,
    dsv_version: u64,
    companion_version: u64,
    latest_version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StencilAliasUndo {
    dsv: ImageHandle,
    before: StencilPairState,
    after: StencilPairState,
}

#[derive(Default)]
pub(crate) struct StencilAliasTracker {
    pairs: HashMap<ImageHandle, StencilPairState>,
    companion_to_dsv: HashMap<ImageHandle, ImageHandle>,
    planned: HashMap<ImageHandle, StencilPairState>,
}

impl StencilAliasTracker {
    pub(crate) fn register_dsv(&mut self, dsv: ImageHandle) {
        if !self.pairs.contains_key(&dsv) {
            self.pairs.extend([(dsv, StencilPairState::default())]);
        }
    }

    pub(crate) fn pair_companion(&mut self, dsv: ImageHandle, companion: ImageHandle) {
        if self.pairs.get(&dsv).and_then(|state| state.companion) == Some(companion) {
            return;
        }
        let existing_companion_version = self
            .companion_to_dsv
            .get(&companion)
            .and_then(|old_dsv| self.pairs.get(old_dsv))
            .filter(|state| state.companion == Some(companion))
            .map_or(0, |state| state.companion_version);
        self.remove_image(companion);
        let entry = self.pairs.entry(dsv).or_default();
        if let Some(prev) = entry.companion.replace(companion) {
            evict_map_key(&mut self.companion_to_dsv, &prev);
        }
        entry.companion_version = existing_companion_version;
        entry.latest_version = entry.latest_version.max(existing_companion_version);
        self.companion_to_dsv.extend([(companion, dsv)]);
    }

    #[must_use]
    pub(crate) fn dsv_state(&self, dsv: ImageHandle) -> Option<StencilPairState> {
        self.pairs.get(&dsv).copied()
    }

    #[must_use]
    pub(crate) fn dsv_version(&self, dsv: ImageHandle) -> u64 {
        self.pairs.get(&dsv).map_or(0, |state| state.dsv_version)
    }

    pub(crate) fn set_dsv_version(&mut self, dsv: ImageHandle, version: u64) {
        if version == 0 {
            return;
        }
        let entry = self.pairs.entry(dsv).or_default();
        entry.dsv_version = entry.dsv_version.max(version);
        entry.latest_version = entry.latest_version.max(entry.dsv_version);
    }

    pub(crate) fn inherit_dsv(
        &mut self,
        old_dsv: ImageHandle,
        new_dsv: ImageHandle,
        old_state: Option<StencilPairState>,
        preserve_dsv_contents: bool,
    ) {
        if old_dsv == new_dsv {
            return;
        }
        let Some(old) = old_state.or_else(|| self.pairs.get(&old_dsv).copied()) else {
            return;
        };
        let existing = self.pairs.get(&new_dsv).copied().unwrap_or_default();
        let companion = old.companion.or(existing.companion);
        if let (Some(old_comp), Some(new_comp)) = (old.companion, existing.companion)
            && old_comp != new_comp
            && self.companion_to_dsv.get(&new_comp) == Some(&new_dsv)
        {
            evict_map_key(&mut self.companion_to_dsv, &new_comp);
        }
        let dsv_version = if preserve_dsv_contents {
            old.dsv_version.max(existing.dsv_version)
        } else {
            0
        };
        let companion_version = if old.companion.is_some() {
            old.companion_version
        } else {
            existing.companion_version
        };
        let latest_version = old
            .latest_version
            .max(existing.latest_version)
            .max(dsv_version)
            .max(companion_version);
        self.pairs.extend([(
            new_dsv,
            StencilPairState {
                companion,
                dsv_version,
                companion_version,
                latest_version,
            },
        )]);
        if let Some(comp) = companion {
            self.companion_to_dsv.extend([(comp, new_dsv)]);
        }
    }

    pub(crate) fn remove_image(&mut self, image: ImageHandle) {
        if let Some(state) = self.pairs.remove(&image)
            && let Some(companion) = state.companion
            && self.companion_to_dsv.get(&companion) == Some(&image)
        {
            evict_map_key(&mut self.companion_to_dsv, &companion);
        }
        if let Some(dsv) = self.companion_to_dsv.remove(&image)
            && let Some(state) = self.pairs.get_mut(&dsv)
            && state.companion == Some(image)
        {
            state.companion = None;
            state.companion_version = 0;
        }
    }

    #[must_use]
    pub(crate) fn is_companion(&self, image: ImageHandle) -> bool {
        self.companion_to_dsv.contains_key(&image)
    }

    #[must_use]
    pub(crate) fn is_tracked(&self, image: ImageHandle) -> bool {
        self.pairs.contains_key(&image) || self.companion_to_dsv.contains_key(&image)
    }

    #[must_use]
    pub(crate) fn has_tracked(&self) -> bool {
        !self.pairs.is_empty()
    }

    #[must_use]
    pub(crate) fn is_paired(&self, image: ImageHandle) -> bool {
        self.companion_to_dsv.contains_key(&image)
            || self
                .pairs
                .get(&image)
                .is_some_and(|state| state.companion.is_some())
    }

    #[must_use]
    pub(crate) fn dsv_for(&self, image: ImageHandle) -> Option<ImageHandle> {
        if self.pairs.contains_key(&image) {
            Some(image)
        } else {
            self.companion_to_dsv.get(&image).copied()
        }
    }

    #[must_use]
    pub(crate) fn dsv_has_stencil_contents(&self, dsv: ImageHandle) -> bool {
        self.pairs
            .get(&dsv)
            .is_some_and(|state| state.dsv_version > 0)
    }

    #[must_use]
    pub(crate) fn companion_of(&self, dsv: ImageHandle) -> Option<ImageHandle> {
        self.pairs.get(&dsv).and_then(|state| state.companion)
    }

    fn plan_pair_mut(&mut self, dsv: ImageHandle) -> Option<&mut StencilPairState> {
        let state = self.pairs.get_mut(&dsv)?;
        if !self.planned.contains_key(&dsv) {
            self.planned.extend([(dsv, *state)]);
        }
        Some(state)
    }

    #[must_use]
    pub(crate) fn plan_refresh(&mut self, image: ImageHandle) -> Option<ImageHandle> {
        let dsv = self.dsv_for(image)?;
        let state = self.plan_pair_mut(dsv)?;
        let companion = state.companion?;
        if image == dsv {
            if state.dsv_version < state.companion_version {
                state.dsv_version = state.companion_version;
                return Some(companion);
            }
        } else if state.companion_version < state.dsv_version {
            state.companion_version = state.dsv_version;
            return Some(dsv);
        }
        None
    }

    pub(crate) fn plan_write(&mut self, image: ImageHandle) {
        let Some(dsv) = self.dsv_for(image) else {
            return;
        };
        let Some(state) = self.plan_pair_mut(dsv) else {
            return;
        };
        let next = state.latest_version.saturating_add(1);
        state.latest_version = next;
        if image == dsv {
            state.dsv_version = next;
        } else if state.companion == Some(image) {
            state.companion_version = next;
        }
    }

    pub(crate) fn plan_sync_both(&mut self, dsv: ImageHandle) {
        let Some(state) = self.plan_pair_mut(dsv) else {
            return;
        };
        let next = state.latest_version.saturating_add(1);
        state.latest_version = next;
        state.dsv_version = next;
        if state.companion.is_some() {
            state.companion_version = next;
        }
    }

    #[must_use]
    pub(crate) fn finish_plan(&mut self) -> Vec<StencilAliasUndo> {
        self.planned
            .drain()
            .filter_map(|(dsv, before)| {
                let after = *self.pairs.get(&dsv)?;
                (before != after).then_some(StencilAliasUndo { dsv, before, after })
            })
            .collect()
    }

    pub(crate) fn undo_plan(&mut self, undo: Vec<StencilAliasUndo>) {
        for entry in undo {
            if let Some(state) = self.pairs.get_mut(&entry.dsv)
                && *state == entry.after
            {
                *state = entry.before;
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct DeviceImageTracking {
    next_pending_seq: u64,
    next_write_seq: u64,
    image_to_resources: HashMap<ImageHandle, HashSet<u64>>,
    pub(crate) stencil_aliases: StencilAliasTracker,
}

impl DeviceImageTracking {
    pub(crate) fn alloc_pending_seq(&mut self) -> u64 {
        self.next_pending_seq = self.next_pending_seq.saturating_add(1);
        self.next_pending_seq
    }

    #[must_use]
    pub(crate) const fn next_write_seq(&self) -> u64 {
        self.next_write_seq
    }

    pub(crate) fn alloc_write_seq(&mut self) -> u64 {
        self.next_write_seq = self.next_write_seq.saturating_add(1);
        self.next_write_seq
    }

    pub(crate) fn attach_resource(&mut self, image: ImageHandle, resource_handle: u64) {
        self.image_to_resources
            .entry(image)
            .or_default()
            .extend([resource_handle]);
    }

    pub(crate) fn detach_resource(&mut self, image: ImageHandle, resource_handle: u64) {
        if let Some(set) = self.image_to_resources.get_mut(&image) {
            evict_set_key(set, &resource_handle);
            if set.is_empty() {
                evict_map_key(&mut self.image_to_resources, &image);
            }
        }
    }

    pub(crate) fn remove_image(&mut self, image: ImageHandle) {
        evict_map_key(&mut self.image_to_resources, &image);
        self.stencil_aliases.remove_image(image);
    }

    pub(crate) fn resources_for(&self, image: ImageHandle) -> impl Iterator<Item = u64> + '_ {
        self.image_to_resources
            .get(&image)
            .into_iter()
            .flatten()
            .copied()
    }
}

pub(super) fn device_luid_for(gpu_device: Option<&Arc<dyn GraphicsDevice>>) -> D3D12Luid {
    gpu_device.map_or(
        D3D12Luid {
            low_part: 0x5556_5201,
            high_part: 0,
        },
        |dev| {
            let uuid = dev.capabilities().device_uuid;
            let low = u32::from_le_bytes([uuid[0], uuid[1], uuid[2], uuid[3]]);
            let high = i32::from_le_bytes([uuid[4], uuid[5], uuid[6], uuid[7]]);
            let low_part = if low == 0 && high == 0 {
                0x5556_5202
            } else {
                low
            };
            D3D12Luid {
                low_part,
                high_part: high,
            }
        },
    )
}
