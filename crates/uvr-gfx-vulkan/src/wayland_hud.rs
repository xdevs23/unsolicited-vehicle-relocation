// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs::File;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;

use rustix::fs::{MemfdFlags, memfd_create};
use uvr_gfx_core::HudOverlaySnapshot;
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_shm, wl_shm_pool, wl_subcompositor, wl_subsurface, wl_surface,
};
use wayland_client::{Proxy, QueueHandle};

use crate::hud_render::{HudRenderer, HudSurfaceImage};
use crate::wayland_events::WaylandState;

const HUD_OFFSET_X: i32 = 12;
const HUD_OFFSET_Y: i32 = 12;

struct ShmSlot {
    file: File,
    pool: wl_shm_pool::WlShmPool,
    buffer: wl_buffer::WlBuffer,
    width: u32,
    height: u32,
    busy: bool,
}

impl ShmSlot {
    fn create(
        shm: &wl_shm::WlShm,
        img: &HudSurfaceImage,
        slot_index: usize,
        qh: &QueueHandle<WaylandState>,
    ) -> Option<Self> {
        let byte_len_u64 = u64::try_from(img.pixels.len()).ok()?;
        let size_i32 = i32::try_from(img.pixels.len()).ok()?;
        let width_i32 = i32::try_from(img.width).ok()?;
        let height_i32 = i32::try_from(img.height).ok()?;
        let stride_i32 = width_i32.checked_mul(4)?;

        let fd = memfd_create(c"uvr-hud", MemfdFlags::CLOEXEC).ok()?;
        let file = File::from(fd);
        file.set_len(byte_len_u64).ok()?;
        file.write_all_at(&img.pixels, 0).ok()?;

        let pool = shm.create_pool(file.as_fd(), size_i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            width_i32,
            height_i32,
            stride_i32,
            wl_shm::Format::Argb8888,
            qh,
            slot_index,
        );
        Some(Self {
            file,
            pool,
            buffer,
            width: img.width,
            height: img.height,
            busy: false,
        })
    }

    fn destroy(self) {
        self.buffer.destroy();
        self.pool.destroy();
    }
}

pub(crate) struct WaylandHud {
    shm: wl_shm::WlShm,
    surface: wl_surface::WlSurface,
    subsurface: wl_subsurface::WlSubsurface,
    slots: [Option<ShmSlot>; 2],
    renderer: HudRenderer,
    mapped: bool,
    destroyed: bool,
}

impl WaylandHud {
    #[must_use]
    pub(crate) fn create(
        compositor: &wl_compositor::WlCompositor,
        subcompositor: &wl_subcompositor::WlSubcompositor,
        shm: wl_shm::WlShm,
        parent_surface: &wl_surface::WlSurface,
        qh: &QueueHandle<WaylandState>,
    ) -> Self {
        let surface = compositor.create_surface(qh, ());
        let empty_region = compositor.create_region(qh, ());
        surface.set_input_region(Some(&empty_region));
        empty_region.destroy();

        let subsurface = subcompositor.get_subsurface(&surface, parent_surface, qh, ());
        subsurface.set_position(HUD_OFFSET_X, HUD_OFFSET_Y);
        subsurface.place_above(parent_surface);
        subsurface.set_desync();

        Self {
            shm,
            surface,
            subsurface,
            slots: [None, None],
            renderer: HudRenderer::new(),
            mapped: false,
            destroyed: false,
        }
    }

    pub(crate) fn release_buffer(&mut self, slot_index: usize) {
        if let Some(Some(slot)) = self.slots.get_mut(slot_index) {
            slot.busy = false;
        }
    }

    pub(crate) fn update(&mut self, snapshot: &HudOverlaySnapshot, qh: &QueueHandle<WaylandState>) {
        if self.destroyed {
            return;
        }
        let Some(slot_index) = self
            .slots
            .iter()
            .position(|slot| slot.as_ref().is_none_or(|s| !s.busy))
        else {
            return;
        };

        let img = self.renderer.render(snapshot);
        let Ok(width_i32) = i32::try_from(img.width) else {
            return;
        };
        let Ok(height_i32) = i32::try_from(img.height) else {
            return;
        };

        let reusable = self.slots[slot_index]
            .as_ref()
            .is_some_and(|slot| slot.width == img.width && slot.height == img.height);

        if reusable {
            if let Some(slot) = self.slots[slot_index].as_mut() {
                if slot.file.write_all_at(&img.pixels, 0).is_err() {
                    return;
                }
                slot.busy = true;
                self.surface.attach(Some(&slot.buffer), 0, 0);
                self.surface.damage(0, 0, width_i32, height_i32);
                self.surface.commit();
                self.mapped = true;
            }
            return;
        }

        if let Some(old) = self.slots[slot_index].take() {
            old.destroy();
        }
        let Some(mut fresh) = ShmSlot::create(&self.shm, &img, slot_index, qh) else {
            return;
        };
        fresh.busy = true;
        self.surface.attach(Some(&fresh.buffer), 0, 0);
        self.surface.damage(0, 0, width_i32, height_i32);
        self.surface.commit();
        self.mapped = true;
        self.slots[slot_index] = Some(fresh);
    }

    pub(crate) fn hide(&mut self) {
        if self.destroyed || !self.mapped {
            return;
        }
        self.surface.attach(None, 0, 0);
        self.surface.commit();
        self.mapped = false;
    }

    pub(crate) fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        self.mapped = false;
        for slot in &mut self.slots {
            if let Some(owned) = slot.take() {
                owned.destroy();
            }
        }
        self.subsurface.destroy();
        self.surface.destroy();
        if self.shm.version() >= 2 {
            self.shm.release();
        }
    }
}
