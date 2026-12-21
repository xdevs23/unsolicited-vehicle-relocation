// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_gfx_core::{HudOverlayProvider, SurfaceExtent, WindowKeySink};
use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_keyboard, wl_region, wl_registry, wl_seat, wl_shm, wl_shm_pool,
    wl_subcompositor, wl_subsurface, wl_surface,
};
use wayland_client::{Connection, Dispatch, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use crate::wayland_hud::WaylandHud;

const KEY_LEFTSHIFT: u32 = 42;
const KEY_RIGHTSHIFT: u32 = 54;
const KEY_F12: u32 = 88;

pub(crate) fn pack_extent(extent: SurfaceExtent) -> u64 {
    (u64::from(extent.width.get()) << 32) | u64::from(extent.height.get())
}

pub(crate) fn unpack_extent(packed: u64) -> Option<SurfaceExtent> {
    if packed == 0 {
        return None;
    }
    let width = u32::try_from(packed >> 32).ok()?;
    let height = u32::try_from(packed & u64::from(u32::MAX)).ok()?;
    SurfaceExtent::new(width, height).ok()
}

#[derive(Default)]
struct ShiftMask(u8);

impl ShiftMask {
    const LEFT: u8 = 1 << 0;
    const RIGHT: u8 = 1 << 1;
    const MODS: u8 = 1 << 2;

    const fn set(&mut self, bit: u8, active: bool) {
        if active {
            self.0 |= bit;
        } else {
            self.0 &= !bit;
        }
    }

    const fn is_held(&self) -> bool {
        self.0 != 0
    }

    const fn clear(&mut self) {
        self.0 = 0;
    }
}

pub(crate) struct KeyboardEventRouter {
    shift: ShiftMask,
    hud_toggle_requested: bool,
    suppressed_f12: bool,
    key_sink: Option<Arc<dyn WindowKeySink>>,
}

impl KeyboardEventRouter {
    #[must_use]
    pub(crate) fn new(key_sink: Option<Arc<dyn WindowKeySink>>) -> Self {
        Self {
            shift: ShiftMask::default(),
            hud_toggle_requested: false,
            suppressed_f12: false,
            key_sink,
        }
    }

    pub(crate) fn on_key(&mut self, key: u32, pressed: bool) {
        if pressed {
            match key {
                KEY_LEFTSHIFT => self.shift.set(ShiftMask::LEFT, true),
                KEY_RIGHTSHIFT => self.shift.set(ShiftMask::RIGHT, true),
                KEY_F12 if self.shift.is_held() => {
                    self.hud_toggle_requested = true;
                    self.suppressed_f12 = true;
                    return;
                }
                _ => {}
            }
        } else {
            match key {
                KEY_LEFTSHIFT => self.shift.set(ShiftMask::LEFT, false),
                KEY_RIGHTSHIFT => self.shift.set(ShiftMask::RIGHT, false),
                KEY_F12 if self.suppressed_f12 => {
                    self.suppressed_f12 = false;
                    return;
                }
                _ => {}
            }
        }
        if let Some(sink) = self.key_sink.as_ref() {
            sink.on_key(key, pressed);
        }
    }

    pub(crate) const fn on_modifiers(&mut self, mods_depressed: u32) {
        self.shift.set(ShiftMask::MODS, (mods_depressed & 1) != 0);
    }

    pub(crate) fn on_focus_lost(&mut self) {
        self.shift.clear();
        self.suppressed_f12 = false;
        if let Some(sink) = self.key_sink.as_ref() {
            sink.on_focus_lost();
        }
    }

    pub(crate) const fn take_hud_toggle(&mut self) -> bool {
        let pending = self.hud_toggle_requested;
        self.hud_toggle_requested = false;
        pending
    }
}

pub(crate) struct WaylandState {
    pub(crate) configured: bool,
    live_extent: Arc<AtomicU64>,
    compositor: Option<wl_compositor::WlCompositor>,
    subcompositor: Option<wl_subcompositor::WlSubcompositor>,
    seat: Option<wl_seat::WlSeat>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    keyboard_router: KeyboardEventRouter,
    pub(crate) hud: Option<WaylandHud>,
    pub(crate) hud_provider: Option<Arc<dyn HudOverlayProvider>>,
}

impl WaylandState {
    #[must_use]
    pub(crate) fn new(
        live_extent: Arc<AtomicU64>,
        compositor: wl_compositor::WlCompositor,
        subcompositor: Option<wl_subcompositor::WlSubcompositor>,
        seat: Option<wl_seat::WlSeat>,
        hud: Option<WaylandHud>,
        hud_provider: Option<Arc<dyn HudOverlayProvider>>,
        key_sink: Option<Arc<dyn WindowKeySink>>,
    ) -> Self {
        Self {
            configured: false,
            live_extent,
            compositor: Some(compositor),
            subcompositor,
            seat,
            keyboard: None,
            keyboard_router: KeyboardEventRouter::new(key_sink),
            hud,
            hud_provider,
        }
    }

    pub(crate) const fn take_hud_toggle(&mut self) -> bool {
        self.keyboard_router.take_hud_toggle()
    }

    pub(crate) fn cleanup(&mut self) {
        self.keyboard_router.on_focus_lost();
        if let Some(mut hud) = self.hud.take() {
            hud.destroy();
        }
        if let Some(kb) = self.keyboard.take()
            && kb.version() >= 3
        {
            kb.release();
        }
        if let Some(seat) = self.seat.take()
            && seat.version() >= 5
        {
            seat.release();
        }
        if let Some(subcompositor) = self.subcompositor.take() {
            subcompositor.destroy();
        }
        drop(self.compositor.take());
    }
}

impl Drop for WaylandState {
    fn drop(&mut self) {
        self.cleanup();
    }
}

delegate_noop!(WaylandState: ignore wl_compositor::WlCompositor);
delegate_noop!(WaylandState: ignore wl_surface::WlSurface);
delegate_noop!(WaylandState: ignore wl_region::WlRegion);
delegate_noop!(WaylandState: ignore wl_subcompositor::WlSubcompositor);
delegate_noop!(WaylandState: ignore wl_subsurface::WlSubsurface);
delegate_noop!(WaylandState: ignore wl_shm::WlShm);
delegate_noop!(WaylandState: ignore wl_shm_pool::WlShmPool);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        _event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_buffer::WlBuffer, usize> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &wl_buffer::WlBuffer,
        event: wl_buffer::Event,
        slot_index: &usize,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_buffer::Event::Release)
            && let Some(hud) = state.hud.as_mut()
        {
            hud.release_buffer(*slot_index);
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        wm_base: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WaylandState {
    fn event(
        state: &mut Self,
        surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
            state.configured = true;
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _toplevel: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_toplevel::Event::Configure { width, height, .. } = event
            && let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height))
            && let Ok(extent) = SurfaceExtent::new(w, h)
        {
            state
                .live_extent
                .store(pack_extent(extent), Ordering::Release);
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WaylandState {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Keyboard) {
                if state.keyboard.is_none() {
                    state.keyboard = Some(seat.get_keyboard(qh, ()));
                }
            } else if let Some(kb) = state.keyboard.take() {
                if kb.version() >= 3 {
                    kb.release();
                }
                state.keyboard_router.on_focus_lost();
            }
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _keyboard: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Key {
                key,
                state: key_state,
                ..
            } => match key_state {
                WEnum::Value(wl_keyboard::KeyState::Pressed) => {
                    state.keyboard_router.on_key(key, true);
                }
                WEnum::Value(wl_keyboard::KeyState::Released) => {
                    state.keyboard_router.on_key(key, false);
                }
                _ => {}
            },
            wl_keyboard::Event::Modifiers { mods_depressed, .. } => {
                state.keyboard_router.on_modifiers(mods_depressed);
            }
            wl_keyboard::Event::Leave { .. } => {
                state.keyboard_router.on_focus_lost();
            }
            _ => {}
        }
    }
}
