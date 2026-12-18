// SPDX-License-Identifier: MIT

mod compositor;
mod output;
mod shell;
mod shm;
mod subsurface;
mod viewport;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use wayland_protocols::wp::viewporter::server::wp_viewport::WpViewport;
use wayland_protocols::wp::viewporter::server::wp_viewporter::WpViewporter;
use wayland_protocols::xdg::shell::server::xdg_popup::XdgPopup;
use wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface;
use wayland_protocols::xdg::shell::server::xdg_toplevel::{self, XdgToplevel};
use wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase;
use wayland_server::backend::{GlobalId, ObjectId};
use wayland_server::protocol::wl_buffer::WlBuffer;
use wayland_server::protocol::wl_callback::WlCallback;
use wayland_server::protocol::wl_compositor::WlCompositor;
use wayland_server::protocol::wl_output::WlOutput;
use wayland_server::protocol::wl_shm::WlShm;
use wayland_server::protocol::wl_subcompositor::WlSubcompositor;
use wayland_server::protocol::wl_subsurface::WlSubsurface;
use wayland_server::{DataInit, Dispatch, DisplayHandle, New, Resource};

pub struct SurfaceId(pub ObjectId);

pub struct WineWindowServer {
    globals: [GlobalId; 6],
    surfaces: HashMap<ObjectId, SurfaceState>,
    positioner_sizes: HashMap<ObjectId, (i32, i32)>,
    configure_serial: u32,
    started: Instant,
}

#[derive(Default)]
pub enum SurfaceRole {
    #[default]
    Unassigned,
    XdgSurface(XdgSurface),
    Toplevel {
        xdg_surface: XdgSurface,
        toplevel: XdgToplevel,
        configured: bool,
        fullscreen: bool,
        maximized: bool,
    },
    Popup {
        xdg_surface: XdgSurface,
        popup: XdgPopup,
        size: (i32, i32),
        configured: bool,
    },
    Subsurface(WlSubsurface),
}

impl SurfaceRole {
    pub fn clear_xdg_surface(&mut self, id: &ObjectId) {
        let matches_id = match self {
            Self::XdgSurface(xdg_surface)
            | Self::Toplevel { xdg_surface, .. }
            | Self::Popup { xdg_surface, .. } => xdg_surface.id() == *id,
            Self::Unassigned | Self::Subsurface(_) => false,
        };
        if matches_id {
            *self = Self::Unassigned;
        }
    }

    pub fn clear_toplevel(&mut self, id: &ObjectId) {
        if !matches!(self, Self::Toplevel { toplevel, .. } if toplevel.id() == *id) {
            return;
        }
        if let Self::Toplevel { xdg_surface, .. } = std::mem::replace(self, Self::Unassigned) {
            *self = Self::XdgSurface(xdg_surface);
        }
    }

    pub fn clear_popup(&mut self, id: &ObjectId) {
        if !matches!(self, Self::Popup { popup, .. } if popup.id() == *id) {
            return;
        }
        if let Self::Popup { xdg_surface, .. } = std::mem::replace(self, Self::Unassigned) {
            *self = Self::XdgSurface(xdg_surface);
        }
    }

    pub fn clear_subsurface(&mut self, id: &ObjectId) {
        if matches!(self, Self::Subsurface(subsurface) if subsurface.id() == *id) {
            *self = Self::Unassigned;
        }
    }
}

#[derive(Default)]
pub struct SurfaceState {
    pub role: SurfaceRole,
    pub viewport: Option<WpViewport>,
    pub pending_buffer: Option<WlBuffer>,
    pub pending_frame_callbacks: Vec<WlCallback>,
}

pub fn init_resource<I, U>(
    data_init: &mut DataInit<'_, WineWindowServer>,
    resource: New<I>,
    data: U,
) where
    I: Resource + 'static,
    U: Send + Sync + 'static,
    WineWindowServer: Dispatch<I, U>,
{
    let initialized = data_init.init(resource, data);
    if !initialized.is_alive() {
        eprintln!(
            "uvr-wine-wayland: initialized dead resource {}",
            I::interface().name
        );
    }
}

fn encode_toplevel_states(fullscreen: bool, maximized: bool) -> Vec<u8> {
    let mut states = Vec::with_capacity(3 * size_of::<u32>());
    states.extend_from_slice(&u32::from(xdg_toplevel::State::Activated).to_ne_bytes());
    if fullscreen {
        states.extend_from_slice(&u32::from(xdg_toplevel::State::Fullscreen).to_ne_bytes());
    }
    if maximized {
        states.extend_from_slice(&u32::from(xdg_toplevel::State::Maximized).to_ne_bytes());
    }
    states
}

fn frame_timestamp_ms(elapsed: Duration) -> u32 {
    let wrapped = elapsed.as_millis() & u128::from(u32::MAX);
    u32::try_from(wrapped).unwrap_or(0)
}

impl WineWindowServer {
    pub fn new(display: &DisplayHandle) -> Self {
        let globals = [
            display.create_global::<Self, WlCompositor, _>(4, ()),
            display.create_global::<Self, XdgWmBase, _>(2, ()),
            display.create_global::<Self, WlShm, _>(1, ()),
            display.create_global::<Self, WlSubcompositor, _>(1, ()),
            display.create_global::<Self, WpViewporter, _>(1, ()),
            display.create_global::<Self, WlOutput, _>(2, ()),
        ];
        Self {
            globals,
            surfaces: HashMap::new(),
            positioner_sizes: HashMap::new(),
            configure_serial: 0,
            started: Instant::now(),
        }
    }

    pub fn shutdown(self, display: &DisplayHandle) {
        for global in self.globals {
            display.remove_global::<Self>(global);
        }
    }

    pub fn send_toplevel_configure(&mut self, surface: &ObjectId) {
        let Some(state) = self.surfaces.get_mut(surface) else {
            return;
        };
        let SurfaceRole::Toplevel {
            xdg_surface,
            toplevel,
            configured,
            fullscreen,
            maximized,
        } = &mut state.role
        else {
            return;
        };
        self.configure_serial = self.configure_serial.wrapping_add(1);
        let (width, height) = if *fullscreen || *maximized {
            (output::WIDTH, output::HEIGHT)
        } else {
            (0, 0)
        };
        toplevel.configure(
            width,
            height,
            encode_toplevel_states(*fullscreen, *maximized),
        );
        xdg_surface.configure(self.configure_serial);
        *configured = true;
    }

    pub fn commit(&mut self, surface: &ObjectId) {
        let Some(state) = self.surfaces.get_mut(surface) else {
            return;
        };
        match &mut state.role {
            SurfaceRole::Toplevel {
                xdg_surface,
                toplevel,
                configured,
                fullscreen,
                maximized,
            } if !*configured => {
                self.configure_serial = self.configure_serial.wrapping_add(1);
                let (width, height) = if *fullscreen || *maximized {
                    (output::WIDTH, output::HEIGHT)
                } else {
                    (0, 0)
                };
                toplevel.configure(
                    width,
                    height,
                    encode_toplevel_states(*fullscreen, *maximized),
                );
                xdg_surface.configure(self.configure_serial);
                *configured = true;
            }
            SurfaceRole::Popup {
                xdg_surface,
                popup,
                size,
                configured,
            } if !*configured => {
                self.configure_serial = self.configure_serial.wrapping_add(1);
                popup.configure(0, 0, size.0, size.1);
                xdg_surface.configure(self.configure_serial);
                popup.popup_done();
                *configured = true;
            }
            SurfaceRole::Unassigned
            | SurfaceRole::XdgSurface(_)
            | SurfaceRole::Toplevel { .. }
            | SurfaceRole::Popup { .. }
            | SurfaceRole::Subsurface(_) => {}
        }
        if let Some(buffer) = state.pending_buffer.take() {
            buffer.release();
        }
        let frame_time = frame_timestamp_ms(self.started.elapsed());
        for callback in std::mem::take(&mut state.pending_frame_callbacks) {
            callback.done(frame_time);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::frame_timestamp_ms;

    #[test]
    fn frame_timestamp_wraps_modulo_2_to_32() {
        assert_eq!(frame_timestamp_ms(Duration::from_millis(0)), 0);
        assert_eq!(frame_timestamp_ms(Duration::from_millis(42)), 42);
        assert_eq!(
            frame_timestamp_ms(Duration::from_millis(u64::from(u32::MAX))),
            u32::MAX
        );
        assert_eq!(
            frame_timestamp_ms(Duration::from_millis(u64::from(u32::MAX) + 1)),
            0
        );
        assert_eq!(
            frame_timestamp_ms(Duration::from_millis(u64::from(u32::MAX) + 5)),
            4
        );
    }
}
