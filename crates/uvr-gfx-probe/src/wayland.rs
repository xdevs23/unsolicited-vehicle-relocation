// SPDX-License-Identifier: MIT

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use raw_window_handle::{
    DisplayHandle, RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
    WindowHandle,
};
use uvr_gfx_core::{GfxError, PresentationFailureKind, SurfaceExtent, SurfaceHandleOwner};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{wl_compositor, wl_registry, wl_surface};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use crate::error::{WaylandError, WaylandHandleKind};

struct WaylandState {
    configured: bool,
    configured_extent: Option<SurfaceExtent>,
}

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

impl Dispatch<wl_compositor::WlCompositor, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_compositor::WlCompositor,
        _event: wl_compositor::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_surface::WlSurface,
        _event: wl_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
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
            state.configured_extent = Some(extent);
        }
    }
}

pub struct WaylandWindow {
    toplevel: xdg_toplevel::XdgToplevel,
    xdg_surface: xdg_surface::XdgSurface,
    surface: wl_surface::WlSurface,
    wm_base: xdg_wm_base::XdgWmBase,
    event_queue: Mutex<EventQueue<WaylandState>>,
    connection: Connection,
    configured_extent: Option<SurfaceExtent>,
}

impl WaylandWindow {
    pub fn open() -> Result<Arc<Self>, WaylandError> {
        let connection = Connection::connect_to_env().map_err(WaylandError::Connect)?;
        let (globals, mut queue) =
            registry_queue_init::<WaylandState>(&connection).map_err(WaylandError::Global)?;
        let qh = queue.handle();

        let compositor: wl_compositor::WlCompositor = globals
            .bind(
                &qh,
                1..=wl_compositor::WlCompositor::interface().version,
                (),
            )
            .map_err(WaylandError::Bind)?;
        let wm_base: xdg_wm_base::XdgWmBase = globals
            .bind(&qh, 1..=xdg_wm_base::XdgWmBase::interface().version, ())
            .map_err(WaylandError::Bind)?;

        let surface = compositor.create_surface(&qh, ());
        let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surface.get_toplevel(&qh, ());
        toplevel.set_title(String::from("uvr-gfx-probe"));
        surface.commit();

        let mut state = WaylandState {
            configured: false,
            configured_extent: None,
        };
        let mut dispatched_events = 0usize;

        while !state.configured {
            let dispatched = queue
                .blocking_dispatch(&mut state)
                .map_err(WaylandError::Dispatch)?;
            dispatched_events = dispatched_events.saturating_add(dispatched);
            if dispatched == 0 && !state.configured {
                return Err(WaylandError::ConfigureNotReceived);
            }
        }

        surface.commit();
        dispatched_events = dispatched_events.saturating_add(
            queue
                .roundtrip(&mut state)
                .map_err(WaylandError::Dispatch)?,
        );
        if dispatched_events == 0 {
            return Err(WaylandError::ConfigureNotReceived);
        }

        if connection.backend().display_ptr().is_null() {
            return Err(WaylandError::MissingHandle(WaylandHandleKind::Display));
        }
        if surface.id().as_ptr().is_null() {
            return Err(WaylandError::MissingHandle(WaylandHandleKind::Surface));
        }

        Ok(Arc::new(Self {
            toplevel,
            xdg_surface,
            surface,
            wm_base,
            event_queue: Mutex::new(queue),
            connection,
            configured_extent: state.configured_extent,
        }))
    }

    #[must_use]
    pub const fn configured_extent(&self) -> Option<SurfaceExtent> {
        self.configured_extent
    }
}

impl SurfaceHandleOwner for WaylandWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, GfxError> {
        let display_ptr = self.connection.backend().display_ptr().cast();
        let display = NonNull::new(display_ptr).ok_or(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })?;
        let raw = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display));
        // SAFETY: `raw-window-handle` exposes only `unsafe fn borrow_raw` and `wayland-client`
        // does not implement `HasWindowHandle` for `WlSurface`; `display` is non-null and stays
        // valid for the borrow lifetime of `&self` because `self.connection` owns the display.
        Ok(unsafe { DisplayHandle::borrow_raw(raw) })
    }

    fn window_handle(&self) -> Result<WindowHandle<'_>, GfxError> {
        let surface_ptr = self.surface.id().as_ptr().cast();
        let surface = NonNull::new(surface_ptr).ok_or(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })?;
        let raw = RawWindowHandle::Wayland(WaylandWindowHandle::new(surface));
        // SAFETY: `raw-window-handle` exposes only `unsafe fn borrow_raw` and `wayland-client`
        // does not implement `HasWindowHandle` for `WlSurface`; `surface` is non-null and stays
        // valid for the borrow lifetime of `&self` because `self.surface` owns the proxy.
        Ok(unsafe { WindowHandle::borrow_raw(raw) })
    }
}

impl Drop for WaylandWindow {
    fn drop(&mut self) {
        self.toplevel.destroy();
        self.xdg_surface.destroy();
        self.surface.destroy();
        self.wm_base.destroy();
        if let Ok(queue) = self.event_queue.lock()
            && let Err(err) = queue.flush()
        {
            eprintln!("uvr-gfx-probe: wayland flush during window drop failed: {err}");
        }
    }
}
