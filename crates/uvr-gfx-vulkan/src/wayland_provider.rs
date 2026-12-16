// SPDX-License-Identifier: MIT

use std::env;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use raw_window_handle::{
    DisplayHandle, RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
    WindowHandle,
};
use rustix::event::{EventfdFlags, eventfd};
use rustix::io::Errno;
use uvr_gfx_core::{
    GfxError, HudOverlayConsumer, HudOverlayProvider, PresentSurfaceProvider, PresentTarget,
    PresentationFailureKind, SurfaceExtent, SurfaceHandleOwner, WindowKeySink,
    WindowKeySinkConsumer,
};
use wayland_client::globals::registry_queue_init;
use wayland_client::protocol::{wl_compositor, wl_seat, wl_shm, wl_subcompositor, wl_surface};
use wayland_client::{Connection, Proxy};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use crate::wayland_events::{WaylandState, run_wayland_event_loop, unpack_extent};
use crate::wayland_hud::WaylandHud;

fn connect_wayland_display() -> Option<Connection> {
    if let Some(display) = env::var_os("UVR_WAYLAND_DISPLAY").filter(|v| !v.is_empty()) {
        let display_path = Path::new(&display);
        let sock_path = if display_path.is_absolute() {
            PathBuf::from(display_path)
        } else {
            let runtime_dir = env::var_os("UVR_XDG_RUNTIME_DIR")
                .filter(|v| !v.is_empty())
                .or_else(|| env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()))?;
            PathBuf::from(runtime_dir).join(display_path)
        };
        let stream = UnixStream::connect(&sock_path).ok()?;
        return Connection::from_socket(stream).ok();
    }
    Connection::connect_to_env().ok()
}

struct WaylandWindowProxies {
    toplevel: xdg_toplevel::XdgToplevel,
    xdg_surface: xdg_surface::XdgSurface,
    surface: wl_surface::WlSurface,
    wm_base: xdg_wm_base::XdgWmBase,
    connection: Connection,
}

impl WaylandWindowProxies {
    fn destroy_all(&self) {
        self.toplevel.destroy();
        self.xdg_surface.destroy();
        self.surface.destroy();
        self.wm_base.destroy();
        if let Err(err) = self.connection.flush() {
            eprintln!("uvr-gfx-vulkan: wayland flush during window cleanup failed: {err}");
        }
    }
}

struct WindowProxyGuard {
    proxies: Option<WaylandWindowProxies>,
}

impl WindowProxyGuard {
    const fn new(proxies: WaylandWindowProxies) -> Self {
        Self {
            proxies: Some(proxies),
        }
    }

    fn into_proxies(mut self) -> Option<WaylandWindowProxies> {
        self.proxies.take()
    }
}

impl Drop for WindowProxyGuard {
    fn drop(&mut self) {
        if let Some(proxies) = self.proxies.take() {
            proxies.destroy_all();
        }
    }
}

struct VulkanWaylandWindow {
    proxies: WaylandWindowProxies,
    live_extent: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    wakeup_fd: Arc<OwnedFd>,
    event_thread: Mutex<Option<JoinHandle<()>>>,
}

impl VulkanWaylandWindow {
    fn open(
        hud_provider: Option<Arc<dyn HudOverlayProvider>>,
        key_sink: Option<Arc<dyn WindowKeySink>>,
    ) -> Option<Arc<Self>> {
        let connection = connect_wayland_display()?;
        let (globals, mut queue) = registry_queue_init::<WaylandState>(&connection).ok()?;
        let qh = queue.handle();

        let compositor: wl_compositor::WlCompositor = globals
            .bind(
                &qh,
                1..=wl_compositor::WlCompositor::interface().version,
                (),
            )
            .ok()?;
        let wm_base: xdg_wm_base::XdgWmBase = globals
            .bind(&qh, 1..=xdg_wm_base::XdgWmBase::interface().version, ())
            .ok()?;
        let subcompositor: Option<wl_subcompositor::WlSubcompositor> = globals
            .bind(
                &qh,
                1..=wl_subcompositor::WlSubcompositor::interface().version,
                (),
            )
            .ok();
        let shm: Option<wl_shm::WlShm> = globals
            .bind(&qh, 1..=wl_shm::WlShm::interface().version, ())
            .ok();
        let seat: Option<wl_seat::WlSeat> = globals
            .bind(&qh, 1..=wl_seat::WlSeat::interface().version, ())
            .ok();

        let surface = compositor.create_surface(&qh, ());
        let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surface.get_toplevel(&qh, ());
        toplevel.set_title(String::from("uvr"));
        surface.commit();

        let hud = match (&subcompositor, shm) {
            (Some(sub), Some(shm_obj)) => {
                Some(WaylandHud::create(&compositor, sub, shm_obj, &surface, &qh))
            }
            _ => None,
        };

        let proxy_guard = WindowProxyGuard::new(WaylandWindowProxies {
            toplevel,
            xdg_surface,
            surface,
            wm_base,
            connection,
        });
        let live_extent = Arc::new(AtomicU64::new(0));
        let mut state = WaylandState::new(
            Arc::clone(&live_extent),
            compositor,
            subcompositor,
            seat,
            hud,
            hud_provider,
            key_sink,
        );
        let mut dispatched_events = 0usize;

        while !state.configured {
            let dispatched = queue.blocking_dispatch(&mut state).ok()?;
            dispatched_events = dispatched_events.saturating_add(dispatched);
            if dispatched == 0 && !state.configured {
                return None;
            }
        }

        let proxies_ref = proxy_guard.proxies.as_ref()?;
        proxies_ref.surface.commit();
        let roundtrip_count = queue.roundtrip(&mut state).ok()?;
        dispatched_events = dispatched_events.saturating_add(roundtrip_count);
        if dispatched_events == 0 {
            return None;
        }

        if proxies_ref.connection.backend().display_ptr().is_null()
            || proxies_ref.surface.id().as_ptr().is_null()
        {
            return None;
        }

        let wakeup_fd = Arc::new(eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).ok()?);
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);
        let thread_wakeup = Arc::clone(&wakeup_fd);
        let event_handle = match thread::Builder::new()
            .name(String::from("uvr-wayland-evt"))
            .spawn(move || run_wayland_event_loop(queue, state, &thread_shutdown, &thread_wakeup))
        {
            Ok(handle) => handle,
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: failed spawning wayland event thread: {err}");
                return None;
            }
        };

        let proxies = proxy_guard.into_proxies()?;
        Some(Arc::new(Self {
            proxies,
            live_extent,
            shutdown,
            wakeup_fd,
            event_thread: Mutex::new(Some(event_handle)),
        }))
    }
}

impl SurfaceHandleOwner for VulkanWaylandWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, GfxError> {
        let display_ptr = self.proxies.connection.backend().display_ptr().cast();
        let display = NonNull::new(display_ptr).ok_or(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })?;
        let raw = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display));
        // SAFETY: `raw-window-handle` exposes only `unsafe fn borrow_raw` and `wayland-client`
        // does not implement `HasDisplayHandle` for `Connection`; `display` is non-null and stays
        // valid for the borrow lifetime of `&self` because `self.proxies.connection` owns the display.
        Ok(unsafe { DisplayHandle::borrow_raw(raw) })
    }

    fn window_handle(&self) -> Result<WindowHandle<'_>, GfxError> {
        let surface_ptr = self.proxies.surface.id().as_ptr().cast();
        let surface = NonNull::new(surface_ptr).ok_or(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })?;
        let raw = RawWindowHandle::Wayland(WaylandWindowHandle::new(surface));
        // SAFETY: `raw-window-handle` exposes only `unsafe fn borrow_raw` and `wayland-client`
        // does not implement `HasWindowHandle` for `WlSurface`; `surface` is non-null and stays
        // valid for the borrow lifetime of `&self` because `self.proxies.surface` owns the proxy.
        Ok(unsafe { WindowHandle::borrow_raw(raw) })
    }

    fn current_extent(&self) -> Option<SurfaceExtent> {
        unpack_extent(self.live_extent.load(Ordering::Acquire))
    }
}

impl Drop for VulkanWaylandWindow {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Err(err) = rustix::io::write(&self.wakeup_fd, &1u64.to_ne_bytes())
            && err != Errno::AGAIN
        {
            eprintln!("uvr-gfx-vulkan: wayland wakeup signal failed: {err}");
        }
        let handle = self
            .event_thread
            .lock()
            .ok()
            .and_then(|mut guard| guard.take());
        if let Some(handle) = handle
            && handle.join().is_err()
        {
            eprintln!("uvr-gfx-vulkan: wayland event thread panicked");
        }
        self.proxies.destroy_all();
    }
}

pub struct WaylandPresentProvider {
    hud_provider: OnceLock<Arc<dyn HudOverlayProvider>>,
    key_sink: OnceLock<Arc<dyn WindowKeySink>>,
}

impl WaylandPresentProvider {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hud_provider: OnceLock::new(),
            key_sink: OnceLock::new(),
        }
    }
}

impl HudOverlayConsumer for WaylandPresentProvider {
    fn attach_hud_overlay_provider(&self, provider: Arc<dyn HudOverlayProvider>) {
        if self.hud_provider.set(provider).is_err() {
            eprintln!("uvr-gfx-vulkan: hud overlay provider already attached");
        }
    }
}

impl WindowKeySinkConsumer for WaylandPresentProvider {
    fn attach_window_key_sink(&self, sink: Arc<dyn WindowKeySink>) {
        if self.key_sink.set(sink).is_err() {
            eprintln!("uvr-gfx-vulkan: window key sink already attached");
        }
    }
}

impl PresentSurfaceProvider for WaylandPresentProvider {
    fn create_present_target(&self) -> Result<(PresentTarget, Option<SurfaceExtent>), GfxError> {
        let has_display = env::var_os("UVR_WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
            || env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_display {
            return Ok((PresentTarget::Headless, None));
        }
        let hud_provider = self.hud_provider.get().cloned();
        let key_sink = self.key_sink.get().cloned();
        if let Some(window) = VulkanWaylandWindow::open(hud_provider, key_sink) {
            let extent = window.current_extent();
            return Ok((PresentTarget::Window(window), extent));
        }
        Ok((PresentTarget::Headless, None))
    }
}
