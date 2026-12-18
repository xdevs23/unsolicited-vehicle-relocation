// SPDX-License-Identifier: MIT

use wayland_client::protocol::{
    wl_buffer, wl_callback, wl_compositor, wl_output, wl_registry, wl_shm, wl_shm_pool,
    wl_subcompositor, wl_subsurface, wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::wp::viewporter::client::{wp_viewport, wp_viewporter};
use wayland_protocols::xdg::shell::client::{
    xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base,
};

use crate::harness::{TestError, TestResult};

const MAX_ROUNDTRIPS: usize = 16;

pub struct AdvertisedGlobal {
    pub name: u32,
    pub interface: String,
    pub version: u32,
}

#[derive(Clone, Copy)]
pub enum SurfaceKind {
    Toplevel,
    Popup,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ToplevelConfigure {
    pub width: i32,
    pub height: i32,
    pub states: Vec<u32>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PopupEvent {
    Configure {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    SurfaceConfigure(u32),
    PopupDone,
}

#[derive(Default)]
pub struct WineClient {
    pub globals: Vec<AdvertisedGlobal>,
    pub frame_callbacks: Vec<wl_callback::WlCallback>,
    pub toplevel_configures: Vec<ToplevelConfigure>,
    pub xdg_surface_configures: Vec<u32>,
    pub popup_events: Vec<PopupEvent>,
    pub frame_done: bool,
    pub buffer_released: bool,
    pub output_mode: Option<(i32, i32)>,
    pub output_done: bool,
}

macro_rules! ignore_events {
    ($($interface:ty),* $(,)?) => {
        $(
            impl Dispatch<$interface, ()> for WineClient {
                fn event(
                    _state: &mut Self,
                    _proxy: &$interface,
                    _event: <$interface as Proxy>::Event,
                    _data: &(),
                    _connection: &Connection,
                    _queue: &QueueHandle<Self>,
                ) {
                }
            }
        )*
    };
}

ignore_events!(
    wl_compositor::WlCompositor,
    wl_surface::WlSurface,
    wl_shm::WlShm,
    wl_shm_pool::WlShmPool,
    wl_subcompositor::WlSubcompositor,
    wl_subsurface::WlSubsurface,
    wp_viewporter::WpViewporter,
    wp_viewport::WpViewport,
    xdg_wm_base::XdgWmBase,
    xdg_positioner::XdgPositioner,
);

impl Dispatch<wl_registry::WlRegistry, ()> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            state.globals.push(AdvertisedGlobal {
                name,
                interface,
                version,
            });
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, SurfaceKind> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        data: &SurfaceKind,
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            match data {
                SurfaceKind::Toplevel => state.xdg_surface_configures.push(serial),
                SurfaceKind::Popup => state
                    .popup_events
                    .push(PopupEvent::SurfaceConfigure(serial)),
            }
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _data: &(),
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        if let xdg_toplevel::Event::Configure {
            width,
            height,
            states,
        } = event
        {
            let decoded = states
                .as_chunks::<{ size_of::<u32>() }>()
                .0
                .iter()
                .copied()
                .map(u32::from_ne_bytes)
                .collect();
            state.toplevel_configures.push(ToplevelConfigure {
                width,
                height,
                states: decoded,
            });
        }
    }
}

impl Dispatch<xdg_popup::XdgPopup, ()> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &xdg_popup::XdgPopup,
        event: xdg_popup::Event,
        _data: &(),
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        match event {
            xdg_popup::Event::Configure {
                x,
                y,
                width,
                height,
            } => state.popup_events.push(PopupEvent::Configure {
                x,
                y,
                width,
                height,
            }),
            xdg_popup::Event::PopupDone => state.popup_events.push(PopupEvent::PopupDone),
            _ => {}
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        _data: &(),
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            state.frame_done = true;
        }
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &wl_buffer::WlBuffer,
        event: wl_buffer::Event,
        _data: &(),
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event {
            state.buffer_released = true;
        }
    }
}

impl Dispatch<wl_output::WlOutput, ()> for WineClient {
    fn event(
        state: &mut Self,
        _proxy: &wl_output::WlOutput,
        event: wl_output::Event,
        _data: &(),
        _connection: &Connection,
        _queue: &QueueHandle<Self>,
    ) {
        match event {
            wl_output::Event::Mode { width, height, .. } => {
                state.output_mode = Some((width, height));
            }
            wl_output::Event::Done => state.output_done = true,
            _ => {}
        }
    }
}

pub fn roundtrip_until(
    queue: &mut EventQueue<WineClient>,
    client: &mut WineClient,
    reached: impl Fn(&WineClient) -> bool,
) -> TestResult {
    for _ in 0..MAX_ROUNDTRIPS {
        if reached(client) {
            return Ok(());
        }
        if queue.roundtrip(client)? == 0 {
            return Err(TestError::ServerStopped);
        }
    }
    Err(TestError::ExpectedStateNotReached)
}

pub fn advertised_global<'a>(
    client: &'a WineClient,
    interface: &'static str,
) -> TestResult<&'a AdvertisedGlobal> {
    client
        .globals
        .iter()
        .find(|global| global.interface == interface)
        .ok_or(TestError::MissingGlobal(interface))
}
