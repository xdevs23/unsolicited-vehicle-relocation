// SPDX-License-Identifier: MIT

use wayland_server::backend::ClientId;
use wayland_server::protocol::{wl_callback, wl_compositor, wl_region, wl_surface};
use wayland_server::{Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource};

use super::{SurfaceState, WineWindowServer, init_resource};

impl GlobalDispatch<wl_compositor::WlCompositor, ()> for WineWindowServer {
    fn bind(
        _state: &mut Self,
        _display: &DisplayHandle,
        _client: &Client,
        resource: New<wl_compositor::WlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        init_resource(data_init, resource, ());
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_compositor::WlCompositor,
        request: wl_compositor::Request,
        _data: &(),
        _display: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_compositor::Request::CreateSurface { id } => {
                let surface = data_init.init(id, ());
                if state
                    .surfaces
                    .insert(surface.id(), SurfaceState::default())
                    .is_some()
                {
                    eprintln!("uvr-wine-wayland: replaced existing surface state");
                }
            }
            wl_compositor::Request::CreateRegion { id } => {
                init_resource(data_init, id, ());
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &wl_surface::WlSurface,
        request: wl_surface::Request,
        _data: &(),
        _display: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let surface_id = resource.id();
        match request {
            wl_surface::Request::Attach { buffer, .. } => {
                if let Some(surface) = state.surfaces.get_mut(&surface_id) {
                    surface.pending_buffer = buffer;
                }
            }
            wl_surface::Request::Frame { callback } => {
                let callback = data_init.init(callback, ());
                if let Some(surface) = state.surfaces.get_mut(&surface_id) {
                    surface.pending_frame_callbacks.push(callback);
                }
            }
            wl_surface::Request::Commit => state.commit(&surface_id),
            _ => {}
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &wl_surface::WlSurface,
        _data: &(),
    ) {
        if state.surfaces.remove(&resource.id()).is_none() {
            eprintln!("uvr-wine-wayland: destroyed untracked surface");
        }
    }
}

impl Dispatch<wl_region::WlRegion, ()> for WineWindowServer {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_region::WlRegion,
        _request: wl_region::Request,
        _data: &(),
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for WineWindowServer {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_callback::WlCallback,
        _request: wl_callback::Request,
        _data: &(),
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}
