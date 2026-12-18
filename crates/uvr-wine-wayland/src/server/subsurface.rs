// SPDX-License-Identifier: MIT

use wayland_server::backend::ClientId;
use wayland_server::protocol::{wl_subcompositor, wl_subsurface};
use wayland_server::{Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource};

use super::{SurfaceId, SurfaceRole, WineWindowServer, init_resource};

impl GlobalDispatch<wl_subcompositor::WlSubcompositor, ()> for WineWindowServer {
    fn bind(
        _state: &mut Self,
        _display: &DisplayHandle,
        _client: &Client,
        resource: New<wl_subcompositor::WlSubcompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        init_resource(data_init, resource, ());
    }
}

impl Dispatch<wl_subcompositor::WlSubcompositor, ()> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &wl_subcompositor::WlSubcompositor,
        request: wl_subcompositor::Request,
        _data: &(),
        _display: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_subcompositor::Request::GetSubsurface { id, surface, .. } = request {
            let surface_id = surface.id();
            let subsurface = data_init.init(id, SurfaceId(surface_id.clone()));
            match state.surfaces.get_mut(&surface_id) {
                Some(surface_state) if matches!(surface_state.role, SurfaceRole::Unassigned) => {
                    surface_state.role = SurfaceRole::Subsurface(subsurface);
                }
                _ => resource.post_error(
                    wl_subcompositor::Error::BadSurface,
                    "wl_surface already has a role",
                ),
            }
        }
    }
}

impl Dispatch<wl_subsurface::WlSubsurface, SurfaceId> for WineWindowServer {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_subsurface::WlSubsurface,
        _request: wl_subsurface::Request,
        _data: &SurfaceId,
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &wl_subsurface::WlSubsurface,
        data: &SurfaceId,
    ) {
        if let Some(surface) = state.surfaces.get_mut(&data.0) {
            surface.role.clear_subsurface(&resource.id());
        }
    }
}
