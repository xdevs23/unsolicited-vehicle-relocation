// SPDX-License-Identifier: MIT

use wayland_protocols::wp::viewporter::server::{wp_viewport, wp_viewporter};
use wayland_server::backend::ClientId;
use wayland_server::{Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource};

use super::{SurfaceId, WineWindowServer, init_resource};

impl GlobalDispatch<wp_viewporter::WpViewporter, ()> for WineWindowServer {
    fn bind(
        _state: &mut Self,
        _display: &DisplayHandle,
        _client: &Client,
        resource: New<wp_viewporter::WpViewporter>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        init_resource(data_init, resource, ());
    }
}

impl Dispatch<wp_viewporter::WpViewporter, ()> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &wp_viewporter::WpViewporter,
        request: wp_viewporter::Request,
        _data: &(),
        _display: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_viewporter::Request::GetViewport { id, surface } = request {
            let surface_id = surface.id();
            let viewport = data_init.init(id, SurfaceId(surface_id.clone()));
            match state.surfaces.get_mut(&surface_id) {
                Some(surface_state) if surface_state.viewport.is_none() => {
                    surface_state.viewport = Some(viewport);
                }
                _ => resource.post_error(
                    wp_viewporter::Error::ViewportExists,
                    "wl_surface already has a viewport",
                ),
            }
        }
    }
}

impl Dispatch<wp_viewport::WpViewport, SurfaceId> for WineWindowServer {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wp_viewport::WpViewport,
        _request: wp_viewport::Request,
        _data: &SurfaceId,
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &wp_viewport::WpViewport,
        data: &SurfaceId,
    ) {
        if let Some(surface) = state.surfaces.get_mut(&data.0)
            && surface
                .viewport
                .as_ref()
                .is_some_and(|existing| existing.id() == resource.id())
        {
            surface.viewport = None;
        }
    }
}
