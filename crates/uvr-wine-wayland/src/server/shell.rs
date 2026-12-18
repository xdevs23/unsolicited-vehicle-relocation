// SPDX-License-Identifier: MIT

use wayland_protocols::xdg::shell::server::{
    xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base,
};
use wayland_server::backend::ClientId;
use wayland_server::{Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New, Resource};

use super::{SurfaceId, SurfaceRole, WineWindowServer, init_resource};

const DEFAULT_POPUP_SIZE: (i32, i32) = (1, 1);

impl GlobalDispatch<xdg_wm_base::XdgWmBase, ()> for WineWindowServer {
    fn bind(
        _state: &mut Self,
        _display: &DisplayHandle,
        _client: &Client,
        resource: New<xdg_wm_base::XdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        init_resource(data_init, resource, ());
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &xdg_wm_base::XdgWmBase,
        request: xdg_wm_base::Request,
        _data: &(),
        _display: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_wm_base::Request::CreatePositioner { id } => {
                init_resource(data_init, id, ());
            }
            xdg_wm_base::Request::GetXdgSurface { id, surface } => {
                let surface_id = surface.id();
                let xdg_surface = data_init.init(id, SurfaceId(surface_id.clone()));
                match state.surfaces.get_mut(&surface_id) {
                    Some(surface_state)
                        if matches!(surface_state.role, SurfaceRole::Unassigned) =>
                    {
                        surface_state.role = SurfaceRole::XdgSurface(xdg_surface);
                    }
                    _ => resource
                        .post_error(xdg_wm_base::Error::Role, "wl_surface already has a role"),
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, SurfaceId> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &xdg_surface::XdgSurface,
        request: xdg_surface::Request,
        data: &SurfaceId,
        _display: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_surface::Request::GetToplevel { id } => {
                let toplevel = data_init.init(id, SurfaceId(data.0.clone()));
                let Some(surface) = state.surfaces.get_mut(&data.0) else {
                    resource.post_error(
                        xdg_surface::Error::AlreadyConstructed,
                        "xdg_surface has no backing wl_surface",
                    );
                    return;
                };
                if !matches!(surface.role, SurfaceRole::XdgSurface(_)) {
                    resource.post_error(
                        xdg_surface::Error::AlreadyConstructed,
                        "xdg_surface already has a role object",
                    );
                    return;
                }
                if let SurfaceRole::XdgSurface(xdg_surface) =
                    std::mem::replace(&mut surface.role, SurfaceRole::Unassigned)
                {
                    surface.role = SurfaceRole::Toplevel {
                        xdg_surface,
                        toplevel,
                        configured: false,
                        fullscreen: false,
                        maximized: false,
                    };
                }
            }
            xdg_surface::Request::GetPopup { id, positioner, .. } => {
                let size = state
                    .positioner_sizes
                    .get(&positioner.id())
                    .copied()
                    .unwrap_or(DEFAULT_POPUP_SIZE);
                let popup = data_init.init(id, SurfaceId(data.0.clone()));
                let Some(surface) = state.surfaces.get_mut(&data.0) else {
                    resource.post_error(
                        xdg_surface::Error::AlreadyConstructed,
                        "xdg_surface has no backing wl_surface",
                    );
                    return;
                };
                if !matches!(surface.role, SurfaceRole::XdgSurface(_)) {
                    resource.post_error(
                        xdg_surface::Error::AlreadyConstructed,
                        "xdg_surface already has a role object",
                    );
                    return;
                }
                if let SurfaceRole::XdgSurface(xdg_surface) =
                    std::mem::replace(&mut surface.role, SurfaceRole::Unassigned)
                {
                    surface.role = SurfaceRole::Popup {
                        xdg_surface,
                        popup,
                        size,
                        configured: false,
                    };
                }
            }
            _ => {}
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &xdg_surface::XdgSurface,
        data: &SurfaceId,
    ) {
        if let Some(surface) = state.surfaces.get_mut(&data.0) {
            surface.role.clear_xdg_surface(&resource.id());
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, SurfaceId> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &xdg_toplevel::XdgToplevel,
        request: xdg_toplevel::Request,
        data: &SurfaceId,
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let Some(surface) = state.surfaces.get_mut(&data.0) else {
            return;
        };
        let SurfaceRole::Toplevel {
            configured,
            fullscreen,
            maximized,
            ..
        } = &mut surface.role
        else {
            return;
        };
        match request {
            xdg_toplevel::Request::SetFullscreen { .. } => *fullscreen = true,
            xdg_toplevel::Request::UnsetFullscreen => *fullscreen = false,
            xdg_toplevel::Request::SetMaximized => *maximized = true,
            xdg_toplevel::Request::UnsetMaximized => *maximized = false,
            _ => return,
        }
        if *configured {
            state.send_toplevel_configure(&data.0);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &xdg_toplevel::XdgToplevel,
        data: &SurfaceId,
    ) {
        if let Some(surface) = state.surfaces.get_mut(&data.0) {
            surface.role.clear_toplevel(&resource.id());
        }
    }
}

impl Dispatch<xdg_positioner::XdgPositioner, ()> for WineWindowServer {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &xdg_positioner::XdgPositioner,
        request: xdg_positioner::Request,
        _data: &(),
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_positioner::Request::SetSize { width, height } = request
            && width > 0
            && height > 0
        {
            let id = resource.id();
            if let Some(existing) = state.positioner_sizes.get_mut(&id) {
                *existing = (width, height);
            } else if state.positioner_sizes.insert(id, (width, height)).is_some() {
                eprintln!("uvr-wine-wayland: replaced tracked positioner size");
            }
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &xdg_positioner::XdgPositioner,
        _data: &(),
    ) {
        state.positioner_sizes.retain(|id, _| *id != resource.id());
    }
}

impl Dispatch<xdg_popup::XdgPopup, SurfaceId> for WineWindowServer {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &xdg_popup::XdgPopup,
        _request: xdg_popup::Request,
        _data: &SurfaceId,
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &xdg_popup::XdgPopup,
        data: &SurfaceId,
    ) {
        if let Some(surface) = state.surfaces.get_mut(&data.0) {
            surface.role.clear_popup(&resource.id());
        }
    }
}
