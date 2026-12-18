// SPDX-License-Identifier: MIT

use wayland_server::protocol::wl_output;
use wayland_server::{Client, DataInit, Dispatch, DisplayHandle, GlobalDispatch, New};

use super::WineWindowServer;

pub const WIDTH: i32 = 1920;
pub const HEIGHT: i32 = 1080;
const REFRESH_MILLIHERTZ: i32 = 60_000;

impl GlobalDispatch<wl_output::WlOutput, ()> for WineWindowServer {
    fn bind(
        _state: &mut Self,
        _display: &DisplayHandle,
        _client: &Client,
        resource: New<wl_output::WlOutput>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let output = data_init.init(resource, ());
        output.geometry(
            0,
            0,
            0,
            0,
            wl_output::Subpixel::Unknown,
            String::new(),
            String::new(),
            wl_output::Transform::Normal,
        );
        output.mode(
            wl_output::Mode::Current | wl_output::Mode::Preferred,
            WIDTH,
            HEIGHT,
            REFRESH_MILLIHERTZ,
        );
        output.scale(1);
        output.done();
    }
}

impl Dispatch<wl_output::WlOutput, ()> for WineWindowServer {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_output::WlOutput,
        _request: wl_output::Request,
        _data: &(),
        _display: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}
