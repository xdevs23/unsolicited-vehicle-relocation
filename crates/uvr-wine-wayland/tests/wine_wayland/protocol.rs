// SPDX-License-Identifier: MIT

use std::os::fd::AsFd;

use rustix::fs::{MemfdFlags, ftruncate, memfd_create};
use wayland_client::protocol::{wl_compositor, wl_output, wl_shm, wl_subcompositor};
use wayland_protocols::wp::viewporter::client::wp_viewporter;
use wayland_protocols::xdg::shell::client::{xdg_toplevel, xdg_wm_base};

use crate::client::{PopupEvent, SurfaceKind, WineClient, advertised_global, roundtrip_until};
use crate::harness::{ScratchDir, TestError, TestResult, connect_to_supervisor, start_supervisor};

const BUFFER_WIDTH: i32 = 64;
const BUFFER_HEIGHT: i32 = 64;
const BUFFER_BYTES_PER_PIXEL: i32 = 4;

#[test]
fn wine_window_flow_reaches_configured_surface_with_frame_callback() -> TestResult {
    let scratch = ScratchDir::new("flow")?;
    let supervisor = start_supervisor(&scratch.socket_dir(), "echo ready; read line || true")?;
    let connection = connect_to_supervisor(&scratch.socket_dir())?;
    let mut queue = connection.new_event_queue();
    let handle = queue.handle();
    let mut client = WineClient::default();
    let registry = connection.display().get_registry(&handle, ());
    roundtrip_until(&mut queue, &mut client, |client| !client.globals.is_empty())?;

    let compositor_global = advertised_global(&client, "wl_compositor")?;
    assert!(compositor_global.version >= 4);
    let wm_base_global = advertised_global(&client, "xdg_wm_base")?;
    let compositor: wl_compositor::WlCompositor =
        registry.bind(compositor_global.name, 4, &handle, ());
    let wm_base: xdg_wm_base::XdgWmBase = registry.bind(
        wm_base_global.name,
        wm_base_global.version.min(2),
        &handle,
        (),
    );
    let shm: wl_shm::WlShm =
        registry.bind(advertised_global(&client, "wl_shm")?.name, 1, &handle, ());
    let subcompositor: wl_subcompositor::WlSubcompositor = registry.bind(
        advertised_global(&client, "wl_subcompositor")?.name,
        1,
        &handle,
        (),
    );
    let viewporter: wp_viewporter::WpViewporter = registry.bind(
        advertised_global(&client, "wp_viewporter")?.name,
        1,
        &handle,
        (),
    );

    let surface = compositor.create_surface(&handle, ());
    let xdg_surface = wm_base.get_xdg_surface(&surface, &handle, SurfaceKind::Toplevel);
    let toplevel = xdg_surface.get_toplevel(&handle, ());
    toplevel.set_title(String::from("wine"));
    surface.commit();
    roundtrip_until(&mut queue, &mut client, |client| {
        !client.xdg_surface_configures.is_empty()
    })?;
    let initial = client
        .toplevel_configures
        .first()
        .ok_or(TestError::MissingConfigure)?;
    assert_eq!((initial.width, initial.height), (0, 0));
    assert!(
        initial
            .states
            .contains(&u32::from(xdg_toplevel::State::Activated))
    );
    let serial = *client
        .xdg_surface_configures
        .last()
        .ok_or(TestError::MissingConfigure)?;
    xdg_surface.ack_configure(serial);

    let buffer_size = u64::try_from(BUFFER_WIDTH * BUFFER_HEIGHT * BUFFER_BYTES_PER_PIXEL)?;
    let buffer_fd = memfd_create("uvr-wine-wayland-test", MemfdFlags::CLOEXEC)?;
    ftruncate(&buffer_fd, buffer_size)?;
    let pool = shm.create_pool(buffer_fd.as_fd(), i32::try_from(buffer_size)?, &handle, ());
    let buffer = pool.create_buffer(
        0,
        BUFFER_WIDTH,
        BUFFER_HEIGHT,
        BUFFER_WIDTH * BUFFER_BYTES_PER_PIXEL,
        wl_shm::Format::Argb8888,
        &handle,
        (),
    );
    pool.destroy();

    let child_surface = compositor.create_surface(&handle, ());
    let subsurface = subcompositor.get_subsurface(&child_surface, &surface, &handle, ());
    let viewport = viewporter.get_viewport(&child_surface, &handle, ());
    viewport.set_destination(BUFFER_WIDTH, BUFFER_HEIGHT);
    subsurface.set_position(0, 0);

    surface.attach(Some(&buffer), 0, 0);
    surface.damage(0, 0, BUFFER_WIDTH, BUFFER_HEIGHT);
    client.frame_callbacks.push(surface.frame(&handle, ()));
    surface.commit();
    roundtrip_until(&mut queue, &mut client, |client| client.frame_done)?;
    assert!(client.buffer_released);

    buffer.destroy();
    viewport.destroy();
    subsurface.destroy();
    child_surface.destroy();
    toplevel.destroy();
    xdg_surface.destroy();
    surface.destroy();
    assert_eq!(queue.roundtrip(&mut client)?, 0);
    assert!(connection.protocol_error().is_none());

    let status = supervisor.finish()?;
    assert_eq!(status.code(), Some(0));
    Ok(())
}

#[test]
fn xdg_toplevel_reconfigures_on_fullscreen_and_maximized_requests() -> TestResult {
    let scratch = ScratchDir::new("toplevel-states")?;
    let supervisor = start_supervisor(&scratch.socket_dir(), "echo ready; read line || true")?;
    let connection = connect_to_supervisor(&scratch.socket_dir())?;
    let mut queue = connection.new_event_queue();
    let handle = queue.handle();
    let mut client = WineClient::default();
    let registry = connection.display().get_registry(&handle, ());
    roundtrip_until(&mut queue, &mut client, |client| !client.globals.is_empty())?;

    let compositor: wl_compositor::WlCompositor = registry.bind(
        advertised_global(&client, "wl_compositor")?.name,
        4,
        &handle,
        (),
    );
    let wm_base_global = advertised_global(&client, "xdg_wm_base")?;
    let wm_base: xdg_wm_base::XdgWmBase = registry.bind(
        wm_base_global.name,
        wm_base_global.version.min(2),
        &handle,
        (),
    );

    let surface = compositor.create_surface(&handle, ());
    let xdg_surface = wm_base.get_xdg_surface(&surface, &handle, SurfaceKind::Toplevel);
    let toplevel = xdg_surface.get_toplevel(&handle, ());
    surface.commit();
    roundtrip_until(&mut queue, &mut client, |client| {
        !client.xdg_surface_configures.is_empty()
    })?;

    toplevel.set_fullscreen(None);
    roundtrip_until(&mut queue, &mut client, |client| {
        client.xdg_surface_configures.len() >= 2
    })?;
    let fullscreen = client
        .toplevel_configures
        .last()
        .ok_or(TestError::MissingConfigure)?;
    assert!(
        fullscreen
            .states
            .contains(&u32::from(xdg_toplevel::State::Activated))
    );
    assert!(
        fullscreen
            .states
            .contains(&u32::from(xdg_toplevel::State::Fullscreen))
    );

    toplevel.unset_fullscreen();
    roundtrip_until(&mut queue, &mut client, |client| {
        client.xdg_surface_configures.len() >= 3
    })?;
    let restored = client
        .toplevel_configures
        .last()
        .ok_or(TestError::MissingConfigure)?;
    assert!(
        !restored
            .states
            .contains(&u32::from(xdg_toplevel::State::Fullscreen))
    );

    toplevel.set_maximized();
    roundtrip_until(&mut queue, &mut client, |client| {
        client.xdg_surface_configures.len() >= 4
    })?;
    let maximized = client
        .toplevel_configures
        .last()
        .ok_or(TestError::MissingConfigure)?;
    assert!(
        maximized
            .states
            .contains(&u32::from(xdg_toplevel::State::Maximized))
    );

    toplevel.unset_maximized();
    roundtrip_until(&mut queue, &mut client, |client| {
        client.xdg_surface_configures.len() >= 5
    })?;
    let unmaximized = client
        .toplevel_configures
        .last()
        .ok_or(TestError::MissingConfigure)?;
    assert!(
        !unmaximized
            .states
            .contains(&u32::from(xdg_toplevel::State::Maximized))
    );

    toplevel.destroy();
    xdg_surface.destroy();
    surface.destroy();
    assert_eq!(queue.roundtrip(&mut client)?, 0);
    assert!(connection.protocol_error().is_none());

    let status = supervisor.finish()?;
    assert_eq!(status.code(), Some(0));
    Ok(())
}

#[test]
fn xdg_popup_configures_before_surface_configure_and_popup_done() -> TestResult {
    let scratch = ScratchDir::new("popup")?;
    let supervisor = start_supervisor(&scratch.socket_dir(), "echo ready; read line || true")?;
    let connection = connect_to_supervisor(&scratch.socket_dir())?;
    let mut queue = connection.new_event_queue();
    let handle = queue.handle();
    let mut client = WineClient::default();
    let registry = connection.display().get_registry(&handle, ());
    roundtrip_until(&mut queue, &mut client, |client| !client.globals.is_empty())?;

    let compositor: wl_compositor::WlCompositor = registry.bind(
        advertised_global(&client, "wl_compositor")?.name,
        4,
        &handle,
        (),
    );
    let wm_base_global = advertised_global(&client, "xdg_wm_base")?;
    let wm_base: xdg_wm_base::XdgWmBase = registry.bind(
        wm_base_global.name,
        wm_base_global.version.min(2),
        &handle,
        (),
    );

    let parent_surface = compositor.create_surface(&handle, ());
    let parent_xdg = wm_base.get_xdg_surface(&parent_surface, &handle, SurfaceKind::Toplevel);
    let parent_toplevel = parent_xdg.get_toplevel(&handle, ());
    parent_surface.commit();
    roundtrip_until(&mut queue, &mut client, |client| {
        !client.xdg_surface_configures.is_empty()
    })?;

    let positioner = wm_base.create_positioner(&handle, ());
    positioner.set_size(200, 120);
    let popup_surface = compositor.create_surface(&handle, ());
    let popup_xdg = wm_base.get_xdg_surface(&popup_surface, &handle, SurfaceKind::Popup);
    let popup = popup_xdg.get_popup(Some(&parent_xdg), &positioner, &handle, ());
    popup_surface.commit();
    roundtrip_until(&mut queue, &mut client, |client| {
        client.popup_events.len() >= 3
    })?;

    assert_eq!(client.popup_events.len(), 3);
    assert_eq!(
        client.popup_events[0],
        PopupEvent::Configure {
            x: 0,
            y: 0,
            width: 200,
            height: 120,
        }
    );
    assert!(matches!(
        client.popup_events[1],
        PopupEvent::SurfaceConfigure(_)
    ));
    assert_eq!(client.popup_events[2], PopupEvent::PopupDone);

    popup.destroy();
    popup_xdg.destroy();
    popup_surface.destroy();
    positioner.destroy();
    parent_toplevel.destroy();
    parent_xdg.destroy();
    parent_surface.destroy();
    assert_eq!(queue.roundtrip(&mut client)?, 0);
    assert!(connection.protocol_error().is_none());

    let status = supervisor.finish()?;
    assert_eq!(status.code(), Some(0));
    Ok(())
}

#[test]
fn wine_display_cache_receives_one_output_with_a_mode() -> TestResult {
    let scratch = ScratchDir::new("output")?;
    let supervisor = start_supervisor(&scratch.socket_dir(), "echo ready; read line || true")?;
    let connection = connect_to_supervisor(&scratch.socket_dir())?;
    let mut queue = connection.new_event_queue();
    let handle = queue.handle();
    let mut client = WineClient::default();
    let registry = connection.display().get_registry(&handle, ());
    roundtrip_until(&mut queue, &mut client, |client| !client.globals.is_empty())?;

    let output_global = advertised_global(&client, "wl_output")?;
    let output: wl_output::WlOutput = registry.bind(
        output_global.name,
        output_global.version.min(2),
        &handle,
        (),
    );
    roundtrip_until(&mut queue, &mut client, |client| client.output_done)?;
    let (width, height) = client.output_mode.ok_or(TestError::MissingOutputMode)?;
    assert!(width > 0 && height > 0);
    output.release();

    let status = supervisor.finish()?;
    assert_eq!(status.code(), Some(0));
    Ok(())
}
