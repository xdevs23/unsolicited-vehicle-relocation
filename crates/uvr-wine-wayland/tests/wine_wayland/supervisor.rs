// SPDX-License-Identifier: MIT

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

use rustix::process::{Signal, kill_process};
use wayland_client::protocol::wl_compositor;

use crate::client::{WineClient, advertised_global, roundtrip_until};
use crate::harness::{
    SOCKET_NAME, ScratchDir, TestResult, connect_to_supervisor, start_supervisor,
    supervisor_arguments,
};

#[test]
fn command_runs_against_private_socket_and_cleans_up_after_exit() -> TestResult {
    let scratch = ScratchDir::new("environment")?;
    let socket_dir = scratch.socket_dir();
    let script = concat!(
        "printf 'XDG_RUNTIME_DIR=%s\\n' \"$XDG_RUNTIME_DIR\"\n",
        "printf 'WAYLAND_DISPLAY=%s\\n' \"$WAYLAND_DISPLAY\"\n",
        "printf 'DISPLAY=%s\\n' \"${DISPLAY-<unset>}\"\n",
        "test -S \"$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY\" && printf 'SOCKET=bound\\n'\n",
        "exit 3\n"
    );
    let output = Command::new(env!("CARGO_BIN_EXE_uvr-wine-wayland"))
        .args(supervisor_arguments(&socket_dir, script))
        .env("DISPLAY", ":0")
        .output()?;
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(
        String::from_utf8(output.stdout)?,
        format!(
            "XDG_RUNTIME_DIR={}\nWAYLAND_DISPLAY={SOCKET_NAME}\nDISPLAY=<unset>\nSOCKET=bound\n",
            socket_dir.display()
        )
    );
    assert_eq!(
        fs::metadata(&socket_dir)?.permissions().mode() & 0o777,
        0o700
    );
    let socket_path = socket_dir.join(SOCKET_NAME);
    assert!(!socket_path.exists());
    assert!(!socket_path.with_extension("lock").exists());
    Ok(())
}

#[test]
fn relative_socket_dir_is_rejected() -> TestResult {
    let output = Command::new(env!("CARGO_BIN_EXE_uvr-wine-wayland"))
        .args(["--socket-dir", "relative/wayland", "--", "true"])
        .output()?;
    assert_eq!(output.status.code(), Some(125));
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("absolute directory"));
    Ok(())
}

#[test]
fn command_killed_by_signal_sets_128_plus_signal_status() -> TestResult {
    let scratch = ScratchDir::new("killed")?;
    let status = Command::new(env!("CARGO_BIN_EXE_uvr-wine-wayland"))
        .args(supervisor_arguments(&scratch.socket_dir(), "kill -KILL $$"))
        .status()?;
    assert_eq!(status.code(), Some(128 + 9));
    Ok(())
}

#[test]
fn supervisor_keeps_serving_while_command_ignores_signal() -> TestResult {
    let scratch = ScratchDir::new("serving")?;
    let supervisor = start_supervisor(
        &scratch.socket_dir(),
        "trap '' TERM; echo ready; read line || true; wait",
    )?;
    let connection = connect_to_supervisor(&scratch.socket_dir())?;
    let mut queue = connection.new_event_queue();
    let handle = queue.handle();
    let mut client = WineClient::default();

    kill_process(supervisor.pid(), Signal::TERM)?;
    let registry = connection.display().get_registry(&handle, ());
    roundtrip_until(&mut queue, &mut client, |client| !client.globals.is_empty())?;
    let compositor: wl_compositor::WlCompositor = registry.bind(
        advertised_global(&client, "wl_compositor")?.name,
        4,
        &handle,
        (),
    );
    compositor.create_surface(&handle, ()).destroy();

    let status = supervisor.finish()?;
    assert_eq!(status.code(), Some(0));
    Ok(())
}

#[test]
fn termination_signal_reaches_the_command() -> TestResult {
    let scratch = ScratchDir::new("signal")?;
    let supervisor = start_supervisor(
        &scratch.socket_dir(),
        "trap 'exit 42' TERM; echo ready; read line || true; wait",
    )?;
    kill_process(supervisor.pid(), Signal::TERM)?;
    let status = supervisor.wait_without_closing_stdin()?;
    assert_eq!(status.code(), Some(42));
    Ok(())
}
