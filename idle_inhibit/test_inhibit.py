# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
import os
import selectors
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr
from dataclasses import dataclass
from pathlib import Path
from typing import Self
from unittest import mock

from jeepney import (
    DBusAddress,
    HeaderFields,
    Message,
    MessageType,
    new_error,
    new_method_call,
    new_method_return,
)
from jeepney.fds import FileDescriptor
from jeepney.io.blocking import DBusConnection, open_dbus_connection

from idle_inhibit.cli import main as cli_main
from idle_inhibit.dbus_client import (
    _DBUS_ACQUIRE_TIMEOUT_SECS,
    _DBUS_RELEASE_TIMEOUT_SECS,
    APP_NAME,
    INHIBIT_REASON,
    IdleInhibitor,
)

_TEST_IO_TIMEOUT_SECONDS = 5.0
_DBUS_DAEMON_ADDRESS = DBusAddress(
    "/org/freedesktop/DBus",
    bus_name="org.freedesktop.DBus",
    interface="org.freedesktop.DBus",
)


@dataclass(frozen=True, slots=True)
class _RecordedCall:
    path: str | int | None
    destination: str | int | None
    interface: str | int | None
    member: str | int | None
    signature: str | int | None
    body: tuple[object, ...]


class _FakeDBusConnection:
    def __init__(
        self,
        handler: Callable[[Message], Message],
    ) -> None:
        self._handler = handler
        self.calls: list[_RecordedCall] = []
        self.timeouts: list[float | None] = []
        self.closed = False

    def send_and_get_reply(
        self, message: Message, *, timeout: float | None = None
    ) -> Message:
        self.timeouts.append(timeout)
        fields = message.header.fields
        self.calls.append(
            _RecordedCall(
                path=fields.get(HeaderFields.path),
                destination=fields.get(HeaderFields.destination),
                interface=fields.get(HeaderFields.interface),
                member=fields.get(HeaderFields.member),
                signature=fields.get(HeaderFields.signature),
                body=message.body,
            )
        )
        return self._handler(message)

    def close(self) -> None:
        self.closed = True


class _LocalDBusService:
    def __init__(
        self,
        bus_address: str,
        *,
        screensaver_path: str = "/org/freedesktop/ScreenSaver",
    ) -> None:
        self._bus_address = bus_address
        self._screensaver_path = screensaver_path
        self._thread: threading.Thread | None = None
        self._stop_read_fd = -1
        self._stop_write_fd = -1
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self.screensaver_inhibits: list[tuple[str, tuple[object, ...]]] = []
        self.screensaver_uninhibits: list[tuple[str, tuple[object, ...]]] = []
        self.login1_inhibits: list[tuple[object, ...]] = []
        self.login1_read_fds: list[int] = []
        self.screensaver_acquired = threading.Event()
        self.screensaver_released = threading.Event()
        self.login1_acquired = threading.Event()
        self._next_cookie = 77

    def __enter__(self) -> Self:
        self._stop_read_fd, self._stop_write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        if not self._ready.wait(_TEST_IO_TIMEOUT_SECONDS):
            self._close_resources()
            raise RuntimeError("timed out starting local D-Bus service")
        if self._error is not None:
            self._close_resources()
            raise self._error
        return self

    def _close_resources(self) -> None:
        if self._stop_write_fd >= 0:
            try:
                os.write(self._stop_write_fd, b"x")
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=_TEST_IO_TIMEOUT_SECONDS)
            self._thread = None
        if self._stop_write_fd >= 0:
            os.close(self._stop_write_fd)
            self._stop_write_fd = -1
        if self._stop_read_fd >= 0:
            os.close(self._stop_read_fd)
            self._stop_read_fd = -1
        for fd in self.login1_read_fds:
            os.close(fd)
        self.login1_read_fds.clear()

    def __exit__(self, *_: object) -> None:
        self._close_resources()

    def _serve(self) -> None:
        conn: DBusConnection | None = None
        try:
            conn = open_dbus_connection(bus=self._bus_address, enable_fds=True)
            for bus_name in ("org.freedesktop.ScreenSaver", "org.freedesktop.login1"):
                reply = conn.send_and_get_reply(
                    new_method_call(
                        _DBUS_DAEMON_ADDRESS,
                        "RequestName",
                        "su",
                        (bus_name, 0),
                    ),
                    timeout=_TEST_IO_TIMEOUT_SECONDS,
                )
                if reply.header.message_type is MessageType.error:
                    raise RuntimeError(f"RequestName({bus_name}) failed: {reply.body}")
            while True:
                try:
                    msg = conn.receive(timeout=0)
                except TimeoutError:
                    break
                if msg.header.message_type is MessageType.method_call:
                    self._handle_call(conn, msg)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            self._error = exc
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            self._ready.set()
            return

        self._ready.set()
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(self._stop_read_fd, selectors.EVENT_READ, data="stop")
                sel.register(conn.sock, selectors.EVENT_READ, data="dbus")
                while True:
                    for key, _mask in sel.select():
                        if key.data == "stop":
                            return
                        if key.data == "dbus":
                            while True:
                                try:
                                    msg = conn.receive(timeout=0)
                                except TimeoutError:
                                    break
                                except OSError:
                                    return
                                if msg.header.message_type is MessageType.method_call:
                                    self._handle_call(conn, msg)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle_call(self, conn: DBusConnection, msg: Message) -> None:
        fields = msg.header.fields
        path = fields.get(HeaderFields.path)
        interface = fields.get(HeaderFields.interface)
        member = fields.get(HeaderFields.member)

        if interface == "org.freedesktop.ScreenSaver" and isinstance(path, str):
            if path != self._screensaver_path:
                conn.send(
                    new_error(
                        msg,
                        "org.freedesktop.DBus.Error.UnknownObject",
                        "s",
                        (f"unknown path {path}",),
                    )
                )
                return
            if member == "Inhibit":
                cookie = self._next_cookie
                self._next_cookie += 1
                self.screensaver_inhibits.append((path, msg.body))
                conn.send(new_method_return(msg, "u", (cookie,)))
                self.screensaver_acquired.set()
                return
            if member == "UnInhibit":
                self.screensaver_uninhibits.append((path, msg.body))
                conn.send(new_method_return(msg))
                self.screensaver_released.set()
                return

        if (
            interface == "org.freedesktop.login1.Manager"
            and path == "/org/freedesktop/login1"
            and member == "Inhibit"
        ):
            read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
            self.login1_read_fds.append(read_fd)
            self.login1_inhibits.append(msg.body)
            try:
                conn.send(new_method_return(msg, "h", (write_fd,)))
            finally:
                os.close(write_fd)
            self.login1_acquired.set()
            return

        conn.send(
            new_error(
                msg,
                "org.freedesktop.DBus.Error.UnknownMethod",
                "s",
                (f"unhandled {interface}.{member} on {path}",),
            )
        )


def _start_dbus_daemon(tmp_dir: Path) -> tuple[subprocess.Popen[str], str]:
    dbus_daemon = shutil.which("dbus-daemon")
    if dbus_daemon is None:
        raise RuntimeError("dbus-daemon is required on PATH for D-Bus tests")
    sock_path = tmp_dir / "bus.sock"
    config_path = tmp_dir / "bus.conf"
    config_path.write_text(
        '<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"\n'
        ' "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">\n'
        "<busconfig>\n"
        "  <type>session</type>\n"
        f"  <listen>unix:path={sock_path}</listen>\n"
        "  <auth>EXTERNAL</auth>\n"
        '  <policy context="default">\n'
        '    <allow send_destination="*" eavesdrop="true"/>\n'
        '    <allow eavesdrop="true"/>\n'
        '    <allow own="*"/>\n'
        "  </policy>\n"
        "</busconfig>\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [
            dbus_daemon,
            f"--config-file={config_path}",
            "--nofork",
            "--nopidfile",
            "--print-address=1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    address = proc.stdout.readline().strip()
    if not address:
        assert proc.stderr is not None
        err = proc.stderr.read()
        _stop_process(proc)
        raise RuntimeError(f"dbus-daemon failed to print address: {err}")
    return proc, address


def _stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=_TEST_IO_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()


def _wait_for_fd_eof(fd: int) -> bool:
    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_READ)
        ready = sel.select(timeout=_TEST_IO_TIMEOUT_SECONDS)
        if not ready:
            return False
        return os.read(fd, 16) == b""


def _subprocess_env() -> dict[str, str]:
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing}" if existing else repo_root
    return env


class IdleInhibitorUnitTests(unittest.TestCase):
    def test_acquires_and_releases_both_dbus_inhibitors(self) -> None:
        read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        login_fd = FileDescriptor(write_fd)

        def _session_handler(msg: Message) -> Message:
            if msg.header.fields.get(HeaderFields.member) == "Inhibit":
                return new_method_return(msg, "u", (12345,))
            return new_method_return(msg)

        def _system_handler(msg: Message) -> Message:
            return new_method_return(msg, "h", (login_fd,))

        session_conn = _FakeDBusConnection(_session_handler)
        system_conn = _FakeDBusConnection(_system_handler)
        opened: list[tuple[str, bool]] = []

        def _fake_open(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del auth_timeout
            opened.append((bus, enable_fds))
            return session_conn if bus == "SESSION" else system_conn

        stderr_buf = io.StringIO()
        try:
            with (
                mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _fake_open),
                redirect_stderr(stderr_buf),
            ):
                with IdleInhibitor() as inhibitor:
                    self.assertEqual(opened, [("SESSION", False), ("SYSTEM", True)])
                    self.assertEqual(
                        session_conn.calls,
                        [
                            _RecordedCall(
                                path="/org/freedesktop/ScreenSaver",
                                destination="org.freedesktop.ScreenSaver",
                                interface="org.freedesktop.ScreenSaver",
                                member="Inhibit",
                                signature="ss",
                                body=(APP_NAME, INHIBIT_REASON),
                            )
                        ],
                    )
                    self.assertEqual(
                        system_conn.calls,
                        [
                            _RecordedCall(
                                path="/org/freedesktop/login1",
                                destination="org.freedesktop.login1",
                                interface="org.freedesktop.login1.Manager",
                                member="Inhibit",
                                signature="ssss",
                                body=("idle", APP_NAME, INHIBIT_REASON, "block"),
                            )
                        ],
                    )
                    self.assertFalse(session_conn.closed)
                    self.assertFalse(system_conn.closed)
                    with self.assertRaises(BlockingIOError):
                        os.read(read_fd, 1)

                self.assertEqual(
                    session_conn.calls[-1],
                    _RecordedCall(
                        path="/org/freedesktop/ScreenSaver",
                        destination="org.freedesktop.ScreenSaver",
                        interface="org.freedesktop.ScreenSaver",
                        member="UnInhibit",
                        signature="u",
                        body=(12345,),
                    ),
                )
                self.assertEqual(
                    session_conn.timeouts,
                    [_DBUS_ACQUIRE_TIMEOUT_SECS, _DBUS_RELEASE_TIMEOUT_SECS],
                )
                self.assertEqual(system_conn.timeouts, [_DBUS_ACQUIRE_TIMEOUT_SECS])
                self.assertTrue(session_conn.closed)
                self.assertTrue(system_conn.closed)
                self.assertEqual(os.read(read_fd, 1), b"")

                inhibitor.release()
                self.assertEqual(len(session_conn.calls), 2)
        finally:
            os.close(read_fd)
            login_fd.close()

        self.assertEqual(stderr_buf.getvalue(), "")

    def test_screensaver_falls_back_to_legacy_path(self) -> None:
        for fallback_error in (
            "org.freedesktop.DBus.Error.UnknownObject",
            "org.freedesktop.DBus.Error.UnknownMethod",
            "org.freedesktop.DBus.Error.UnknownInterface",
        ):
            with self.subTest(error=fallback_error):

                def _session_handler(
                    msg: Message, err_name: str = fallback_error
                ) -> Message:
                    path = msg.header.fields.get(HeaderFields.path)
                    member = msg.header.fields.get(HeaderFields.member)
                    if path == "/org/freedesktop/ScreenSaver":
                        return new_error(msg, err_name, "s", ("not found",))
                    if member == "Inhibit":
                        return new_method_return(msg, "u", (99,))
                    return new_method_return(msg)

                session_conn = _FakeDBusConnection(_session_handler)

                def _fake_open(
                    bus: str = "SESSION",
                    enable_fds: bool = False,
                    auth_timeout: float = 1.0,
                    conn: _FakeDBusConnection = session_conn,
                ) -> _FakeDBusConnection:
                    del enable_fds, auth_timeout
                    if bus == "SESSION":
                        return conn
                    raise FileNotFoundError("no system bus")

                stderr_buf = io.StringIO()
                with (
                    mock.patch(
                        "idle_inhibit.dbus_client.open_dbus_connection", _fake_open
                    ),
                    redirect_stderr(stderr_buf),
                ):
                    with IdleInhibitor():
                        self.assertEqual(
                            [call.path for call in session_conn.calls],
                            ["/org/freedesktop/ScreenSaver", "/ScreenSaver"],
                        )
                    self.assertEqual(
                        session_conn.calls[-1],
                        _RecordedCall(
                            path="/ScreenSaver",
                            destination="org.freedesktop.ScreenSaver",
                            interface="org.freedesktop.ScreenSaver",
                            member="UnInhibit",
                            signature="u",
                            body=(99,),
                        ),
                    )
                    self.assertTrue(session_conn.closed)
                self.assertEqual(stderr_buf.getvalue(), "")

    def test_degrades_silently_when_buses_unavailable_and_logs_unexpected_errors(
        self,
    ) -> None:
        def _missing_buses(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            if bus == "SESSION":
                raise KeyError("DBUS_SESSION_BUS_ADDRESS")
            raise ConnectionRefusedError("no system bus")

        quiet_err = io.StringIO()
        with (
            mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _missing_buses),
            redirect_stderr(quiet_err),
            IdleInhibitor(),
        ):
            pass
        self.assertEqual(quiet_err.getvalue(), "")

        verbose_err = io.StringIO()
        with (
            mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _missing_buses),
            redirect_stderr(verbose_err),
            IdleInhibitor(verbose=True),
        ):
            pass
        self.assertIn("session D-Bus unavailable", verbose_err.getvalue())
        self.assertIn("system D-Bus unavailable", verbose_err.getvalue())

        denied_conn = _FakeDBusConnection(
            lambda msg: new_error(
                msg, "org.freedesktop.DBus.Error.AccessDenied", "s", ("denied",)
            )
        )
        read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        login_fd = FileDescriptor(write_fd)
        system_conn = _FakeDBusConnection(
            lambda msg: new_method_return(msg, "h", (login_fd,))
        )

        def _partial_open(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            return denied_conn if bus == "SESSION" else system_conn

        partial_err = io.StringIO()
        try:
            with (
                mock.patch(
                    "idle_inhibit.dbus_client.open_dbus_connection", _partial_open
                ),
                redirect_stderr(partial_err),
            ):
                with IdleInhibitor():
                    self.assertEqual(len(denied_conn.calls), 1)
                    self.assertTrue(denied_conn.closed)
                    self.assertFalse(system_conn.closed)
                self.assertTrue(system_conn.closed)
                self.assertEqual(os.read(read_fd, 1), b"")
        finally:
            os.close(read_fd)
            login_fd.close()

        self.assertIn("AccessDenied", partial_err.getvalue())

    def test_malformed_replies_close_connections_and_extra_fds(self) -> None:
        bad_session = _FakeDBusConnection(
            lambda msg: new_method_return(msg, "b", (True,))
        )
        r1, w1 = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        r2, w2 = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        fd1 = FileDescriptor(w1)
        fd2 = FileDescriptor(w2)
        bad_system = _FakeDBusConnection(
            lambda msg: new_method_return(msg, "hh", (fd1, fd2))
        )

        def _fake_open(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            return bad_session if bus == "SESSION" else bad_system

        stderr_buf = io.StringIO()
        try:
            with (
                mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _fake_open),
                redirect_stderr(stderr_buf),
                IdleInhibitor(),
            ):
                self.assertTrue(bad_session.closed)
                self.assertTrue(bad_system.closed)
                self.assertEqual(os.read(r1, 1), b"")
                self.assertEqual(os.read(r2, 1), b"")
        finally:
            os.close(r1)
            os.close(r2)
            fd1.close()
            fd2.close()

        self.assertIn("unexpected ScreenSaver.Inhibit reply", stderr_buf.getvalue())
        self.assertIn("unexpected login1.Manager.Inhibit reply", stderr_buf.getvalue())

    def test_service_unknown_and_name_has_no_owner_degrade_silently(self) -> None:
        for err_name in (
            "org.freedesktop.DBus.Error.ServiceUnknown",
            "org.freedesktop.DBus.Error.NameHasNoOwner",
        ):
            with self.subTest(error=err_name):

                def _error_handler(msg: Message, name: str = err_name) -> Message:
                    return new_error(msg, name, "s", ("missing",))

                session_conn = _FakeDBusConnection(_error_handler)
                system_conn = _FakeDBusConnection(_error_handler)

                def _fake_open(
                    bus: str = "SESSION",
                    enable_fds: bool = False,
                    auth_timeout: float = 1.0,
                    s_conn: _FakeDBusConnection = session_conn,
                    sys_conn: _FakeDBusConnection = system_conn,
                ) -> _FakeDBusConnection:
                    del enable_fds, auth_timeout
                    return s_conn if bus == "SESSION" else sys_conn

                quiet_err = io.StringIO()
                with (
                    mock.patch(
                        "idle_inhibit.dbus_client.open_dbus_connection", _fake_open
                    ),
                    redirect_stderr(quiet_err),
                    IdleInhibitor(),
                ):
                    pass
                self.assertEqual(quiet_err.getvalue(), "")
                self.assertTrue(session_conn.closed)
                self.assertTrue(system_conn.closed)
                self.assertEqual(len(session_conn.calls), 1)
                self.assertEqual(len(system_conn.calls), 1)

    def test_key_error_during_method_call_is_logged_not_swallowed(self) -> None:
        def _raise_key_error(_msg: Message) -> Message:
            raise KeyError("unexpected_field")

        session_conn = _FakeDBusConnection(_raise_key_error)
        system_conn = _FakeDBusConnection(_raise_key_error)

        def _fake_open(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            return session_conn if bus == "SESSION" else system_conn

        stderr_buf = io.StringIO()
        with (
            mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _fake_open),
            redirect_stderr(stderr_buf),
            IdleInhibitor(),
        ):
            pass
        self.assertTrue(session_conn.closed)
        self.assertTrue(system_conn.closed)
        self.assertIn(
            "org.freedesktop.ScreenSaver inhibit failed", stderr_buf.getvalue()
        )
        self.assertIn("org.freedesktop.login1 inhibit failed", stderr_buf.getvalue())
        self.assertIn("unexpected_field", stderr_buf.getvalue())

        def _fail_uninhibit(msg: Message) -> Message:
            if msg.header.fields.get(HeaderFields.member) == "Inhibit":
                return new_method_return(msg, "u", (7,))
            raise KeyError("release_field")

        release_session = _FakeDBusConnection(_fail_uninhibit)

        def _open_release(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            if bus == "SESSION":
                return release_session
            raise FileNotFoundError("no system bus")

        release_err = io.StringIO()
        with (
            mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _open_release),
            redirect_stderr(release_err),
            IdleInhibitor(),
        ):
            pass
        self.assertTrue(release_session.closed)
        self.assertIn(
            "failed to release org.freedesktop.ScreenSaver", release_err.getvalue()
        )
        self.assertIn("release_field", release_err.getvalue())

    def test_enter_exception_safety_releases_screensaver_on_unexpected_login1_error(
        self,
    ) -> None:
        def _session_handler(msg: Message) -> Message:
            if msg.header.fields.get(HeaderFields.member) == "Inhibit":
                return new_method_return(msg, "u", (42,))
            return new_method_return(msg)

        session_conn = _FakeDBusConnection(_session_handler)

        def _fake_open(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            if bus == "SESSION":
                return session_conn
            raise struct.error("malformed packet")

        with (
            mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _fake_open),
            self.assertRaises(struct.error),
            IdleInhibitor(),
        ):
            self.fail("should not enter body when login1 raises unexpected error")

        self.assertEqual(
            [call.member for call in session_conn.calls], ["Inhibit", "UnInhibit"]
        )
        self.assertEqual(session_conn.calls[1].body, (42,))
        self.assertTrue(session_conn.closed)

    def test_release_closes_login1_before_screensaver_even_when_uninhibit_fails(
        self,
    ) -> None:
        read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        login_fd = FileDescriptor(write_fd)
        login1_closed_before_uninhibit = False

        def _session_handler(msg: Message) -> Message:
            nonlocal login1_closed_before_uninhibit
            if msg.header.fields.get(HeaderFields.member) == "Inhibit":
                return new_method_return(msg, "u", (55,))
            login1_closed_before_uninhibit = os.read(read_fd, 1) == b""
            raise TimeoutError("screensaver wedged")

        session_conn = _FakeDBusConnection(_session_handler)
        system_conn = _FakeDBusConnection(
            lambda msg: new_method_return(msg, "h", (login_fd,))
        )

        def _fake_open(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            return session_conn if bus == "SESSION" else system_conn

        stderr_buf = io.StringIO()
        try:
            with (
                mock.patch("idle_inhibit.dbus_client.open_dbus_connection", _fake_open),
                redirect_stderr(stderr_buf),
            ):
                with IdleInhibitor():
                    pass
                self.assertTrue(login1_closed_before_uninhibit)
                self.assertTrue(system_conn.closed)
                self.assertTrue(session_conn.closed)
                self.assertEqual(
                    session_conn.timeouts,
                    [_DBUS_ACQUIRE_TIMEOUT_SECS, _DBUS_RELEASE_TIMEOUT_SECS],
                )
        finally:
            os.close(read_fd)
            login_fd.close()

        self.assertIn("screensaver wedged", stderr_buf.getvalue())

    def test_signal_during_dbus_acquire_aborts_before_popen_and_releases(self) -> None:
        def _session_handler(msg: Message) -> Message:
            if msg.header.fields.get(HeaderFields.member) == "Inhibit":
                return new_method_return(msg, "u", (88,))
            return new_method_return(msg)

        session_conn = _FakeDBusConnection(_session_handler)

        def _open_with_sigterm(
            bus: str = "SESSION",
            enable_fds: bool = False,
            auth_timeout: float = 1.0,
        ) -> _FakeDBusConnection:
            del enable_fds, auth_timeout
            if bus == "SESSION":
                return session_conn
            os.kill(os.getpid(), signal.SIGTERM)
            raise FileNotFoundError("no system bus")

        with (
            mock.patch(
                "idle_inhibit.dbus_client.open_dbus_connection", _open_with_sigterm
            ),
            mock.patch("idle_inhibit.cli.subprocess.Popen") as mock_popen,
        ):
            rc = cli_main(["--", sys.executable, "-c", "raise SystemExit(0)"])

        self.assertEqual(rc, 128 + int(signal.SIGTERM))
        mock_popen.assert_not_called()
        self.assertEqual(
            [call.member for call in session_conn.calls], ["Inhibit", "UnInhibit"]
        )
        self.assertEqual(session_conn.calls[1].body, (88,))
        self.assertTrue(session_conn.closed)


class RealDBusAndCliTests(unittest.TestCase):
    def test_real_dbus_session_and_login1_fd_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            daemon, address = _start_dbus_daemon(Path(tmp))
            try:
                with (
                    _LocalDBusService(address, screensaver_path="/ScreenSaver") as svc,
                    mock.patch.dict(
                        os.environ,
                        {
                            "DBUS_SESSION_BUS_ADDRESS": address,
                            "DBUS_SYSTEM_BUS_ADDRESS": address,
                        },
                    ),
                ):
                    with IdleInhibitor():
                        self.assertTrue(
                            svc.screensaver_acquired.wait(_TEST_IO_TIMEOUT_SECONDS)
                        )
                        self.assertTrue(
                            svc.login1_acquired.wait(_TEST_IO_TIMEOUT_SECONDS)
                        )
                        self.assertEqual(
                            svc.screensaver_inhibits,
                            [("/ScreenSaver", (APP_NAME, INHIBIT_REASON))],
                        )
                        self.assertEqual(
                            svc.login1_inhibits,
                            [("idle", APP_NAME, INHIBIT_REASON, "block")],
                        )
                        self.assertEqual(len(svc.login1_read_fds), 1)
                        with self.assertRaises(BlockingIOError):
                            os.read(svc.login1_read_fds[0], 1)

                    self.assertTrue(
                        svc.screensaver_released.wait(_TEST_IO_TIMEOUT_SECONDS)
                    )
                    self.assertEqual(
                        svc.screensaver_uninhibits, [("/ScreenSaver", (77,))]
                    )
                    self.assertTrue(_wait_for_fd_eof(svc.login1_read_fds[0]))
            finally:
                _stop_process(daemon)

    def test_cli_vm_dir_exits_and_releases_on_dir_deletion_and_sigterm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            daemon, address = _start_dbus_daemon(root)
            try:
                env = _subprocess_env()
                env["DBUS_SESSION_BUS_ADDRESS"] = address
                env["DBUS_SYSTEM_BUS_ADDRESS"] = address

                for trigger in ("delete", "sigterm", "rename_parent"):
                    with self.subTest(trigger=trigger):
                        if trigger == "rename_parent":
                            parent_dir = root / "parent-orig"
                            vm_dir = parent_dir / "vm"
                            vm_dir.mkdir(parents=True)
                        else:
                            parent_dir = root
                            vm_dir = root / f"vm-{trigger}"
                            vm_dir.mkdir()
                        with _LocalDBusService(address) as svc:
                            proc = subprocess.Popen(
                                [
                                    sys.executable,
                                    "-m",
                                    "idle_inhibit.cli",
                                    "--vm-dir",
                                    str(vm_dir),
                                ],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                                env=env,
                            )
                            try:
                                self.assertTrue(
                                    svc.screensaver_acquired.wait(
                                        _TEST_IO_TIMEOUT_SECONDS
                                    )
                                )
                                self.assertTrue(
                                    svc.login1_acquired.wait(_TEST_IO_TIMEOUT_SECONDS)
                                )
                                self.assertIsNone(proc.poll())
                                if trigger == "delete":
                                    shutil.rmtree(vm_dir)
                                elif trigger == "rename_parent":
                                    parent_dir.rename(root / "parent-renamed")
                                else:
                                    proc.send_signal(signal.SIGTERM)
                                rc = proc.wait(timeout=_TEST_IO_TIMEOUT_SECONDS)
                                self.assertEqual(rc, 0)
                                self.assertTrue(
                                    svc.screensaver_released.wait(
                                        _TEST_IO_TIMEOUT_SECONDS
                                    )
                                )
                                self.assertTrue(
                                    _wait_for_fd_eof(svc.login1_read_fds[0])
                                )
                            finally:
                                _stop_process(proc)

                missing_res = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "idle_inhibit.cli",
                        "--vm-dir",
                        str(root / "already-gone"),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=_TEST_IO_TIMEOUT_SECONDS,
                    check=False,
                )
                self.assertEqual(missing_res.returncode, 0, missing_res.stderr)
            finally:
                _stop_process(daemon)

    def test_cli_wrapped_command_exit_code_args_and_signal_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            daemon, address = _start_dbus_daemon(root)
            try:
                env = _subprocess_env()
                env["DBUS_SESSION_BUS_ADDRESS"] = address
                env["DBUS_SYSTEM_BUS_ADDRESS"] = address

                with _LocalDBusService(address) as svc:
                    res = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "idle_inhibit.cli",
                            "--",
                            sys.executable,
                            "-c",
                            "import sys; print('|'.join(sys.argv[1:])); raise SystemExit(42)",
                            "--",
                            "--flag",
                            "value",
                        ],
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=_TEST_IO_TIMEOUT_SECONDS,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 42, res.stderr)
                    self.assertEqual(res.stdout.strip(), "--|--flag|value")
                    self.assertTrue(
                        svc.screensaver_released.wait(_TEST_IO_TIMEOUT_SECONDS)
                    )
                    self.assertTrue(_wait_for_fd_eof(svc.login1_read_fds[0]))

                for forwarded_sig in (signal.SIGTERM, signal.SIGINT):
                    with (
                        self.subTest(sig=forwarded_sig.name),
                        _LocalDBusService(address) as svc,
                    ):
                        child_code = (
                            "import signal\n"
                            "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
                            "print('READY', flush=True)\n"
                            "signal.pause()\n"
                        )
                        wrapper_code = (
                            "import os, signal, sys\n"
                            "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
                            "os.execv(sys.executable, [sys.executable, '-m', 'idle_inhibit.cli', '--', *sys.argv[1:]])\n"
                        )
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-c",
                                wrapper_code,
                                sys.executable,
                                "-c",
                                child_code,
                            ],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            env=env,
                        )
                        try:
                            assert proc.stdout is not None
                            self.assertEqual(proc.stdout.readline().strip(), "READY")
                            self.assertTrue(
                                svc.screensaver_acquired.wait(_TEST_IO_TIMEOUT_SECONDS)
                            )
                            self.assertTrue(
                                svc.login1_acquired.wait(_TEST_IO_TIMEOUT_SECONDS)
                            )
                            proc.send_signal(forwarded_sig)
                            rc = proc.wait(timeout=_TEST_IO_TIMEOUT_SECONDS)
                            self.assertEqual(rc, 128 + int(forwarded_sig))
                            self.assertTrue(
                                svc.screensaver_released.wait(_TEST_IO_TIMEOUT_SECONDS)
                            )
                            self.assertTrue(_wait_for_fd_eof(svc.login1_read_fds[0]))
                        finally:
                            _stop_process(proc)

                sigign_res = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import os, signal, subprocess, sys\n"
                            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                            "res = subprocess.run([\n"
                            "    sys.executable, '-m', 'idle_inhibit.cli', '--',\n"
                            "    sys.executable, '-c',\n"
                            "    'import signal; print(signal.getsignal(signal.SIGINT) is signal.SIG_IGN)',\n"
                            "], capture_output=True, text=True, check=True)\n"
                            "print(res.stdout.strip())\n"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=_TEST_IO_TIMEOUT_SECONDS,
                    check=False,
                )
                self.assertEqual(sigign_res.returncode, 0, sigign_res.stderr)
                self.assertEqual(sigign_res.stdout.strip(), "True")

                missing_cmd = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "idle_inhibit.cli",
                        "--",
                        str(root / "no-such-binary"),
                    ],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=_TEST_IO_TIMEOUT_SECONDS,
                    check=False,
                )
                self.assertEqual(missing_cmd.returncode, 127)
            finally:
                _stop_process(daemon)

    def test_cli_rejects_invalid_mode_combinations(self) -> None:
        for bad_argv in (
            [],
            ["--"],
            ["--vm-dir", "/tmp/vm", "--", "true"],
        ):
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf), self.assertRaises(SystemExit) as ctx:
                cli_main(bad_argv)
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
