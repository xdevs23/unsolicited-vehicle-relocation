# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
import os
import selectors
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from vm_lifecycle.inotify import (
    IN_CREATE,
    IN_MOVE_SELF,
    IN_MOVED_TO,
    InotifyEvent,
    InotifyWatcher,
)
from vm_lifecycle.vm_dir import (
    VM_PARENT_WATCH_MASK,
    VmDirWatch,
    is_vm_dir_gone,
    open_vm_dir_watch,
)

from gamepad import linux_uapi as uapi
from gamepad.evdev import build_resync_events, filter_raw_events
from gamepad.guest import VirtualGamepad, run_guest_bridge
from gamepad.host import accept_authenticated_client, serve_session
from gamepad.linux_uapi import AbsInfo, EvdevDevice
from gamepad.protocol import (
    FRAME_HEADER,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    TOKEN_LENGTH,
    AbsAxisSpec,
    BridgeMessage,
    DeviceAddMessage,
    DeviceRemoveMessage,
    DeviceSpec,
    EventMessage,
    HelloMessage,
    InputEvent,
    MessageType,
    ProtocolError,
    create_token_file,
    decode_frame,
    decode_hello_frame,
    is_allowed_event,
    is_gamepad_device,
    pack_message,
    read_token_file,
    recv_message,
    send_message,
)

# https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input-event-codes.h (checked 2026-12-13)
_KEY_ENTER = 28
_KEY_A = 30
_EV_REL = 0x02
_EV_MSC = 0x04
_REL_X = 0x00
_MSC_SCAN = 0x04
_BTN_LEFT = 0x110

_CLIENT_IO_LIMIT_SECONDS = 5.0


def _switch_pro_spec(device_id: int = 1) -> DeviceSpec:
    return DeviceSpec(
        device_id=device_id,
        bustype=0x0003,
        vendor=0x057E,
        product=0x2009,
        version=0x8111,
        name="Nintendo Co., Ltd. Pro Controller",
        key_codes=(
            uapi.BTN_SOUTH,
            uapi.BTN_EAST,
            uapi.BTN_NORTH,
            uapi.BTN_WEST,
            uapi.BTN_Z,
            uapi.BTN_TL,
            uapi.BTN_TR,
            uapi.BTN_TL2,
            uapi.BTN_TR2,
            uapi.BTN_SELECT,
            uapi.BTN_START,
            uapi.BTN_MODE,
            uapi.BTN_THUMBL,
            uapi.BTN_THUMBR,
        ),
        abs_axes=(
            AbsAxisSpec(uapi.ABS_X, 0, -32767, 32767, 250, 500, 0),
            AbsAxisSpec(uapi.ABS_Y, 0, -32767, 32767, 250, 500, 0),
            AbsAxisSpec(uapi.ABS_RX, 0, -32767, 32767, 250, 500, 0),
            AbsAxisSpec(uapi.ABS_RY, 0, -32767, 32767, 250, 500, 0),
            AbsAxisSpec(uapi.ABS_HAT0X, 0, -1, 1, 0, 0, 0),
            AbsAxisSpec(uapi.ABS_HAT0Y, 0, -1, 1, 0, 0, 0),
        ),
    )


class _PipeEvdevDevice(EvdevDevice):
    def __init__(
        self,
        read_fd: int,
        pressed_keys: frozenset[int],
        axis_values: dict[int, int],
    ) -> None:
        self.path = Path("/dev/input/event0")
        self._fd = read_fd
        self._pressed_keys = pressed_keys
        self._axis_values = axis_values

    def query_key_state(self) -> frozenset[int]:
        return self._pressed_keys

    def query_abs_state(self, abs_code: int) -> AbsInfo:
        return AbsInfo(self._axis_values.get(abs_code, 0), -32767, 32767, 0, 0, 0)


class UapiAndProtocolTests(unittest.TestCase):
    def test_exact_x86_64_uapi_constants_and_struct_sizes(self) -> None:
        self.assertEqual(uapi.UI_DEV_SETUP, 0x405C5503)
        self.assertEqual(uapi.UI_ABS_SETUP, 0x401C5504)
        self.assertEqual(uapi.EVIOCGID, 0x80084502)
        self.assertEqual(uapi.INPUT_EVENT_STRUCT.size, 24)
        self.assertEqual(uapi.UINPUT_SETUP_STRUCT.size, 92)
        self.assertEqual(uapi.UINPUT_ABS_SETUP_STRUCT.size, 28)

    def test_roundtrip_all_message_types(self) -> None:
        token = bytes(range(TOKEN_LENGTH))
        spec = _switch_pro_spec()
        messages: list[BridgeMessage] = [
            HelloMessage(version=PROTOCOL_VERSION, token=token),
            DeviceAddMessage(spec=spec),
            EventMessage(InputEvent(1, uapi.EV_KEY, uapi.BTN_SOUTH, 1)),
            EventMessage(InputEvent(1, uapi.EV_ABS, uapi.ABS_X, -16384)),
            EventMessage(InputEvent(1, uapi.EV_SYN, uapi.SYN_REPORT, 0)),
            DeviceRemoveMessage(device_id=1),
        ]

        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        with left, right:
            left.settimeout(_CLIENT_IO_LIMIT_SECONDS)
            right.settimeout(_CLIENT_IO_LIMIT_SECONDS)
            for msg in messages:
                send_message(left, msg)
            left.shutdown(socket.SHUT_WR)
            received = []
            while (decoded := recv_message(right)) is not None:
                received.append(decoded)

        self.assertEqual(received, messages)

    def test_capability_filtering_and_tablet_rejection(self) -> None:
        self.assertFalse(
            is_gamepad_device(frozenset({_KEY_A, _KEY_ENTER}), frozenset())
        )
        self.assertFalse(is_gamepad_device(frozenset({_BTN_LEFT}), frozenset()))
        self.assertFalse(
            is_gamepad_device(
                frozenset({uapi.BTN_TOUCH}), frozenset({uapi.ABS_X, uapi.ABS_Y})
            )
        )
        self.assertFalse(
            is_gamepad_device(
                frozenset({uapi.BTN_SOUTH, uapi.BTN_TOUCH}),
                frozenset({uapi.ABS_X, uapi.ABS_Y}),
            )
        )
        self.assertFalse(
            is_gamepad_device(
                frozenset({uapi.BTN_SOUTH, uapi.BTN_TOOL_PEN}),
                frozenset({uapi.ABS_X, uapi.ABS_Y}),
            )
        )
        self.assertFalse(
            is_gamepad_device(frozenset({uapi.BTN_SOUTH}), frozenset({uapi.ABS_X}))
        )
        self.assertTrue(
            is_gamepad_device(
                frozenset({uapi.BTN_SOUTH}), frozenset({uapi.ABS_X, uapi.ABS_Y})
            )
        )

        self.assertFalse(is_allowed_event(uapi.EV_KEY, _KEY_A))
        self.assertFalse(is_allowed_event(uapi.EV_KEY, _KEY_ENTER))
        self.assertFalse(is_allowed_event(_EV_REL, _REL_X))
        self.assertFalse(is_allowed_event(_EV_MSC, _MSC_SCAN))
        self.assertTrue(is_allowed_event(uapi.EV_KEY, uapi.BTN_TRIGGER_HAPPY1))
        self.assertTrue(is_allowed_event(uapi.EV_KEY, uapi.BTN_TRIGGER_HAPPY4))
        self.assertTrue(is_allowed_event(uapi.EV_ABS, uapi.ABS_GAS))
        self.assertTrue(is_allowed_event(uapi.EV_ABS, uapi.ABS_BRAKE))
        self.assertTrue(is_allowed_event(uapi.EV_ABS, uapi.ABS_HAT3Y))
        self.assertTrue(is_allowed_event(uapi.EV_SYN, uapi.SYN_REPORT))

        with self.assertRaises(ProtocolError):
            pack_message(EventMessage(InputEvent(1, uapi.EV_KEY, _KEY_A, 1)))
        with self.assertRaises(ProtocolError):
            pack_message(EventMessage(InputEvent(1, _EV_REL, _REL_X, 5)))
        with self.assertRaises(ProtocolError):
            decode_frame(
                int(MessageType.EVENT),
                struct.pack("!IHHi", 1, uapi.EV_KEY, _KEY_ENTER, 1),
            )
        with self.assertRaises(ProtocolError):
            decode_frame(99, b"")

    def test_rejects_malformed_truncated_and_duplicate_device_add(self) -> None:
        valid_frame = pack_message(DeviceAddMessage(_switch_pro_spec()))
        valid_payload = valid_frame[FRAME_HEADER.size :]

        for cut in (0, 5, 13, 20, len(valid_payload) - 1):
            with self.assertRaises(ProtocolError):
                decode_frame(int(MessageType.DEVICE_ADD), valid_payload[:cut])

        with self.assertRaises(ProtocolError):
            decode_frame(int(MessageType.DEVICE_ADD), valid_payload + b"\x00")

        bad_utf8 = (
            struct.pack("!IHHHHB", 1, 3, 1, 2, 1, 2)
            + b"\xff\xfe"
            + struct.pack("!HH", 0, 0)
        )
        with self.assertRaises(ProtocolError):
            decode_frame(int(MessageType.DEVICE_ADD), bad_utf8)

        dup_keys_spec = DeviceSpec(
            device_id=1,
            bustype=3,
            vendor=1,
            product=2,
            version=1,
            name="DupKeys",
            key_codes=(uapi.BTN_SOUTH, uapi.BTN_SOUTH),
            abs_axes=(
                AbsAxisSpec(uapi.ABS_X, 0, -1, 1, 0, 0, 0),
                AbsAxisSpec(uapi.ABS_Y, 0, -1, 1, 0, 0, 0),
            ),
        )
        with self.assertRaises(ProtocolError):
            pack_message(DeviceAddMessage(dup_keys_spec))

        dup_keys_wire = (
            struct.pack("!IHHHHB", 1, 3, 1, 2, 1, 1)
            + b"X"
            + struct.pack("!HHH", 2, uapi.BTN_SOUTH, uapi.BTN_SOUTH)
            + struct.pack("!H", 2)
            + struct.pack("!Hiiiiii", uapi.ABS_X, 0, -1, 1, 0, 0, 0)
            + struct.pack("!Hiiiiii", uapi.ABS_Y, 0, -1, 1, 0, 0, 0)
        )
        with self.assertRaises(ProtocolError):
            decode_frame(int(MessageType.DEVICE_ADD), dup_keys_wire)

        dup_axes_wire = (
            struct.pack("!IHHHHB", 1, 3, 1, 2, 1, 1)
            + b"X"
            + struct.pack("!HH", 1, uapi.BTN_SOUTH)
            + struct.pack("!H", 3)
            + struct.pack("!Hiiiiii", uapi.ABS_X, 0, -1, 1, 0, 0, 0)
            + struct.pack("!Hiiiiii", uapi.ABS_Y, 0, -1, 1, 0, 0, 0)
            + struct.pack("!Hiiiiii", uapi.ABS_X, 0, -1, 1, 0, 0, 0)
        )
        with self.assertRaises(ProtocolError):
            decode_frame(int(MessageType.DEVICE_ADD), dup_axes_wire)

    def test_rejects_oversized_frame_and_garbage_hello(self) -> None:
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        with left, right:
            left.settimeout(_CLIENT_IO_LIMIT_SECONDS)
            right.settimeout(_CLIENT_IO_LIMIT_SECONDS)
            left.sendall(
                FRAME_HEADER.pack(int(MessageType.DEVICE_ADD), MAX_PAYLOAD_BYTES + 1)
            )
            left.shutdown(socket.SHUT_WR)
            with self.assertRaises(ProtocolError):
                recv_message(right)

        for bad_hello in (
            b"",
            b"short",
            b"\xff" * 36,
            FRAME_HEADER.pack(int(MessageType.DEVICE_REMOVE), 33) + b"\x00" * 33,
            FRAME_HEADER.pack(int(MessageType.HELLO), 4) + b"\x00" * 33,
        ):
            with self.assertRaises(ProtocolError):
                decode_hello_frame(bad_hello)

    def test_filter_raw_events_and_syn_dropped_resync(self) -> None:
        raw = b"".join(
            [
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, _EV_MSC, _MSC_SCAN, 42),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, uapi.EV_KEY, _KEY_A, 1),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, _EV_REL, _REL_X, 12),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, uapi.EV_SYN, uapi.SYN_REPORT, 0),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, uapi.EV_KEY, uapi.BTN_SOUTH, 1),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, uapi.EV_ABS, uapi.ABS_X, 12345),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, uapi.EV_SYN, uapi.SYN_REPORT, 0),
                uapi.INPUT_EVENT_STRUCT.pack(0, 0, uapi.EV_SYN, uapi.SYN_REPORT, 0),
            ]
        )
        events, pending_syn, dropped = filter_raw_events(7, raw, pending_syn=False)
        self.assertFalse(pending_syn)
        self.assertFalse(dropped)
        self.assertEqual(
            events,
            [
                InputEvent(7, uapi.EV_KEY, uapi.BTN_SOUTH, 1),
                InputEvent(7, uapi.EV_ABS, uapi.ABS_X, 12345),
                InputEvent(7, uapi.EV_SYN, uapi.SYN_REPORT, 0),
            ],
        )

        dropped_raw = uapi.INPUT_EVENT_STRUCT.pack(
            0, 0, uapi.EV_SYN, uapi.SYN_DROPPED, 0
        )
        events, pending_syn, dropped = filter_raw_events(
            7, dropped_raw, pending_syn=True
        )
        self.assertEqual(events, [])
        self.assertFalse(pending_syn)
        self.assertTrue(dropped)

        spec = DeviceSpec(
            device_id=7,
            bustype=3,
            vendor=1,
            product=2,
            version=1,
            name="Pad",
            key_codes=(uapi.BTN_SOUTH, uapi.BTN_EAST),
            abs_axes=(
                AbsAxisSpec(uapi.ABS_X, 0, -32767, 32767, 0, 0, 0),
                AbsAxisSpec(uapi.ABS_Y, 0, -32767, 32767, 0, 0, 0),
            ),
        )
        r_fd, w_fd = os.pipe()
        os.close(w_fd)
        fake_dev = _PipeEvdevDevice(
            r_fd,
            pressed_keys=frozenset({uapi.BTN_EAST}),
            axis_values={uapi.ABS_X: -500, uapi.ABS_Y: 1200},
        )
        try:
            resync = build_resync_events(fake_dev, spec)
        finally:
            fake_dev.close()

        self.assertEqual(
            resync,
            [
                InputEvent(7, uapi.EV_KEY, uapi.BTN_SOUTH, 0),
                InputEvent(7, uapi.EV_KEY, uapi.BTN_EAST, 1),
                InputEvent(7, uapi.EV_ABS, uapi.ABS_X, -500),
                InputEvent(7, uapi.EV_ABS, uapi.ABS_Y, 1200),
                InputEvent(7, uapi.EV_SYN, uapi.SYN_REPORT, 0),
            ],
        )

    def test_create_token_file_rejects_existing_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            token_path = root / "gamepad-token"
            token = create_token_file(token_path)
            self.assertEqual(len(token), TOKEN_LENGTH)
            self.assertEqual(read_token_file(token_path), token)
            self.assertEqual(stat.S_IMODE(token_path.stat().st_mode), 0o600)

            with self.assertRaises(FileExistsError):
                create_token_file(token_path)
            self.assertEqual(token_path.read_bytes(), token)

            target = root / "target"
            target.write_bytes(b"keep")
            symlink = root / "token-link"
            symlink.symlink_to(target)
            with self.assertRaises(OSError):
                create_token_file(symlink)
            self.assertEqual(target.read_bytes(), b"keep")

            dangling = root / "dangling-link"
            dangling.symlink_to(root / "missing-target")
            with self.assertRaises(OSError):
                create_token_file(dangling)
            self.assertFalse((root / "missing-target").exists())


class HostAndGuestBridgeTests(unittest.TestCase):
    def test_auth_rejects_bad_clients_and_evicts_pending_flood(self) -> None:
        expected_token = os.urandom(TOKEN_LENGTH)
        wrong_token = bytes(b ^ 0xFF for b in expected_token)

        with tempfile.TemporaryDirectory() as tmp:
            sock_path = Path(tmp) / "bridge.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(os.fspath(sock_path))
            server.listen(16)

            done = threading.Event()
            accepted: list[socket.socket | None] = []

            def _accept() -> None:
                try:
                    accepted.append(
                        accept_authenticated_client(
                            server, expected_token, max_pending=3
                        )
                    )
                finally:
                    done.set()

            thread = threading.Thread(target=_accept)
            thread.start()
            stalled: list[socket.socket] = []
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as bad_client:
                    bad_client.settimeout(_CLIENT_IO_LIMIT_SECONDS)
                    bad_client.connect(os.fspath(sock_path))
                    send_message(
                        bad_client, HelloMessage(PROTOCOL_VERSION, wrong_token)
                    )
                    self.assertEqual(bad_client.recv(1), b"")

                with socket.socket(
                    socket.AF_UNIX, socket.SOCK_STREAM
                ) as garbage_client:
                    garbage_client.settimeout(_CLIENT_IO_LIMIT_SECONDS)
                    garbage_client.connect(os.fspath(sock_path))
                    garbage_client.sendall(b"\xff" * 36)
                    self.assertEqual(garbage_client.recv(1), b"")

                for _ in range(5):
                    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    client.settimeout(_CLIENT_IO_LIMIT_SECONDS)
                    client.connect(os.fspath(sock_path))
                    client.sendall(b"\x01")
                    stalled.append(client)

                self.assertEqual(stalled[0].recv(1), b"")
                self.assertEqual(stalled[1].recv(1), b"")

                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as good_client:
                    good_client.settimeout(_CLIENT_IO_LIMIT_SECONDS)
                    good_client.connect(os.fspath(sock_path))
                    send_message(
                        good_client, HelloMessage(PROTOCOL_VERSION, expected_token)
                    )
                    self.assertTrue(done.wait(_CLIENT_IO_LIMIT_SECONDS))
                    thread.join()
                    self.assertEqual(len(accepted), 1)
                    conn = accepted[0]
                    self.assertIsNotNone(conn)
                    assert conn is not None
                    conn.close()
            finally:
                for sock in stalled:
                    sock.close()
                server.close()

    def test_accept_exits_when_vm_dir_deleted(self) -> None:
        token = os.urandom(TOKEN_LENGTH)
        with tempfile.TemporaryDirectory() as tmp:
            vm_dir = Path(tmp) / "vm"
            vm_dir.mkdir()
            sock_path = Path(tmp) / "bridge.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(os.fspath(sock_path))
            server.listen(4)

            done = threading.Event()
            result: list[socket.socket | None] = []
            with InotifyWatcher() as watcher:
                parent_wd = watcher.add_watch(vm_dir.parent, VM_PARENT_WATCH_MASK)

                def _accept() -> None:
                    try:
                        result.append(
                            accept_authenticated_client(
                                server,
                                token,
                                watcher=watcher,
                                vm_dir_watch=VmDirWatch(wd=parent_wd, path=vm_dir),
                            )
                        )
                    finally:
                        done.set()

                thread = threading.Thread(target=_accept)
                thread.start()
                shutil.rmtree(vm_dir)
                self.assertTrue(done.wait(_CLIENT_IO_LIMIT_SECONDS))
                thread.join()
            server.close()
            self.assertEqual(result, [None])

    def test_parent_dir_move_self_marks_vm_dir_gone(self) -> None:
        watch = VmDirWatch(wd=7, path=Path("/tmp/parent/vm"))
        self.assertTrue(
            is_vm_dir_gone(InotifyEvent(wd=7, mask=IN_MOVE_SELF, name=""), watch)
        )
        self.assertFalse(
            is_vm_dir_gone(InotifyEvent(wd=8, mask=IN_MOVE_SELF, name=""), watch)
        )

        token = os.urandom(TOKEN_LENGTH)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            parent_dir = root / "parent-orig"
            vm_dir = parent_dir / "vm"
            vm_dir.mkdir(parents=True)
            sock_path = root / "bridge.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(os.fspath(sock_path))
            server.listen(4)

            done = threading.Event()
            result: list[socket.socket | None] = []
            with InotifyWatcher() as watcher:
                vm_watch = open_vm_dir_watch(watcher, vm_dir, prog="test")
                self.assertIsNotNone(vm_watch)

                def _accept() -> None:
                    try:
                        result.append(
                            accept_authenticated_client(
                                server,
                                token,
                                watcher=watcher,
                                vm_dir_watch=vm_watch,
                            )
                        )
                    finally:
                        done.set()

                thread = threading.Thread(target=_accept)
                thread.start()
                parent_dir.rename(root / "parent-moved")
                self.assertTrue(done.wait(_CLIENT_IO_LIMIT_SECONDS))
                thread.join()
            server.close()
            self.assertEqual(result, [None])

    def test_serve_session_syn_dropped_emits_resync(self) -> None:
        spec = DeviceSpec(
            device_id=1,
            bustype=3,
            vendor=1,
            product=2,
            version=1,
            name="PipePad",
            key_codes=(uapi.BTN_SOUTH, uapi.BTN_EAST),
            abs_axes=(
                AbsAxisSpec(uapi.ABS_X, 0, -32767, 32767, 0, 0, 0),
                AbsAxisSpec(uapi.ABS_Y, 0, -32767, 32767, 0, 0, 0),
            ),
        )
        r_fd, w_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        fake_dev = _PipeEvdevDevice(
            r_fd,
            pressed_keys=frozenset(),
            axis_values={uapi.ABS_X: 100, uapi.ABS_Y: -200},
        )
        host_sock, guest_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        done = threading.Event()
        with tempfile.TemporaryDirectory() as input_tmp, host_sock, guest_sock:
            guest_sock.settimeout(_CLIENT_IO_LIMIT_SECONDS)
            (Path(input_tmp) / "event0").touch()

            def _serve() -> None:
                try:
                    with mock.patch(
                        "gamepad.host_session.probe_gamepad",
                        return_value=(fake_dev, spec),
                    ):
                        serve_session(host_sock, Path(input_tmp))
                finally:
                    done.set()

            thread = threading.Thread(target=_serve)
            thread.start()
            try:
                self.assertEqual(recv_message(guest_sock), DeviceAddMessage(spec))
                os.write(
                    w_fd,
                    uapi.INPUT_EVENT_STRUCT.pack(
                        0, 0, uapi.EV_SYN, uapi.SYN_DROPPED, 0
                    ),
                )
                resync_received = [recv_message(guest_sock) for _ in range(5)]
                self.assertEqual(
                    resync_received,
                    [
                        EventMessage(InputEvent(1, uapi.EV_KEY, uapi.BTN_SOUTH, 0)),
                        EventMessage(InputEvent(1, uapi.EV_KEY, uapi.BTN_EAST, 0)),
                        EventMessage(InputEvent(1, uapi.EV_ABS, uapi.ABS_X, 100)),
                        EventMessage(InputEvent(1, uapi.EV_ABS, uapi.ABS_Y, -200)),
                        EventMessage(InputEvent(1, uapi.EV_SYN, uapi.SYN_REPORT, 0)),
                    ],
                )
                guest_sock.shutdown(socket.SHUT_RDWR)
                self.assertTrue(done.wait(_CLIENT_IO_LIMIT_SECONDS))
                thread.join()
            finally:
                os.close(w_fd)
                fake_dev.close()

    def test_guest_bridge_continues_after_single_uinput_error_and_short_write(
        self,
    ) -> None:
        token = os.urandom(TOKEN_LENGTH)
        spec_fail = _switch_pro_spec(device_id=1)
        spec_ok = _switch_pro_spec(device_id=2)
        created: list[int] = []
        emitted: list[tuple[int, int, int]] = []
        closed = 0

        class _FlakyGamepad:
            def __init__(
                self, spec: DeviceSpec, uinput_path: Path = Path("/dev/uinput")
            ) -> None:
                del uinput_path
                if spec.device_id == 1:
                    raise OSError("uinput busy")
                created.append(spec.device_id)

            def emit(self, ev_type: int, code: int, value: int) -> None:
                emitted.append((ev_type, code, value))

            def close(self) -> None:
                nonlocal closed
                closed += 1

        host_sock, guest_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        done = threading.Event()
        stderr_buf = io.StringIO()
        with (
            host_sock,
            guest_sock,
            mock.patch("gamepad.guest.VirtualGamepad", _FlakyGamepad),
            redirect_stderr(stderr_buf),
        ):
            host_sock.settimeout(_CLIENT_IO_LIMIT_SECONDS)

            def _guest() -> None:
                try:
                    run_guest_bridge(guest_sock, token)
                finally:
                    done.set()

            thread = threading.Thread(target=_guest)
            thread.start()
            self.assertEqual(
                recv_message(host_sock), HelloMessage(PROTOCOL_VERSION, token)
            )
            send_message(host_sock, DeviceAddMessage(spec_fail))
            send_message(host_sock, DeviceAddMessage(spec_ok))
            send_message(
                host_sock, EventMessage(InputEvent(2, uapi.EV_KEY, uapi.BTN_SOUTH, 1))
            )
            send_message(
                host_sock, EventMessage(InputEvent(2, uapi.EV_SYN, uapi.SYN_REPORT, 0))
            )
            send_message(host_sock, DeviceRemoveMessage(2))
            host_sock.shutdown(socket.SHUT_WR)
            self.assertTrue(done.wait(_CLIENT_IO_LIMIT_SECONDS))
            thread.join()

        self.assertIn("failed to create virtual gamepad", stderr_buf.getvalue())
        self.assertEqual(created, [2])
        self.assertEqual(
            emitted,
            [(uapi.EV_KEY, uapi.BTN_SOUTH, 1), (uapi.EV_SYN, uapi.SYN_REPORT, 0)],
        )
        self.assertEqual(closed, 1)

        with (
            mock.patch("os.open", return_value=99),
            mock.patch("fcntl.ioctl", return_value=0),
            mock.patch("os.close"),
            mock.patch("os.write", return_value=4),
            VirtualGamepad(spec_ok) as pad,
            self.assertRaises(OSError),
        ):
            pad.emit(uapi.EV_KEY, uapi.BTN_SOUTH, 1)

    def test_sigterm_exits_zero_for_host_and_guest(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)

        host_code = (
            "import os, socket, tempfile\n"
            "from pathlib import Path\n"
            "from gamepad.host import accept_authenticated_client\n"
            "from vm_lifecycle.signals import SignalWakeup\n"
            "with tempfile.TemporaryDirectory() as tmp, SignalWakeup() as stop:\n"
            "    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "    s.bind(os.fspath(Path(tmp) / 'h.sock'))\n"
            "    s.listen(1)\n"
            "    print('READY', flush=True)\n"
            "    res = accept_authenticated_client(s, b'a' * 32, stop_signal=stop)\n"
            "    s.close()\n"
            "    raise SystemExit(0 if res is None else 2)\n"
        )
        guest_code = (
            "import socket\n"
            "from gamepad.guest import run_guest_bridge\n"
            "from vm_lifecycle.signals import SignalWakeup\n"
            "host_s, guest_s = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "with host_s, guest_s, SignalWakeup() as stop:\n"
            "    print('READY', flush=True)\n"
            "    run_guest_bridge(guest_s, b'a' * 32, stop_signal=stop)\n"
            "raise SystemExit(0)\n"
        )

        for script in (host_code, guest_code):
            proc = subprocess.Popen(
                [sys.executable, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                assert proc.stdout is not None
                self.assertEqual(proc.stdout.readline().strip(), "READY")
                proc.send_signal(signal.SIGTERM)
                self.assertEqual(proc.wait(timeout=_CLIENT_IO_LIMIT_SECONDS), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_launch_extension_fifo_handoff_and_failure_modes(self) -> None:
        bash = shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        common_sh = scripts_dir / "common.sh"
        template = scripts_dir / "launch-extension.sh"
        raw_script = template.read_text(encoding="utf-8").replace(
            "@commonSh@", str(common_sh)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            project_dir = root / "project"
            vm_dir = root / "vm"
            data_dir = root / "data"
            game_dir = root / "game-files"
            xdg_data_home = root / "xdg-data"
            xdg_cache_home = root / "xdg-cache"
            expected_host_data = xdg_data_home / "unsolicited-vehicle-relocation"
            expected_host_cache = xdg_cache_home / "unsolicited-vehicle-relocation"
            project_dir.mkdir()
            vm_dir.mkdir()
            data_dir.mkdir()
            game_dir.mkdir()

            ext_env = {
                key: value
                for key, value in os.environ.items()
                if key
                not in {
                    "UVR_DATA_DIR",
                    "UVR_STATE_DIR",
                    "UVR_GAME_DIR",
                    "UVR_GAME_EXE",
                    "UVR_INHIBIT_IDLE",
                }
            }
            ext_env["UVR_GAME_DIR"] = str(game_dir)
            ext_env["XDG_DATA_HOME"] = str(xdg_data_home)
            ext_env["XDG_CACHE_HOME"] = str(xdg_cache_home)
            expected_game_output = (
                f"rule\timmutable\t/var/lib/uvr/game\t{game_dir}\n"
                "env\tUVR_GAME_DIR\t/var/lib/uvr/game\n"
                "env\tUVR_GAME_MOUNT_IMMUTABLE\t1\n"
            )
            expected_share_output = (
                expected_game_output
                + f"share\t{expected_host_data}\t/var/lib/uvr/data\trw\t/var/lib/uvr/data\n"
                + "env\tUVR_DATA_DIR\t/var/lib/uvr/data\n"
                + f"share\t{expected_host_cache}\t/var/cache/uvr\trw\t/var/cache/uvr\n"
                + "env\tUVR_STATE_DIR\t/var/cache/uvr\n"
                + "env\tUVR_INHIBIT_IDLE\t0\n"
            )

            stub_inhibit = root / "stub-inhibit.sh"
            stub_inhibit.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'vm_arg=""\n'
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                '    --vm-dir) vm_arg="$2"; shift 2 ;;\n'
                "    *) shift ;;\n"
                "  esac\n"
                "done\n"
                'printf "INHIBIT=%s\\n" "$vm_arg"\n'
                ': > "$vm_arg/idle-inhibit.done"\n',
                encoding="utf-8",
            )
            stub_inhibit.chmod(0o755)

            stub_ok = root / "stub-ok.sh"
            stub_ok.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                "token_file=''\n"
                "port_fd=''\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                '    --create-token-file) token_file="$2"; shift 2 ;;\n'
                '    --port-fd) port_fd="$2"; shift 2 ;;\n'
                "    *) shift ;;\n"
                "  esac\n"
                "done\n"
                "printf '0123456789abcdef0123456789abcdef' > \"$token_file\"\n"
                "printf '4242\\n' >&\"$port_fd\"\n",
                encoding="utf-8",
            )
            stub_ok.chmod(0o755)

            ext_ok = root / "ext-ok.sh"
            ext_ok.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@gamepadHostBin@", str(stub_ok)).replace(
                    "@idleInhibitBin@", str(stub_inhibit)
                ),
                encoding="utf-8",
            )
            ext_ok.chmod(0o755)

            with (
                InotifyWatcher() as vm_watcher,
                selectors.DefaultSelector() as sel,
            ):
                vm_watcher.add_watch(vm_dir, IN_CREATE | IN_MOVED_TO)
                sel.register(vm_watcher, selectors.EVENT_READ)
                res = subprocess.run(
                    [bash, str(ext_ok), str(project_dir), str(vm_dir), str(data_dir)],
                    capture_output=True,
                    text=True,
                    env=ext_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                done_marker = vm_dir / "idle-inhibit.done"
                deadline = time.monotonic() + _CLIENT_IO_LIMIT_SECONDS
                while not done_marker.exists():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not sel.select(timeout=remaining):
                        break
                    vm_watcher.read_events()
                self.assertTrue(done_marker.exists())
            self.assertTrue(expected_host_data.is_dir())
            self.assertTrue(expected_host_cache.is_dir())
            self.assertEqual(
                res.stdout,
                expected_share_output + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )
            self.assertTrue((data_dir / "gamepad-token").is_file())
            self.assertEqual(
                (vm_dir / "idle-inhibit.log").read_text(encoding="utf-8").strip(),
                f"INHIBIT={vm_dir}",
            )
            self.assertEqual(list(vm_dir.glob("gamepad-fifo.*")), [])

            vm_no_inhibit = root / "vm-no-inhibit"
            data_no_inhibit = root / "data-no-inhibit"
            vm_no_inhibit.mkdir()
            data_no_inhibit.mkdir()
            no_inhibit_env = dict(ext_env)
            no_inhibit_env["UVR_INHIBIT_IDLE"] = "0"
            res_no_inhibit = subprocess.run(
                [
                    bash,
                    str(ext_ok),
                    str(project_dir),
                    str(vm_no_inhibit),
                    str(data_no_inhibit),
                ],
                capture_output=True,
                text=True,
                env=no_inhibit_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(res_no_inhibit.returncode, 0, res_no_inhibit.stderr)
            self.assertEqual(
                res_no_inhibit.stdout,
                expected_share_output + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )
            self.assertFalse((vm_no_inhibit / "idle-inhibit.log").exists())

            vm_exe = root / "vm-exe"
            data_exe = root / "data-exe"
            vm_exe.mkdir()
            data_exe.mkdir()
            exe_env = dict(ext_env)
            exe_env["UVR_GAME_EXE"] = "title.exe"
            res_exe = subprocess.run(
                [bash, str(ext_ok), str(project_dir), str(vm_exe), str(data_exe)],
                capture_output=True,
                text=True,
                env=exe_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(res_exe.returncode, 0, res_exe.stderr)
            self.assertEqual(
                res_exe.stdout,
                expected_game_output
                + "env\tUVR_GAME_EXE\ttitle.exe\n"
                + f"share\t{expected_host_data}\t/var/lib/uvr/data\trw\t/var/lib/uvr/data\n"
                + "env\tUVR_DATA_DIR\t/var/lib/uvr/data\n"
                + f"share\t{expected_host_cache}\t/var/cache/uvr\trw\t/var/cache/uvr\n"
                + "env\tUVR_STATE_DIR\t/var/cache/uvr\n"
                + "env\tUVR_INHIBIT_IDLE\t0\n"
                + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )

            for bad_exe_idx, bad_exe_name in enumerate(
                (
                    "../title.exe",
                    "foo/bar.exe",
                    "readme.txt",
                    'bad"name.exe',
                    "bad\tname.exe",
                )
            ):
                vm_bad_exe = root / f"vm-bad-exe-{bad_exe_idx}"
                data_bad_exe = root / f"data-bad-exe-{bad_exe_idx}"
                vm_bad_exe.mkdir()
                data_bad_exe.mkdir()
                bad_exe_env = dict(ext_env)
                bad_exe_env["UVR_GAME_EXE"] = bad_exe_name
                res_bad_exe = subprocess.run(
                    [
                        bash,
                        str(ext_ok),
                        str(project_dir),
                        str(vm_bad_exe),
                        str(data_bad_exe),
                    ],
                    capture_output=True,
                    text=True,
                    env=bad_exe_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(res_bad_exe.returncode, 0, bad_exe_name)
                self.assertEqual(res_bad_exe.stdout, "", bad_exe_name)
                self.assertIn("UVR_GAME_EXE", res_bad_exe.stderr, bad_exe_name)
                self.assertEqual(list(vm_bad_exe.glob("gamepad-fifo.*")), [])

            bad_args = subprocess.run(
                [bash, str(ext_ok), "", str(vm_dir), str(data_dir)],
                capture_output=True,
                text=True,
                env=ext_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(bad_args.returncode, 0)

            stub_fail = root / "stub-fail.sh"
            stub_fail.write_text(f"#!{bash}\nexit 1\n", encoding="utf-8")
            stub_fail.chmod(0o755)
            ext_fail = root / "ext-fail.sh"
            ext_fail.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@gamepadHostBin@", str(stub_fail)).replace(
                    "@idleInhibitBin@", str(stub_inhibit)
                ),
                encoding="utf-8",
            )
            ext_fail.chmod(0o755)

            vm_fail = root / "vm-fail"
            data_fail = root / "data-fail"
            vm_fail.mkdir()
            data_fail.mkdir()
            res_fail = subprocess.run(
                [bash, str(ext_fail), str(project_dir), str(vm_fail), str(data_fail)],
                capture_output=True,
                text=True,
                env=ext_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(res_fail.returncode, 0, res_fail.stderr)
            self.assertEqual(res_fail.stdout, expected_share_output)
            self.assertIn(
                "warning:", (vm_fail / "gamepad-host.log").read_text(encoding="utf-8")
            )
            self.assertEqual(list(vm_fail.glob("gamepad-fifo.*")), [])

            vm_bad_log = root / "vm-bad-log"
            vm_bad_log.mkdir()
            (vm_bad_log / "gamepad-host.log").mkdir()
            res_bad_log = subprocess.run(
                [bash, str(ext_ok), str(project_dir), str(vm_bad_log), str(data_fail)],
                capture_output=True,
                text=True,
                env=ext_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(res_bad_log.returncode, 0)
            self.assertEqual(res_bad_log.stdout, "")
            self.assertEqual(list(vm_bad_log.glob("gamepad-fifo.*")), [])

    def test_launch_vm_cli_parsing_and_validation(self) -> None:
        bash = shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        common_sh = scripts_dir / "common.sh"
        template = scripts_dir / "launch-vm.sh"
        raw_script = template.read_text(encoding="utf-8").replace(
            "@commonSh@", str(common_sh)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            game_dir = root / "game-files"
            game_dir.mkdir()
            game_exe = game_dir / "title.exe"
            game_exe.write_bytes(b"")
            (game_dir / "readme.txt").write_bytes(b"")

            spaced_dir = root / "my game dir"
            spaced_dir.mkdir()
            spaced_exe = spaced_dir / "My Title.exe"
            spaced_exe.write_bytes(b"")

            empty_dir = root / "empty-dir"
            empty_dir.mkdir()

            multi_dir = root / "multi-dir"
            multi_dir.mkdir()
            first_exe = multi_dir / "alpha.exe"
            second_exe = multi_dir / "BETA.EXE"
            first_exe.write_bytes(b"")
            second_exe.write_bytes(b"")

            quote_dir = root / "quote-dir"
            quote_dir.mkdir()
            quote_exe = quote_dir / 'bad"name.exe'
            quote_exe.write_bytes(b"")

            tab_dir = root / "tab-dir"
            tab_dir.mkdir()
            tab_exe = tab_dir / "bad\tname.exe"
            tab_exe.write_bytes(b"")

            in_dir_symlink_dir = root / "in-dir-symlink"
            (in_dir_symlink_dir / "sub").mkdir(parents=True)
            (in_dir_symlink_dir / "sub" / "real.exe").write_bytes(b"")
            in_dir_link = in_dir_symlink_dir / "launch.exe"
            in_dir_link.symlink_to(Path("sub") / "real.exe")

            outside_exe = root / "outside.exe"
            outside_exe.write_bytes(b"")
            escape_dir = root / "escape-symlink"
            escape_dir.mkdir()
            escape_link = escape_dir / "escape.exe"
            escape_link.symlink_to(outside_exe)

            stub_launcher = root / "stub-launcher.sh"
            stub_launcher.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'printf "GAME_DIR=%s\\n" "${UVR_GAME_DIR:-}"\n'
                'printf "GAME_EXE=%s\\n" "${UVR_GAME_EXE:-}"\n'
                'for arg in "$@"; do\n'
                '  printf "ARG=%s\\n" "$arg"\n'
                "done\n",
                encoding="utf-8",
            )
            stub_launcher.chmod(0o755)

            vm_script = root / "launch-vm.sh"
            vm_script.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@ultraVmLauncher@", str(stub_launcher)),
                encoding="utf-8",
            )
            vm_script.chmod(0o755)

            clean_env = {
                key: value
                for key, value in os.environ.items()
                if key not in {"UVR_GAME_DIR", "UVR_GAME_EXE"}
            }

            help_res = subprocess.run(
                [bash, str(vm_script), "--help"],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(help_res.returncode, 0, help_res.stderr)
            for token in ("--game-dir", "--game-dir=", "-g", ".exe", "UVR_GAME_EXE"):
                self.assertIn(token, help_res.stdout)

            bad_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(root / "missing")],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertIn("UVR_GAME_DIR", bad_res.stderr)

            empty_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(empty_dir)],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(empty_res.returncode, 0)
            self.assertIn("no top-level .exe file", empty_res.stderr)

            multi_fail_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(multi_dir)],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(multi_fail_res.returncode, 0)
            self.assertIn("multiple top-level .exe files", multi_fail_res.stderr)
            self.assertIn("UVR_GAME_EXE", multi_fail_res.stderr)

            multi_direct_res = subprocess.run(
                [bash, str(vm_script), str(second_exe)],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(multi_direct_res.returncode, 0, multi_direct_res.stderr)
            self.assertEqual(
                multi_direct_res.stdout.splitlines(),
                [f"GAME_DIR={multi_dir}", "GAME_EXE=BETA.EXE"],
            )

            override_env = dict(clean_env)
            override_env["UVR_GAME_EXE"] = "alpha.exe"
            multi_env_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(multi_dir)],
                capture_output=True,
                text=True,
                env=override_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(multi_env_res.returncode, 0, multi_env_res.stderr)
            self.assertEqual(
                multi_env_res.stdout.splitlines(),
                [f"GAME_DIR={multi_dir}", "GAME_EXE=alpha.exe"],
            )

            for bad_exe_value in (
                "../title.exe",
                "readme.txt",
                'bad"name.exe',
                "bad\tname.exe",
            ):
                bad_override_env = dict(clean_env)
                bad_override_env["UVR_GAME_EXE"] = bad_exe_value
                bad_override_res = subprocess.run(
                    [bash, str(vm_script), "--game-dir", str(game_dir)],
                    capture_output=True,
                    text=True,
                    env=bad_override_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(bad_override_res.returncode, 0, bad_exe_value)
                self.assertEqual(bad_override_res.stdout, "", bad_exe_value)
                self.assertIn("UVR_GAME_EXE", bad_override_res.stderr, bad_exe_value)

            for bad_path in (quote_dir, quote_exe, tab_dir, tab_exe):
                bad_name_res = subprocess.run(
                    [bash, str(vm_script), str(bad_path)],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(bad_name_res.returncode, 0, str(bad_path))
                self.assertEqual(bad_name_res.stdout, "", str(bad_path))

            direct_env = dict(clean_env)
            direct_env["UVR_GAME_DIR"] = str(spaced_exe)
            direct_env_res = subprocess.run(
                [bash, str(vm_script)],
                capture_output=True,
                text=True,
                env=direct_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(direct_env_res.returncode, 0, direct_env_res.stderr)
            self.assertEqual(
                direct_env_res.stdout.splitlines(),
                [f"GAME_DIR={spaced_dir}", "GAME_EXE=My Title.exe"],
            )

            for in_dir_argv in (
                [str(in_dir_symlink_dir)],
                [str(in_dir_link)],
            ):
                in_dir_res = subprocess.run(
                    [bash, str(vm_script), *in_dir_argv],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(in_dir_res.returncode, 0, in_dir_res.stderr)
                self.assertEqual(
                    in_dir_res.stdout.splitlines(),
                    [f"GAME_DIR={in_dir_symlink_dir}", "GAME_EXE=launch.exe"],
                )

            in_dir_env = dict(clean_env)
            in_dir_env["UVR_GAME_EXE"] = "launch.exe"
            in_dir_env_res = subprocess.run(
                [bash, str(vm_script), str(in_dir_symlink_dir)],
                capture_output=True,
                text=True,
                env=in_dir_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(in_dir_env_res.returncode, 0, in_dir_env_res.stderr)
            self.assertEqual(
                in_dir_env_res.stdout.splitlines(),
                [f"GAME_DIR={in_dir_symlink_dir}", "GAME_EXE=launch.exe"],
            )

            for escape_argv, escape_env in (
                ([str(escape_dir)], clean_env),
                ([str(escape_link)], clean_env),
                ([str(escape_dir)], {**clean_env, "UVR_GAME_EXE": "escape.exe"}),
            ):
                escape_res = subprocess.run(
                    [bash, str(vm_script), *escape_argv],
                    capture_output=True,
                    text=True,
                    env=escape_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(escape_res.returncode, 0, str(escape_argv))
                self.assertEqual(escape_res.stdout, "", str(escape_argv))

            for argv, expected_dir, expected_exe, expected_args in (
                (["--game-dir", str(game_dir)], game_dir, "title.exe", []),
                (
                    [f"--game-dir={game_dir}", "--", "--help"],
                    game_dir,
                    "title.exe",
                    ["--", "--help"],
                ),
                (
                    ["-g", str(game_dir), "--", "--foo", "bar"],
                    game_dir,
                    "title.exe",
                    ["--", "--foo", "bar"],
                ),
                ([str(game_dir)], game_dir, "title.exe", []),
                ([str(game_exe)], game_dir, "title.exe", []),
                ([str(spaced_dir)], spaced_dir, "My Title.exe", []),
                ([str(spaced_exe)], spaced_dir, "My Title.exe", []),
            ):
                ok_res = subprocess.run(
                    [bash, str(vm_script), *argv],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
                expected_lines = [
                    f"GAME_DIR={expected_dir}",
                    f"GAME_EXE={expected_exe}",
                ] + [f"ARG={arg}" for arg in expected_args]
                self.assertEqual(ok_res.stdout.splitlines(), expected_lines)

    def test_launch_game_cli_parsing_and_validation(self) -> None:
        bash = shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
        common_sh = scripts_dir / "common.sh"
        template = scripts_dir / "launch-game.sh"
        raw_script = template.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            larp_dir = root / "larp"
            (larp_dir / "bin").mkdir(parents=True)
            (larp_dir / "bin" / "larp.exe").write_bytes(b"")

            spaced_dir = root / "my game dir"
            spaced_dir.mkdir()
            spaced_exe = spaced_dir / "My Title.exe"
            spaced_exe.write_bytes(b"")
            (spaced_dir / "readme.txt").write_bytes(b"")

            quote_dir = root / "quote-dir"
            quote_dir.mkdir()
            quote_exe = quote_dir / 'bad"name.exe'
            quote_exe.write_bytes(b"")

            tab_dir = root / "tab-dir"
            tab_dir.mkdir()
            tab_exe = tab_dir / "bad\tname.exe"
            tab_exe.write_bytes(b"")

            in_dir_symlink_dir = root / "in-dir-symlink"
            (in_dir_symlink_dir / "sub").mkdir(parents=True)
            (in_dir_symlink_dir / "sub" / "real.exe").write_bytes(b"")
            in_dir_link = in_dir_symlink_dir / "launch.exe"
            in_dir_link.symlink_to(Path("sub") / "real.exe")

            outside_exe = root / "outside.exe"
            outside_exe.write_bytes(b"")
            escape_dir = root / "escape-symlink"
            escape_dir.mkdir()
            escape_link = escape_dir / "escape.exe"
            escape_link.symlink_to(outside_exe)

            stub_gpu_detect = root / "stub-gpu-detect.sh"
            stub_gpu_detect.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                f'printf \'{{"vendor":"amd","vulkanIcds":"/dev/null","larpVariant":"linux","larpDir":"%s","env":{{}}}}\\n\' "{larp_dir}"\n',
                encoding="utf-8",
            )
            stub_gpu_detect.chmod(0o755)

            stub_display = root / "stub-display.sh"
            stub_display.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'if [[ "${1:-}" == "--" ]]; then shift; fi\n'
                'exec "$@"\n',
                encoding="utf-8",
            )
            stub_display.chmod(0o755)

            record_file = root / "recorded-batch.cmd"
            stub_proton = root / "stub-proton.sh"
            stub_proton.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'batch_linux="${3#Z:}"\n'
                'batch_linux="${batch_linux//\\\\//}"\n'
                f'cat "$batch_linux" > "{record_file}"\n',
                encoding="utf-8",
            )
            stub_proton.chmod(0o755)

            inhibit_marker = root / "inhibit-invoked"
            stub_inhibit = root / "stub-game-inhibit.sh"
            stub_inhibit.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                f'printf "1\\n" > "{inhibit_marker}"\n'
                'if [[ "${1:-}" == "--" ]]; then shift; fi\n'
                'exec "$@"\n',
                encoding="utf-8",
            )
            stub_inhibit.chmod(0o755)

            game_script = root / "launch-game.sh"
            game_script.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@commonSh@", str(common_sh))
                .replace("@gpuDetectBin@", str(stub_gpu_detect))
                .replace("@displayBin@", str(stub_display))
                .replace("@protonBin@", str(stub_proton))
                .replace("@idleInhibitBin@", str(stub_inhibit)),
                encoding="utf-8",
            )
            game_script.chmod(0o755)

            state_dir = root / "state"
            data_dir = root / "data"
            clean_env = {
                key: value
                for key, value in os.environ.items()
                if key
                not in {
                    "UVR_GAME_DIR",
                    "UVR_GAME_EXE",
                    "UVR_STATE_DIR",
                    "UVR_DATA_DIR",
                    "UVR_CAPTURE_INTERVAL",
                    "UVR_INHIBIT_IDLE",
                }
            }
            clean_env["UVR_STATE_DIR"] = str(state_dir)
            clean_env["UVR_DATA_DIR"] = str(data_dir)

            for help_flag in ("--help", "-h"):
                help_res = subprocess.run(
                    [bash, str(game_script), help_flag],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(help_res.returncode, 0, help_res.stderr)
                for token in (
                    "uvr-game",
                    "--game-dir",
                    "--game-dir=",
                    "-g",
                    ".exe",
                    "UVR_GAME_EXE",
                ):
                    self.assertIn(token, help_res.stdout)
                self.assertFalse(record_file.exists())

            spaced_res = subprocess.run(
                [bash, str(game_script), "--game-dir", str(spaced_dir), "--", "--help"],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(spaced_res.returncode, 0, spaced_res.stderr)
            self.assertTrue(inhibit_marker.exists())
            batch_text = record_file.read_text(encoding="utf-8")
            expected_win_exe = "Z:" + str(spaced_exe).replace("/", "\\")
            self.assertIn(f'"{expected_win_exe}" "--execute" "--help"', batch_text)

            inhibit_marker.unlink()
            record_file.unlink()
            no_inhibit_game_env = dict(clean_env)
            no_inhibit_game_env["UVR_INHIBIT_IDLE"] = "0"
            no_inhibit_game_res = subprocess.run(
                [bash, str(game_script), "--game-dir", str(spaced_dir)],
                capture_output=True,
                text=True,
                env=no_inhibit_game_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(
                no_inhibit_game_res.returncode, 0, no_inhibit_game_res.stderr
            )
            self.assertFalse(inhibit_marker.exists())
            self.assertIn(
                f'"{expected_win_exe}" "--execute"',
                record_file.read_text(encoding="utf-8"),
            )

            record_file.unlink()
            direct_env = dict(clean_env)
            direct_env["UVR_GAME_DIR"] = str(spaced_exe)
            direct_res = subprocess.run(
                [bash, str(game_script)],
                capture_output=True,
                text=True,
                env=direct_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(direct_res.returncode, 0, direct_res.stderr)
            self.assertIn(
                f'"{expected_win_exe}" "--execute"',
                record_file.read_text(encoding="utf-8"),
            )

            expected_in_dir_win = "Z:" + str(in_dir_link.resolve()).replace("/", "\\")
            for in_dir_argv, in_dir_env in (
                ([str(in_dir_symlink_dir)], clean_env),
                ([str(in_dir_link)], clean_env),
                (
                    [str(in_dir_symlink_dir)],
                    {**clean_env, "UVR_GAME_EXE": "launch.exe"},
                ),
            ):
                if record_file.exists():
                    record_file.unlink()
                in_dir_res = subprocess.run(
                    [bash, str(game_script), *in_dir_argv],
                    capture_output=True,
                    text=True,
                    env=in_dir_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(in_dir_res.returncode, 0, in_dir_res.stderr)
                self.assertIn(
                    f'"{expected_in_dir_win}" "--execute"',
                    record_file.read_text(encoding="utf-8"),
                )

            record_file.unlink()
            for bad_argv, bad_env in (
                ([str(spaced_dir)], {**clean_env, "UVR_GAME_EXE": "readme.txt"}),
                ([str(spaced_dir)], {**clean_env, "UVR_GAME_EXE": 'bad"name.exe'}),
                ([str(spaced_dir)], {**clean_env, "UVR_GAME_EXE": "bad\tname.exe"}),
                ([str(quote_dir)], clean_env),
                ([str(quote_exe)], clean_env),
                ([str(tab_dir)], clean_env),
                ([str(tab_exe)], clean_env),
                ([str(escape_dir)], clean_env),
                ([str(escape_link)], clean_env),
                ([str(escape_dir)], {**clean_env, "UVR_GAME_EXE": "escape.exe"}),
            ):
                bad_res = subprocess.run(
                    [bash, str(game_script), *bad_argv],
                    capture_output=True,
                    text=True,
                    env=bad_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(bad_res.returncode, 0, str(bad_argv))
                self.assertFalse(record_file.exists(), str(bad_argv))


if __name__ == "__main__":
    unittest.main()
