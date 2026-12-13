# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import errno
import fcntl
import os
import selectors
import socket
import sys
from pathlib import Path
from typing import Self

from vm_lifecycle.signals import SignalWakeup

from gamepad import linux_uapi as uapi
from gamepad.protocol import (
    PROTOCOL_VERSION,
    DeviceAddMessage,
    DeviceRemoveMessage,
    DeviceSpec,
    EventMessage,
    FrameDecoder,
    HelloMessage,
    ProtocolError,
    is_allowed_event,
    pack_message,
    read_token_file,
    validate_device_spec,
)


class VirtualGamepad:
    def __init__(
        self, spec: DeviceSpec, uinput_path: Path = Path("/dev/uinput")
    ) -> None:
        name_bytes = validate_device_spec(spec)
        fd = os.open(os.fspath(uinput_path), os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        self._fd = fd
        self._created = False
        try:
            for ev_type in (uapi.EV_SYN, uapi.EV_KEY, uapi.EV_ABS):
                fcntl.ioctl(fd, uapi.UI_SET_EVBIT, ev_type)
            for key_code in spec.key_codes:
                fcntl.ioctl(fd, uapi.UI_SET_KEYBIT, key_code)
            for axis in spec.abs_axes:
                fcntl.ioctl(fd, uapi.UI_SET_ABSBIT, axis.code)
                abs_setup = uapi.UINPUT_ABS_SETUP_STRUCT.pack(
                    axis.code,
                    axis.value,
                    axis.minimum,
                    axis.maximum,
                    axis.fuzz,
                    axis.flat,
                    axis.resolution,
                )
                fcntl.ioctl(fd, uapi.UI_ABS_SETUP, abs_setup)
            dev_setup = uapi.UINPUT_SETUP_STRUCT.pack(
                spec.bustype,
                spec.vendor,
                spec.product,
                spec.version,
                name_bytes.ljust(uapi.UINPUT_MAX_NAME_SIZE, b"\x00"),
                0,
            )
            fcntl.ioctl(fd, uapi.UI_DEV_SETUP, dev_setup)
            fcntl.ioctl(fd, uapi.UI_DEV_CREATE)
            self._created = True
        except Exception:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def emit(self, ev_type: int, code: int, value: int) -> None:
        if self._fd < 0 or not is_allowed_event(ev_type, code):
            return
        payload = uapi.INPUT_EVENT_STRUCT.pack(0, 0, ev_type, code, value)
        written = os.write(self._fd, payload)
        if written != len(payload):
            raise OSError(
                f"short write to uinput device: {written} of {len(payload)} bytes"
            )

    def close(self) -> None:
        fd = self._fd
        if fd < 0:
            return
        self._fd = -1
        if self._created:
            self._created = False
            try:
                fcntl.ioctl(fd, uapi.UI_DEV_DESTROY)
            except OSError:
                pass
        os.close(fd)


def _connect_interruptible(
    sock: socket.socket,
    address: tuple[int, int] | str,
    stop_signal: SignalWakeup | None,
) -> bool:
    sock.setblocking(False)
    try:
        sock.connect(address)
        return True
    except BlockingIOError:
        pass

    selector = selectors.DefaultSelector()
    try:
        selector.register(sock, selectors.EVENT_WRITE, data="connect")
        if stop_signal is not None:
            selector.register(stop_signal, selectors.EVENT_READ, data="signal")
        while True:
            for key, _mask in selector.select():
                if key.data == "signal" and stop_signal is not None:
                    stop_signal.drain()
                    return False
                if key.data == "connect":
                    err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                    if err != 0:
                        raise OSError(err, os.strerror(err))
                    return True
    finally:
        selector.close()


def _send_all_interruptible(
    sock: socket.socket,
    data: bytes,
    selector: selectors.BaseSelector,
    stop_signal: SignalWakeup | None,
) -> bool:
    pending = memoryview(data)
    selector.register(sock, selectors.EVENT_WRITE, data="hello")
    try:
        while pending:
            for key, _mask in selector.select():
                if key.data == "signal" and stop_signal is not None:
                    stop_signal.drain()
                    return False
                if key.data == "hello":
                    try:
                        sent = sock.send(pending)
                    except BlockingIOError:
                        continue
                    if sent == 0:
                        raise ProtocolError("connection closed while sending HELLO")
                    pending = pending[sent:]
        return True
    finally:
        selector.unregister(sock)


def run_guest_bridge(
    sock: socket.socket,
    token: bytes,
    uinput_path: Path = Path("/dev/uinput"),
    stop_signal: SignalWakeup | None = None,
) -> None:
    sock.setblocking(False)
    devices: dict[int, VirtualGamepad] = {}
    decoder = FrameDecoder()
    selector = selectors.DefaultSelector()

    try:
        if stop_signal is not None:
            selector.register(stop_signal, selectors.EVENT_READ, data="signal")

        hello_frame = pack_message(HelloMessage(version=PROTOCOL_VERSION, token=token))
        if not _send_all_interruptible(sock, hello_frame, selector, stop_signal):
            return

        selector.register(sock, selectors.EVENT_READ, data="sock")
        while True:
            for key, _mask in selector.select():
                if key.data == "signal" and stop_signal is not None:
                    stop_signal.drain()
                    return
                if key.data != "sock":
                    continue
                try:
                    chunk = sock.recv(4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    if decoder.has_partial_frame:
                        raise ProtocolError("unexpected EOF while reading frame")
                    return
                for message in decoder.feed(chunk):
                    match message:
                        case DeviceAddMessage(spec=spec):
                            previous = devices.pop(spec.device_id, None)
                            if previous is not None:
                                previous.close()
                            try:
                                devices[spec.device_id] = VirtualGamepad(
                                    spec, uinput_path=uinput_path
                                )
                            except OSError as exc:
                                print(
                                    f"uvr-gamepad-guest: failed to create virtual gamepad {spec.name!r}: {exc}",
                                    file=sys.stderr,
                                )
                        case EventMessage(event=event):
                            device = devices.get(event.device_id)
                            if device is not None:
                                try:
                                    device.emit(event.ev_type, event.code, event.value)
                                except OSError as exc:
                                    print(
                                        f"uvr-gamepad-guest: failed to emit event for device {event.device_id}: {exc}",
                                        file=sys.stderr,
                                    )
                                    devices.pop(event.device_id, None)
                                    device.close()
                        case DeviceRemoveMessage(device_id=device_id):
                            removed = devices.pop(device_id, None)
                            if removed is not None:
                                removed.close()
                        case HelloMessage():
                            raise ProtocolError("unexpected HELLO message from host")
    finally:
        selector.close()
        for device in devices.values():
            device.close()
        devices.clear()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="uvr-gamepad-guest")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--cid", type=int, default=socket.VMADDR_CID_HOST)
    parser.add_argument("--uinput", type=Path, default=Path("/dev/uinput"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        token = read_token_file(args.token_file)
    except (OSError, ProtocolError) as exc:
        print(f"uvr-gamepad-guest: {exc}", file=sys.stderr)
        return 1

    try:
        with (
            SignalWakeup() as stop_signal,
            socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as sock,
        ):
            if not _connect_interruptible(sock, (args.cid, args.port), stop_signal):
                return 0
            run_guest_bridge(
                sock, token, uinput_path=args.uinput, stop_signal=stop_signal
            )
    except OSError as exc:
        if exc.errno in (errno.ECONNRESET, errno.EPIPE):
            return 0
        print(f"uvr-gamepad-guest: {exc}", file=sys.stderr)
        return 1
    except ProtocolError as exc:
        print(f"uvr-gamepad-guest: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
