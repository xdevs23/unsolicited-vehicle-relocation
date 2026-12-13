# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import errno
import hmac
import os
import selectors
import socket
import sys
from pathlib import Path

from vm_lifecycle.inotify import InotifyWatcher
from vm_lifecycle.signals import SignalWakeup
from vm_lifecycle.vm_dir import VmDirWatch, is_vm_dir_gone, open_vm_dir_watch

from gamepad.evdev import build_resync_events, filter_raw_events, probe_gamepad
from gamepad.host_session import serve_session
from gamepad.protocol import (
    HELLO_FRAME_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    create_token_file,
    decode_hello_frame,
    read_token_file,
)

__all__ = [
    "MAX_PENDING_CLIENTS",
    "accept_authenticated_client",
    "build_resync_events",
    "filter_raw_events",
    "main",
    "probe_gamepad",
    "serve_session",
]

# Bounds unauthenticated vsock fds against fd-exhaustion DoS (one legitimate guest per daemon).
MAX_PENDING_CLIENTS = 16


def _verify_hello_frame(frame: bytes, expected_token: bytes) -> bool:
    try:
        message = decode_hello_frame(frame)
    except ProtocolError:
        return False
    return message.version == PROTOCOL_VERSION and hmac.compare_digest(
        message.token, expected_token
    )


def accept_authenticated_client(
    server_sock: socket.socket,
    expected_token: bytes,
    watcher: InotifyWatcher | None = None,
    vm_dir_watch: VmDirWatch | None = None,
    stop_signal: SignalWakeup | None = None,
    max_pending: int = MAX_PENDING_CLIENTS,
) -> socket.socket | None:
    server_sock.setblocking(False)
    selector = selectors.DefaultSelector()
    pending: dict[socket.socket, bytearray] = {}

    def _drop_pending(sock: socket.socket) -> None:
        pending.pop(sock, None)
        try:
            selector.unregister(sock)
        except KeyError:
            pass
        sock.close()

    try:
        selector.register(server_sock, selectors.EVENT_READ, data="accept")
        if watcher is not None and vm_dir_watch is not None:
            selector.register(watcher, selectors.EVENT_READ, data="inotify")
        if stop_signal is not None:
            selector.register(stop_signal, selectors.EVENT_READ, data="signal")

        while True:
            for key, _mask in selector.select():
                if key.data == "signal" and stop_signal is not None:
                    stop_signal.drain()
                    return None
                if key.data == "inotify" and watcher is not None:
                    if any(
                        is_vm_dir_gone(ev, vm_dir_watch) for ev in watcher.read_events()
                    ):
                        return None
                elif key.data == "accept":
                    try:
                        conn, _addr = server_sock.accept()
                    except (BlockingIOError, ConnectionAbortedError):
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EMFILE, errno.ENFILE):
                            if pending:
                                _drop_pending(next(iter(pending)))
                            print(
                                f"uvr-gamepad-host: accept deferred: {exc}",
                                file=sys.stderr,
                            )
                            continue
                        raise
                    if len(pending) >= max_pending:
                        _drop_pending(next(iter(pending)))
                    conn.setblocking(False)
                    pending[conn] = bytearray()
                    selector.register(conn, selectors.EVENT_READ, data="pending")
                elif key.data == "pending":
                    pending_sock = key.fileobj
                    assert isinstance(pending_sock, socket.socket)
                    buf = pending[pending_sock]
                    try:
                        chunk = pending_sock.recv(HELLO_FRAME_BYTES - len(buf))
                    except BlockingIOError:
                        continue
                    except OSError:
                        _drop_pending(pending_sock)
                        continue
                    if not chunk:
                        _drop_pending(pending_sock)
                        continue
                    buf.extend(chunk)
                    if len(buf) < HELLO_FRAME_BYTES:
                        continue
                    if _verify_hello_frame(bytes(buf), expected_token):
                        pending.pop(pending_sock, None)
                        selector.unregister(pending_sock)
                        pending_sock.setblocking(True)
                        return pending_sock
                    _drop_pending(pending_sock)
    finally:
        for sock in list(pending):
            _drop_pending(sock)
        selector.close()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="uvr-gamepad-host")
    token_group = parser.add_mutually_exclusive_group(required=True)
    token_group.add_argument("--token-file", type=Path)
    token_group.add_argument("--create-token-file", type=Path)
    parser.add_argument("--vm-dir", type=Path, default=None)
    parser.add_argument("--port-fd", type=int, default=None)
    parser.add_argument("--input-dir", type=Path, default=Path("/dev/input"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    created_token_path: Path | None = None
    try:
        if args.create_token_file is not None:
            token = create_token_file(args.create_token_file)
            created_token_path = args.create_token_file
        else:
            token = read_token_file(args.token_file)
    except (OSError, ProtocolError) as exc:
        print(f"uvr-gamepad-host: {exc}", file=sys.stderr)
        return 1

    port_announced = False
    try:
        with SignalWakeup() as stop_signal, InotifyWatcher() as watcher:
            vm_dir_watch: VmDirWatch | None = None
            if args.vm_dir is not None:
                try:
                    vm_dir_watch = open_vm_dir_watch(
                        watcher, args.vm_dir, prog="uvr-gamepad-host"
                    )
                except OSError:
                    return 1
                if vm_dir_watch is None:
                    return 0

            with socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM) as server_sock:
                server_sock.bind((socket.VMADDR_CID_ANY, socket.VMADDR_PORT_ANY))
                server_sock.listen(4)
                port = server_sock.getsockname()[1]

                if args.port_fd is not None:
                    os.write(args.port_fd, f"{port}\n".encode("ascii"))
                    os.close(args.port_fd)
                else:
                    print(port, flush=True)
                port_announced = True

                conn = accept_authenticated_client(
                    server_sock,
                    expected_token=token,
                    watcher=watcher,
                    vm_dir_watch=vm_dir_watch,
                    stop_signal=stop_signal,
                )

            if conn is None:
                return 0

            with conn:
                serve_session(
                    conn,
                    input_dir=args.input_dir,
                    watcher=watcher,
                    vm_dir_watch=vm_dir_watch,
                    stop_signal=stop_signal,
                )
    except OSError as exc:
        print(f"uvr-gamepad-host: {exc}", file=sys.stderr)
        return 1
    finally:
        if created_token_path is not None and not port_announced:
            created_token_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
