# SPDX-License-Identifier: MIT
from __future__ import annotations

import errno
import selectors
import socket
import sys
from dataclasses import dataclass
from pathlib import Path

from vm_lifecycle.inotify import (
    IN_ATTRIB,
    IN_CREATE,
    IN_DELETE,
    IN_MOVED_TO,
    InotifyWatcher,
)
from vm_lifecycle.signals import SignalWakeup
from vm_lifecycle.vm_dir import VmDirWatch, is_vm_dir_gone

from gamepad import linux_uapi as uapi
from gamepad.evdev import build_resync_events, filter_raw_events, probe_gamepad
from gamepad.linux_uapi import EvdevDevice
from gamepad.protocol import (
    BridgeMessage,
    DeviceAddMessage,
    DeviceRemoveMessage,
    DeviceSpec,
    EventMessage,
    InputEvent,
    pack_message,
)

INPUT_WATCH_MASK = IN_CREATE | IN_ATTRIB | IN_MOVED_TO | IN_DELETE

_DISCONNECT_ERRNOS = frozenset(
    {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED, errno.ESHUTDOWN, errno.ENOTCONN}
)
_DEVICE_GONE_ERRNOS = frozenset({errno.ENODEV, errno.EBADF, errno.EIO})

# Bounds buffered events for a stalled guest (~4000 events) before disconnecting.
MAX_OUTBOUND_BYTES = 65536


@dataclass(slots=True)
class _TrackedDevice:
    device_id: int
    name: str
    device: EvdevDevice
    spec: DeviceSpec
    pending_syn: bool = False


def _is_event_node_name(name: str) -> bool:
    return name.startswith("event") and name[5:].isdigit()


def serve_session(
    conn: socket.socket,
    input_dir: Path,
    watcher: InotifyWatcher | None = None,
    vm_dir_watch: VmDirWatch | None = None,
    stop_signal: SignalWakeup | None = None,
    max_outbound_bytes: int = MAX_OUTBOUND_BYTES,
) -> None:
    conn.setblocking(False)
    selector = selectors.DefaultSelector()
    devices_by_name: dict[str, _TrackedDevice] = {}
    outbound = bytearray()
    writing = False
    next_device_id = 1
    input_wd: int | None = None

    def _set_write_interest(want_write: bool) -> None:
        nonlocal writing
        if want_write == writing:
            return
        events = selectors.EVENT_READ | (selectors.EVENT_WRITE if want_write else 0)
        selector.modify(conn, events, data="conn")
        writing = want_write

    def _flush_outbound() -> bool:
        while outbound:
            try:
                sent = conn.send(outbound)
            except BlockingIOError:
                _set_write_interest(True)
                return True
            except OSError as exc:
                if exc.errno not in _DISCONNECT_ERRNOS:
                    print(
                        f"uvr-gamepad-host: guest send failed: {exc}", file=sys.stderr
                    )
                return False
            if sent == 0:
                return False
            del outbound[:sent]
        _set_write_interest(False)
        return True

    def _queue_message(message: BridgeMessage) -> bool:
        frame = pack_message(message)
        if len(outbound) + len(frame) > max_outbound_bytes:
            print(
                "uvr-gamepad-host: guest outbound buffer full; disconnecting",
                file=sys.stderr,
            )
            return False
        was_empty = not outbound
        outbound.extend(frame)
        return _flush_outbound() if was_empty else True

    def _add_device(path: Path) -> bool:
        nonlocal next_device_id
        if path.name in devices_by_name or not _is_event_node_name(path.name):
            return True
        probed = probe_gamepad(path, next_device_id)
        if probed is None:
            return True
        device, spec = probed
        next_device_id += 1
        tracked = _TrackedDevice(spec.device_id, path.name, device, spec)
        devices_by_name[path.name] = tracked
        selector.register(device, selectors.EVENT_READ, data=tracked)
        if not _queue_message(DeviceAddMessage(spec=spec)):
            return False
        try:
            pressed = device.query_key_state() & frozenset(spec.key_codes)
        except OSError:
            pressed = frozenset()
        if pressed:
            for code in sorted(pressed):
                if not _queue_message(
                    EventMessage(InputEvent(spec.device_id, uapi.EV_KEY, code, 1))
                ):
                    return False
            if not _queue_message(
                EventMessage(
                    InputEvent(spec.device_id, uapi.EV_SYN, uapi.SYN_REPORT, 0)
                )
            ):
                return False
        return True

    def _remove_device(tracked: _TrackedDevice, notify: bool) -> bool:
        if devices_by_name.pop(tracked.name, None) is None:
            return True
        try:
            selector.unregister(tracked.device)
        except (KeyError, ValueError):
            pass
        tracked.device.close()
        return (
            _queue_message(DeviceRemoveMessage(tracked.device_id)) if notify else True
        )

    def _scan_input_dir() -> bool:
        for name, tracked in list(devices_by_name.items()):
            if not (input_dir / name).exists() and not _remove_device(
                tracked, notify=True
            ):
                return False
        if not input_dir.is_dir():
            return True
        nodes = sorted(
            (entry for entry in input_dir.iterdir() if _is_event_node_name(entry.name)),
            key=lambda entry: int(entry.name[5:]),
        )
        return all(_add_device(node) for node in nodes)

    try:
        selector.register(conn, selectors.EVENT_READ, data="conn")
        if stop_signal is not None:
            selector.register(stop_signal, selectors.EVENT_READ, data="signal")
        if watcher is not None:
            try:
                input_wd = watcher.add_watch(input_dir, INPUT_WATCH_MASK)
            except OSError as exc:
                print(
                    f"uvr-gamepad-host: unable to watch {input_dir}: {exc}",
                    file=sys.stderr,
                )
                input_wd = None
            if input_wd is not None or vm_dir_watch is not None:
                selector.register(watcher, selectors.EVENT_READ, data="inotify")

        if not _scan_input_dir():
            return

        while True:
            for key, mask in selector.select():
                if key.data == "signal" and stop_signal is not None:
                    stop_signal.drain()
                    return
                if key.data == "conn":
                    if mask & selectors.EVENT_READ:
                        try:
                            data = conn.recv(256)
                        except BlockingIOError:
                            data = None
                        except OSError as exc:
                            if exc.errno not in _DISCONNECT_ERRNOS:
                                print(
                                    f"uvr-gamepad-host: guest recv failed: {exc}",
                                    file=sys.stderr,
                                )
                            return
                        if data is not None:
                            return
                    if mask & selectors.EVENT_WRITE and not _flush_outbound():
                        return
                    continue
                if key.data == "inotify" and watcher is not None:
                    rescan = False
                    for ev in watcher.read_events():
                        if is_vm_dir_gone(ev, vm_dir_watch):
                            return
                        if ev.overflow:
                            rescan = True
                        elif input_wd is not None and ev.wd == input_wd:
                            if ev.watch_ended:
                                print(
                                    f"uvr-gamepad-host: watch ended for {input_dir}",
                                    file=sys.stderr,
                                )
                                input_wd = None
                            elif _is_event_node_name(ev.name):
                                if ev.mask & IN_DELETE:
                                    existing = devices_by_name.get(ev.name)
                                    if existing is not None and not _remove_device(
                                        existing, notify=True
                                    ):
                                        return
                                elif ev.mask & (
                                    IN_CREATE | IN_ATTRIB | IN_MOVED_TO
                                ) and not _add_device(input_dir / ev.name):
                                    return
                    if rescan and not _scan_input_dir():
                        return
                    continue

                tracked = key.data
                assert isinstance(tracked, _TrackedDevice)
                try:
                    raw = tracked.device.read_events()
                except BlockingIOError:
                    continue
                except OSError as exc:
                    if exc.errno not in _DEVICE_GONE_ERRNOS:
                        print(
                            f"uvr-gamepad-host: read failed on {tracked.name}: {exc}",
                            file=sys.stderr,
                        )
                    if not _remove_device(tracked, notify=True):
                        return
                    continue
                if not raw:
                    if not _remove_device(tracked, notify=True):
                        return
                    continue

                events, tracked.pending_syn, dropped = filter_raw_events(
                    tracked.device_id, raw, tracked.pending_syn
                )
                if dropped:
                    try:
                        events = build_resync_events(tracked.device, tracked.spec)
                    except OSError as exc:
                        if exc.errno not in _DEVICE_GONE_ERRNOS:
                            print(
                                f"uvr-gamepad-host: resync failed on {tracked.name}: {exc}",
                                file=sys.stderr,
                            )
                        if not _remove_device(tracked, notify=True):
                            return
                        continue
                for event in events:
                    if not _queue_message(EventMessage(event=event)):
                        return
    finally:
        for tracked in list(devices_by_name.values()):
            _remove_device(tracked, notify=False)
        selector.close()
