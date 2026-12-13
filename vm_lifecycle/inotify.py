# SPDX-License-Identifier: MIT
from __future__ import annotations

import ctypes
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Self

# https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/inotify.h (checked 2026-12-13)
IN_ATTRIB = 0x00000004
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_DELETE_SELF = 0x00000400
IN_MOVE_SELF = 0x00000800
IN_UNMOUNT = 0x00002000
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_NONBLOCK = os.O_NONBLOCK
IN_CLOEXEC = os.O_CLOEXEC
INOTIFY_EVENT_STRUCT = struct.Struct("iIII")


@dataclass(frozen=True, slots=True)
class InotifyEvent:
    wd: int
    mask: int
    name: str

    @property
    def overflow(self) -> bool:
        return bool(self.mask & IN_Q_OVERFLOW)

    @property
    def watch_ended(self) -> bool:
        return bool(self.mask & (IN_UNMOUNT | IN_IGNORED))


class InotifyWatcher:
    def __init__(self) -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.inotify_init1.argtypes = [ctypes.c_int]
        libc.inotify_init1.restype = ctypes.c_int
        libc.inotify_add_watch.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        libc.inotify_add_watch.restype = ctypes.c_int
        self._libc = libc

        fd = int(libc.inotify_init1(IN_NONBLOCK | IN_CLOEXEC))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        self._fd = fd

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fileno(self) -> int:
        if self._fd < 0:
            raise ValueError("inotify watcher is closed")
        return self._fd

    def add_watch(self, path: Path, mask: int) -> int:
        wd = int(self._libc.inotify_add_watch(self.fileno(), os.fsencode(path), mask))
        if wd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), os.fspath(path))
        return wd

    def read_events(self) -> list[InotifyEvent]:
        events: list[InotifyEvent] = []
        while True:
            try:
                data = os.read(self.fileno(), 4096)
            except BlockingIOError:
                break
            if not data:
                break
            offset = 0
            while offset + INOTIFY_EVENT_STRUCT.size <= len(data):
                wd, mask, _cookie, name_len = INOTIFY_EVENT_STRUCT.unpack_from(
                    data, offset
                )
                offset += INOTIFY_EVENT_STRUCT.size
                if offset + name_len > len(data):
                    break
                raw_name = data[offset : offset + name_len]
                offset += name_len
                name = raw_name.split(b"\x00", 1)[0].decode(
                    "utf-8", errors="surrogateescape"
                )
                events.append(InotifyEvent(wd=wd, mask=mask, name=name))
        return events

    def close(self) -> None:
        fd = self._fd
        if fd >= 0:
            self._fd = -1
            os.close(fd)
