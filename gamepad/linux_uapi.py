# SPDX-License-Identifier: MIT
from __future__ import annotations

import fcntl
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Self

# https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/asm-generic/ioctl.h (checked 2026-12-13)
_IOC_NONE = 0
_IOC_WRITE = 1
_IOC_READ = 2
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = 8
_IOC_SIZESHIFT = 16
_IOC_DIRSHIFT = 30


def linux_ioc(direction: int, ioc_type: int, nr: int, size: int) -> int:
    return (
        (direction << _IOC_DIRSHIFT)
        | (ioc_type << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


def linux_io(ioc_type: int, nr: int) -> int:
    return linux_ioc(_IOC_NONE, ioc_type, nr, 0)


def linux_ior(ioc_type: int, nr: int, size: int) -> int:
    return linux_ioc(_IOC_READ, ioc_type, nr, size)


def linux_iow(ioc_type: int, nr: int, size: int) -> int:
    return linux_ioc(_IOC_WRITE, ioc_type, nr, size)


# https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/uinput.h (checked 2026-12-13)
UINPUT_MAX_NAME_SIZE = 80
MAX_DEVICE_NAME_BYTES = UINPUT_MAX_NAME_SIZE - 1
UINPUT_SETUP_STRUCT = struct.Struct(f"HHHH{UINPUT_MAX_NAME_SIZE}sI")
UINPUT_ABS_SETUP_STRUCT = struct.Struct("Hxxiiiiii")
_INT_SIZE = struct.calcsize("i")
_UINPUT_IOCTL_BASE = ord("U")

UI_DEV_CREATE = linux_io(_UINPUT_IOCTL_BASE, 1)
UI_DEV_DESTROY = linux_io(_UINPUT_IOCTL_BASE, 2)
UI_DEV_SETUP = linux_iow(_UINPUT_IOCTL_BASE, 3, UINPUT_SETUP_STRUCT.size)
UI_ABS_SETUP = linux_iow(_UINPUT_IOCTL_BASE, 4, UINPUT_ABS_SETUP_STRUCT.size)
UI_SET_EVBIT = linux_iow(_UINPUT_IOCTL_BASE, 100, _INT_SIZE)
UI_SET_KEYBIT = linux_iow(_UINPUT_IOCTL_BASE, 101, _INT_SIZE)
UI_SET_ABSBIT = linux_iow(_UINPUT_IOCTL_BASE, 103, _INT_SIZE)

# https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input.h (checked 2026-12-13)
INPUT_ID_STRUCT = struct.Struct("HHHH")
INPUT_ABSINFO_STRUCT = struct.Struct("iiiiii")
INPUT_EVENT_STRUCT = struct.Struct("llHHi")
_EV_IOCTL_BASE = ord("E")
EVIOCGID = linux_ior(_EV_IOCTL_BASE, 0x02, INPUT_ID_STRUCT.size)

# https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/uapi/linux/input-event-codes.h (checked 2026-12-13)
EV_SYN = 0x00
EV_KEY = 0x01
EV_ABS = 0x03
EV_MAX = 0x1F

SYN_REPORT = 0x00
SYN_DROPPED = 0x03

BTN_SOUTH = 0x130
BTN_EAST = 0x131
BTN_C = 0x132
BTN_NORTH = 0x133
BTN_WEST = 0x134
BTN_Z = 0x135
BTN_TL = 0x136
BTN_TR = 0x137
BTN_TL2 = 0x138
BTN_TR2 = 0x139
BTN_SELECT = 0x13A
BTN_START = 0x13B
BTN_MODE = 0x13C
BTN_THUMBL = 0x13D
BTN_THUMBR = 0x13E
BTN_TOOL_PEN = 0x140
BTN_TOUCH = 0x14A
BTN_DPAD_UP = 0x220
BTN_DPAD_DOWN = 0x221
BTN_DPAD_LEFT = 0x222
BTN_DPAD_RIGHT = 0x223
BTN_TRIGGER_HAPPY1 = 0x2C0
BTN_TRIGGER_HAPPY2 = 0x2C1
BTN_TRIGGER_HAPPY3 = 0x2C2
BTN_TRIGGER_HAPPY4 = 0x2C3
KEY_MAX = 0x2FF

ABS_X = 0x00
ABS_Y = 0x01
ABS_Z = 0x02
ABS_RX = 0x03
ABS_RY = 0x04
ABS_RZ = 0x05
ABS_GAS = 0x09
ABS_BRAKE = 0x0A
ABS_HAT0X = 0x10
ABS_HAT0Y = 0x11
ABS_HAT1X = 0x12
ABS_HAT1Y = 0x13
ABS_HAT2X = 0x14
ABS_HAT2Y = 0x15
ABS_HAT3X = 0x16
ABS_HAT3Y = 0x17
ABS_MAX = 0x3F

_EV_BIT_BYTES = (EV_MAX // 8) + 1
_KEY_BIT_BYTES = (KEY_MAX // 8) + 1
_ABS_BIT_BYTES = (ABS_MAX // 8) + 1
_NAME_QUERY_BYTES = UINPUT_MAX_NAME_SIZE
_EVDEV_READ_BATCH = INPUT_EVENT_STRUCT.size * 64


def eviocgname(size: int) -> int:
    return linux_ior(_EV_IOCTL_BASE, 0x06, size)


def eviocgkey(size: int) -> int:
    return linux_ior(_EV_IOCTL_BASE, 0x18, size)


def eviocgbit(ev_type: int, size: int) -> int:
    return linux_ior(_EV_IOCTL_BASE, 0x20 + ev_type, size)


def eviocgabs(abs_code: int) -> int:
    return linux_ior(_EV_IOCTL_BASE, 0x40 + abs_code, INPUT_ABSINFO_STRUCT.size)


def decode_bitmask(raw: bytes) -> frozenset[int]:
    return frozenset(
        byte_index * 8 + bit
        for byte_index, byte_value in enumerate(raw)
        if byte_value
        for bit in range(8)
        if byte_value & (1 << bit)
    )


def truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


@dataclass(frozen=True, slots=True)
class AbsInfo:
    value: int
    minimum: int
    maximum: int
    fuzz: int
    flat: int
    resolution: int


class EvdevDevice:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fileno(self) -> int:
        if self._fd < 0:
            raise ValueError("evdev device is closed")
        return self._fd

    def read_events(self) -> bytes:
        return os.read(self.fileno(), _EVDEV_READ_BATCH)

    def _read_bitmask(self, ev_type: int, size: int) -> frozenset[int]:
        buf = bytearray(size)
        fcntl.ioctl(self.fileno(), eviocgbit(ev_type, size), buf, True)
        return decode_bitmask(bytes(buf))

    def query_ev_bits(self) -> frozenset[int]:
        return self._read_bitmask(0, _EV_BIT_BYTES)

    def query_key_bits(self) -> frozenset[int]:
        return self._read_bitmask(EV_KEY, _KEY_BIT_BYTES)

    def query_abs_bits(self) -> frozenset[int]:
        return self._read_bitmask(EV_ABS, _ABS_BIT_BYTES)

    def query_input_id(self) -> tuple[int, int, int, int]:
        id_buf = bytearray(INPUT_ID_STRUCT.size)
        fcntl.ioctl(self.fileno(), EVIOCGID, id_buf, True)
        b, v, p, ver = INPUT_ID_STRUCT.unpack(id_buf)
        return int(b), int(v), int(p), int(ver)

    def query_name(self, fallback: str) -> str:
        name_buf = bytearray(_NAME_QUERY_BYTES)
        try:
            fcntl.ioctl(self.fileno(), eviocgname(_NAME_QUERY_BYTES), name_buf, True)
            raw_name = (
                bytes(name_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            )
        except OSError:
            raw_name = fallback
        return truncate_utf8(raw_name or fallback, MAX_DEVICE_NAME_BYTES)

    def query_key_state(self) -> frozenset[int]:
        buf = bytearray(_KEY_BIT_BYTES)
        fcntl.ioctl(self.fileno(), eviocgkey(_KEY_BIT_BYTES), buf, True)
        return decode_bitmask(bytes(buf))

    def query_abs_state(self, abs_code: int) -> AbsInfo:
        abs_buf = bytearray(INPUT_ABSINFO_STRUCT.size)
        fcntl.ioctl(self.fileno(), eviocgabs(abs_code), abs_buf, True)
        return AbsInfo(*INPUT_ABSINFO_STRUCT.unpack(abs_buf))

    def close(self) -> None:
        fd = self._fd
        if fd >= 0:
            self._fd = -1
            os.close(fd)
