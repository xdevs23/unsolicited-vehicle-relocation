# SPDX-License-Identifier: MIT
from __future__ import annotations

from dataclasses import dataclass

from gamepad import linux_uapi as uapi

ALLOWED_EV_TYPES: frozenset[int] = frozenset({uapi.EV_SYN, uapi.EV_KEY, uapi.EV_ABS})
ALLOWED_KEY_CODES: frozenset[int] = frozenset(
    {
        uapi.BTN_SOUTH,
        uapi.BTN_EAST,
        uapi.BTN_C,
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
        uapi.BTN_DPAD_UP,
        uapi.BTN_DPAD_DOWN,
        uapi.BTN_DPAD_LEFT,
        uapi.BTN_DPAD_RIGHT,
        uapi.BTN_TRIGGER_HAPPY1,
        uapi.BTN_TRIGGER_HAPPY2,
        uapi.BTN_TRIGGER_HAPPY3,
        uapi.BTN_TRIGGER_HAPPY4,
    }
)
ALLOWED_ABS_CODES: frozenset[int] = frozenset(
    {
        uapi.ABS_X,
        uapi.ABS_Y,
        uapi.ABS_Z,
        uapi.ABS_RX,
        uapi.ABS_RY,
        uapi.ABS_RZ,
        uapi.ABS_GAS,
        uapi.ABS_BRAKE,
        uapi.ABS_HAT0X,
        uapi.ABS_HAT0Y,
        uapi.ABS_HAT1X,
        uapi.ABS_HAT1Y,
        uapi.ABS_HAT2X,
        uapi.ABS_HAT2Y,
        uapi.ABS_HAT3X,
        uapi.ABS_HAT3Y,
    }
)


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AbsAxisSpec:
    code: int
    value: int
    minimum: int
    maximum: int
    fuzz: int
    flat: int
    resolution: int


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    device_id: int
    bustype: int
    vendor: int
    product: int
    version: int
    name: str
    key_codes: tuple[int, ...]
    abs_axes: tuple[AbsAxisSpec, ...]


@dataclass(frozen=True, slots=True)
class InputEvent:
    device_id: int
    ev_type: int
    code: int
    value: int


@dataclass(frozen=True, slots=True)
class HelloMessage:
    version: int
    token: bytes


@dataclass(frozen=True, slots=True)
class DeviceAddMessage:
    spec: DeviceSpec


@dataclass(frozen=True, slots=True)
class EventMessage:
    event: InputEvent


@dataclass(frozen=True, slots=True)
class DeviceRemoveMessage:
    device_id: int


BridgeMessage = HelloMessage | DeviceAddMessage | EventMessage | DeviceRemoveMessage


def is_gamepad_device(key_codes: frozenset[int], abs_codes: frozenset[int]) -> bool:
    return (
        uapi.BTN_SOUTH in key_codes
        and uapi.ABS_X in abs_codes
        and uapi.ABS_Y in abs_codes
        and uapi.BTN_TOOL_PEN not in key_codes
        and uapi.BTN_TOUCH not in key_codes
    )


def is_allowed_event(ev_type: int, code: int) -> bool:
    if ev_type == uapi.EV_SYN:
        return code == uapi.SYN_REPORT
    if ev_type == uapi.EV_KEY:
        return code in ALLOWED_KEY_CODES
    if ev_type == uapi.EV_ABS:
        return code in ALLOWED_ABS_CODES
    return False


def validate_device_spec(spec: DeviceSpec) -> bytes:
    name_bytes = spec.name.encode("utf-8")
    if len(name_bytes) > uapi.MAX_DEVICE_NAME_BYTES:
        raise ProtocolError(f"device name exceeds {uapi.MAX_DEVICE_NAME_BYTES} bytes")

    seen_keys: set[int] = set()
    for code in spec.key_codes:
        if code not in ALLOWED_KEY_CODES:
            raise ProtocolError(f"disallowed key code: {code:#x}")
        if code in seen_keys:
            raise ProtocolError(f"duplicate key code: {code:#x}")
        seen_keys.add(code)

    seen_axes: set[int] = set()
    for axis in spec.abs_axes:
        if axis.code not in ALLOWED_ABS_CODES:
            raise ProtocolError(f"disallowed abs code: {axis.code:#x}")
        if axis.code in seen_axes:
            raise ProtocolError(f"duplicate abs code: {axis.code:#x}")
        seen_axes.add(axis.code)

    if not is_gamepad_device(frozenset(seen_keys), frozenset(seen_axes)):
        raise ProtocolError("device does not satisfy gamepad capability requirements")

    return name_bytes
