# SPDX-License-Identifier: MIT
from __future__ import annotations

from pathlib import Path

from gamepad import linux_uapi as uapi
from gamepad.linux_uapi import EvdevDevice
from gamepad.protocol import (
    ALLOWED_ABS_CODES,
    ALLOWED_KEY_CODES,
    AbsAxisSpec,
    DeviceSpec,
    InputEvent,
    is_allowed_event,
    is_gamepad_device,
)


def probe_gamepad(path: Path, device_id: int) -> tuple[EvdevDevice, DeviceSpec] | None:
    try:
        device = EvdevDevice(path)
    except OSError:
        return None

    try:
        ev_bits = device.query_ev_bits()
        if uapi.EV_KEY not in ev_bits or uapi.EV_ABS not in ev_bits:
            device.close()
            return None

        key_bits = device.query_key_bits()
        abs_bits = device.query_abs_bits()
        if not is_gamepad_device(key_bits, abs_bits):
            device.close()
            return None

        bustype, vendor, product, version = device.query_input_id()
        name = device.query_name(fallback=path.name)
        allowed_keys = tuple(sorted(key_bits & ALLOWED_KEY_CODES))
        allowed_axes: list[AbsAxisSpec] = []
        for code in sorted(abs_bits & ALLOWED_ABS_CODES):
            info = device.query_abs_state(code)
            allowed_axes.append(
                AbsAxisSpec(
                    code=code,
                    value=info.value,
                    minimum=info.minimum,
                    maximum=info.maximum,
                    fuzz=info.fuzz,
                    flat=info.flat,
                    resolution=info.resolution,
                )
            )
        spec = DeviceSpec(
            device_id=device_id,
            bustype=bustype,
            vendor=vendor,
            product=product,
            version=version,
            name=name,
            key_codes=allowed_keys,
            abs_axes=tuple(allowed_axes),
        )
        return device, spec
    except OSError:
        device.close()
        return None


def filter_raw_events(
    device_id: int,
    raw_bytes: bytes,
    pending_syn: bool,
) -> tuple[list[InputEvent], bool, bool]:
    forwarded: list[InputEvent] = []
    usable = (
        len(raw_bytes) // uapi.INPUT_EVENT_STRUCT.size
    ) * uapi.INPUT_EVENT_STRUCT.size
    for offset in range(0, usable, uapi.INPUT_EVENT_STRUCT.size):
        _sec, _usec, ev_type, code, value = uapi.INPUT_EVENT_STRUCT.unpack_from(
            raw_bytes, offset
        )
        if ev_type == uapi.EV_SYN:
            if code == uapi.SYN_DROPPED:
                return [], False, True
            if code == uapi.SYN_REPORT and pending_syn:
                forwarded.append(InputEvent(device_id, uapi.EV_SYN, uapi.SYN_REPORT, 0))
                pending_syn = False
        elif is_allowed_event(ev_type, code):
            forwarded.append(InputEvent(device_id, ev_type, code, value))
            pending_syn = True
    return forwarded, pending_syn, False


def build_resync_events(device: EvdevDevice, spec: DeviceSpec) -> list[InputEvent]:
    pressed = device.query_key_state()
    events = [
        InputEvent(spec.device_id, uapi.EV_KEY, code, 1 if code in pressed else 0)
        for code in spec.key_codes
    ]
    for axis in spec.abs_axes:
        abs_info = device.query_abs_state(axis.code)
        events.append(
            InputEvent(spec.device_id, uapi.EV_ABS, axis.code, abs_info.value)
        )
    events.append(InputEvent(spec.device_id, uapi.EV_SYN, uapi.SYN_REPORT, 0))
    return events
