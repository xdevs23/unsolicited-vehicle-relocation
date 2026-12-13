# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import socket
import struct
from enum import IntEnum
from pathlib import Path

from gamepad.linux_uapi import MAX_DEVICE_NAME_BYTES
from gamepad.messages import (
    ALLOWED_ABS_CODES,
    ALLOWED_EV_TYPES,
    ALLOWED_KEY_CODES,
    AbsAxisSpec,
    BridgeMessage,
    DeviceAddMessage,
    DeviceRemoveMessage,
    DeviceSpec,
    EventMessage,
    HelloMessage,
    InputEvent,
    ProtocolError,
    is_allowed_event,
    is_gamepad_device,
    validate_device_spec,
)

__all__ = [
    "ALLOWED_ABS_CODES",
    "ALLOWED_EV_TYPES",
    "ALLOWED_KEY_CODES",
    "FRAME_HEADER",
    "HELLO_FRAME_BYTES",
    "MAX_PAYLOAD_BYTES",
    "PROTOCOL_VERSION",
    "TOKEN_LENGTH",
    "AbsAxisSpec",
    "BridgeMessage",
    "DeviceAddMessage",
    "DeviceRemoveMessage",
    "DeviceSpec",
    "EventMessage",
    "FrameDecoder",
    "HelloMessage",
    "InputEvent",
    "MessageType",
    "ProtocolError",
    "create_token_file",
    "decode_frame",
    "decode_hello_frame",
    "is_allowed_event",
    "is_gamepad_device",
    "pack_message",
    "read_token_file",
    "recv_message",
    "send_message",
    "validate_device_spec",
]

PROTOCOL_VERSION = 1
TOKEN_LENGTH = 32

FRAME_HEADER = struct.Struct("!BH")
_HELLO_STRUCT = struct.Struct(f"!B{TOKEN_LENGTH}s")
HELLO_FRAME_BYTES = FRAME_HEADER.size + _HELLO_STRUCT.size
_DEVICE_HEADER = struct.Struct("!IHHHHB")
_COUNT_STRUCT = struct.Struct("!H")
_KEY_CODE_STRUCT = struct.Struct("!H")
_ABS_AXIS_STRUCT = struct.Struct("!Hiiiiii")
_EVENT_STRUCT = struct.Struct("!IHHi")
_DEVICE_REMOVE_STRUCT = struct.Struct("!I")

MAX_PAYLOAD_BYTES = (
    _DEVICE_HEADER.size
    + MAX_DEVICE_NAME_BYTES
    + _COUNT_STRUCT.size
    + len(ALLOWED_KEY_CODES) * _KEY_CODE_STRUCT.size
    + _COUNT_STRUCT.size
    + len(ALLOWED_ABS_CODES) * _ABS_AXIS_STRUCT.size
)


class MessageType(IntEnum):
    HELLO = 1
    DEVICE_ADD = 2
    EVENT = 3
    DEVICE_REMOVE = 4


def pack_message(message: BridgeMessage) -> bytes:
    match message:
        case HelloMessage(version=version, token=token):
            if len(token) != TOKEN_LENGTH:
                raise ProtocolError(f"token must be {TOKEN_LENGTH} bytes")
            msg_type = MessageType.HELLO
            payload = _HELLO_STRUCT.pack(version, token)
        case DeviceAddMessage(spec=spec):
            name_bytes = validate_device_spec(spec)
            parts = [
                _DEVICE_HEADER.pack(
                    spec.device_id,
                    spec.bustype,
                    spec.vendor,
                    spec.product,
                    spec.version,
                    len(name_bytes),
                ),
                name_bytes,
                _COUNT_STRUCT.pack(len(spec.key_codes)),
                *(_KEY_CODE_STRUCT.pack(code) for code in spec.key_codes),
                _COUNT_STRUCT.pack(len(spec.abs_axes)),
                *(
                    _ABS_AXIS_STRUCT.pack(
                        axis.code,
                        axis.value,
                        axis.minimum,
                        axis.maximum,
                        axis.fuzz,
                        axis.flat,
                        axis.resolution,
                    )
                    for axis in spec.abs_axes
                ),
            ]
            msg_type = MessageType.DEVICE_ADD
            payload = b"".join(parts)
        case EventMessage(event=event):
            if not is_allowed_event(event.ev_type, event.code):
                raise ProtocolError(
                    f"disallowed event ({event.ev_type:#x}, {event.code:#x})"
                )
            msg_type = MessageType.EVENT
            payload = _EVENT_STRUCT.pack(
                event.device_id, event.ev_type, event.code, event.value
            )
        case DeviceRemoveMessage(device_id=device_id):
            msg_type = MessageType.DEVICE_REMOVE
            payload = _DEVICE_REMOVE_STRUCT.pack(device_id)

    return FRAME_HEADER.pack(int(msg_type), len(payload)) + payload


def _decode_device_add(payload: bytes) -> DeviceAddMessage:
    offset = 0
    if len(payload) < _DEVICE_HEADER.size:
        raise ProtocolError("truncated DEVICE_ADD header")
    device_id, bustype, vendor, product, version, name_len = _DEVICE_HEADER.unpack_from(
        payload, offset
    )
    offset += _DEVICE_HEADER.size

    if name_len > MAX_DEVICE_NAME_BYTES or offset + name_len > len(payload):
        raise ProtocolError("invalid DEVICE_ADD name length")
    try:
        name = payload[offset : offset + name_len].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError("invalid UTF-8 device name") from exc
    offset += name_len

    if offset + _COUNT_STRUCT.size > len(payload):
        raise ProtocolError("truncated DEVICE_ADD key count")
    (key_count,) = _COUNT_STRUCT.unpack_from(payload, offset)
    offset += _COUNT_STRUCT.size
    if key_count > len(ALLOWED_KEY_CODES):
        raise ProtocolError("excessive DEVICE_ADD key count")
    keys_end = offset + key_count * _KEY_CODE_STRUCT.size
    if keys_end > len(payload):
        raise ProtocolError("truncated DEVICE_ADD keys")
    key_codes = tuple(
        _KEY_CODE_STRUCT.unpack_from(payload, offset + i * _KEY_CODE_STRUCT.size)[0]
        for i in range(key_count)
    )
    offset = keys_end

    if offset + _COUNT_STRUCT.size > len(payload):
        raise ProtocolError("truncated DEVICE_ADD abs count")
    (abs_count,) = _COUNT_STRUCT.unpack_from(payload, offset)
    offset += _COUNT_STRUCT.size
    if abs_count > len(ALLOWED_ABS_CODES):
        raise ProtocolError("excessive DEVICE_ADD abs count")
    axes_end = offset + abs_count * _ABS_AXIS_STRUCT.size
    if axes_end != len(payload):
        raise ProtocolError("malformed DEVICE_ADD length")
    abs_axes = tuple(
        AbsAxisSpec(
            *_ABS_AXIS_STRUCT.unpack_from(payload, offset + i * _ABS_AXIS_STRUCT.size)
        )
        for i in range(abs_count)
    )

    spec = DeviceSpec(
        device_id=device_id,
        bustype=bustype,
        vendor=vendor,
        product=product,
        version=version,
        name=name,
        key_codes=key_codes,
        abs_axes=abs_axes,
    )
    validate_device_spec(spec)
    return DeviceAddMessage(spec=spec)


def decode_frame(raw_type: int, payload: bytes) -> BridgeMessage:
    try:
        msg_type = MessageType(raw_type)
    except ValueError as exc:
        raise ProtocolError(f"unknown message type: {raw_type}") from exc

    match msg_type:
        case MessageType.HELLO:
            if len(payload) != _HELLO_STRUCT.size:
                raise ProtocolError("invalid HELLO payload length")
            version, token = _HELLO_STRUCT.unpack(payload)
            return HelloMessage(version=version, token=token)
        case MessageType.DEVICE_ADD:
            return _decode_device_add(payload)
        case MessageType.EVENT:
            if len(payload) != _EVENT_STRUCT.size:
                raise ProtocolError("invalid EVENT payload length")
            device_id, ev_type, code, value = _EVENT_STRUCT.unpack(payload)
            if not is_allowed_event(ev_type, code):
                raise ProtocolError(f"disallowed event ({ev_type:#x}, {code:#x})")
            return EventMessage(event=InputEvent(device_id, ev_type, code, value))
        case MessageType.DEVICE_REMOVE:
            if len(payload) != _DEVICE_REMOVE_STRUCT.size:
                raise ProtocolError("invalid DEVICE_REMOVE payload length")
            (device_id,) = _DEVICE_REMOVE_STRUCT.unpack(payload)
            return DeviceRemoveMessage(device_id=device_id)


def decode_hello_frame(frame: bytes) -> HelloMessage:
    if len(frame) != HELLO_FRAME_BYTES:
        raise ProtocolError("invalid HELLO frame length")
    raw_type, payload_len = FRAME_HEADER.unpack_from(frame, 0)
    if payload_len != _HELLO_STRUCT.size:
        raise ProtocolError("invalid HELLO payload length")
    message = decode_frame(raw_type, frame[FRAME_HEADER.size :])
    if not isinstance(message, HelloMessage):
        raise ProtocolError("expected HELLO message")
    return message


class FrameDecoder:
    def __init__(self) -> None:
        self._buf = bytearray()

    @property
    def has_partial_frame(self) -> bool:
        return bool(self._buf)

    def feed(self, chunk: bytes) -> list[BridgeMessage]:
        self._buf.extend(chunk)
        messages: list[BridgeMessage] = []
        while len(self._buf) >= FRAME_HEADER.size:
            raw_type, payload_len = FRAME_HEADER.unpack_from(self._buf, 0)
            if payload_len > MAX_PAYLOAD_BYTES:
                raise ProtocolError(
                    f"frame payload {payload_len} exceeds limit {MAX_PAYLOAD_BYTES}"
                )
            frame_end = FRAME_HEADER.size + payload_len
            if len(self._buf) < frame_end:
                break
            payload = bytes(self._buf[FRAME_HEADER.size : frame_end])
            del self._buf[:frame_end]
            messages.append(decode_frame(raw_type, payload))
        return messages


def create_token_file(path: Path) -> bytes:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(os.fspath(path), flags, 0o600)
    token = os.urandom(TOKEN_LENGTH)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(token)
        written = 0
        while written < len(token):
            count = os.write(fd, view[written:])
            if count <= 0:
                raise OSError("short write while creating token file")
            written += count
    except Exception:
        os.close(fd)
        path.unlink(missing_ok=True)
        raise
    os.close(fd)
    return token


def read_token_file(path: Path) -> bytes:
    token = path.read_bytes()
    if len(token) != TOKEN_LENGTH:
        raise ProtocolError(f"token file {path} must be exactly {TOKEN_LENGTH} bytes")
    return token


def send_message(sock: socket.socket, message: BridgeMessage) -> None:
    sock.sendall(pack_message(message))


def _recv_exact(
    sock: socket.socket, count: int, allow_eof_at_start: bool
) -> bytes | None:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            if allow_eof_at_start and not chunks:
                return None
            raise ProtocolError("unexpected EOF while reading frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket) -> BridgeMessage | None:
    header = _recv_exact(sock, FRAME_HEADER.size, allow_eof_at_start=True)
    if header is None:
        return None
    raw_type, payload_len = FRAME_HEADER.unpack(header)
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(
            f"frame payload {payload_len} exceeds limit {MAX_PAYLOAD_BYTES}"
        )
    payload = _recv_exact(sock, payload_len, allow_eof_at_start=False)
    assert payload is not None
    return decode_frame(raw_type, payload)
