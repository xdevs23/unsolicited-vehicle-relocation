# SPDX-License-Identifier: MIT
from enum import Enum, IntEnum

class HeaderFields(IntEnum):
    path = 1
    interface = 2
    member = 3
    error_name = 4
    reply_serial = 5
    destination = 6
    sender = 7
    signature = 8
    unix_fds = 9

class MessageType(Enum):
    method_call = 1
    method_return = 2
    error = 3
    signal = 4

class Header:
    message_type: MessageType
    serial: int
    fields: dict[HeaderFields, str | int]

class Message:
    header: Header
    body: tuple[object, ...]
    def __init__(self, header: Header, body: tuple[object, ...]) -> None: ...

class DBusAddress:
    object_path: str
    bus_name: str | None
    interface: str | None
    def __init__(
        self,
        object_path: str,
        bus_name: str | None = None,
        interface: str | None = None,
    ) -> None: ...

class DBusErrorResponse(Exception):
    name: str | None
    data: tuple[object, ...]
    def __init__(self, msg: Message) -> None: ...

def new_method_call(
    remote_obj: DBusAddress,
    method: str,
    signature: str | None = None,
    body: tuple[object, ...] = (),
) -> Message: ...
def new_method_return(
    parent_msg: Message,
    signature: str | None = None,
    body: tuple[object, ...] = (),
) -> Message: ...
def new_error(
    parent_msg: Message,
    error_name: str,
    signature: str | None = None,
    body: tuple[object, ...] = (),
) -> Message: ...
