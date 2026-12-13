# SPDX-License-Identifier: MIT
import socket
from typing import Literal, Self

from jeepney.wrappers import Message

class DBusConnection:
    sock: socket.socket
    unique_name: str | None
    def send(self, message: Message, serial: int | None = None) -> None: ...
    def receive(self, *, timeout: float | None = None) -> Message: ...
    def send_and_get_reply(
        self, message: Message, *, timeout: float | None = None
    ) -> Message: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: object, exc_val: object, exc_tb: object
    ) -> Literal[False]: ...

def open_dbus_connection(
    bus: str = "SESSION",
    enable_fds: bool = False,
    auth_timeout: float = 1.0,
) -> DBusConnection: ...
