# SPDX-License-Identifier: MIT
from __future__ import annotations

import sys
from typing import Self

from jeepney import (
    DBusAddress,
    DBusErrorResponse,
    MessageType,
    new_method_call,
)
from jeepney.fds import FileDescriptor
from jeepney.io.blocking import DBusConnection, open_dbus_connection

APP_NAME = "unsolicited-vehicle-relocation"
INHIBIT_REASON = "Game session active"

_SCREENSAVER_BUS_NAME = "org.freedesktop.ScreenSaver"
_SCREENSAVER_INTERFACE = "org.freedesktop.ScreenSaver"
_SCREENSAVER_PATHS = (
    "/org/freedesktop/ScreenSaver",
    "/ScreenSaver",
)
_SCREENSAVER_FALLBACK_ERRORS = frozenset(
    {
        "org.freedesktop.DBus.Error.UnknownObject",
        "org.freedesktop.DBus.Error.UnknownMethod",
        "org.freedesktop.DBus.Error.UnknownInterface",
    }
)

_LOGIN1_ADDRESS = DBusAddress(
    "/org/freedesktop/login1",
    bus_name="org.freedesktop.login1",
    interface="org.freedesktop.login1.Manager",
)
_LOGIN1_WHAT = "idle"
_LOGIN1_MODE = "block"

_UINT32_MAX = (1 << 32) - 1

# External desktop/system D-Bus services can stall indefinitely if wedged.
_DBUS_ACQUIRE_TIMEOUT_SECS = 5.0
_DBUS_RELEASE_TIMEOUT_SECS = 2.0

_UNAVAILABLE_DBUS_ERRORS = _SCREENSAVER_FALLBACK_ERRORS | frozenset(
    {
        "org.freedesktop.DBus.Error.ServiceUnknown",
        "org.freedesktop.DBus.Error.NameHasNoOwner",
        "org.freedesktop.DBus.Error.Spawn.ServiceNotFound",
        "org.freedesktop.DBus.Error.Spawn.ExecFailed",
    }
)

_DBUS_ERRORS = (
    OSError,
    KeyError,
    RuntimeError,
    ValueError,
    TimeoutError,
    DBusErrorResponse,
)


def _log(message: str) -> None:
    print(f"uvr-idle-inhibit: {message}", file=sys.stderr)


def _is_expected_connect_unavailable(exc: BaseException) -> bool:
    return isinstance(exc, (KeyError, FileNotFoundError, ConnectionRefusedError))


def _is_expected_call_unavailable(exc: BaseException) -> bool:
    if isinstance(exc, (FileNotFoundError, ConnectionRefusedError)):
        return True
    return isinstance(exc, DBusErrorResponse) and exc.name in _UNAVAILABLE_DBUS_ERRORS


def _call_method(
    conn: DBusConnection,
    address: DBusAddress,
    method: str,
    signature: str,
    body: tuple[object, ...],
    *,
    timeout: float,
) -> tuple[object, ...]:
    reply = conn.send_and_get_reply(
        new_method_call(address, method, signature, body),
        timeout=timeout,
    )
    if reply.header.message_type is MessageType.error:
        raise DBusErrorResponse(reply)
    return reply.body


def _close_connection(conn: DBusConnection) -> None:
    try:
        conn.close()
    except OSError:
        pass


def _close_fds(items: tuple[object, ...]) -> None:
    for item in items:
        if isinstance(item, FileDescriptor):
            try:
                item.close()
            except (OSError, RuntimeError):
                pass


class _ScreenSaverHold:
    def __init__(self, conn: DBusConnection, address: DBusAddress, cookie: int) -> None:
        self._conn: DBusConnection | None = conn
        self._address = address
        self._cookie = cookie

    def release(self, *, verbose: bool) -> None:
        conn, self._conn = self._conn, None
        if conn is None:
            return
        try:
            _call_method(
                conn,
                self._address,
                "UnInhibit",
                "u",
                (self._cookie,),
                timeout=_DBUS_RELEASE_TIMEOUT_SECS,
            )
            if verbose:
                _log(
                    f"released {_SCREENSAVER_BUS_NAME} ({self._address.object_path}, cookie={self._cookie})"
                )
        except _DBUS_ERRORS as exc:
            if verbose or not _is_expected_call_unavailable(exc):
                _log(f"failed to release {_SCREENSAVER_BUS_NAME}: {exc}")
        finally:
            _close_connection(conn)


class _Login1Hold:
    def __init__(self, conn: DBusConnection, fd: FileDescriptor) -> None:
        self._conn: DBusConnection | None = conn
        self._fd: FileDescriptor | None = fd

    def release(self, *, verbose: bool) -> None:
        fd, self._fd = self._fd, None
        conn, self._conn = self._conn, None
        try:
            if fd is not None:
                try:
                    fd.close()
                except (OSError, RuntimeError) as exc:
                    if verbose:
                        _log(f"failed to close login1 inhibitor fd: {exc}")
                else:
                    if verbose:
                        _log("released org.freedesktop.login1 idle inhibitor")
        finally:
            if conn is not None:
                _close_connection(conn)


def _call_screensaver_inhibit(
    conn: DBusConnection, app_name: str, reason: str
) -> tuple[DBusAddress, tuple[object, ...]]:
    for path in _SCREENSAVER_PATHS[:-1]:
        address = DBusAddress(
            path,
            bus_name=_SCREENSAVER_BUS_NAME,
            interface=_SCREENSAVER_INTERFACE,
        )
        try:
            return address, _call_method(
                conn,
                address,
                "Inhibit",
                "ss",
                (app_name, reason),
                timeout=_DBUS_ACQUIRE_TIMEOUT_SECS,
            )
        except DBusErrorResponse as exc:
            if exc.name not in _SCREENSAVER_FALLBACK_ERRORS:
                raise
    address = DBusAddress(
        _SCREENSAVER_PATHS[-1],
        bus_name=_SCREENSAVER_BUS_NAME,
        interface=_SCREENSAVER_INTERFACE,
    )
    return address, _call_method(
        conn,
        address,
        "Inhibit",
        "ss",
        (app_name, reason),
        timeout=_DBUS_ACQUIRE_TIMEOUT_SECS,
    )


def _acquire_screensaver(
    app_name: str, reason: str, *, verbose: bool
) -> _ScreenSaverHold | None:
    try:
        conn = open_dbus_connection(bus="SESSION")
    except _DBUS_ERRORS as exc:
        if verbose or not _is_expected_connect_unavailable(exc):
            _log(f"session D-Bus unavailable ({_SCREENSAVER_BUS_NAME}): {exc}")
        return None

    transferred = False
    try:
        address, body = _call_screensaver_inhibit(conn, app_name, reason)
        if (
            len(body) != 1
            or not isinstance(body[0], int)
            or isinstance(body[0], bool)
            or not (0 <= body[0] <= _UINT32_MAX)
        ):
            raise ValueError(f"unexpected ScreenSaver.Inhibit reply: {body!r}")
        cookie = body[0]
        if verbose:
            _log(
                f"acquired {_SCREENSAVER_BUS_NAME} ({address.object_path}, cookie={cookie})"
            )
        hold = _ScreenSaverHold(conn, address, cookie)
        transferred = True
        return hold
    except _DBUS_ERRORS as exc:
        if verbose or not _is_expected_call_unavailable(exc):
            _log(f"{_SCREENSAVER_BUS_NAME} inhibit failed: {exc}")
        return None
    finally:
        if not transferred:
            _close_connection(conn)


def _acquire_login1(app_name: str, reason: str, *, verbose: bool) -> _Login1Hold | None:
    try:
        conn = open_dbus_connection(bus="SYSTEM", enable_fds=True)
    except _DBUS_ERRORS as exc:
        if verbose or not _is_expected_connect_unavailable(exc):
            _log(f"system D-Bus unavailable (org.freedesktop.login1): {exc}")
        return None

    transferred = False
    received_body: tuple[object, ...] = ()
    try:
        received_body = _call_method(
            conn,
            _LOGIN1_ADDRESS,
            "Inhibit",
            "ssss",
            (_LOGIN1_WHAT, app_name, reason, _LOGIN1_MODE),
            timeout=_DBUS_ACQUIRE_TIMEOUT_SECS,
        )
        if len(received_body) != 1 or not isinstance(received_body[0], FileDescriptor):
            raise ValueError(
                f"unexpected login1.Manager.Inhibit reply: {received_body!r}"
            )
        if verbose:
            _log("acquired org.freedesktop.login1 idle inhibitor")
        hold = _Login1Hold(conn, received_body[0])
        transferred = True
        return hold
    except _DBUS_ERRORS as exc:
        if verbose or not _is_expected_call_unavailable(exc):
            _log(f"org.freedesktop.login1 inhibit failed: {exc}")
        return None
    finally:
        if not transferred:
            _close_fds(received_body)
            _close_connection(conn)


class IdleInhibitor:
    def __init__(
        self,
        app_name: str = APP_NAME,
        reason: str = INHIBIT_REASON,
        *,
        verbose: bool = False,
    ) -> None:
        self._app_name = app_name
        self._reason = reason
        self._verbose = verbose
        self._screensaver: _ScreenSaverHold | None = None
        self._login1: _Login1Hold | None = None

    def acquire(self) -> None:
        if self._screensaver is None:
            self._screensaver = _acquire_screensaver(
                self._app_name, self._reason, verbose=self._verbose
            )
        if self._login1 is None:
            self._login1 = _acquire_login1(
                self._app_name, self._reason, verbose=self._verbose
            )

    def release(self) -> None:
        login1, self._login1 = self._login1, None
        screensaver, self._screensaver = self._screensaver, None
        try:
            if login1 is not None:
                login1.release(verbose=self._verbose)
        finally:
            if screensaver is not None:
                screensaver.release(verbose=self._verbose)

    def __enter__(self) -> Self:
        try:
            self.acquire()
        except BaseException:
            self.release()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
