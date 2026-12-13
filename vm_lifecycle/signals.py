# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import signal
from collections.abc import Callable
from types import FrameType
from typing import Self

_SignalHandler = Callable[[int, FrameType | None], object] | int | None


def _noop_signal_handler(_signum: int, _frame: FrameType | None) -> None:
    pass


class SignalWakeup:
    def __init__(
        self, signals: tuple[int, ...] = (signal.SIGTERM, signal.SIGINT)
    ) -> None:
        self._signals = signals
        self._read_fd = -1
        self._write_fd = -1
        self._prev_wakeup_fd = -1
        self._wakeup_installed = False
        self._prev_handlers: list[tuple[int, _SignalHandler]] = []

    def __enter__(self) -> Self:
        self._read_fd, self._write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            self._prev_wakeup_fd = signal.set_wakeup_fd(
                self._write_fd, warn_on_full_buffer=False
            )
            self._wakeup_installed = True
            for signum in self._signals:
                prev = signal.signal(signum, _noop_signal_handler)
                self._prev_handlers.append((signum, prev))
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fileno(self) -> int:
        if self._read_fd < 0:
            raise ValueError("signal wakeup is closed")
        return self._read_fd

    def drain(self) -> bytes:
        chunks: list[bytes] = []
        while True:
            try:
                data = os.read(self.fileno(), 64)
            except BlockingIOError:
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)

    def close(self) -> None:
        if self._wakeup_installed:
            self._wakeup_installed = False
            signal.set_wakeup_fd(self._prev_wakeup_fd)
        for signum, prev in reversed(self._prev_handlers):
            signal.signal(signum, prev)
        self._prev_handlers.clear()
        if self._write_fd >= 0:
            os.close(self._write_fd)
            self._write_fd = -1
        if self._read_fd >= 0:
            os.close(self._read_fd)
            self._read_fd = -1
