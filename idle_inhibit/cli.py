# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import selectors
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

from vm_lifecycle.inotify import InotifyWatcher
from vm_lifecycle.signals import SignalWakeup
from vm_lifecycle.vm_dir import is_vm_dir_gone, open_vm_dir_watch

from idle_inhibit.dbus_client import IdleInhibitor


@dataclass(frozen=True, slots=True)
class _CliOptions:
    vm_dir: Path | None
    command: tuple[str, ...]
    verbose: bool


def _parse_args(argv: list[str] | None) -> _CliOptions:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        opt_args = raw_argv[:sep]
        command = tuple(raw_argv[sep + 1 :])
    else:
        opt_args = raw_argv
        command = ()

    parser = argparse.ArgumentParser(
        prog="uvr-idle-inhibit",
        usage="uvr-idle-inhibit [-v] (--vm-dir <path> | -- <command...>)",
    )
    parser.add_argument("--vm-dir", type=Path, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(opt_args)

    if args.vm_dir is not None and command:
        parser.error("cannot specify both --vm-dir and a command")
    if args.vm_dir is None and not command:
        parser.error("expected --vm-dir <path> or -- <command...>")

    return _CliOptions(
        vm_dir=args.vm_dir,
        command=command,
        verbose=bool(args.verbose),
    )


def _run_vm_dir_watch(vm_dir: Path, *, verbose: bool) -> int:
    try:
        with (
            SignalWakeup() as stop_signal,
            IdleInhibitor(verbose=verbose),
            InotifyWatcher() as watcher,
        ):
            try:
                vm_dir_watch = open_vm_dir_watch(
                    watcher, vm_dir, prog="uvr-idle-inhibit"
                )
            except OSError:
                return 1
            if vm_dir_watch is None:
                return 0

            with selectors.DefaultSelector() as selector:
                selector.register(stop_signal, selectors.EVENT_READ, data="signal")
                selector.register(watcher, selectors.EVENT_READ, data="inotify")

                while True:
                    for key, _mask in selector.select():
                        if key.data == "signal":
                            stop_signal.drain()
                            return 0
                        if key.data == "inotify" and any(
                            is_vm_dir_gone(ev, vm_dir_watch)
                            for ev in watcher.read_events()
                        ):
                            return 0
    except OSError as exc:
        print(f"uvr-idle-inhibit: {exc}", file=sys.stderr)
        return 1


def _run_wrapped_command(command: tuple[str, ...], *, verbose: bool) -> int:
    child: subprocess.Popen[bytes] | None = None
    pending_signal: int | None = None

    def _forward_signal(signum: int, _frame: FrameType | None) -> None:
        nonlocal pending_signal
        if child is not None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass
        else:
            pending_signal = signum

    prev_term = signal.signal(signal.SIGTERM, _forward_signal)
    prev_int = signal.getsignal(signal.SIGINT)
    installed_int = False
    try:
        if prev_int is not signal.SIG_IGN:
            signal.signal(signal.SIGINT, _forward_signal)
            installed_int = True
        if pending_signal is not None:
            return 128 + pending_signal
        with IdleInhibitor(verbose=verbose):
            if pending_signal is not None:
                return 128 + pending_signal
            try:
                child = subprocess.Popen(list(command))
            except OSError as exc:
                print(f"uvr-idle-inhibit: {exc}", file=sys.stderr)
                return 127 if isinstance(exc, FileNotFoundError) else 126
            if pending_signal is not None:
                try:
                    child.send_signal(pending_signal)
                except ProcessLookupError:
                    pass
            returncode = child.wait()
            if returncode < 0:
                return 128 + (-returncode)
            return returncode
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        if installed_int:
            signal.signal(signal.SIGINT, prev_int)
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


def main(argv: list[str] | None = None) -> int:
    options = _parse_args(argv)
    if options.vm_dir is not None:
        return _run_vm_dir_watch(options.vm_dir, verbose=options.verbose)
    return _run_wrapped_command(options.command, verbose=options.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
