# SPDX-License-Identifier: MIT
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from vm_lifecycle.inotify import (
    IN_DELETE,
    IN_MOVE_SELF,
    IN_MOVED_FROM,
    InotifyEvent,
    InotifyWatcher,
)

VM_PARENT_WATCH_MASK = IN_DELETE | IN_MOVED_FROM | IN_MOVE_SELF


@dataclass(frozen=True, slots=True)
class VmDirWatch:
    wd: int
    path: Path


def open_vm_dir_watch(
    watcher: InotifyWatcher,
    vm_dir: Path,
    *,
    prog: str,
) -> VmDirWatch | None:
    resolved = vm_dir.resolve()
    try:
        parent_wd = watcher.add_watch(resolved.parent, VM_PARENT_WATCH_MASK)
    except OSError as exc:
        if not resolved.exists():
            return None
        print(
            f"{prog}: unable to watch {resolved.parent}: {exc}",
            file=sys.stderr,
        )
        raise
    if not resolved.exists():
        return None
    return VmDirWatch(wd=parent_wd, path=resolved)


def is_vm_dir_gone(ev: InotifyEvent, vm_dir_watch: VmDirWatch | None) -> bool:
    if vm_dir_watch is None:
        return False
    if ev.overflow:
        return not vm_dir_watch.path.exists()
    if ev.wd != vm_dir_watch.wd:
        return False
    if ev.watch_ended or bool(ev.mask & IN_MOVE_SELF):
        return True
    return ev.name == vm_dir_watch.path.name and bool(
        ev.mask & (IN_DELETE | IN_MOVED_FROM)
    )
