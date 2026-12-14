// SPDX-License-Identifier: MIT
use std::ffi::OsString;
use std::fs;
use std::io;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};

use crate::sys::{IN_DELETE, IN_MOVE_SELF, IN_MOVED_FROM, InotifyEvent, InotifyWatcher};

pub const VM_PARENT_WATCH_MASK: u32 = IN_DELETE | IN_MOVED_FROM | IN_MOVE_SELF;

pub struct VmDirWatch {
    watcher: InotifyWatcher,
    wd: i32,
    path: PathBuf,
    name: OsString,
}

impl VmDirWatch {
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.watcher.as_raw_fd()
    }

    #[must_use]
    pub fn is_gone_event(&self, ev: &InotifyEvent) -> bool {
        if ev.overflow() {
            return !self.path.exists();
        }
        if ev.wd != self.wd {
            return false;
        }
        if ev.watch_ended() || (ev.mask & IN_MOVE_SELF) != 0 {
            return true;
        }
        ev.name == self.name && (ev.mask & (IN_DELETE | IN_MOVED_FROM)) != 0
    }

    pub fn poll_gone(&self) -> io::Result<bool> {
        let events = self.watcher.read_events()?;
        Ok(events.iter().any(|ev| self.is_gone_event(ev)))
    }
}

pub fn open_vm_dir_watch(vm_dir: &Path) -> io::Result<Option<VmDirWatch>> {
    let resolved = match fs::canonicalize(vm_dir) {
        Ok(path) => path,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(parent) = resolved.parent() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "vm_dir has no parent directory",
        ));
    };
    let Some(name) = resolved.file_name().map(std::ffi::OsStr::to_os_string) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "vm_dir has no file name",
        ));
    };

    let watcher = InotifyWatcher::new()?;
    let wd = match watcher.add_watch(parent, VM_PARENT_WATCH_MASK) {
        Ok(wd) => wd,
        Err(err) => {
            if !resolved.exists() {
                return Ok(None);
            }
            return Err(err);
        }
    };

    if !resolved.exists() {
        return Ok(None);
    }

    Ok(Some(VmDirWatch {
        watcher,
        wd,
        path: resolved,
        name,
    }))
}
