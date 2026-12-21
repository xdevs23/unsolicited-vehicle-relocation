// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::{Mutex, OnceLock};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{write_aligned, write_unaligned};
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome};

use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, HRESULT_E_INSUFFICIENT_BUFFER,
    HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::title_config::{TitleConfig, package_bytes};
use crate::xasync_queue::{XAsyncTaskQueueState, completion_to_outcome, fault_outcome};
use crate::xgameruntime::com_outcome;
use crate::xgamesave_io::read_utf8_cstr;
use crate::xgr_wire::{
    complete_async_hr, next_nonzero_id, query_single_interface, take_async_u64, write_cstr_buffer,
    write_registration_token,
};
use crate::xstorage_fs::resolve_guest_path;

pub(crate) const API_XPACKAGE: [u8; 16] = [
    0x16, 0x60, 0x40, 0xaf, 0x50, 0xe8, 0xa8, 0x4a, 0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e,
];
pub(crate) const IID_XPACKAGE: [u8; 16] = [
    0x6e, 0x55, 0x9d, 0x0b, 0x70, 0xab, 0xf4, 0x43, 0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40,
];

const DEFAULT_USER_LOCALE: &str = "en-US";
const CHUNK_AVAILABILITY_READY: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct InstallationProgress {
    pub(crate) total_bytes: u64,
    pub(crate) installed_bytes: u64,
    pub(crate) launch_bytes: u64,
    pub(crate) launchable: u8,
    pub(crate) completed: u8,
    pub(crate) pad: [u8; 6],
}

const _: () = {
    assert!(size_of::<InstallationProgress>() == 32);
    assert!(offset_of!(InstallationProgress, total_bytes) == 0);
    assert!(offset_of!(InstallationProgress, installed_bytes) == 8);
    assert!(offset_of!(InstallationProgress, launch_bytes) == 16);
    assert!(offset_of!(InstallationProgress, launchable) == 24);
    assert!(offset_of!(InstallationProgress, completed) == 25);
    assert!(offset_of!(InstallationProgress, pad) == 26);
};

struct PackageTables {
    monitors: HashSet<u64>,
    mounts: HashMap<u64, String>,
}

pub(crate) struct XPackageState {
    package_id: String,
    package_root: Option<PathBuf>,
    wineprefix: Option<PathBuf>,
    cached_bytes: OnceLock<u64>,
    next_handle: AtomicU64,
    next_token: AtomicU64,
    tables: Mutex<PackageTables>,
}

impl XPackageState {
    pub(crate) fn new(config: &TitleConfig, wineprefix: Option<PathBuf>) -> Self {
        Self {
            package_id: config.package_identifier(),
            package_root: config.package_root.clone(),
            wineprefix,
            cached_bytes: OnceLock::new(),
            next_handle: AtomicU64::new(1),
            next_token: AtomicU64::new(1),
            tables: Mutex::new(PackageTables {
                monitors: HashSet::new(),
                mounts: HashMap::new(),
            }),
        }
    }

    pub(crate) fn invoke_com(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        match slot {
            0 => ComInvokeOutcome::Completed(query_single_interface(
                handle,
                ComInterfaceId::XPackageApi,
                &[IID_XPACKAGE, API_XPACKAGE],
                args,
            )),
            3 => ComInvokeOutcome::Completed(self.get_current_process_package_identifier(args)),
            4 | 8 | 10 => ComInvokeOutcome::Completed(com_outcome(1, None)),
            5 => ComInvokeOutcome::Completed(self.create_installation_monitor(args)),
            6 => ComInvokeOutcome::Completed(self.close_installation_monitor(args)),
            7 => ComInvokeOutcome::Completed(self.get_installation_progress(args)),
            9 => ComInvokeOutcome::Completed(self.register_progress_changed(args)),
            11 => ComInvokeOutcome::Completed(get_user_locale(args)),
            12 => ComInvokeOutcome::Completed(self.find_chunk_availability(args)),
            14 | 19 => ComInvokeOutcome::Completed(self.validate_package_id_arg(args)),
            16 => self.install_chunks_async(args, xasync),
            17 | 38 => ComInvokeOutcome::Completed(take_async_u64(args, xasync)),
            18 => ComInvokeOutcome::Completed(self.estimate_download_size(args)),
            25 => ComInvokeOutcome::Completed(self.get_mount_path(args)),
            26 => ComInvokeOutcome::Completed(self.close_mount_handle(args)),
            34 => ComInvokeOutcome::Completed(com_outcome(0, None)),
            37 => self.mount_with_ui_async(args, xasync),
            39 => ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None)),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    fn total_package_bytes(&self) -> u64 {
        *self
            .cached_bytes
            .get_or_init(|| self.package_root.as_deref().map_or(0, package_bytes))
    }

    fn matches_package_id(&self, pkg_id_ptr: u64) -> Result<bool, u64> {
        if pkg_id_ptr == 0 {
            return Err(HRESULT_E_INVALIDARG);
        }
        // SAFETY: Guest `XPackage*` passes a NUL-terminated UTF-8 package identifier C string.
        let pkg_id = unsafe { read_utf8_cstr(pkg_id_ptr) }.map_err(|_| HRESULT_E_INVALIDARG)?;
        Ok(pkg_id.eq_ignore_ascii_case(&self.package_id))
    }

    fn alloc_monitor_handle(&self) -> Result<u64, ComCallOutcome> {
        let Ok(mut tables) = self.tables.lock() else {
            return Err(fault_outcome());
        };
        let handle = next_nonzero_id(&self.next_handle);
        if !tables.monitors.insert(handle) {
            return Err(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        Ok(handle)
    }

    fn alloc_mount_handle(&self, guest_path: String) -> Result<u64, ComCallOutcome> {
        let Ok(mut tables) = self.tables.lock() else {
            return Err(fault_outcome());
        };
        let handle = next_nonzero_id(&self.next_handle);
        if tables.mounts.insert(handle, guest_path).is_some() {
            return Err(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        Ok(handle)
    }

    fn get_current_process_package_identifier(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&buf_size), Some(&buf_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        write_cstr_buffer(
            &self.package_id,
            buf_size,
            buf_ptr,
            None,
            HRESULT_E_INSUFFICIENT_BUFFER,
        )
    }

    fn create_installation_monitor(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&pkg_id_ptr), Some(&out_monitor_ptr)) = (args.first(), args.get(5)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_monitor_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        match self.matches_package_id(pkg_id_ptr) {
            Ok(true) => {}
            Ok(false) => return com_outcome(HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, None),
            Err(hr) => return com_outcome(hr, None),
        }
        let monitor = match self.alloc_monitor_handle() {
            Ok(id) => id,
            Err(outcome) => return outcome,
        };
        // SAFETY: Guest `XPackageCreateInstallationMonitor` passes a writable `XPackageInstallationMonitorHandle *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_monitor_ptr, monitor) }.is_err() {
            if let Ok(mut tables) = self.tables.lock() {
                tables.monitors.retain(|&id| id != monitor);
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn close_installation_monitor(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&monitor) = args.first()
            && monitor != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.monitors.retain(|&id| id != monitor);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn get_installation_progress(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&monitor), Some(&out_progress_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_progress_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        if !tables.monitors.contains(&monitor) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        drop(tables);
        let bytes = self.total_package_bytes();
        let progress = InstallationProgress {
            total_bytes: bytes,
            installed_bytes: bytes,
            launch_bytes: bytes,
            launchable: 1,
            completed: 1,
            pad: [0; 6],
        };
        // SAFETY: Guest `XPackageGetInstallationProgress` passes a writable 32-byte 8-byte-aligned `XPackageInstallationProgress *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<InstallationProgress>(out_progress_ptr, progress) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn register_progress_changed(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&monitor), Some(&out_token_ptr)) = (args.first(), args.get(3)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        if !tables.monitors.contains(&monitor) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        drop(tables);
        write_registration_token(&self.next_token, out_token_ptr)
    }

    fn find_chunk_availability(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&pkg_id_ptr), Some(&out_avail_ptr)) = (args.first(), args.get(3)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_avail_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        match self.matches_package_id(pkg_id_ptr) {
            Ok(true) => {}
            Ok(false) => return com_outcome(HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, None),
            Err(hr) => return com_outcome(hr, None),
        }
        // SAFETY: Guest `XPackageFindChunkAvailability` passes a writable `XPackageChunkAvailability *` (`u32`) out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u32>(out_avail_ptr, CHUNK_AVAILABILITY_READY) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn validate_package_id_arg(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&pkg_id_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        match self.matches_package_id(pkg_id_ptr) {
            Ok(true) => com_outcome(HRESULT_S_OK, None),
            Ok(false) => com_outcome(HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, None),
            Err(hr) => com_outcome(hr, None),
        }
    }

    fn install_chunks_async(
        &self,
        args: &[u64],
        xasync: &XAsyncTaskQueueState,
    ) -> ComInvokeOutcome {
        let (Some(&pkg_id_ptr), Some(&async_ptr)) = (args.first(), args.get(5)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        match self.matches_package_id(pkg_id_ptr) {
            Ok(true) => {}
            Ok(false) => {
                return complete_async_hr(
                    async_ptr,
                    HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER,
                    xasync,
                );
            }
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        }
        let monitor = match self.alloc_monitor_handle() {
            Ok(id) => id,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let res = xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, monitor, Vec::new());
        if res.is_err()
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.monitors.retain(|&id| id != monitor);
        }
        completion_to_outcome(res)
    }

    fn get_mount_path(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&mount), Some(&buf_size), Some(&buf_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let guest_path = {
            let Ok(tables) = self.tables.lock() else {
                return fault_outcome();
            };
            let Some(path) = tables.mounts.get(&mount) else {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            };
            path.clone()
        };
        write_cstr_buffer(
            &guest_path,
            buf_size,
            buf_ptr,
            None,
            HRESULT_E_INSUFFICIENT_BUFFER,
        )
    }

    fn close_mount_handle(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&mount) = args.first()
            && mount != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.mounts.retain(|&id, _| id != mount);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn mount_with_ui_async(&self, args: &[u64], xasync: &XAsyncTaskQueueState) -> ComInvokeOutcome {
        let (Some(&pkg_id_ptr), Some(&async_ptr)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        match self.matches_package_id(pkg_id_ptr) {
            Ok(true) => {}
            Ok(false) => {
                return complete_async_hr(
                    async_ptr,
                    HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER,
                    xasync,
                );
            }
            Err(hr) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
        }
        let Some(root) = self.package_root.as_deref() else {
            return complete_async_hr(async_ptr, HRESULT_E_FAIL, xasync);
        };
        let Ok(guest_path) = resolve_guest_path(root, self.wineprefix.as_deref()) else {
            return complete_async_hr(async_ptr, HRESULT_E_FAIL, xasync);
        };
        let mount = match self.alloc_mount_handle(guest_path) {
            Ok(id) => id,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let res = xasync.enqueue_async_completion(async_ptr, HRESULT_S_OK, mount, Vec::new());
        if res.is_err()
            && let Ok(mut tables) = self.tables.lock()
        {
            tables.mounts.retain(|&id, _| id != mount);
        }
        completion_to_outcome(res)
    }

    fn estimate_download_size(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&pkg_id_ptr), Some(&out_size_ptr)) = (args.first(), args.get(3)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_size_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        match self.matches_package_id(pkg_id_ptr) {
            Ok(true) => {}
            Ok(false) => return com_outcome(HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER, None),
            Err(hr) => return com_outcome(hr, None),
        }
        // SAFETY: Guest `XPackageEstimateDownloadSize` passes a writable `uint64_t *` out pointer; `write_aligned` validates non-null, alignment, and bounds.
        if unsafe { write_aligned::<u64>(out_size_ptr, 0) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        if let Some(&out_confirm_ptr) = args.get(4)
            && out_confirm_ptr != 0
        {
            // SAFETY: Guest `XPackageEstimateDownloadSize` passes an optional writable `bool *` out pointer; `write_unaligned` validates non-null and non-overflowing bounds.
            if unsafe { write_unaligned::<u8>(out_confirm_ptr, 0) }.is_err() {
                return com_outcome(HRESULT_E_POINTER, None);
            }
        }
        com_outcome(HRESULT_S_OK, None)
    }
}

fn get_user_locale(args: &[u64]) -> ComCallOutcome {
    let (Some(&buf_size), Some(&buf_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    write_cstr_buffer(
        DEFAULT_USER_LOCALE,
        buf_size,
        buf_ptr,
        None,
        HRESULT_E_INSUFFICIENT_BUFFER,
    )
}
