// SPDX-License-Identifier: MIT

use std::error::Error as _;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_aligned, read_utf16_nul, write_aligned};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    ByHandleFileInformation, DSTORAGE_MAX_QUEUE_CAPACITY, DSTORAGE_SOURCE_FILE,
    DSTORAGE_SOURCE_MEMORY, DStorageQueueDesc, FILE_ATTRIBUTE_NORMAL, IID_IDSTORAGE_FACTORY,
    IID_IDSTORAGE_FACTORY_X2, IID_IDSTORAGE_FILE, IID_IDSTORAGE_FILE_X, IID_IDSTORAGE_QUEUE,
    IID_IDSTORAGE_QUEUE_X2, IID_IDSTORAGE_QUEUE1, IID_IDSTORAGE_QUEUE2, IID_IDSTORAGE_STATUS_ARRAY,
    IID_IDSTORAGE_STATUS_ARRAY_X, IID_IUNKNOWN, system_time_to_filetime, translate_win32_path,
};
use crate::com::{OpenedFile, XcrdModule, com_created, com_hresult, com_not_impl};
use crate::com_iid::{check_iid_and_ppv, handle_query_interface, read_accepted_iid};
use crate::coordinator::CoordinatorCommand;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK, XcrdError};
use crate::profile_observe::relative_path_under_canonical_root;
use crate::queue_priority::QueuePriority;
use crate::queue_request::QueueAbiKind;
use crate::status::StatusArrayState;

pub(crate) fn log_xcrd_error(err: &XcrdError) {
    if let Some(source) = err.source() {
        eprintln!("uvr-hle-xcrdapi: {err} (cause: {source})");
    } else {
        eprintln!("uvr-hle-xcrdapi: {err}");
    }
}

impl XcrdModule {
    pub(crate) fn invoke_factory_x(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => handle_query_interface(
                ComInterfaceId::DStorageFactoryX,
                handle,
                args,
                &[
                    IID_IUNKNOWN,
                    IID_IDSTORAGE_FACTORY,
                    IID_IDSTORAGE_FACTORY_X2,
                ],
                &self.inner.telemetry,
            ),
            3 => self.factory_create_queue_with_abi(handle, args, QueueAbiKind::ConsoleX, false),
            10 => self.factory_create_queue_with_abi(handle, args, QueueAbiKind::ConsoleX, true),
            4 => self.factory_open_file(handle, args),
            5 => self.factory_create_status_array(handle, args),
            6 | 9 => com_hresult(HRESULT_S_OK),
            7 => self.factory_set_debug_flags(handle, args),
            8 => self.factory_set_staging_buffer_size(handle, args),
            _ => com_not_impl(),
        }
    }

    pub(crate) fn factory_create_queue(&self, factory_handle: u64, args: &[u64]) -> ComCallOutcome {
        self.factory_create_queue_with_abi(factory_handle, args, QueueAbiKind::Pc, false)
    }

    pub(crate) fn factory_create_queue_with_abi(
        &self,
        factory_handle: u64,
        args: &[u64],
        default_abi: QueueAbiKind,
        allow_auto_submit_field: bool,
    ) -> ComCallOutcome {
        let (Some(&desc_ptr), Some(&riid_ptr), Some(&ppv_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let riid = match read_accepted_iid(
            riid_ptr,
            ppv_ptr,
            &[
                IID_IUNKNOWN,
                IID_IDSTORAGE_QUEUE,
                IID_IDSTORAGE_QUEUE1,
                IID_IDSTORAGE_QUEUE2,
                IID_IDSTORAGE_QUEUE_X2,
            ],
            &self.inner.telemetry,
        ) {
            Ok(guid) => guid,
            Err(hr) => return com_hresult(hr),
        };
        // SAFETY: Caller passes a `const DSTORAGE_QUEUE_DESC *` pointer valid for `CreateQueue`.
        let Ok(desc) = (unsafe { read_aligned::<DStorageQueueDesc>(desc_ptr) }) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let valid_source = desc.source_type == u64::from(DSTORAGE_SOURCE_FILE)
            || desc.source_type == u64::from(DSTORAGE_SOURCE_MEMORY);
        if !valid_source || desc.capacity == 0 || desc.capacity > DSTORAGE_MAX_QUEUE_CAPACITY {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let Some(priority) = QueuePriority::from_dstorage(desc.priority) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let abi = if riid == IID_IDSTORAGE_QUEUE_X2 {
            QueueAbiKind::ConsoleX
        } else {
            default_abi
        };
        let auto_submit = allow_auto_submit_field && desc.device_ptr != 0;
        let Ok(queue_handle) = self.inner.ask(|reply| CoordinatorCommand::CreateQueue {
            factory_handle,
            desc,
            priority,
            abi,
            auto_submit,
            reply,
        }) else {
            return com_hresult(XcrdError::ActorStopped.to_hresult());
        };
        let Some(queue_handle) = queue_handle else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        com_created(ComInterfaceId::DStorageQueue, queue_handle, 2)
    }

    pub(crate) fn factory_open_file(&self, factory_handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&path_ptr), Some(&riid_ptr), Some(&ppv_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(hr) = check_iid_and_ppv(
            riid_ptr,
            ppv_ptr,
            &[IID_IUNKNOWN, IID_IDSTORAGE_FILE, IID_IDSTORAGE_FILE_X],
            &self.inner.telemetry,
        ) {
            return com_hresult(hr);
        }
        // SAFETY: Caller passes a NUL-terminated UTF-16 Win32 file path pointer valid for `OpenFile`.
        let Ok(decoded) = (unsafe { read_utf16_nul(path_ptr) }) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let host_path = match translate_win32_path(&decoded) {
            Ok(path) => path,
            Err(err) => {
                log_xcrd_error(&err);
                return com_hresult(err.to_hresult());
            }
        };
        let file = match File::open(&host_path) {
            Ok(opened) => Arc::new(opened),
            Err(source) => {
                let err = XcrdError::Io {
                    operation: "open file",
                    source,
                };
                log_xcrd_error(&err);
                return com_hresult(err.to_hresult());
            }
        };
        let rel_path = if self.inner.profile_observer.is_attached() {
            self.inner
                .cached_game_root()
                .and_then(|root| relative_path_under_canonical_root(&host_path, root))
        } else {
            None
        };
        let opened = OpenedFile {
            file,
            path: Arc::from(host_path.to_string_lossy()),
            rel_path,
        };
        let Ok(file_handle) = self
            .inner
            .ask(|reply| CoordinatorCommand::RegisterOpenedFile {
                factory_handle,
                opened,
                reply,
            })
        else {
            return com_hresult(XcrdError::ActorStopped.to_hresult());
        };
        let Some(file_handle) = file_handle else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        com_created(ComInterfaceId::DStorageFile, file_handle, 2)
    }

    pub(crate) fn factory_create_status_array(
        &self,
        factory_handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let (Some(cap_u32), Some(&riid_ptr), Some(&ppv_ptr)) =
            (arg_u32_at(args, 0), args.get(2), args.get(3))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(hr) = check_iid_and_ppv(
            riid_ptr,
            ppv_ptr,
            &[
                IID_IUNKNOWN,
                IID_IDSTORAGE_STATUS_ARRAY,
                IID_IDSTORAGE_STATUS_ARRAY_X,
            ],
            &self.inner.telemetry,
        ) {
            return com_hresult(hr);
        }
        let Ok(capacity) = usize::try_from(cap_u32) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let state = match StatusArrayState::new(capacity) {
            Ok(created) => Arc::new(created),
            Err(err) => {
                log_xcrd_error(&err);
                return com_hresult(err.to_hresult());
            }
        };
        let Ok(status_handle) = self
            .inner
            .ask(|reply| CoordinatorCommand::RegisterStatusArray {
                factory_handle,
                state,
                reply,
            })
        else {
            return com_hresult(XcrdError::ActorStopped.to_hresult());
        };
        let Some(status_handle) = status_handle else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        com_created(ComInterfaceId::DStorageStatusArray, status_handle, 3)
    }

    pub(crate) fn factory_set_debug_flags(
        &self,
        factory_handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let Some(flags) = arg_u32_at(args, 0) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if self
            .inner
            .ask(|reply| CoordinatorCommand::SetDebugFlags {
                factory_handle,
                flags,
                reply,
            })
            .is_err()
        {
            eprintln!("uvr-hle-xcrdapi: coordinator stopped during SetDebugFlags");
        }
        com_hresult(HRESULT_S_OK)
    }

    pub(crate) fn factory_set_staging_buffer_size(
        &self,
        factory_handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let Some(size) = arg_u32_at(args, 0) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if size == 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let Ok(updated) = self
            .inner
            .ask(|reply| CoordinatorCommand::SetStagingBufferSize {
                factory_handle,
                size,
                reply,
            })
        else {
            return com_hresult(XcrdError::ActorStopped.to_hresult());
        };
        if !updated {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        com_hresult(HRESULT_S_OK)
    }

    pub(crate) fn invoke_file(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => handle_query_interface(
                ComInterfaceId::DStorageFile,
                handle,
                args,
                &[IID_IUNKNOWN, IID_IDSTORAGE_FILE, IID_IDSTORAGE_FILE_X],
                &self.inner.telemetry,
            ),
            3 => {
                if self
                    .inner
                    .ask(|reply| CoordinatorCommand::CloseFile { handle, reply })
                    .is_err()
                {
                    eprintln!("uvr-hle-xcrdapi: coordinator stopped during CloseFile");
                }
                com_hresult(HRESULT_S_OK)
            }
            4 => self.file_get_information(handle, args),
            _ => com_not_impl(),
        }
    }

    fn file_get_information(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&info_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if info_ptr == 0 {
            return com_hresult(HRESULT_E_POINTER);
        }
        let Ok(file) = self
            .inner
            .ask(|reply| CoordinatorCommand::GetFile { handle, reply })
        else {
            return com_hresult(XcrdError::ActorStopped.to_hresult());
        };
        let Some(file) = file else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let meta = match file.metadata() {
            Ok(m) => m,
            Err(source) => {
                let err = XcrdError::Io {
                    operation: "file metadata",
                    source,
                };
                log_xcrd_error(&err);
                return com_hresult(err.to_hresult());
            }
        };
        let size = meta.len();
        let [s0, s1, s2, s3, s4, s5, s6, s7] = size.to_le_bytes();
        let inode = meta.ino();
        let [i0, i1, i2, i3, i4, i5, i6, i7] = inode.to_le_bytes();
        let (ct_low, ct_high) = system_time_to_filetime(meta.created().ok());
        let (at_low, at_high) = system_time_to_filetime(meta.accessed().ok());
        let (wt_low, wt_high) = system_time_to_filetime(meta.modified().ok());
        let info = ByHandleFileInformation {
            file_attributes: FILE_ATTRIBUTE_NORMAL,
            creation_time_low: ct_low,
            creation_time_high: ct_high,
            last_access_time_low: at_low,
            last_access_time_high: at_high,
            last_write_time_low: wt_low,
            last_write_time_high: wt_high,
            volume_serial_number: u32::try_from(meta.dev()).unwrap_or(0),
            file_size_high: u32::from_le_bytes([s4, s5, s6, s7]),
            file_size_low: u32::from_le_bytes([s0, s1, s2, s3]),
            number_of_links: u32::try_from(meta.nlink()).unwrap_or(1),
            file_index_high: u32::from_le_bytes([i4, i5, i6, i7]),
            file_index_low: u32::from_le_bytes([i0, i1, i2, i3]),
        };
        // SAFETY: Caller passes a writable `BY_HANDLE_FILE_INFORMATION *` pointer; `write_aligned` verifies non-null and alignment.
        if unsafe { write_aligned(info_ptr, info) }.is_err() {
            return com_hresult(HRESULT_E_POINTER);
        }
        com_hresult(HRESULT_S_OK)
    }
}
