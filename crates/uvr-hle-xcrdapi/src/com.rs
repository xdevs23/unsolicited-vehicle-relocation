// SPDX-License-Identifier: MIT

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use uvr_actor::{
    ActorHandle, Intake, OnceInit, PublishedMap, PublishedMapReader, ReplySender, spawn_with_weak,
};
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::arg_u32_at;
use uvr_profile_core::ProfileObserver;
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, CarrierHost, ComCallOutcome, ComDispatcher,
    CreatedComObject, FenceSignalSink, IoStreamer, PhysicalPageStore, RuntimeError,
    StreamCompletion, StreamRequest, SymbolKey, TelemetrySink,
};

use crate::abi::{
    IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X2, IID_IDSTORAGE_STATUS_ARRAY,
    IID_IDSTORAGE_STATUS_ARRAY_X, IID_IUNKNOWN,
};
use crate::com_iid::{handle_query_interface, read_accepted_iid};
use crate::coordinator::{CoordinatorCommand, CoordinatorDeps, QueueCommand, XcrdCoordinator};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, XcrdError};
use crate::profile_observe::resolve_canonical_game_root;
use crate::queue::read_memory_source;
use crate::queue_priority::QueuePriority;
use crate::status::{CompletionHub, LateSlot, StatusArrayState};
use crate::uring_actor::{ActorJob, JobCompletionMeta, JobDestination, JobSource};

pub const XCRDAPI_DLL_NAME: &str = "xcrdapi.dll";

pub(crate) struct FactoryState {
    pub(crate) debug_flags: u32,
    pub(crate) staging_buffer_size: u32,
}

pub(crate) struct OpenedFile {
    pub(crate) file: Arc<File>,
    pub(crate) path: Arc<str>,
    pub(crate) rel_path: Option<Arc<str>>,
}

pub(crate) struct XcrdInner {
    coordinator: Option<ActorHandle<CoordinatorCommand>>,
    status_arrays: PublishedMapReader<u64, StatusArrayState>,
    completions: CompletionHub,
    pub(crate) page_store: LateSlot<dyn PhysicalPageStore>,
    pub(crate) carrier_host: LateSlot<dyn CarrierHost>,
    pub(crate) fence_sink: LateSlot<dyn FenceSignalSink>,
    pub(crate) telemetry: LateSlot<dyn TelemetrySink>,
    pub(crate) profile_observer: LateSlot<dyn ProfileObserver>,
    game_root: OnceInit<Option<PathBuf>>,
}

impl XcrdInner {
    fn new() -> Self {
        let status_arrays = PublishedMap::new();
        let status_reader = status_arrays.reader();
        let completions = CompletionHub::new();
        let page_store = LateSlot::new();
        let carrier_host = LateSlot::new();
        let fence_sink = LateSlot::new();
        let telemetry = LateSlot::new();
        let profile_observer = LateSlot::new();
        let deps = CoordinatorDeps {
            status_arrays,
            completions: completions.clone(),
            page_store: page_store.clone(),
            carrier_host: carrier_host.clone(),
            fence_sink: fence_sink.clone(),
            telemetry: telemetry.clone(),
            profile_observer: profile_observer.clone(),
        };
        let coordinator =
            match spawn_with_weak("uvr-xcrd-coord", Intake::unbounded(), move |weak| {
                XcrdCoordinator::new(weak, deps)
            }) {
                Ok(handle) => Some(handle),
                Err(err) => {
                    eprintln!("uvr-hle-xcrdapi: failed to spawn coordinator actor: {err}");
                    None
                }
            };
        Self {
            coordinator,
            status_arrays: status_reader,
            completions,
            page_store,
            carrier_host,
            fence_sink,
            telemetry,
            profile_observer,
            game_root: OnceInit::new(),
        }
    }

    pub(crate) fn cached_game_root(&self) -> Option<&Path> {
        self.game_root
            .get_or_init(resolve_canonical_game_root)
            .as_deref()
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, XcrdError>
    where
        F: FnOnce(ReplySender<R>) -> CoordinatorCommand,
        R: Send + 'static,
    {
        let Some(handle) = self.coordinator.as_ref() else {
            return Err(XcrdError::ActorStopped);
        };
        handle.ask(build).map_err(|_| XcrdError::ActorStopped)
    }

    pub(crate) fn tell(&self, command: CoordinatorCommand) -> Result<(), XcrdError> {
        let Some(handle) = self.coordinator.as_ref() else {
            return Err(XcrdError::ActorStopped);
        };
        handle.tell(command).map_err(|_| XcrdError::ActorStopped)
    }
}

impl Drop for XcrdInner {
    fn drop(&mut self) {
        if let Some(handle) = self.coordinator.take()
            && let Err(err) = handle.stop_and_wait()
        {
            eprintln!("uvr-hle-xcrdapi: failed waiting for coordinator shutdown: {err}");
        }
    }
}

#[derive(Clone)]
pub struct XcrdModule {
    pub(crate) inner: Arc<XcrdInner>,
}

impl XcrdModule {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(XcrdInner::new()),
        }
    }

    fn invoke_factory(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => handle_query_interface(
                ComInterfaceId::DStorageFactory,
                handle,
                args,
                &[IID_IUNKNOWN, IID_IDSTORAGE_FACTORY],
                &self.inner.telemetry,
            ),
            3 => self.factory_create_queue(handle, args),
            4 => self.factory_open_file(handle, args),
            5 => self.factory_create_status_array(handle, args),
            6 => self.factory_set_debug_flags(handle, args),
            7 => self.factory_set_staging_buffer_size(handle, args),
            _ => com_not_impl(),
        }
    }

    fn invoke_status_array(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => handle_query_interface(
                ComInterfaceId::DStorageStatusArray,
                handle,
                args,
                &[
                    IID_IUNKNOWN,
                    IID_IDSTORAGE_STATUS_ARRAY,
                    IID_IDSTORAGE_STATUS_ARRAY_X,
                ],
                &self.inner.telemetry,
            ),
            3 => {
                let Some(idx_u32) = arg_u32_at(args, 0) else {
                    return com_hresult(1);
                };
                let Ok(index) = usize::try_from(idx_u32) else {
                    return com_hresult(1);
                };
                let complete = self
                    .inner
                    .status_arrays
                    .get(&handle)
                    .is_none_or(|state| state.is_complete(index));
                com_hresult(u64::from(complete))
            }
            4 => {
                let Some(idx_u32) = arg_u32_at(args, 0) else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                let Ok(index) = usize::try_from(idx_u32) else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                let hr = self
                    .inner
                    .status_arrays
                    .get(&handle)
                    .map_or(HRESULT_E_INVALIDARG, |state| state.hresult(index));
                com_hresult(hr)
            }
            _ => com_not_impl(),
        }
    }
}

impl Default for XcrdModule {
    fn default() -> Self {
        Self::new()
    }
}

impl ApiModule for XcrdModule {
    fn dll_name(&self) -> &'static str {
        XCRDAPI_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        };
        if name != "DStorageGetFactory" {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        }
        let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
            return CallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_E_INVALIDARG,
                created_object: None,
            };
        };
        let riid = match read_accepted_iid(
            riid_ptr,
            ppv_ptr,
            &[
                IID_IUNKNOWN,
                IID_IDSTORAGE_FACTORY,
                IID_IDSTORAGE_FACTORY_X2,
            ],
            &self.inner.telemetry,
        ) {
            Ok(guid) => guid,
            Err(hr) => {
                return CallOutcome {
                    status: ApiStatus::Ok,
                    return_value: hr,
                    created_object: None,
                };
            }
        };
        let iface = if riid == IID_IDSTORAGE_FACTORY_X2 {
            ComInterfaceId::DStorageFactoryX
        } else {
            ComInterfaceId::DStorageFactory
        };
        let Ok(handle) = self
            .inner
            .ask(|reply| CoordinatorCommand::CreateFactory { iface, reply })
        else {
            return CallOutcome {
                status: ApiStatus::Fault,
                return_value: XcrdError::ActorStopped.to_hresult(),
                created_object: None,
            };
        };
        CallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: iface.as_u32(),
                handle,
                out_arg_index: 1,
                flags: 0,
            }),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum XcrdInterface {
    Factory,
    FactoryX,
    Queue,
    File,
    StatusArray,
}

impl XcrdInterface {
    fn from_raw(iface_id: u32) -> Option<Self> {
        match ComInterfaceId::from_u32(iface_id) {
            Some(ComInterfaceId::DStorageFactory) => Some(Self::Factory),
            Some(ComInterfaceId::DStorageFactoryX) => Some(Self::FactoryX),
            Some(ComInterfaceId::DStorageQueue) => Some(Self::Queue),
            Some(ComInterfaceId::DStorageFile) => Some(Self::File),
            Some(ComInterfaceId::DStorageStatusArray) => Some(Self::StatusArray),
            _ => None,
        }
    }
}

impl ComDispatcher for XcrdModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        XcrdInterface::from_raw(iface_id).is_some()
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match XcrdInterface::from_raw(iface_id) {
            Some(XcrdInterface::Factory) => self.invoke_factory(handle, slot, args),
            Some(XcrdInterface::FactoryX) => self.invoke_factory_x(handle, slot, args),
            Some(XcrdInterface::Queue) => self.invoke_queue(handle, slot, args),
            Some(XcrdInterface::File) => self.invoke_file(handle, slot, args),
            Some(XcrdInterface::StatusArray) => self.invoke_status_array(handle, slot, args),
            None => com_not_impl(),
        }
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        let Some(iface) = XcrdInterface::from_raw(iface_id) else {
            return;
        };
        let result = match iface {
            XcrdInterface::Factory | XcrdInterface::FactoryX => self
                .inner
                .tell(CoordinatorCommand::ReleaseFactory { handle }),
            XcrdInterface::File => self.inner.tell(CoordinatorCommand::ReleaseFile { handle }),
            XcrdInterface::StatusArray => self
                .inner
                .tell(CoordinatorCommand::ReleaseStatusArray { handle }),
            XcrdInterface::Queue => self.inner.ask(|reply| {
                CoordinatorCommand::Queue(QueueCommand::ReleaseQueue { handle, reply })
            }),
        };
        if let Err(err) = result {
            eprintln!("uvr-hle-xcrdapi: release_com failed: {err}");
        }
    }
}

impl IoStreamer for XcrdModule {
    fn submit(&self, request: StreamRequest) -> Result<(), RuntimeError> {
        let compressed_len = usize::try_from(request.compressed_size)
            .map_err(|_| XcrdError::InvalidArgument.into_runtime_error())?;
        let uncompressed_len = usize::try_from(request.uncompressed_size)
            .map_err(|_| XcrdError::InvalidArgument.into_runtime_error())?;
        let bytes = read_memory_source(request.source_offset, compressed_len)
            .map_err(XcrdError::into_runtime_error)?;
        let job = ActorJob {
            source: JobSource::Memory { bytes },
            meta: JobCompletionMeta {
                request_id: request.request_id,
                seq: 0,
                uncompressed_len,
                codec: request.codec,
                destination: JobDestination::VirtualAddress(request.destination_address),
                cancelled: Arc::new(AtomicBool::new(false)),
                priority: QueuePriority::from_stream_priority(request.priority),
                queue_target: None,
                notify_hub: true,
                inflight_recorded: false,
                telemetry: self.inner.telemetry.clone(),
                profile_observer: self.inner.profile_observer.clone(),
            },
        };
        self.inner
            .ask(|reply| CoordinatorCommand::SubmitStreamJob { job, reply })
            .and_then(|res| res)
            .map_err(XcrdError::into_runtime_error)
    }

    fn wait_completion(&self) -> Result<Option<StreamCompletion>, RuntimeError> {
        self.inner
            .completions
            .wait_next()
            .map_err(XcrdError::into_runtime_error)
    }
}

pub(crate) const fn com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) const fn com_not_impl() -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}

pub(crate) const fn com_created(
    iface: ComInterfaceId,
    handle: u64,
    out_arg_index: u16,
) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value: HRESULT_S_OK,
        created_object: Some(CreatedComObject {
            iface_id: iface.as_u32(),
            handle,
            out_arg_index,
            flags: 0,
        }),
    }
}
