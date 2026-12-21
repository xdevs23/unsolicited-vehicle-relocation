// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::arg_u32_at;
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, CarrierHost, ComCallOutcome, ComDispatcher,
    CreatedComObject, FenceSignalSink, IoMetricKind, IoStreamer, PhysicalPageStore, RuntimeError,
    StreamCompletion, StreamRequest, SymbolKey, TelemetrySink,
};

use crate::abi::{
    DSTORAGE_DEFAULT_STAGING_BUFFER_SIZE, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X2,
    IID_IDSTORAGE_STATUS_ARRAY, IID_IDSTORAGE_STATUS_ARRAY_X, IID_IUNKNOWN,
};
use crate::com_iid::{handle_query_interface, read_accepted_iid};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, XcrdError};
use crate::finalize::complete_job_outcome;
use crate::queue::{QueueState, read_memory_source};
use crate::status::{CompletionHub, StatusArrayState};
use crate::uring_actor::{ActorJob, JobCompletionMeta, JobDestination, JobSource, UringActor};

pub const XCRDAPI_DLL_NAME: &str = "xcrdapi.dll";
const HANDLE_TAG_PREFIX: u64 = 0x5556_0000_0000_0000;

pub(crate) struct FactoryState {
    pub(crate) debug_flags: u32,
    pub(crate) staging_buffer_size: u32,
}

pub(crate) struct OpenedFile {
    pub(crate) file: Arc<File>,
    pub(crate) path: Arc<str>,
}

pub(crate) struct ObjectTables {
    pub(crate) factories: HashMap<u64, FactoryState>,
    pub(crate) files: HashMap<u64, Option<OpenedFile>>,
    pub(crate) status_arrays: HashMap<u64, Arc<StatusArrayState>>,
    pub(crate) queues: HashMap<u64, QueueState>,
}

pub(crate) struct XcrdInner {
    next_handle: AtomicU64,
    next_request_id: AtomicU64,
    tables: Mutex<ObjectTables>,
    actor: Mutex<Option<UringActor>>,
    completions: Arc<CompletionHub>,
    pub(crate) page_store: Arc<OnceLock<Arc<dyn PhysicalPageStore>>>,
    pub(crate) carrier_host: Arc<OnceLock<Arc<dyn CarrierHost>>>,
    pub(crate) fence_sink: Arc<OnceLock<Arc<dyn FenceSignalSink>>>,
    pub(crate) telemetry: Arc<OnceLock<Arc<dyn TelemetrySink>>>,
}

impl XcrdInner {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            next_request_id: AtomicU64::new(1),
            tables: Mutex::new(ObjectTables {
                factories: HashMap::new(),
                files: HashMap::new(),
                status_arrays: HashMap::new(),
                queues: HashMap::new(),
            }),
            actor: Mutex::new(None),
            completions: Arc::new(CompletionHub::new()),
            page_store: Arc::new(OnceLock::new()),
            carrier_host: Arc::new(OnceLock::new()),
            fence_sink: Arc::new(OnceLock::new()),
            telemetry: Arc::new(OnceLock::new()),
        }
    }

    pub(crate) fn alloc_handle(&self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        HANDLE_TAG_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }

    pub(crate) fn alloc_request_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn lock_tables(&self) -> Result<MutexGuard<'_, ObjectTables>, XcrdError> {
        self.tables.lock().map_err(|_| XcrdError::StatePoisoned)
    }

    fn fail_jobs(&self, jobs: impl IntoIterator<Item = ActorJob>, err: &XcrdError) {
        let hresult = err.to_hresult();
        let status = err.to_api_status();
        for job in jobs {
            complete_job_outcome(&job.meta, Err((hresult, status)), &self.completions);
        }
    }

    pub(crate) fn submit_jobs(&self, mut jobs: Vec<ActorJob>) -> Result<(), XcrdError> {
        if jobs.is_empty() {
            return Ok(());
        }
        if let Some(sink) = self.telemetry.get()
            && sink.metrics_enabled()
        {
            let count = u64::try_from(jobs.len()).unwrap_or(u64::MAX);
            sink.record_io(IoMetricKind::InflightStart, count, 0);
            for job in &mut jobs {
                job.meta.inflight_recorded = true;
            }
        }
        let Ok(mut guard) = self.actor.lock() else {
            let err = XcrdError::StatePoisoned;
            self.fail_jobs(jobs, &err);
            return Err(err);
        };
        if guard.is_none() {
            match UringActor::spawn(Arc::clone(&self.completions), &self.page_store) {
                Ok(actor) => *guard = Some(actor),
                Err(err) => {
                    self.fail_jobs(jobs, &err);
                    return Err(err);
                }
            }
        }
        let mut iter = jobs.into_iter();
        while let Some(job) = iter.next() {
            let submit_res = if let Some(actor) = guard.as_ref() {
                actor.submit(job)
            } else {
                Err(Box::new((job, XcrdError::WorkerExited)))
            };
            if let Err(failed) = submit_res {
                let (unsent, err) = *failed;
                *guard = None;
                self.fail_jobs(std::iter::once(unsent).chain(iter), &err);
                return Err(err);
            }
        }
        Ok(())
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
                let state = {
                    let Ok(tables) = self.inner.lock_tables() else {
                        return com_hresult(1);
                    };
                    tables.status_arrays.get(&handle).map(Arc::clone)
                };
                let complete = state.is_none_or(|s| s.is_complete(index));
                com_hresult(u64::from(complete))
            }
            4 => {
                let Some(idx_u32) = arg_u32_at(args, 0) else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                let Ok(index) = usize::try_from(idx_u32) else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                let state = {
                    let Ok(tables) = self.inner.lock_tables() else {
                        return com_hresult(XcrdError::StatePoisoned.to_hresult());
                    };
                    tables.status_arrays.get(&handle).map(Arc::clone)
                };
                let hr = state.map_or(HRESULT_E_INVALIDARG, |s| s.hresult(index));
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
        let Ok(mut tables) = self.inner.lock_tables() else {
            return CallOutcome {
                status: ApiStatus::Fault,
                return_value: XcrdError::StatePoisoned.to_hresult(),
                created_object: None,
            };
        };
        let handle = self.inner.alloc_handle(iface);
        let handle = match tables.factories.entry(handle) {
            Entry::Vacant(vacant) => *vacant
                .insert_entry(FactoryState {
                    debug_flags: 0,
                    staging_buffer_size: DSTORAGE_DEFAULT_STAGING_BUFFER_SIZE,
                })
                .key(),
            Entry::Occupied(mut occupied) => {
                *occupied.get_mut() = FactoryState {
                    debug_flags: 0,
                    staging_buffer_size: DSTORAGE_DEFAULT_STAGING_BUFFER_SIZE,
                };
                *occupied.key()
            }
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
        let gate = {
            let Ok(mut tables) = self.inner.lock_tables() else {
                return;
            };
            match iface {
                XcrdInterface::Factory | XcrdInterface::FactoryX => {
                    tables.factories.retain(|&id, _| id != handle);
                    None
                }
                XcrdInterface::File => {
                    if let Some(removed) = tables.files.remove(&handle) {
                        drop(removed);
                    }
                    None
                }
                XcrdInterface::StatusArray => {
                    if let Some(removed) = tables.status_arrays.remove(&handle) {
                        drop(removed);
                    }
                    None
                }
                XcrdInterface::Queue => tables.queues.remove(&handle).map(|mut queue| {
                    queue.closed = true;
                    let (barriers, seqs) = queue.cancel_all();
                    (barriers, seqs, queue.in_flight_gate)
                }),
            }
        };
        if let Some((barriers, seqs, gate)) = gate {
            for seq in seqs {
                barriers.complete_seq(seq, crate::error::HRESULT_E_ABORT);
            }
            gate.wait_drained();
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
                queue_barriers: None,
                queue_errors: None,
                queue_in_flight: None,
                notify_hub: true,
                inflight_recorded: false,
                telemetry: Arc::clone(&self.inner.telemetry),
            },
        };
        self.inner
            .submit_jobs(vec![job])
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
