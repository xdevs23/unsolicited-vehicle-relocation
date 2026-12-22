// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::{Actor, Flow, PublishedMap, ReplySender, WeakActorHandle};
use uvr_bridge_abi::ComInterfaceId;
use uvr_profile_core::ProfileObserver;
use uvr_runtime_core::{
    CarrierHost, FenceSignalSink, IoMetricKind, PhysicalPageStore, StreamCompletion, TelemetrySink,
};

use crate::abi::{
    DSTORAGE_DEFAULT_STAGING_BUFFER_SIZE, DStorageErrorRecord, DStorageQueueDesc, DStorageQueueInfo,
};
use crate::com::{FactoryState, OpenedFile};
use crate::error::XcrdError;
use crate::queue::QueueState;
use crate::queue_priority::QueuePriority;
use crate::queue_request::QueueAbiKind;
use crate::status::{CompletionHub, LateSlot, StatusArrayState};
use crate::uring_actor::{ActorJob, UringActor};

const HANDLE_TAG_PREFIX: u64 = 0x5556_0000_0000_0000;

pub enum QueueCommand {
    EnqueueRequest {
        handle: u64,
        req_ptr: u64,
        reply: ReplySender<()>,
    },
    EnqueueStatus {
        handle: u64,
        status_ptr: u64,
        index: usize,
        reply: ReplySender<()>,
    },
    EnqueueSignal {
        handle: u64,
        fence_ptr: u64,
        value: u64,
        reply: ReplySender<()>,
    },
    EnqueueEvent {
        handle: u64,
        event_handle: NonZeroU64,
        reply: ReplySender<()>,
    },
    SubmitQueue {
        handle: u64,
        reply: ReplySender<()>,
    },
    CancelRequestsWithTag {
        handle: u64,
        mask: u64,
        value: u64,
        reply: ReplySender<()>,
    },
    CloseQueue {
        handle: u64,
        reply: ReplySender<()>,
    },
    ReleaseQueue {
        handle: u64,
        reply: ReplySender<()>,
    },
    TakeErrorRecord {
        handle: u64,
        reply: ReplySender<Option<DStorageErrorRecord>>,
    },
    RestoreErrorRecord {
        handle: u64,
        record: DStorageErrorRecord,
    },
    QueryQueueInfo {
        handle: u64,
        reply: ReplySender<Option<DStorageQueueInfo>>,
    },
    RecordQueueError {
        handle: u64,
        hresult: u64,
        command_type: u32,
    },
}

pub enum CoordinatorCommand {
    CreateFactory {
        iface: ComInterfaceId,
        reply: ReplySender<u64>,
    },
    CreateQueue {
        factory_handle: u64,
        desc: DStorageQueueDesc,
        priority: QueuePriority,
        abi: QueueAbiKind,
        auto_submit: bool,
        reply: ReplySender<Option<u64>>,
    },
    RegisterOpenedFile {
        factory_handle: u64,
        opened: OpenedFile,
        reply: ReplySender<Option<u64>>,
    },
    RegisterStatusArray {
        factory_handle: u64,
        state: Arc<StatusArrayState>,
        reply: ReplySender<Option<u64>>,
    },
    SetDebugFlags {
        factory_handle: u64,
        flags: u32,
        reply: ReplySender<()>,
    },
    SetStagingBufferSize {
        factory_handle: u64,
        size: u32,
        reply: ReplySender<bool>,
    },
    CloseFile {
        handle: u64,
        reply: ReplySender<()>,
    },
    GetFile {
        handle: u64,
        reply: ReplySender<Option<Arc<File>>>,
    },
    ReleaseFactory {
        handle: u64,
    },
    ReleaseFile {
        handle: u64,
    },
    ReleaseStatusArray {
        handle: u64,
    },
    Queue(QueueCommand),
    SubmitStreamJob {
        job: ActorJob,
        reply: ReplySender<Result<(), XcrdError>>,
    },
    CompleteJob {
        queue_handle: u64,
        seq: u64,
        hresult: u64,
        is_cancelled: bool,
    },
}

pub(crate) struct CoordinatorDeps {
    pub(crate) status_arrays: PublishedMap<u64, StatusArrayState>,
    pub(crate) completions: CompletionHub,
    pub(crate) page_store: LateSlot<dyn PhysicalPageStore>,
    pub(crate) carrier_host: LateSlot<dyn CarrierHost>,
    pub(crate) fence_sink: LateSlot<dyn FenceSignalSink>,
    pub(crate) telemetry: LateSlot<dyn TelemetrySink>,
    pub(crate) profile_observer: LateSlot<dyn ProfileObserver>,
}

pub(crate) struct XcrdCoordinator {
    pub(crate) next_handle: u64,
    pub(crate) next_request_id: u64,
    pub(crate) factories: HashMap<u64, FactoryState>,
    pub(crate) files: HashMap<u64, Option<OpenedFile>>,
    pub(crate) status_arrays: PublishedMap<u64, StatusArrayState>,
    pub(crate) queues: HashMap<u64, QueueState>,
    pub(crate) draining_queues: HashMap<u64, QueueState>,
    pub(crate) uring: Option<UringActor>,
    pub(crate) weak: WeakActorHandle<CoordinatorCommand>,
    pub(crate) completions: CompletionHub,
    pub(crate) page_store: LateSlot<dyn PhysicalPageStore>,
    pub(crate) carrier_host: LateSlot<dyn CarrierHost>,
    pub(crate) fence_sink: LateSlot<dyn FenceSignalSink>,
    pub(crate) telemetry: LateSlot<dyn TelemetrySink>,
    pub(crate) profile_observer: LateSlot<dyn ProfileObserver>,
}

impl XcrdCoordinator {
    pub(crate) fn new(weak: WeakActorHandle<CoordinatorCommand>, deps: CoordinatorDeps) -> Self {
        Self {
            next_handle: 1,
            next_request_id: 1,
            factories: HashMap::new(),
            files: HashMap::new(),
            status_arrays: deps.status_arrays,
            queues: HashMap::new(),
            draining_queues: HashMap::new(),
            uring: None,
            weak,
            completions: deps.completions,
            page_store: deps.page_store,
            carrier_host: deps.carrier_host,
            fence_sink: deps.fence_sink,
            telemetry: deps.telemetry,
            profile_observer: deps.profile_observer,
        }
    }

    pub(crate) fn alloc_handle(&mut self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        HANDLE_TAG_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }

    pub(crate) fn alloc_request_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        id
    }

    pub(crate) fn complete_queue_job(
        &mut self,
        queue_handle: u64,
        seq: u64,
        hresult: u64,
        is_cancelled: bool,
    ) {
        if let Some(queue) = self.queues.get_mut(&queue_handle) {
            queue.finish_job(seq, hresult, is_cancelled);
            return;
        }
        if let Some(queue) = self.draining_queues.get_mut(&queue_handle) {
            queue.finish_job(seq, hresult, is_cancelled);
            if queue.in_flight == 0 {
                drop(self.draining_queues.remove(&queue_handle));
            }
        }
    }

    fn fail_jobs(&mut self, jobs: impl IntoIterator<Item = ActorJob>, err: &XcrdError) {
        let hresult = err.to_hresult();
        let status = err.to_api_status();
        for job in jobs {
            if let Some(target) = job.meta.queue_target.as_ref() {
                self.complete_queue_job(target.queue_handle, job.meta.seq, hresult, false);
            }
            if job.meta.inflight_recorded
                && let Some(sink) = job.meta.telemetry.get()
            {
                sink.record_io(IoMetricKind::InflightDone, 1, 0);
            }
            if job.meta.notify_hub {
                self.completions.push(StreamCompletion {
                    request_id: job.meta.request_id,
                    bytes_written: 0,
                    status,
                });
            }
        }
    }

    pub(crate) fn submit_jobs(&mut self, mut jobs: Vec<ActorJob>) -> Result<(), XcrdError> {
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
        if self.uring.is_none() {
            match UringActor::spawn(self.completions.clone(), self.page_store.clone()) {
                Ok(actor) => self.uring = Some(actor),
                Err(err) => {
                    self.fail_jobs(jobs, &err);
                    return Err(err);
                }
            }
        }
        let mut iter = jobs.into_iter();
        while let Some(job) = iter.next() {
            let submit_res = if let Some(actor) = self.uring.as_ref() {
                actor.submit(job)
            } else {
                Err(Box::new((job, XcrdError::WorkerExited)))
            };
            if let Err(failed) = submit_res {
                let (unsent, err) = *failed;
                self.uring = None;
                self.fail_jobs(std::iter::once(unsent).chain(iter), &err);
                return Err(err);
            }
        }
        Ok(())
    }

    fn create_factory(&mut self, iface: ComInterfaceId) -> u64 {
        let handle = self.alloc_handle(iface);
        let state = FactoryState {
            debug_flags: 0,
            staging_buffer_size: DSTORAGE_DEFAULT_STAGING_BUFFER_SIZE,
        };
        match self.factories.entry(handle) {
            Entry::Vacant(vacant) => *vacant.insert_entry(state).key(),
            Entry::Occupied(mut occupied) => {
                *occupied.get_mut() = state;
                *occupied.key()
            }
        }
    }

    fn create_queue(
        &mut self,
        factory_handle: u64,
        desc: DStorageQueueDesc,
        priority: QueuePriority,
        abi: QueueAbiKind,
        auto_submit: bool,
    ) -> Option<u64> {
        self.factories.contains_key(&factory_handle).then(|| {
            let handle = self.alloc_handle(ComInterfaceId::DStorageQueue);
            drop(
                self.queues
                    .insert(handle, QueueState::new(desc, priority, abi, auto_submit)),
            );
            handle
        })
    }

    fn register_opened_file(&mut self, factory_handle: u64, opened: OpenedFile) -> Option<u64> {
        self.factories.contains_key(&factory_handle).then(|| {
            let handle = self.alloc_handle(ComInterfaceId::DStorageFile);
            drop(self.files.insert(handle, Some(opened)));
            handle
        })
    }

    fn register_status_array(
        &mut self,
        factory_handle: u64,
        state: Arc<StatusArrayState>,
    ) -> Option<u64> {
        self.factories.contains_key(&factory_handle).then(|| {
            let handle = self.alloc_handle(ComInterfaceId::DStorageStatusArray);
            drop(self.status_arrays.insert_arc(handle, state));
            handle
        })
    }

    fn handle_command(&mut self, command: CoordinatorCommand) {
        match command {
            CoordinatorCommand::CreateFactory { iface, reply } => {
                reply.send(self.create_factory(iface));
            }
            CoordinatorCommand::CreateQueue {
                factory_handle,
                desc,
                priority,
                abi,
                auto_submit,
                reply,
            } => {
                reply.send(self.create_queue(factory_handle, desc, priority, abi, auto_submit));
            }
            CoordinatorCommand::RegisterOpenedFile {
                factory_handle,
                opened,
                reply,
            } => {
                reply.send(self.register_opened_file(factory_handle, opened));
            }
            CoordinatorCommand::RegisterStatusArray {
                factory_handle,
                state,
                reply,
            } => {
                reply.send(self.register_status_array(factory_handle, state));
            }
            CoordinatorCommand::SetDebugFlags {
                factory_handle,
                flags,
                reply,
            } => {
                if let Some(factory) = self.factories.get_mut(&factory_handle) {
                    factory.debug_flags = flags;
                }
                reply.send(());
            }
            CoordinatorCommand::SetStagingBufferSize {
                factory_handle,
                size,
                reply,
            } => {
                let updated = self.factories.get_mut(&factory_handle).is_some_and(|f| {
                    f.staging_buffer_size = size;
                    true
                });
                reply.send(updated);
            }
            CoordinatorCommand::CloseFile { handle, reply } => {
                if let Some(entry) = self.files.get_mut(&handle) {
                    *entry = None;
                }
                reply.send(());
            }
            CoordinatorCommand::GetFile { handle, reply } => {
                let file = match self.files.get(&handle) {
                    Some(Some(opened)) => Some(Arc::clone(&opened.file)),
                    _ => None,
                };
                reply.send(file);
            }
            CoordinatorCommand::ReleaseFactory { handle } => {
                self.factories.retain(|&id, _| id != handle);
            }
            CoordinatorCommand::ReleaseFile { handle } => {
                drop(self.files.remove(&handle));
            }
            CoordinatorCommand::ReleaseStatusArray { handle } => {
                drop(self.status_arrays.remove(&handle));
            }
            CoordinatorCommand::Queue(queue_command) => self.handle_queue_command(queue_command),
            CoordinatorCommand::SubmitStreamJob { mut job, reply } => {
                if job.meta.request_id == 0 {
                    job.meta.request_id = self.alloc_request_id();
                }
                let result = self.submit_jobs(vec![job]);
                reply.send(result);
            }
            CoordinatorCommand::CompleteJob {
                queue_handle,
                seq,
                hresult,
                is_cancelled,
            } => {
                self.complete_queue_job(queue_handle, seq, hresult, is_cancelled);
            }
        }
    }
}

impl Actor for XcrdCoordinator {
    type Message = CoordinatorCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        self.handle_command(message);
        Flow::Continue
    }

    fn on_stop(&mut self) {
        drop(self.uring.take());
        for queue in self.queues.values_mut() {
            queue.notify_drain_waiters();
        }
        for queue in self.draining_queues.values_mut() {
            queue.notify_drain_waiters();
        }
        self.completions.close();
    }
}
