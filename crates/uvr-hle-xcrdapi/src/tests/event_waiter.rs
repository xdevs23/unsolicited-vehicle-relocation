// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

use uvr_actor::{Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplySender, spawn};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    CarrierHost, CarrierHostConsumer, CarrierVmError, ComDispatcher, DxMetricKind, DxTraceEvent,
    EventLane, FenceSignalError, FenceSignalSink, FenceSignalSinkConsumer, IoMetricKind,
    MissingApiEvent, ShaderCompileActivity, TelemetryConsumer, TelemetrySink, VaReserveMode,
};

use crate::XcrdModule;
use crate::abi::{DStorageQueueDesc, DStorageQueueInfo};
use crate::error::HRESULT_S_OK;

use super::mut_ptr_u64;

enum EventRouterCommand {
    Signal(NonZeroU64),
    Wait {
        handle: NonZeroU64,
        reply: ReplySender<()>,
    },
}

struct EventRouterActor {
    signaled: HashSet<NonZeroU64>,
    waiters: HashMap<NonZeroU64, Vec<ReplySender<()>>>,
}

impl Actor for EventRouterActor {
    type Message = EventRouterCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            EventRouterCommand::Signal(handle) => {
                if let Some(waiters) = self.waiters.remove(&handle) {
                    for waiter in waiters {
                        waiter.send(());
                    }
                } else {
                    self.signaled.extend([handle]);
                }
            }
            EventRouterCommand::Wait { handle, reply } => {
                if self.signaled.remove(&handle) {
                    reply.send(());
                } else {
                    self.waiters.entry(handle).or_default().push(reply);
                }
            }
        }
        Flow::Continue
    }
}

pub(super) struct TestEventRouter {
    next_event: AtomicU64,
    actor: ActorHandle<EventRouterCommand>,
}

impl TestEventRouter {
    pub(super) fn attach(module: &XcrdModule) -> Arc<Self> {
        let actor = match spawn(
            "uvr-xcrd-test-ev",
            Intake::unbounded(),
            EventRouterActor {
                signaled: HashSet::new(),
                waiters: HashMap::new(),
            },
        ) {
            Ok(handle) => handle,
            Err(err) => panic!("failed to spawn test event router: {err}"),
        };
        let router = Arc::new(Self {
            next_event: AtomicU64::new(0x1000),
            actor,
        });
        module.attach_carrier_host(Arc::clone(&router) as Arc<dyn CarrierHost>);
        router
    }

    pub(super) fn alloc_event(&self) -> NonZeroU64 {
        let id = self.next_event.fetch_add(1, Ordering::Relaxed);
        match NonZeroU64::new(id) {
            Some(nz) => nz,
            None => panic!("allocated zero event handle"),
        }
    }

    pub(super) fn wait_event(&self, handle: NonZeroU64) {
        if let Err(err) = self
            .actor
            .ask(|reply| EventRouterCommand::Wait { handle, reply })
        {
            panic!("test event router wait failed: {err}");
        }
    }

    pub(super) fn submit_and_wait(&self, module: &XcrdModule, queue: u64, auto_submit: bool) {
        let q_id = ComInterfaceId::DStorageQueue.as_u32();
        let event_handle = self.alloc_event();
        assert_eq!(
            module
                .invoke_com(q_id, queue, 12, &[event_handle.get()])
                .return_value,
            HRESULT_S_OK
        );
        if !auto_submit {
            assert_eq!(
                module.invoke_com(q_id, queue, 6, &[]).return_value,
                HRESULT_S_OK
            );
        }
        self.wait_event(event_handle);
    }
}

impl Drop for TestEventRouter {
    fn drop(&mut self) {
        if let Err(err) = self.actor.stop_and_wait() {
            panic!("test event router shutdown failed: {err}");
        }
    }
}

impl CarrierHost for TestEventRouter {
    fn reserve_va(
        &self,
        _base_hint: u64,
        _size: usize,
        _mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn release_va(&self, _base: u64, _size: usize) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn signal_event(&self, _: EventLane, event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
        if self
            .actor
            .tell(EventRouterCommand::Signal(event_handle))
            .is_err()
        {
            return Err(CarrierVmError::Unsupported);
        }
        Ok(())
    }

    fn create_event(
        &self,
        _manual_reset: bool,
        _initial_state: bool,
    ) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn duplicate_handle(&self, _handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn close_handle(&self, _: EventLane, _handle: NonZeroU64) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RecordedSignal {
    Event(u64),
    Fence { handle: u64, value: u64 },
}

pub(super) struct RecordingLog {
    entries: ConsistentCell<Vec<RecordedSignal>>,
    tx: Option<Sender<RecordedSignal>>,
}

impl RecordingLog {
    pub(super) fn new() -> (Arc<Self>, Receiver<RecordedSignal>) {
        let (tx, rx) = mpsc::channel();
        let log = Arc::new(Self {
            entries: ConsistentCell::new(Vec::new()),
            tx: Some(tx),
        });
        (log, rx)
    }

    pub(super) fn without_receiver() -> Arc<Self> {
        Arc::new(Self {
            entries: ConsistentCell::new(Vec::new()),
            tx: None,
        })
    }

    pub(super) fn push(&self, signal: RecordedSignal) {
        self.entries.modify(|current| {
            let mut next = current.clone();
            next.push(signal.clone());
            (next, ())
        });
        if let Some(tx) = &self.tx
            && tx.send(signal).is_err()
        {
            eprintln!("uvr-hle-xcrdapi test: recording signal receiver dropped");
        }
    }

    pub(super) fn take(&self) -> Vec<RecordedSignal> {
        self.entries.modify(|current| (Vec::new(), current.clone()))
    }
}

pub(super) struct RecordingCarrierHost {
    pub(super) log: Arc<RecordingLog>,
    pub(super) fail_with: Option<CarrierVmError>,
}

impl CarrierHost for RecordingCarrierHost {
    fn reserve_va(
        &self,
        _base_hint: u64,
        _size: usize,
        _mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn release_va(&self, _base: u64, _size: usize) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn signal_event(&self, _: EventLane, event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
        self.log.push(RecordedSignal::Event(event_handle.get()));
        match self.fail_with {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn create_event(
        &self,
        _manual_reset: bool,
        _initial_state: bool,
    ) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn duplicate_handle(&self, _handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn close_handle(&self, _: EventLane, _handle: NonZeroU64) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }
}

pub(super) struct RecordingFenceSink {
    pub(super) log: Arc<RecordingLog>,
    pub(super) fail_with: Option<FenceSignalError>,
}

impl FenceSignalSink for RecordingFenceSink {
    fn signal_fence(&self, fence_handle: u64, value: u64) -> Result<(), FenceSignalError> {
        self.log.push(RecordedSignal::Fence {
            handle: fence_handle,
            value,
        });
        match self.fail_with {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

pub(super) fn make_recording_module(
    carrier_fail: Option<CarrierVmError>,
    fence_fail: Option<FenceSignalError>,
) -> (XcrdModule, Arc<RecordingLog>, Receiver<RecordedSignal>) {
    let (log, rx) = RecordingLog::new();
    let module = XcrdModule::new();
    module.attach_carrier_host(Arc::new(RecordingCarrierHost {
        log: Arc::clone(&log),
        fail_with: carrier_fail,
    }));
    module.attach_fence_signal_sink(Arc::new(RecordingFenceSink {
        log: Arc::clone(&log),
        fail_with: fence_fail,
    }));
    (module, log, rx)
}

struct InflightDoneTelemetry {
    tx: Sender<()>,
}

impl TelemetrySink for InflightDoneTelemetry {
    fn metrics_enabled(&self) -> bool {
        true
    }

    fn record_dx_metric(&self, _: DxMetricKind, _: u64) {}

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _: DxTraceEvent<'_>) {}

    fn record_io(&self, kind: IoMetricKind, _: u64, _: u64) {
        if kind == IoMetricKind::InflightDone && self.tx.send(()).is_err() {
            eprintln!("uvr-hle-xcrdapi test: inflight waiter receiver dropped");
        }
    }

    fn record_io_file(&self, _: &str, _: u64) {}

    fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
    fn record_missing_api(&self, _: MissingApiEvent<'_>) {}

    fn set_shader_compile_activity(&self, _: u64, _: Option<ShaderCompileActivity>) {}
}

pub(super) struct InflightDoneWaiter {
    rx: Receiver<()>,
}

impl InflightDoneWaiter {
    pub(super) fn attach(module: &XcrdModule) -> Self {
        let (tx, rx) = mpsc::channel();
        module.attach_telemetry(Arc::new(InflightDoneTelemetry { tx }));
        Self { rx }
    }

    pub(super) fn wait_one_and_sync(&self, module: &XcrdModule, queue: u64) -> DStorageQueueInfo {
        if let Err(err) = self.rx.recv() {
            panic!("inflight completion channel closed before job finished: {err}");
        }
        let mut qinfo = DStorageQueueInfo {
            desc: DStorageQueueDesc {
                source_type: 0,
                capacity: 0,
                priority: 0,
                pad0: 0,
                pad1: 0,
                name_ptr: 0,
                device_ptr: 0,
            },
            empty_slot_count: 0,
            request_count_until_auto_submit: 0,
            reserved: 0,
        };
        assert_eq!(
            module
                .invoke_com(
                    ComInterfaceId::DStorageQueue.as_u32(),
                    queue,
                    11,
                    &[mut_ptr_u64(&raw mut qinfo)],
                )
                .return_value,
            HRESULT_S_OK
        );
        qinfo
    }
}
