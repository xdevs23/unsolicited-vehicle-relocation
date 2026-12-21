// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::thread::ThreadId;

use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, ReplyReceiver, ReplySender, reply_channel, spawn,
};
use uvr_gfx_core::{
    CreatedPipeline, GfxError, InputElementSummary, MemoryBudget, MemoryPressure, PipelineHandle,
    PipelineLayoutDesc, PipelineLinkMode, PipelineRasterizerSummary, PipelineTimestampSample,
    PixelFormat, SubmissionTicket,
};

use crate::cache_actor::map_actor_ask_error;

#[derive(Clone, Default)]
pub enum MockTicketMode {
    #[default]
    AlwaysCompleted,
    Explicit(HashSet<SubmissionTicket>),
}

#[derive(Clone, Copy, Default)]
pub enum MockGateBehavior {
    #[default]
    Normal,
    Panic,
    GateOnCall {
        target_call: usize,
        open: bool,
    },
}

pub type MockLtoBehavior = MockGateBehavior;
pub type MockExportBehavior = MockGateBehavior;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockDeviceEvent {
    ExportStart,
    ExportEnd,
    WaitIdle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MockCacheHitKind {
    PreRasterLibrary,
    FragmentShaderLibrary,
    LinkedGraphics,
    MonolithicGraphics,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MockTimestampState {
    pub enabled: bool,
    pub fail_drain: bool,
}

#[derive(Clone, Default)]
pub struct MockDeviceCounters {
    pub next_id: u64,
    pub wait_idle_calls: usize,
    pub wait_idle_before_first_destroy: bool,
    pub layouts_created: usize,
    pub layouts_destroyed: usize,
    pub vi_libs_created: usize,
    pub pr_libs_created: usize,
    pub fs_libs_created: usize,
    pub fo_libs_created: usize,
    pub last_vi_elements: Vec<InputElementSummary>,
    pub last_vi_strides: Vec<u32>,
    pub last_layout_desc: Option<PipelineLayoutDesc>,
    pub last_pr_rasterizer: Option<PipelineRasterizerSummary>,
    pub last_fo_color_formats: Vec<PixelFormat>,
    pub last_link_lib_count: usize,
    pub libs_destroyed: usize,
    pub fast_links: usize,
    pub lto_links: usize,
    pub monolithic_created: usize,
    pub compute_created: usize,
    pub pipelines_destroyed: usize,
    pub destroyed_pipeline_handles: Vec<PipelineHandle>,
    pub refresh_budget_calls: usize,
    pub memory_budgets: Option<Vec<MemoryBudget>>,
    pub memory_pressure: Option<MemoryPressure>,
    pub exported_cache_blob: Vec<u8>,
    pub imported_cache_blobs: Vec<Vec<u8>>,
    pub export_calls: usize,
    pub export_in_flight: usize,
    pub export_callers: Vec<(ThreadId, Option<i32>)>,
    pub wait_idle_during_export: bool,
    pub lifecycle_events: Vec<MockDeviceEvent>,
    pub export_behavior: MockExportBehavior,
    pub ticket_mode: MockTicketMode,
    pub lto_behavior: MockLtoBehavior,
    pub fast_link_rendezvous: usize,
    pub driver_cache_hits: HashSet<MockCacheHitKind>,
    pub timestamps: MockTimestampState,
    pub timestamp_toggles: Vec<bool>,
    pub pending_timestamps: Vec<PipelineTimestampSample>,
}

impl MockDeviceCounters {
    pub fn alloc_nz(&mut self) -> Result<NonZeroU64, GfxError> {
        self.next_id += 1;
        NonZeroU64::new(self.next_id).ok_or(GfxError::HandleSpaceExhausted)
    }

    pub fn note_destroy(&mut self) {
        if self.pipelines_destroyed == 0 && self.libs_destroyed == 0 && self.layouts_destroyed == 0
        {
            self.wait_idle_before_first_destroy = self.wait_idle_calls > 0;
        }
    }
}

pub enum LinkAction {
    Panic,
    Proceed {
        created: Result<CreatedPipeline, GfxError>,
        gate: Option<ReplyReceiver<()>>,
    },
}

pub enum ExportAction {
    Panic,
    Proceed {
        blob: Vec<u8>,
        gate: Option<ReplyReceiver<()>>,
    },
}

type CounterMutator = Box<dyn FnOnce(&mut MockDeviceCounters) + Send + 'static>;

enum MockDeviceMsg {
    Snapshot(ReplySender<MockDeviceCounters>),
    Update {
        mutate: CounterMutator,
        reply: ReplySender<()>,
    },
    WaitLtoCount {
        target: usize,
        reply: ReplySender<()>,
    },
    WaitExportCalls {
        target: usize,
        reply: ReplySender<()>,
    },
    WaitIdleCalls {
        target: usize,
        reply: ReplySender<()>,
    },
    LinkGraphics {
        lib_count: usize,
        mode: PipelineLinkMode,
        reply: ReplySender<LinkAction>,
    },
    ExportStart {
        thread_id: ThreadId,
        nice: Option<i32>,
        reply: ReplySender<ExportAction>,
    },
    ExportEnd(ReplySender<()>),
    WaitIdle(ReplySender<()>),
}

struct MockDeviceActor {
    counters: MockDeviceCounters,
    lto_count_waiters: Vec<(usize, ReplySender<()>)>,
    export_call_waiters: Vec<(usize, ReplySender<()>)>,
    wait_idle_waiters: Vec<(usize, ReplySender<()>)>,
    lto_gate_waiters: Vec<(usize, ReplySender<()>)>,
    export_gate_waiters: Vec<(usize, ReplySender<()>)>,
    fast_link_waiters: Vec<ReplySender<()>>,
}

impl MockDeviceActor {
    fn wake_count_waiters(waiters: &mut Vec<(usize, ReplySender<()>)>, current: usize) {
        let mut remaining = Vec::new();
        for (target, reply) in waiters.drain(..) {
            if current >= target {
                reply.send(());
            } else {
                remaining.push((target, reply));
            }
        }
        *waiters = remaining;
    }

    fn wake_gate_list(waiters: &mut Vec<(usize, ReplySender<()>)>, behavior: MockGateBehavior) {
        let mut remaining = Vec::new();
        for (call, reply) in waiters.drain(..) {
            let blocked = matches!(
                behavior,
                MockGateBehavior::GateOnCall {
                    target_call,
                    open: false,
                } if target_call == call
            );
            if blocked {
                remaining.push((call, reply));
            } else {
                reply.send(());
            }
        }
        *waiters = remaining;
    }

    fn wake_gates(&mut self) {
        Self::wake_gate_list(&mut self.lto_gate_waiters, self.counters.lto_behavior);
        Self::wake_gate_list(&mut self.export_gate_waiters, self.counters.export_behavior);
    }

    fn handle_link_graphics(&mut self, lib_count: usize, mode: PipelineLinkMode) -> LinkAction {
        let mut gate = None;
        match mode {
            PipelineLinkMode::FastLink => {
                self.counters.fast_links += 1;
                if self.counters.fast_link_rendezvous > 1 {
                    let (tx, rx) = reply_channel();
                    self.fast_link_waiters.push(tx);
                    if self.fast_link_waiters.len() >= self.counters.fast_link_rendezvous {
                        self.counters.fast_link_rendezvous = 0;
                        for waiter in self.fast_link_waiters.drain(..) {
                            waiter.send(());
                        }
                    }
                    gate = Some(rx);
                }
            }
            PipelineLinkMode::LinkTimeOptimized => {
                if matches!(self.counters.lto_behavior, MockLtoBehavior::Panic) {
                    return LinkAction::Panic;
                }
                self.counters.lto_links += 1;
                let current_call = self.counters.lto_links;
                Self::wake_count_waiters(&mut self.lto_count_waiters, current_call);
                if matches!(
                    self.counters.lto_behavior,
                    MockLtoBehavior::GateOnCall {
                        target_call,
                        open: false,
                    } if target_call == current_call
                ) {
                    let (tx, rx) = reply_channel();
                    self.lto_gate_waiters.push((current_call, tx));
                    gate = Some(rx);
                }
            }
        }
        self.counters.last_link_lib_count = lib_count;
        let driver_cache_hit = self
            .counters
            .driver_cache_hits
            .contains(&MockCacheHitKind::LinkedGraphics);
        let created = self.counters.alloc_nz().map(|id| CreatedPipeline {
            handle: PipelineHandle::new(id),
            driver_cache_hit,
        });
        LinkAction::Proceed { created, gate }
    }

    fn handle_export_start(&mut self, thread_id: ThreadId, nice: Option<i32>) -> ExportAction {
        self.counters.export_callers.push((thread_id, nice));
        if matches!(self.counters.export_behavior, MockExportBehavior::Panic) {
            self.counters.export_calls += 1;
            Self::wake_count_waiters(&mut self.export_call_waiters, self.counters.export_calls);
            return ExportAction::Panic;
        }
        self.counters.export_calls += 1;
        self.counters.export_in_flight += 1;
        self.counters
            .lifecycle_events
            .push(MockDeviceEvent::ExportStart);
        let current_call = self.counters.export_calls;
        let blob = self.counters.exported_cache_blob.clone();
        Self::wake_count_waiters(&mut self.export_call_waiters, current_call);
        let gate = if matches!(
            self.counters.export_behavior,
            MockExportBehavior::GateOnCall {
                target_call,
                open: false,
            } if target_call == current_call
        ) {
            let (tx, rx) = reply_channel();
            self.export_gate_waiters.push((current_call, tx));
            Some(rx)
        } else {
            None
        };
        ExportAction::Proceed { blob, gate }
    }
}

impl Actor for MockDeviceActor {
    type Message = MockDeviceMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            MockDeviceMsg::Snapshot(reply) => reply.send(self.counters.clone()),
            MockDeviceMsg::Update { mutate, reply } => {
                mutate(&mut self.counters);
                self.wake_gates();
                reply.send(());
            }
            MockDeviceMsg::WaitLtoCount { target, reply } => {
                if self.counters.lto_links >= target {
                    reply.send(());
                } else {
                    self.lto_count_waiters.push((target, reply));
                }
            }
            MockDeviceMsg::WaitExportCalls { target, reply } => {
                if self.counters.export_calls >= target {
                    reply.send(());
                } else {
                    self.export_call_waiters.push((target, reply));
                }
            }
            MockDeviceMsg::WaitIdleCalls { target, reply } => {
                if self.counters.wait_idle_calls >= target {
                    reply.send(());
                } else {
                    self.wait_idle_waiters.push((target, reply));
                }
            }
            MockDeviceMsg::LinkGraphics {
                lib_count,
                mode,
                reply,
            } => {
                reply.send(self.handle_link_graphics(lib_count, mode));
            }
            MockDeviceMsg::ExportStart {
                thread_id,
                nice,
                reply,
            } => reply.send(self.handle_export_start(thread_id, nice)),
            MockDeviceMsg::ExportEnd(reply) => {
                self.counters.export_in_flight -= 1;
                self.counters
                    .lifecycle_events
                    .push(MockDeviceEvent::ExportEnd);
                reply.send(());
            }
            MockDeviceMsg::WaitIdle(reply) => {
                if self.counters.export_in_flight > 0 {
                    self.counters.wait_idle_during_export = true;
                }
                self.counters.wait_idle_calls += 1;
                self.counters
                    .lifecycle_events
                    .push(MockDeviceEvent::WaitIdle);
                Self::wake_count_waiters(
                    &mut self.wait_idle_waiters,
                    self.counters.wait_idle_calls,
                );
                reply.send(());
            }
        }
        Flow::Continue
    }
}

#[derive(Clone)]
pub struct MockCountersHandle {
    handle: ActorHandle<MockDeviceMsg>,
}

impl MockCountersHandle {
    pub fn spawn(initial: MockDeviceCounters) -> Self {
        let actor = MockDeviceActor {
            counters: initial,
            lto_count_waiters: Vec::new(),
            export_call_waiters: Vec::new(),
            wait_idle_waiters: Vec::new(),
            lto_gate_waiters: Vec::new(),
            export_gate_waiters: Vec::new(),
            fast_link_waiters: Vec::new(),
        };
        let handle = match spawn("uvr-mock-dev", Intake::unbounded(), actor) {
            Ok(h) => h,
            Err(err) => panic!("failed spawning mock device actor: {err}"),
        };
        Self { handle }
    }

    pub fn snapshot(&self) -> MockDeviceCounters {
        match self.handle.ask(MockDeviceMsg::Snapshot) {
            Ok(counters) => counters,
            Err(err) => panic!("mock device actor stopped: {err}"),
        }
    }

    pub fn update(&self, mutate: impl FnOnce(&mut MockDeviceCounters) + Send + 'static) {
        if let Err(err) = self.handle.ask(|reply| MockDeviceMsg::Update {
            mutate: Box::new(mutate),
            reply,
        }) {
            panic!("mock device actor stopped: {err}");
        }
    }

    pub fn try_update(&self, mutate: impl FnOnce(&mut MockDeviceCounters) + Send + 'static) {
        if let Err(err) = self.handle.ask(|reply| MockDeviceMsg::Update {
            mutate: Box::new(mutate),
            reply,
        }) {
            eprintln!("uvr-shader-tiers: mock device update after actor stop: {err}");
        }
    }

    pub fn wait_for_lto_count(&self, target: usize) {
        if let Err(err) = self
            .handle
            .ask(|reply| MockDeviceMsg::WaitLtoCount { target, reply })
        {
            panic!("mock device actor stopped waiting for lto count: {err}");
        }
    }

    pub fn wait_for_export_calls(&self, target: usize) {
        if let Err(err) = self
            .handle
            .ask(|reply| MockDeviceMsg::WaitExportCalls { target, reply })
        {
            panic!("mock device actor stopped waiting for export calls: {err}");
        }
    }

    pub fn wait_for_wait_idle_calls(&self, target: usize) {
        if let Err(err) = self
            .handle
            .ask(|reply| MockDeviceMsg::WaitIdleCalls { target, reply })
        {
            panic!("mock device actor stopped waiting for wait_idle calls: {err}");
        }
    }

    pub fn link_graphics(
        &self,
        lib_count: usize,
        mode: PipelineLinkMode,
    ) -> Result<LinkAction, GfxError> {
        self.handle
            .ask(|reply| MockDeviceMsg::LinkGraphics {
                lib_count,
                mode,
                reply,
            })
            .map_err(|err| map_actor_ask_error("mock device", err))
    }

    pub fn export_start(
        &self,
        thread_id: ThreadId,
        nice: Option<i32>,
    ) -> Result<ExportAction, GfxError> {
        self.handle
            .ask(|reply| MockDeviceMsg::ExportStart {
                thread_id,
                nice,
                reply,
            })
            .map_err(|err| map_actor_ask_error("mock device", err))
    }

    pub fn export_end(&self) -> Result<(), GfxError> {
        self.handle
            .ask(MockDeviceMsg::ExportEnd)
            .map_err(|err| map_actor_ask_error("mock device", err))
    }

    pub fn wait_idle(&self) -> Result<(), GfxError> {
        self.handle
            .ask(MockDeviceMsg::WaitIdle)
            .map_err(|err| map_actor_ask_error("mock device", err))
    }

    pub fn run_fallible<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut MockDeviceCounters) -> Result<R, GfxError> + Send + 'static,
    ) -> Result<R, GfxError> {
        let (tx, rx) = reply_channel();
        self.handle
            .ask(|reply| MockDeviceMsg::Update {
                mutate: Box::new(move |counters| {
                    tx.send(f(counters));
                }),
                reply,
            })
            .map_err(|err| map_actor_ask_error("mock device", err))?;
        rx.recv()
            .map_err(|err| map_actor_ask_error("mock device reply", err))?
    }
}
