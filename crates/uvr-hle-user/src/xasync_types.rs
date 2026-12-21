// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use crate::error::{HRESULT_E_INVALIDARG, UserError};

pub(crate) const DEFAULT_PROCESS_TASK_QUEUE: u64 = 1;
pub(crate) const CONTINUATION_TOKEN_PREFIX_MASK: u64 = 0xFFFF_0000_0000_0000;
pub(crate) const CONTINUATION_TOKEN_ID_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
pub(crate) const XASYNC_CONTINUATION_TOKEN_PREFIX: u64 = 0x5841_0000_0000_0000;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum TaskQueuePort {
    Work,
    Completion,
}

impl TaskQueuePort {
    pub(crate) const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Work),
            1 => Some(Self::Completion),
            _ => None,
        }
    }

    pub(crate) const fn as_u32(self) -> u32 {
        match self {
            Self::Work => 0,
            Self::Completion => 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DispatchMode {
    Manual,
    ThreadPool,
    SerializedThreadPool,
    Immediate,
}

impl DispatchMode {
    pub(crate) const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Manual),
            1 => Some(Self::ThreadPool),
            2 => Some(Self::SerializedThreadPool),
            3 => Some(Self::Immediate),
            _ => None,
        }
    }

    pub(crate) const fn uses_threadpool(self) -> bool {
        matches!(self, Self::ThreadPool | Self::SerializedThreadPool)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PortTarget {
    pub(crate) queue_handle: u64,
    pub(crate) port: TaskQueuePort,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PortRouting {
    Local(DispatchMode),
    Redirect(PortTarget),
    Unused,
}

#[derive(Clone, Copy)]
pub(crate) struct ResolvedPort {
    pub(crate) target: PortTarget,
    pub(crate) mode: DispatchMode,
}

#[derive(Clone, Copy)]
pub(crate) struct MonitorRegistration {
    pub(crate) token: u64,
    pub(crate) context: u64,
    pub(crate) callback: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct MonitorCall {
    pub(crate) fn_ptr: u64,
    pub(crate) context: u64,
    pub(crate) queue: u64,
    pub(crate) port: u32,
}

pub(crate) enum PostMonitorAction {
    ReturnValue(u64),
    EnsureAsyncWorker(u64),
    InvokeCallback {
        fn_ptr: u64,
        arg0: u64,
        arg1: u64,
        return_value: u64,
    },
    InvokeAsyncWork {
        fn_ptr: u64,
        async_ptr: u64,
        final_return_value: u64,
    },
}

pub(crate) enum AsyncContinuation {
    CallbackDone {
        async_work_block: Option<u64>,
        port_target: Option<PortTarget>,
        serialized: bool,
        final_return_value: u64,
    },
    MonitorChain {
        remaining: VecDeque<MonitorCall>,
        after: PostMonitorAction,
    },
}

pub(crate) struct QueuedCallback {
    pub(crate) fn_ptr: u64,
    pub(crate) arg0: u64,
    pub(crate) arg1: u64,
    pub(crate) ready_at: Option<Instant>,
    pub(crate) async_work_block: Option<u64>,
    pub(crate) target: Option<PortTarget>,
    pub(crate) serialized: bool,
}

pub(crate) struct TaskQueueEntry {
    work_queue: VecDeque<QueuedCallback>,
    completion_queue: VecDeque<QueuedCallback>,
    work_routing: PortRouting,
    completion_routing: PortRouting,
    work_terminated: bool,
    completion_terminated: bool,
    pub(crate) monitors: Vec<MonitorRegistration>,
    pub(crate) ref_count: usize,
    pub(crate) terminated: bool,
}

impl TaskQueueEntry {
    pub(crate) fn new(work_mode: DispatchMode, completion_mode: DispatchMode) -> Self {
        Self {
            work_queue: VecDeque::new(),
            completion_queue: VecDeque::new(),
            work_routing: PortRouting::Local(work_mode),
            completion_routing: PortRouting::Local(completion_mode),
            work_terminated: false,
            completion_terminated: false,
            monitors: Vec::new(),
            ref_count: 1,
            terminated: false,
        }
    }

    pub(crate) fn new_composite(
        work_redirect: Option<PortTarget>,
        completion_redirect: Option<PortTarget>,
    ) -> Self {
        Self {
            work_queue: VecDeque::new(),
            completion_queue: VecDeque::new(),
            work_routing: work_redirect.map_or(PortRouting::Unused, PortRouting::Redirect),
            completion_routing: completion_redirect
                .map_or(PortRouting::Unused, PortRouting::Redirect),
            work_terminated: false,
            completion_terminated: false,
            monitors: Vec::new(),
            ref_count: 1,
            terminated: false,
        }
    }

    pub(crate) const fn queue_for(&self, port: TaskQueuePort) -> &VecDeque<QueuedCallback> {
        match port {
            TaskQueuePort::Work => &self.work_queue,
            TaskQueuePort::Completion => &self.completion_queue,
        }
    }

    pub(crate) fn queue_for_mut(&mut self, port: TaskQueuePort) -> &mut VecDeque<QueuedCallback> {
        match port {
            TaskQueuePort::Work => &mut self.work_queue,
            TaskQueuePort::Completion => &mut self.completion_queue,
        }
    }

    pub(crate) const fn is_port_terminated(&self, port: TaskQueuePort) -> bool {
        self.terminated
            || match port {
                TaskQueuePort::Work => self.work_terminated,
                TaskQueuePort::Completion => self.completion_terminated,
            }
    }

    pub(crate) fn terminate_port(&mut self, port: TaskQueuePort) {
        match port {
            TaskQueuePort::Work => self.work_terminated = true,
            TaskQueuePort::Completion => self.completion_terminated = true,
        }
        for cb in self.queue_for_mut(port) {
            cb.arg1 = 1;
            cb.ready_at = None;
        }
    }

    pub(crate) fn remove_async_work(&mut self, async_ptr: u64) {
        self.work_queue
            .retain(|cb| cb.async_work_block != Some(async_ptr));
        self.completion_queue
            .retain(|cb| cb.async_work_block != Some(async_ptr));
    }

    fn routing_for(&self, port: TaskQueuePort) -> PortRouting {
        match port {
            TaskQueuePort::Work => self.work_routing,
            TaskQueuePort::Completion => self.completion_routing,
        }
    }
}

#[derive(Clone)]
pub(crate) struct CompletedAsync {
    pub(crate) hr: u64,
    pub(crate) result_size: usize,
    pub(crate) result_u64: u64,
    pub(crate) result_bytes: Vec<u8>,
}

pub(crate) struct QueueTables {
    next_handle: u64,
    next_continuation_id: u64,
    pub(crate) current_process_queue: u64,
    pub(crate) queues: HashMap<u64, TaskQueueEntry>,
    pub(crate) ports: HashMap<u64, PortTarget>,
    pub(crate) in_flight_async: HashSet<u64>,
    pub(crate) completed_async: HashMap<u64, CompletedAsync>,
    pub(crate) threadpool_queue: VecDeque<QueuedCallback>,
    pub(crate) in_flight_callbacks: HashMap<PortTarget, usize>,
    pub(crate) serialized_in_flight: HashSet<PortTarget>,
    pub(crate) continuations: HashMap<u64, AsyncContinuation>,
    pub(crate) idle_workers: usize,
    pub(crate) shutdown: bool,
}

impl QueueTables {
    pub(crate) fn new() -> Self {
        let mut queues = HashMap::new();
        queues.extend([(
            DEFAULT_PROCESS_TASK_QUEUE,
            TaskQueueEntry::new(DispatchMode::ThreadPool, DispatchMode::ThreadPool),
        )]);
        Self {
            next_handle: DEFAULT_PROCESS_TASK_QUEUE + 1,
            next_continuation_id: 1,
            current_process_queue: DEFAULT_PROCESS_TASK_QUEUE,
            queues,
            ports: HashMap::new(),
            in_flight_async: HashSet::new(),
            completed_async: HashMap::new(),
            threadpool_queue: VecDeque::new(),
            in_flight_callbacks: HashMap::new(),
            serialized_in_flight: HashSet::new(),
            continuations: HashMap::new(),
            idle_workers: 0,
            shutdown: false,
        }
    }

    pub(crate) fn alloc_handle(&mut self) -> Result<u64, UserError> {
        let candidate = self.next_handle;
        self.next_handle = candidate.checked_add(1).ok_or(UserError::Overflow)?;
        Ok(candidate)
    }

    pub(crate) fn alloc_continuation_token(&mut self) -> Result<u64, u64> {
        let id = self.next_continuation_id;
        if id == 0 || id > CONTINUATION_TOKEN_ID_MASK {
            return Err(HRESULT_E_INVALIDARG);
        }
        self.next_continuation_id = id.checked_add(1).ok_or(HRESULT_E_INVALIDARG)?;
        Ok(XASYNC_CONTINUATION_TOKEN_PREFIX | id)
    }

    pub(crate) fn insert_continuation_with_token(&mut self, token: u64, cont: AsyncContinuation) {
        if self.continuations.insert(token, cont).is_some() {
            eprintln!("uvr-hle-user: overwriting async continuation token 0x{token:016x}");
        }
    }

    pub(crate) fn insert_continuation(&mut self, cont: AsyncContinuation) -> Result<u64, u64> {
        let token = self.alloc_continuation_token()?;
        self.insert_continuation_with_token(token, cont);
        Ok(token)
    }

    pub(crate) fn begin_async(&mut self, async_ptr: u64) {
        self.completed_async.retain(|&ptr, _| ptr != async_ptr);
        self.in_flight_async.extend([async_ptr]);
    }

    pub(crate) fn clear_in_flight_async(&mut self, async_ptr: u64) {
        self.in_flight_async.retain(|&ptr| ptr != async_ptr);
    }

    pub(crate) fn remove_queued_async_work(&mut self, async_ptr: u64) {
        self.threadpool_queue
            .retain(|cb| cb.async_work_block != Some(async_ptr));
        for entry in self.queues.values_mut() {
            entry.remove_async_work(async_ptr);
        }
    }

    pub(crate) fn increment_in_flight(&mut self, target: PortTarget) {
        let count = self.in_flight_callbacks.entry(target).or_insert(0);
        *count = count.saturating_add(1);
    }

    pub(crate) fn decrement_in_flight(&mut self, target: PortTarget) {
        if let Some(count) = self.in_flight_callbacks.get_mut(&target) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.in_flight_callbacks.retain(|&pt, _| pt != target);
            }
        }
    }

    pub(crate) fn in_flight_count(&self, target: PortTarget) -> usize {
        self.in_flight_callbacks.get(&target).copied().unwrap_or(0)
    }

    pub(crate) fn resolve_target(
        &self,
        raw_queue: u64,
        port: TaskQueuePort,
    ) -> Option<ResolvedPort> {
        let mut current = PortTarget {
            queue_handle: if raw_queue != 0 {
                raw_queue
            } else {
                self.current_process_queue
            },
            port,
        };
        for _ in 0..8 {
            let entry = self.queues.get(&current.queue_handle)?;
            match entry.routing_for(current.port) {
                PortRouting::Local(mode) => {
                    return Some(ResolvedPort {
                        target: current,
                        mode,
                    });
                }
                PortRouting::Redirect(next) => current = next,
                PortRouting::Unused => return None,
            }
        }
        None
    }

    pub(crate) fn has_runnable_threadpool_work(&self) -> bool {
        self.threadpool_queue.iter().any(|cb| {
            !cb.serialized
                || cb
                    .target
                    .is_none_or(|pt| !self.serialized_in_flight.contains(&pt))
        })
    }

    pub(crate) fn needs_async_worker(&self) -> bool {
        self.idle_workers == 0 && self.has_runnable_threadpool_work()
    }
}
