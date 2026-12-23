// SPDX-License-Identifier: MIT

use std::io;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, ReplyReceiver, WeakActorHandle, reply_channel, spawn,
};
use uvr_gfx_core::{
    CompileActivityObserver, GraphicsDevice, PipelineResolver, PipelineResolverConfig, ShaderStage,
    StageBytecodeRef,
};
use uvr_shader_core::{ContainerDecoder, DecodedContainer, ShaderError};

use crate::cache_types::PipelineCacheKind;
use crate::compile_lease::CompileAdmission;
use crate::lane_budget::AdaptiveLaneBudget;
use crate::pending_queue::PendingCompileQueue;
use crate::registration_backlog::{RegistrationBacklog, RegistrationEntry, RegistrationTier};
use crate::resolver::Tier1PipelineResolver;
use crate::stage_costs::StageCostIndex;
use crate::tests_fixtures::{build_tools, owned_stages, sample_compute_input};
use crate::tests_mock::MockDevice;
use crate::tests_worker_pool::{digest, task_job};
use crate::worker::{CompileKey, CompilePriority, HeadroomRegime};
use crate::worker_coord::CompileCoordinatorActor;
use crate::worker_coord_leases::LaneHolder;
use crate::worker_types::{
    CoordCounters, CoordMessage, JobOutcome, WorkerBuildMsg, WorkerIdlePool, WorkerThread,
};

struct IgnoredCoordMessages;

impl Actor for IgnoredCoordMessages {
    type Message = CoordMessage;

    fn handle(&mut self, _message: Self::Message) -> Flow {
        Flow::Continue
    }
}

struct IgnoredBuilds;

impl Actor for IgnoredBuilds {
    type Message = WorkerBuildMsg;

    fn handle(&mut self, _message: Self::Message) -> Flow {
        Flow::Continue
    }
}

struct CoordinatorUnderTest {
    actor: CompileCoordinatorActor,
    lease_sink: ActorHandle<CoordMessage>,
}

fn spawn_or_panic<A: Actor>(name: &str, actor: A) -> ActorHandle<A::Message> {
    match spawn(name, Intake::unbounded(), actor) {
        Ok(handle) => handle,
        Err(err) => panic!("spawning {name} failed: {err}"),
    }
}

impl CoordinatorUnderTest {
    fn new(lanes: usize, worker_count: usize) -> Self {
        let (device, _) = MockDevice::new(true);
        let lease_sink = spawn_or_panic("test-lease-sink", IgnoredCoordMessages);
        let workers = (0..worker_count)
            .map(|_| spawn_or_panic("test-idle-worker", IgnoredBuilds))
            .collect();
        let weak: WeakActorHandle<CoordMessage> = lease_sink.downgrade();
        let Some(lanes) = NonZeroUsize::new(lanes) else {
            panic!("lane count must be non-zero");
        };
        Self {
            actor: CompileCoordinatorActor::new(
                device as Arc<dyn GraphicsDevice>,
                workers,
                WorkerIdlePool::new(worker_count),
                weak,
                CoordCounters::default(),
                AdaptiveLaneBudget::with_initial_lanes(lanes, lanes),
            ),
            lease_sink,
        }
    }

    fn send(&mut self, message: CoordMessage) {
        assert_eq!(self.actor.handle(message), Flow::Continue);
    }

    fn request(&mut self, key: CompileKey, estimated_cost: u64) -> ReplyReceiver<CompileAdmission> {
        let (reply, admission) = reply_channel();
        self.send(CoordMessage::AcquireLease {
            key,
            estimated_cost,
            reply,
        });
        admission
    }

    fn release(&mut self, key: CompileKey) {
        self.send(CoordMessage::ReleaseLease { key });
    }

    fn enqueue(&mut self, key: CompileKey, priority: CompilePriority) {
        self.send(CoordMessage::Enqueue(Box::new(task_job(
            key,
            priority,
            0,
            false,
            || {},
        ))));
    }

    fn open_regime(&mut self, concurrency: usize) {
        self.send(CoordMessage::SetRegime(HeadroomRegime::Open {
            concurrency,
        }));
    }

    fn finish_worker(&mut self, worker_idx: usize, key: CompileKey) {
        self.send(CoordMessage::JobFinished {
            worker_idx,
            key,
            tier2_key: None,
            outcome: JobOutcome::TaskDone,
        });
    }

    fn active_keys(&self) -> Vec<CompileKey> {
        self.actor.in_flight.keys().copied().collect()
    }
}

impl Drop for CoordinatorUnderTest {
    fn drop(&mut self) {
        self.lease_sink.stop();
        for worker in &self.actor.workers {
            worker.stop();
        }
    }
}

fn compute_key(tag: u8) -> CompileKey {
    CompileKey::Pipeline(PipelineCacheKind::Compute, digest(tag))
}

#[test]
fn waiting_submit_compiles_start_longest_first() {
    let mut coord = CoordinatorUnderTest::new(1, 0);
    let mut admissions = vec![coord.request(compute_key(1), 0)];
    for (tag, cost) in [(2, 10), (3, 500), (4, 90)] {
        admissions.push(coord.request(compute_key(tag), cost));
    }
    let mut order = Vec::new();
    for tag in [1, 3, 4, 2] {
        order.extend(coord.active_keys());
        coord.release(compute_key(tag));
    }
    assert_eq!(order, [1, 3, 4, 2].map(compute_key));
    for admission in admissions {
        assert!(matches!(admission.recv(), Ok(CompileAdmission::Granted(_))));
    }
    assert_eq!(coord.active_keys(), []);
}

#[test]
fn submit_and_background_compiles_share_lanes_with_submit_first() {
    let mut coord = CoordinatorUnderTest::new(1, 2);
    coord.open_regime(2);
    let first = coord.request(compute_key(1), 5);
    coord.enqueue(compute_key(2), CompilePriority::ObservedPrewarm);
    let second = coord.request(compute_key(3), 5);
    assert_eq!(coord.active_keys(), [compute_key(1)]);
    coord.release(compute_key(1));
    assert_eq!(coord.active_keys(), [compute_key(3)]);
    coord.release(compute_key(3));
    assert_eq!(coord.active_keys(), [compute_key(2)]);
    for admission in [first, second] {
        assert!(matches!(admission.recv(), Ok(CompileAdmission::Granted(_))));
    }
}

#[test]
fn background_compiles_never_hold_back_the_first_submit_compile() {
    let mut coord = CoordinatorUnderTest::new(1, 2);
    coord.open_regime(2);
    coord.enqueue(compute_key(1), CompilePriority::ObservedPrewarm);
    let submit = coord.request(compute_key(2), 5);
    assert_eq!(coord.active_keys(), [1, 2].map(compute_key));
    assert!(matches!(submit.recv(), Ok(CompileAdmission::Granted(_))));
}

#[test]
fn urgent_async_draw_dispatches_immediately_even_with_queued_sync_leases() {
    let mut coord = CoordinatorUnderTest::new(1, 2);
    coord.open_regime(2);
    let leases = [1, 2, 3].map(|tag| coord.request(compute_key(tag), 100));
    assert_eq!(coord.active_keys(), [compute_key(1)]);

    coord.enqueue(compute_key(9), CompilePriority::UrgentAsyncDraw);
    assert_eq!(coord.active_keys(), [compute_key(1), compute_key(9)]);

    coord.finish_worker(0, compute_key(9));
    for tag in [1, 2, 3] {
        coord.release(compute_key(tag));
    }
    for admission in leases {
        assert!(matches!(admission.recv(), Ok(CompileAdmission::Granted(_))));
    }
}

#[test]
fn eperm_promotion_failure_admits_sync_submit_without_blocking_on_idle_worker() {
    let mut coord = CoordinatorUnderTest::new(4, 2);
    coord.open_regime(1);
    coord.enqueue(compute_key(1), CompilePriority::ObservedPrewarm);
    let submit = coord.request(compute_key(1), 50);
    coord.actor.apply_promotion_result(
        compute_key(1),
        Err(io::Error::from(io::ErrorKind::PermissionDenied)),
    );
    assert_eq!(coord.actor.resolve_waiters(), Flow::Continue);
    assert!(matches!(submit.recv(), Ok(CompileAdmission::Granted(_))));
    assert_eq!(
        coord.actor.in_flight.get(&compute_key(1)).map(|e| e.holder),
        Some(LaneHolder::SubmitThread)
    );
    coord.release(compute_key(1));
    coord.finish_worker(1, compute_key(1));
    assert_eq!(coord.active_keys(), []);
}

#[test]
fn eperm_promotion_failure_dispatches_urgent_async_draw_without_blocking_on_idle_worker() {
    let mut coord = CoordinatorUnderTest::new(4, 2);
    coord.open_regime(1);
    coord.enqueue(compute_key(1), CompilePriority::ObservedPrewarm);
    coord.enqueue(compute_key(1), CompilePriority::UrgentAsyncDraw);
    coord.send(CoordMessage::JobStarted {
        key: compute_key(1),
        thread: WorkerThread {
            tid: rustix::thread::gettid(),
            inherited_nice: 0,
        },
        raise_priority_denied: true,
    });
    assert!(
        coord
            .actor
            .in_flight
            .get(&compute_key(1))
            .is_some_and(|entry| entry.holder.is_urgent_async())
    );
}

#[test]
fn background_compiles_leave_foreground_lane_capacity_when_multiple_lanes_exist() {
    let mut coord = CoordinatorUnderTest::new(4, 4);
    coord.open_regime(4);
    for tag in 1..=4 {
        coord.enqueue(compute_key(tag), CompilePriority::ObservedPrewarm);
    }
    assert_eq!(coord.active_keys().len(), 3);
}

#[test]
fn submit_request_joins_the_same_key_in_flight_on_a_worker() {
    let mut coord = CoordinatorUnderTest::new(4, 2);
    coord.open_regime(1);
    coord.enqueue(compute_key(1), CompilePriority::ObservedPrewarm);
    let joined = coord.request(compute_key(1), 5);
    assert_eq!(coord.active_keys(), [compute_key(1)]);
    coord.finish_worker(1, compute_key(1));
    assert!(matches!(
        joined.recv(),
        Ok(CompileAdmission::InFlightFinished)
    ));
    assert_eq!(coord.active_keys(), []);
}

#[test]
fn duplicate_waiting_requests_join_once_the_first_is_granted() {
    let mut coord = CoordinatorUnderTest::new(1, 0);
    let holder = coord.request(compute_key(1), 0);
    let granted = coord.request(compute_key(2), 7);
    let duplicate = coord.request(compute_key(2), 7);
    coord.release(compute_key(1));
    assert!(matches!(holder.recv(), Ok(CompileAdmission::Granted(_))));
    assert!(matches!(granted.recv(), Ok(CompileAdmission::Granted(_))));
    coord.release(compute_key(2));
    assert!(matches!(
        duplicate.recv(),
        Ok(CompileAdmission::InFlightFinished)
    ));
}

#[test]
fn pending_queue_orders_same_priority_jobs_longest_first() {
    let mut queue = PendingCompileQueue::new();
    for (tag, cost) in [(1, Some(20)), (2, None), (3, Some(900)), (4, Some(150))] {
        let mut job = task_job(
            compute_key(tag),
            CompilePriority::UrgentAsyncDraw,
            0,
            false,
            || {},
        );
        job.estimated_cost = cost;
        queue.insert(job);
    }
    let popped: Vec<CompileKey> =
        std::iter::from_fn(|| queue.pop_eligible(CompilePriority::UrgentAsyncDraw, |_| false))
            .map(|job| job.key)
            .collect();
    assert_eq!(popped, [3, 4, 1, 2].map(compute_key));
}

#[test]
fn registered_compute_backlog_pops_longest_first_and_unknown_costs_last() {
    let mut backlog = RegistrationBacklog::default();
    let (desc, _, _) = sample_compute_input(1);
    let desc = Arc::new(desc);
    for (tag, estimated_cost) in [(1, Some(20)), (2, None), (3, Some(900)), (4, Some(20))] {
        assert!(backlog.push(RegistrationEntry {
            key: compute_key(tag),
            tier: RegistrationTier::Compute,
            desc: Arc::clone(&desc),
            stages: Vec::new(),
            estimated_cost,
        }));
    }
    let popped: Vec<CompileKey> =
        std::iter::from_fn(|| backlog.pop_for_priority(CompilePriority::PsoRegistrationWarm))
            .map(|entry| entry.key)
            .collect();
    assert_eq!(popped, [3, 1, 4, 2].map(compute_key));
}

struct HeaderOnlyDecoder {
    decoded: Arc<AtomicBool>,
}

impl ContainerDecoder for HeaderOnlyDecoder {
    fn format_name(&self) -> &'static str {
        "header-only-test"
    }

    fn decode(&self, _raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        self.decoded.store(true, Ordering::SeqCst);
        Err(ShaderError::InvalidContainer {
            offset: 0,
            reason: uvr_shader_core::ContainerErrorKind::InvalidMagic,
        })
    }

    fn estimate_bytecode_bytes(&self, raw: &[u8]) -> Option<u64> {
        raw.first().map(|&b| u64::from(b) * 1024)
    }
}

#[test]
fn stage_cost_estimator_uses_header_reader_without_decoding() {
    let decoded = Arc::new(AtomicBool::new(false));
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(HeaderOnlyDecoder {
        decoded: Arc::clone(&decoded),
    })];
    let index = StageCostIndex::new();
    let stages = owned_stages(&[StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: digest(0x44),
        bytes: &[7, 1, 2, 3],
    }]);
    assert_eq!(index.estimate(&tools, &stages), Some(7 * 1024));
    assert!(!decoded.load(Ordering::SeqCst));
}

struct CountingObserver {
    active: Arc<AtomicUsize>,
    starts: Arc<AtomicUsize>,
}

impl CompileActivityObserver for CountingObserver {
    fn compile_started(&mut self) {
        assert!(self.starts.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        assert!(self.active.fetch_add(1, Ordering::SeqCst) < usize::MAX);
    }

    fn compile_finished(&mut self) {
        assert!(self.active.fetch_sub(1, Ordering::SeqCst) >= 1);
    }
}

#[test]
fn waiting_for_lease_does_not_inflate_active_compile_observer_count() {
    let (dev, _) = MockDevice::new(true);
    let (tools, _) = build_tools();
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => Arc::new(r),
        Err(err) => panic!("resolver init failed: {err}"),
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(0x71);
    let key = CompileKey::Pipeline(
        PipelineCacheKind::Compute,
        crate::keys::compute_pipeline_key(&cs_desc, cs_digest),
    );
    let held_lease = match resolver.worker.acquire_compile_lease(key, 64) {
        Ok(CompileAdmission::Granted(lease)) => lease,
        Ok(CompileAdmission::InFlightFinished) => panic!("expected granted lease"),
        Err(err) => panic!("acquire_compile_lease failed: {err}"),
    };

    let active = Arc::new(AtomicUsize::new(0));
    let starts = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = reply_channel();
    let (resolver_bg, active_bg, starts_bg) = (
        Arc::clone(&resolver),
        Arc::clone(&active),
        Arc::clone(&starts),
    );
    let (cs_desc_bg, cs_bytes_bg) = (cs_desc.clone(), cs_bytes);
    let handle = std::thread::spawn(move || {
        let mut observer = CountingObserver {
            active: active_bg,
            starts: starts_bg,
        };
        entered_tx.send(());
        resolver_bg.resolve_compute_observed(
            &cs_desc_bg,
            StageBytecodeRef {
                stage: ShaderStage::Compute,
                digest: cs_digest,
                bytes: &cs_bytes_bg,
            },
            &mut observer,
        )
    });
    assert_eq!(entered_rx.recv(), Ok(()));
    assert!(resolver.worker.flush_and_drain().is_ok());
    assert_eq!(
        (active.load(Ordering::SeqCst), starts.load(Ordering::SeqCst)),
        (0, 0)
    );

    drop(held_lease);
    match handle.join() {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => panic!("resolve_compute_observed failed: {err}"),
        Err(panic) => std::panic::resume_unwind(panic),
    }
    assert_eq!(
        (active.load(Ordering::SeqCst), starts.load(Ordering::SeqCst)),
        (0, 1)
    );

    let mut cached_observer = CountingObserver {
        active: Arc::clone(&active),
        starts: Arc::clone(&starts),
    };
    assert!(
        resolver
            .resolve_compute_observed(
                &cs_desc,
                StageBytecodeRef {
                    stage: ShaderStage::Compute,
                    digest: cs_digest,
                    bytes: &cs_bytes,
                },
                &mut cached_observer,
            )
            .is_ok()
    );
    assert_eq!(starts.load(Ordering::SeqCst), 1);
}
