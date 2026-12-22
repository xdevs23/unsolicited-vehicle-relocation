// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_actor::{Actor, ActorHandle, AskError, Flow, Intake, ReplySender, SpawnError, spawn};
use uvr_profile_core::{
    AdaptiveProfileModel, HintBatch, HostHeadroom, Observation, ProfileActuator, ProfileObserver,
};

use crate::monitor_metrics::{DxCounters, IoCounters};
use crate::profile_headroom::{HostHeadroomMonitor, read_mem_available_bytes};
use crate::profile_phase::{PhaseCountersSnapshot, PhaseTracker};
use crate::profile_store::{
    ProfilePersistenceConfig, derive_title_key_for_exe, load_profile_model, save_profile_model,
};

const PHASE_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
const MAX_HINTS_PER_DISPATCH: usize = 32;
const HINTS_PER_IDLE_CORE: usize = 4;

pub(crate) struct ProfileActorInit {
    pub(crate) persistence: Option<ProfilePersistenceConfig>,
    pub(crate) actuators: Vec<Arc<dyn ProfileActuator>>,
    pub(crate) phase_counters: Option<(Arc<DxCounters>, Arc<IoCounters>)>,
}

pub(crate) enum ProfileActorMsg {
    InitializePersistence(ProfilePersistenceConfig),
    Observe(Observation),
    FlushSync(ReplySender<usize>),
}

pub(crate) struct ProfileActor {
    pub(crate) model: AdaptiveProfileModel,
    headroom: HostHeadroomMonitor,
    actuators: Vec<Arc<dyn ProfileActuator>>,
    phase_tracker: PhaseTracker,
    phase_counters: Option<(Arc<DxCounters>, Arc<IoCounters>)>,
    observed_work_bytes: u64,
    profiles_dir: Option<PathBuf>,
    dirty: bool,
    started_at: Instant,
    last_phase_at: Instant,
    last_pressure_evict_epoch: Option<u64>,
}

impl ProfileActor {
    pub(crate) fn new(
        actuators: Vec<Arc<dyn ProfileActuator>>,
        phase_counters: Option<(Arc<DxCounters>, Arc<IoCounters>)>,
        started_at: Instant,
    ) -> Self {
        Self {
            model: AdaptiveProfileModel::new([0u8; 32]),
            headroom: HostHeadroomMonitor::new(),
            actuators,
            phase_tracker: PhaseTracker::new(),
            phase_counters,
            observed_work_bytes: 0,
            profiles_dir: None,
            dirty: false,
            started_at,
            last_phase_at: started_at,
            last_pressure_evict_epoch: None,
        }
    }

    fn handle_initialize_persistence(&mut self, cfg: ProfilePersistenceConfig) {
        match derive_title_key_for_exe(&cfg.exe_path, Some(&cfg.profiles_dir)) {
            Ok(title_key) => {
                let mem_avail = read_mem_available_bytes();
                self.model = load_profile_model(&cfg.profiles_dir, title_key, mem_avail);
                self.profiles_dir = Some(cfg.profiles_dir);
                self.dirty = false;
            }
            Err(err) => {
                eprintln!(
                    "uvr-runtime: skipping adaptive profile persistence for {}: {err}",
                    cfg.exe_path.display()
                );
            }
        }
    }

    pub(crate) fn enforce_memory_pressure(&mut self, headroom: HostHeadroom, sample_epoch: u64) {
        if headroom.mem_available_bytes == 0 {
            return;
        }
        let budget_u64 = if headroom.mem_psi_elevated {
            if self.last_pressure_evict_epoch == Some(sample_epoch) {
                return;
            }
            self.last_pressure_evict_epoch = Some(sample_epoch);
            headroom.mem_available_bytes / 256
        } else {
            headroom.mem_available_bytes / 64
        };
        let budget = usize::try_from(budget_u64).unwrap_or(usize::MAX);
        if self.model.estimated_bytes() > budget && self.model.evict_to_byte_budget(budget) > 0 {
            self.dirty = true;
        }
    }

    pub(crate) fn dispatch_predictions(&mut self, now_ns: u64, headroom: HostHeadroom) {
        if headroom.idle_cores < 1 || headroom.mem_psi_elevated {
            return;
        }
        let max_hints = headroom
            .idle_cores
            .saturating_mul(HINTS_PER_IDLE_CORE)
            .clamp(1, MAX_HINTS_PER_DISPATCH);
        for actuator in &self.actuators {
            if !actuator.accepts_headroom(headroom) {
                continue;
            }
            let hints = self
                .model
                .predict_for_stream(actuator.stream(), now_ns, max_hints);
            if !hints.is_empty() {
                actuator.apply(HintBatch { hints, headroom });
            }
        }
    }

    fn current_phase_snapshot(&self) -> PhaseCountersSnapshot {
        match &self.phase_counters {
            Some((dx, io)) => {
                let dx_snap = dx.snapshot();
                let io_snap = io.snapshot();
                PhaseCountersSnapshot {
                    io_bytes: io_snap.read_bytes.max(self.observed_work_bytes),
                    uma_upload_bytes: dx_snap.uma_upload_bytes,
                    resource_creates: dx_snap.create_resource,
                    presents: dx_snap.present,
                }
            }
            None => PhaseCountersSnapshot {
                io_bytes: self.observed_work_bytes,
                uma_upload_bytes: 0,
                resource_creates: 0,
                presents: 0,
            },
        }
    }

    fn persist_if_possible(&mut self) -> usize {
        if !self.dirty {
            return 0;
        }
        let Some(dir) = self.profiles_dir.as_deref() else {
            self.dirty = false;
            return 0;
        };
        match save_profile_model(dir, &self.model) {
            Ok(written) => {
                self.dirty = false;
                written
            }
            Err(err) => {
                eprintln!(
                    "uvr-runtime: failed persisting adaptive profile in {}: {err}",
                    dir.display()
                );
                0
            }
        }
    }

    fn handle_observation(&mut self, mut obs: Observation) {
        let now = Instant::now();
        if obs.at_ns == 0 {
            obs.at_ns = u64::try_from(now.saturating_duration_since(self.started_at).as_nanos())
                .unwrap_or(u64::MAX);
        }
        self.observed_work_bytes = self.observed_work_bytes.saturating_add(obs.work_bytes);

        let obs_at_ns = obs.at_ns;
        self.model.observe(obs);
        self.dirty = true;

        if now.saturating_duration_since(self.last_phase_at) >= PHASE_SAMPLE_INTERVAL {
            self.last_phase_at = now;
            let snap = self.current_phase_snapshot();
            if let Some(phase_key) = self.phase_tracker.sample(obs_at_ns, snap) {
                self.model.set_phase(phase_key, obs_at_ns);
            }
        }

        let (headroom, sample_epoch) = self.headroom.sample(now);
        self.enforce_memory_pressure(headroom, sample_epoch);
        self.dispatch_predictions(obs_at_ns, headroom);
    }
}

impl Actor for ProfileActor {
    type Message = ProfileActorMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            ProfileActorMsg::InitializePersistence(cfg) => self.handle_initialize_persistence(cfg),
            ProfileActorMsg::Observe(obs) => self.handle_observation(obs),
            ProfileActorMsg::FlushSync(reply) => {
                let written = self.persist_if_possible();
                reply.send(written);
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        if self.persist_if_possible() > 0 {
            self.dirty = false;
        }
    }
}

pub(crate) struct ProfileActorHandle {
    handle: ActorHandle<ProfileActorMsg>,
    started_at: Instant,
}

impl ProfileActorHandle {
    pub(crate) fn spawn(init: ProfileActorInit) -> Result<Arc<Self>, SpawnError> {
        let now = Instant::now();
        let actor = ProfileActor::new(init.actuators, init.phase_counters, now);
        let handle = spawn("uvr-profile", Intake::unbounded(), actor)?;
        if let Some(cfg) = init.persistence
            && let Err(err) = handle.tell(ProfileActorMsg::InitializePersistence(cfg))
        {
            eprintln!("uvr-runtime: failed scheduling adaptive profile startup load: {err}");
        }
        Ok(Arc::new(Self {
            handle,
            started_at: now,
        }))
    }

    pub(crate) fn flush_sync(&self) -> Result<usize, AskError> {
        self.handle.ask(ProfileActorMsg::FlushSync)
    }

    pub(crate) fn shutdown(&self) {
        if self.handle.is_closed() {
            return;
        }
        if let Err(err) = self.flush_sync()
            && !matches!(err, AskError::ActorStopped)
        {
            eprintln!("uvr-runtime: failed flushing adaptive profile on shutdown: {err}");
        }
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-runtime: failed stopping adaptive profile actor: {err}");
        }
    }
}

impl ProfileObserver for ProfileActorHandle {
    fn observe(&self, mut obs: Observation) {
        if obs.at_ns == 0 {
            obs.at_ns = u64::try_from(
                Instant::now()
                    .saturating_duration_since(self.started_at)
                    .as_nanos(),
            )
            .unwrap_or(u64::MAX);
        }
        if let Err(err) = self.handle.tell(ProfileActorMsg::Observe(obs)) {
            eprintln!("uvr-runtime: adaptive profile observer stopped: {err}");
        }
    }
}

impl Drop for ProfileActorHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}
