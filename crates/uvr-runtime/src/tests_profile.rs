// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{ShaderTelemetryConsumer, ShaderTelemetrySource};
use uvr_profile_core::{
    HintBatch, HostHeadroom, Observation, ProfileActuator, ProfileHint, ProfileObserver,
    ProfileObserverConsumer, ProfileObserverConsumerSlot, ProfileStream,
};
use uvr_registry_core::LayerStore;

use crate::monitor::{LiveMonitor, MonitorConfig};
use crate::profile_actor::{ProfileActor, ProfileActorHandle, ProfileActorInit};
use crate::profile_headroom::{HostHeadroomMonitor, PsiSample, RawHeadroomSample, cpu_tick_sample};
use crate::profile_phase::{PhaseCountersSnapshot, PhaseTracker, log2_bin, quantize_phase_rates};
use crate::profile_store::{
    ProfilePersistenceConfig, derive_title_key_for_exe, load_profile_model, profile_file_path,
    resolve_game_executable_from, save_profile_model, write_file_atomic_with_dir_sync,
};
use crate::profile_wiring::{feature_enabled_for_disable_env, wire_adaptive_profile_with_enabled};

const FILE_STREAM: ProfileStream = ProfileStream {
    name: "file-region",
    locator_version: 1,
};
const SHADER_STREAM: ProfileStream = ProfileStream {
    name: "shader-pipeline",
    locator_version: 1,
};

static PROFILE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempProfileDir {
    path: PathBuf,
}

impl TempProfileDir {
    fn new(label: &str) -> Self {
        let seq = PROFILE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "uvr-runtime-profile-{label}-{}-{seq}",
            std::process::id()
        ));
        if let Err(err) = fs::create_dir_all(&path) {
            panic!("failed creating temp profile dir {}: {err}", path.display());
        }
        Self { path }
    }
}

impl Drop for TempProfileDir {
    fn drop(&mut self) {
        if self.path.exists() {
            drop(fs::remove_dir_all(&self.path));
        }
    }
}

struct RecordingActuator {
    stream: ProfileStream,
    reject_io_psi: bool,
    received: ConsistentCell<Vec<ProfileHint>>,
}

impl RecordingActuator {
    fn new(stream: ProfileStream, reject_io_psi: bool) -> Self {
        Self {
            stream,
            reject_io_psi,
            received: ConsistentCell::new(Vec::new()),
        }
    }

    fn hints(&self) -> Vec<ProfileHint> {
        self.received.read().to_vec()
    }
}

impl ProfileActuator for RecordingActuator {
    fn stream(&self) -> ProfileStream {
        self.stream
    }

    fn accepts_headroom(&self, headroom: HostHeadroom) -> bool {
        headroom.idle_cores >= 1
            && !headroom.mem_psi_elevated
            && (!self.reject_io_psi || !headroom.io_psi_elevated)
    }

    fn apply(&self, batch: HintBatch) {
        self.received.modify(|cur| {
            let mut next = cur.clone();
            next.extend(batch.hints);
            (next, ())
        });
    }
}

fn open_headroom() -> HostHeadroom {
    HostHeadroom {
        idle_cores: 4,
        cpu_psi_elevated: false,
        io_psi_elevated: false,
        mem_psi_elevated: false,
        mem_available_bytes: 8 * 1024 * 1024 * 1024,
    }
}

fn make_obs(stream: ProfileStream, key: u64, at_ns: u64, stall_cost_ns: u64) -> Observation {
    Observation {
        stream,
        key,
        locator: Some(key.to_le_bytes().to_vec().into_boxed_slice()),
        at_ns,
        stall_cost_ns,
        work_bytes: 65_536,
    }
}

#[test]
fn headroom_monitor_ignores_nice_ticks_and_returns_zero_on_first_sample() {
    let mut monitor = HostHeadroomMonitor::with_cores(8);
    let first = monitor.update_from_raw(
        RawHeadroomSample {
            cpu: Some(cpu_tick_sample(100, 200, 0, 500, 0)),
            cpu_psi: Some(PsiSample {
                some_total_us: 1_000,
                some_avg10: 0.0,
            }),
            io_psi: Some(PsiSample {
                some_total_us: 2_000,
                some_avg10: 0.0,
            }),
            mem_psi: Some(PsiSample {
                some_total_us: 500,
                some_avg10: 0.0,
            }),
            mem_available_bytes: 8 * 1024 * 1024 * 1024,
        },
        0,
    );
    assert_eq!(first.idle_cores, 0);
    assert!(!first.cpu_psi_elevated);
    assert!(!first.io_psi_elevated);
    assert!(!first.mem_psi_elevated);

    let second = monitor.update_from_raw(
        RawHeadroomSample {
            cpu: Some(cpu_tick_sample(100, 1_000, 0, 500, 0)),
            cpu_psi: Some(PsiSample {
                some_total_us: 1_000,
                some_avg10: 0.0,
            }),
            io_psi: Some(PsiSample {
                some_total_us: 12_000,
                some_avg10: 0.0,
            }),
            mem_psi: Some(PsiSample {
                some_total_us: 500,
                some_avg10: 0.0,
            }),
            mem_available_bytes: 4 * 1024 * 1024 * 1024,
        },
        100_000,
    );
    assert_eq!(second.idle_cores, 0);
    assert!(second.io_psi_elevated);

    let third = monitor.update_from_raw(
        RawHeadroomSample {
            cpu: Some(cpu_tick_sample(150, 1_050, 0, 600, 0)),
            cpu_psi: Some(PsiSample {
                some_total_us: 1_000,
                some_avg10: 0.0,
            }),
            io_psi: Some(PsiSample {
                some_total_us: 12_000,
                some_avg10: 0.0,
            }),
            mem_psi: Some(PsiSample {
                some_total_us: 500,
                some_avg10: 0.0,
            }),
            mem_available_bytes: 4 * 1024 * 1024 * 1024,
        },
        100_000,
    );
    assert_eq!(third.idle_cores, 4);
    assert!(!third.io_psi_elevated);
}

#[test]
fn profile_store_resolves_game_exe_prunes_stale_sidecars_and_bounds_reads() {
    let dir = TempProfileDir::new("store");
    let game_dir = dir.path.join("game");
    if let Err(err) = fs::create_dir_all(&game_dir) {
        panic!("create game dir failed: {err}");
    }
    let exe_path = game_dir.join("title.exe");
    if let Err(err) = fs::write(&exe_path, b"synthetic-game-binary") {
        panic!("write exe failed: {err}");
    }
    assert_eq!(
        resolve_game_executable_from(Some(OsStr::new("title.exe")), Some(game_dir.as_os_str())),
        Some(exe_path.clone())
    );
    assert_eq!(resolve_game_executable_from(None, None), None);

    let profiles_dir = dir.path.join("profiles");
    let stale_sidecar = profiles_dir.join("exe-1-1.key");
    if let Err(err) = write_file_atomic_with_dir_sync(&stale_sidecar, b"corrupt-stale-sidecar") {
        panic!("write stale sidecar failed: {err}");
    }
    assert!(stale_sidecar.is_file());

    let title_key = match derive_title_key_for_exe(&exe_path, Some(&profiles_dir)) {
        Ok(k) => k,
        Err(err) => panic!("derive_title_key_for_exe failed: {err}"),
    };
    let cached_key = match derive_title_key_for_exe(&exe_path, Some(&profiles_dir)) {
        Ok(k) => k,
        Err(err) => panic!("cached derive_title_key_for_exe failed: {err}"),
    };
    assert_eq!(title_key, cached_key);
    assert!(!stale_sidecar.exists());

    let oversized_path = profile_file_path(&profiles_dir, &title_key);
    if let Err(err) = write_file_atomic_with_dir_sync(&oversized_path, &vec![0u8; 2 * 1024 * 1024])
    {
        panic!("write oversized profile failed: {err}");
    }
    let loaded = load_profile_model(&profiles_dir, title_key, 16 * 1024 * 1024);
    assert_eq!(loaded.transition_count(), 0);
}

#[test]
fn profile_actor_persists_reloads_async_and_gates_dispatches_by_actuator_headroom() {
    let dir = TempProfileDir::new("roundtrip");
    let exe_path = dir.path.join("entry.bin");
    if let Err(err) = fs::write(&exe_path, b"synthetic-entry-executable-payload") {
        panic!("write exe failed: {err}");
    }
    let profiles_dir = dir.path.join("profiles");

    let run1 = match ProfileActorHandle::spawn(ProfileActorInit {
        persistence: Some(ProfilePersistenceConfig {
            profiles_dir: profiles_dir.clone(),
            exe_path: exe_path.clone(),
        }),
        actuators: Vec::new(),
        phase_counters: None,
    }) {
        Ok(h) => h,
        Err(err) => panic!("spawn run1 profile actor failed: {err}"),
    };
    run1.observe(make_obs(FILE_STREAM, 101, 1_000, 50_000));
    run1.observe(make_obs(FILE_STREAM, 202, 2_000, 120_000));
    run1.observe(make_obs(SHADER_STREAM, 303, 3_000, 200_000));
    let saved_bytes = match run1.flush_sync() {
        Ok(n) => n,
        Err(err) => panic!("run1 flush_sync failed: {err}"),
    };
    assert!(saved_bytes > 0);
    run1.shutdown();

    let title_key = match derive_title_key_for_exe(&exe_path, Some(&profiles_dir)) {
        Ok(k) => k,
        Err(err) => panic!("derive_title_key_for_exe failed: {err}"),
    };
    let saved_path = profile_file_path(&profiles_dir, &title_key);
    assert!(saved_path.is_file());

    let loaded = load_profile_model(&profiles_dir, title_key, 4 * 1024 * 1024 * 1024);
    let before_transitions = loaded.transition_count();
    assert!(before_transitions > 0);
    assert!(save_profile_model(&profiles_dir, &loaded).is_ok());
    assert_eq!(loaded.transition_count(), before_transitions);

    let file_actuator = Arc::new(RecordingActuator::new(FILE_STREAM, true));
    let shader_actuator = Arc::new(RecordingActuator::new(SHADER_STREAM, false));
    let mut actor = ProfileActor::new(
        vec![
            Arc::clone(&file_actuator) as Arc<dyn ProfileActuator>,
            Arc::clone(&shader_actuator) as Arc<dyn ProfileActuator>,
        ],
        None,
        Instant::now(),
    );
    actor.model = loaded;
    actor
        .model
        .observe(make_obs(FILE_STREAM, 101, 10_000, 50_000));

    let io_busy = HostHeadroom {
        io_psi_elevated: true,
        ..open_headroom()
    };
    actor.dispatch_predictions(10_000, io_busy);
    assert_eq!(file_actuator.hints(), [] as [ProfileHint; 0]);
    assert!(shader_actuator.hints().iter().any(|h| h.key == 303));

    actor.dispatch_predictions(10_100, open_headroom());
    assert!(file_actuator.hints().iter().any(|h| h.key == 202));
}

#[test]
fn profile_actor_memory_pressure_evicts_at_most_once_per_headroom_epoch() {
    let mut actor = ProfileActor::new(Vec::new(), None, Instant::now());
    let mut t = 1_000u64;
    for key in 1u64..=80 {
        actor.model.observe(Observation {
            stream: FILE_STREAM,
            key,
            locator: Some(vec![0x7Au8; 1024].into_boxed_slice()),
            at_ns: t,
            stall_cost_ns: 10_000,
            work_bytes: 1024,
        });
        t += 100;
    }
    let before = actor.model.estimated_bytes();
    let mem_pressure = HostHeadroom {
        mem_psi_elevated: true,
        mem_available_bytes: u64::try_from(before).unwrap_or(0).saturating_mul(128),
        ..open_headroom()
    };
    actor.enforce_memory_pressure(mem_pressure, 1);
    let after_first = actor.model.estimated_bytes();
    assert!(after_first < before);

    actor.enforce_memory_pressure(mem_pressure, 1);
    assert_eq!(actor.model.estimated_bytes(), after_first);
}

#[test]
fn disable_env_and_phase_tracker_quantize_rates() {
    assert!(feature_enabled_for_disable_env(None));
    assert!(feature_enabled_for_disable_env(Some("")));
    assert!(feature_enabled_for_disable_env(Some("0")));
    assert!(feature_enabled_for_disable_env(Some("false")));
    assert!(!feature_enabled_for_disable_env(Some("1")));
    assert!(!feature_enabled_for_disable_env(Some("true")));
    assert!(!feature_enabled_for_disable_env(Some("YES")));
    assert!(!feature_enabled_for_disable_env(Some(" on ")));

    assert_eq!(log2_bin(0), 0);
    assert_eq!(log2_bin(1), 1);
    assert_eq!(log2_bin(2), 2);
    assert_eq!(log2_bin(1024), 11);
    assert_eq!(quantize_phase_rates(0, 1, 2, 1024), [0, 1, 2, 11]);

    let mut tracker = PhaseTracker::new();
    let s0 = PhaseCountersSnapshot::default();
    assert!(tracker.sample(1_000_000_000, s0).is_none());

    let s1 = PhaseCountersSnapshot {
        io_bytes: 1_048_576,
        uma_upload_bytes: 0,
        resource_creates: 10,
        presents: 0,
    };
    let key1 = tracker.sample(2_000_000_000, s1);
    assert!(key1.is_some());

    let s2 = PhaseCountersSnapshot {
        io_bytes: 2_097_152,
        uma_upload_bytes: 0,
        resource_creates: 20,
        presents: 0,
    };
    assert!(tracker.sample(3_000_000_000, s2).is_none());

    let s3 = PhaseCountersSnapshot {
        io_bytes: 2_097_152,
        uma_upload_bytes: 65_536,
        resource_creates: 20,
        presents: 60,
    };
    let key3 = tracker.sample(4_000_000_000, s3);
    assert!(key3.is_some());
    assert_ne!(key1, key3);
}

struct FlagObserverConsumer {
    attached: Arc<AtomicBool>,
}

impl ProfileObserverConsumer for FlagObserverConsumer {
    fn attach_profile_observer(&self, _observer: Arc<dyn ProfileObserver>) {
        self.attached.store(true, Ordering::Release);
    }
}

struct FlagTelemetrySource {
    attached: Arc<AtomicBool>,
}

impl ShaderTelemetrySource for FlagTelemetrySource {
    fn attach_telemetry_consumer(&self, _consumer: Arc<dyn ShaderTelemetryConsumer>) {
        self.attached.store(true, Ordering::Release);
    }
}

#[test]
fn disabled_profile_skips_spawning_and_wiring() {
    let obs_attached = Arc::new(AtomicBool::new(false));
    let tel_attached = Arc::new(AtomicBool::new(false));
    let mut hle_store = LayerStore::new();
    let mut shader_store = LayerStore::new();
    hle_store.register::<ProfileObserverConsumerSlot>(Arc::new(FlagObserverConsumer {
        attached: Arc::clone(&obs_attached),
    }));
    let telemetry_sources: Vec<Box<dyn ShaderTelemetrySource>> =
        vec![Box::new(FlagTelemetrySource {
            attached: Arc::clone(&tel_attached),
        })];
    let monitor = LiveMonitor::start(MonitorConfig {
        socket_path: None,
        missing_apis_path: None,
        env_dx_trace: false,
        hud_visible: false,
    });

    let disabled_enabled = feature_enabled_for_disable_env(Some("1"));
    assert!(!disabled_enabled);
    let wired = match wire_adaptive_profile_with_enabled(
        disabled_enabled,
        &mut hle_store,
        &mut shader_store,
        &telemetry_sources,
        &monitor,
    ) {
        Ok(res) => res,
        Err(err) => panic!("wire_adaptive_profile_with_enabled failed: {err}"),
    };
    assert!(wired.is_none());
    assert!(!obs_attached.load(Ordering::Acquire));
    assert!(!tel_attached.load(Ordering::Acquire));
    monitor.shutdown();
}
