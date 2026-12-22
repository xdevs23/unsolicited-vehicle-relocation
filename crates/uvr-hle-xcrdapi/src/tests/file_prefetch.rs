// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs;
use std::os::fd::AsFd;
use std::os::unix::fs::symlink;
use std::sync::Arc;

use rustix::fs::{CWD, FileType, Mode, mknodat};
use uvr_actor::ConsistentCell;
use uvr_profile_core::{
    HintBatch, HostHeadroom, Observation, ProfileActuator, ProfileActuatorSlot, ProfileHint,
    ProfileObserver, ProfileObserverConsumerSlot,
};
use uvr_registry_core::LayerStore;

use super::{
    FilePrefetchActor, FilePrefetchActuator, bounded_prefetch_len, open_root_dir,
    open_safe_relative_file,
};
use crate::profile_observe::{
    FILE_REGION_STREAM, FILE_REGION_STREAM_NAME, decode_file_region_locator,
    emit_file_read_observation, encode_file_region_locator, relative_path_under_canonical_root,
};
use crate::register;
use crate::status::LateSlot;
use crate::tests::TempDir;

struct RecordingObserver {
    events: ConsistentCell<Vec<Observation>>,
}

impl RecordingObserver {
    fn new() -> Self {
        Self {
            events: ConsistentCell::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<Observation> {
        self.events.read().to_vec()
    }
}

impl ProfileObserver for RecordingObserver {
    fn observe(&self, obs: Observation) {
        self.events.modify(|current| {
            let mut next = current.clone();
            next.push(obs);
            (next, ())
        });
    }
}

fn open_headroom() -> HostHeadroom {
    HostHeadroom {
        idle_cores: 2,
        cpu_psi_elevated: false,
        io_psi_elevated: false,
        mem_psi_elevated: false,
        mem_available_bytes: 4 * 1024 * 1024 * 1024,
    }
}

#[test]
fn openat_rejects_traversal_absolute_symlinks_and_fifo() {
    let game_dir = TempDir::new("prefetch_root");
    let outside_dir = TempDir::new("prefetch_outside");
    let nested_dir = game_dir.root.join("assets");
    if let Err(err) = fs::create_dir_all(&nested_dir) {
        panic!("create_dir_all failed: {err}");
    }
    let inside_file = nested_dir.join("chunk.bin");
    let outside_file = outside_dir.root.join("secret.bin");
    if let Err(err) = fs::write(&inside_file, vec![0x5Au8; 8192]) {
        panic!("write inside failed: {err}");
    }
    if let Err(err) = fs::write(&outside_file, vec![0xA5u8; 8192]) {
        panic!("write outside failed: {err}");
    }
    let escape_link = nested_dir.join("escape.bin");
    if let Err(err) = symlink(&outside_file, &escape_link) {
        panic!("symlink file failed: {err}");
    }
    let dir_link = game_dir.root.join("linked_dir");
    if let Err(err) = symlink(&nested_dir, &dir_link) {
        panic!("symlink dir failed: {err}");
    }
    let fifo_path = nested_dir.join("pipe.fifo");
    if let Err(err) = mknodat(CWD, &fifo_path, FileType::Fifo, Mode::RUSR | Mode::WUSR, 0) {
        panic!("mknodat fifo failed: {err}");
    }

    let Some(root_fd) = open_root_dir(&game_dir.root) else {
        panic!("open_root_dir failed");
    };
    let opened = open_safe_relative_file(root_fd.as_fd(), "assets/chunk.bin");
    assert_eq!(opened.map(|(_, size)| size), Some(8192));
    assert!(open_safe_relative_file(root_fd.as_fd(), "").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "/etc/passwd").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "../secret.bin").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "assets/../../secret.bin").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "assets/escape.bin").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "linked_dir/chunk.bin").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "assets/pipe.fifo").is_none());
    assert!(open_safe_relative_file(root_fd.as_fd(), "assets/bad\0name").is_none());
}

#[test]
fn file_prefetch_bounds_length_advises_regular_files_and_gates_on_psi() {
    let game_dir = TempDir::new("prefetch_fadvise");
    let data_dir = game_dir.root.join("pak");
    if let Err(err) = fs::create_dir_all(&data_dir) {
        panic!("create_dir_all failed: {err}");
    }
    let target = data_dir.join("stream.bin");
    if let Err(err) = fs::write(&target, vec![0x33u8; 131_072]) {
        panic!("write failed: {err}");
    }

    let clamped = bounded_prefetch_len(0, 1024 * 1024 * 1024, 131_072, 4 * 1024 * 1024 * 1024);
    assert_eq!(clamped.map(std::num::NonZeroU64::get), Some(131_072));
    assert_eq!(
        bounded_prefetch_len(131_072, 65_536, 131_072, 4 * 1024 * 1024 * 1024),
        None
    );
    let mem_clamped =
        bounded_prefetch_len(0, 1024 * 1024 * 1024, 1024 * 1024 * 1024, 128 * 1024 * 1024);
    assert_eq!(
        mem_clamped.map(std::num::NonZeroU64::get),
        Some(1024 * 1024)
    );

    let actuator = FilePrefetchActuator::new_from_env();
    assert_eq!(actuator.stream(), FILE_REGION_STREAM);
    assert!(actuator.accepts_headroom(open_headroom()));
    assert!(!actuator.accepts_headroom(HostHeadroom {
        io_psi_elevated: true,
        ..open_headroom()
    }));

    let Some(root_fd) = open_root_dir(&game_dir.root) else {
        panic!("open_root_dir failed");
    };
    let mut actor = FilePrefetchActor::new(Some(root_fd));
    let hint = ProfileHint {
        key: 42,
        locator: encode_file_region_locator("pak/stream.bin", 0, 65_536),
        score: 1000,
        lead_ns: 50_000_000,
    };

    assert_eq!(
        actor.apply_batch(HintBatch {
            hints: vec![hint.clone()],
            headroom: HostHeadroom {
                io_psi_elevated: true,
                ..open_headroom()
            },
        }),
        0
    );
    assert_eq!(
        actor.apply_batch(HintBatch {
            hints: vec![hint.clone()],
            headroom: HostHeadroom {
                mem_psi_elevated: true,
                ..open_headroom()
            },
        }),
        0
    );
    assert_eq!(
        actor.apply_batch(HintBatch {
            hints: vec![hint.clone()],
            headroom: HostHeadroom {
                idle_cores: 0,
                ..open_headroom()
            },
        }),
        0
    );
    assert_eq!(
        actor.apply_batch(HintBatch {
            hints: vec![hint.clone()],
            headroom: open_headroom(),
        }),
        1
    );
    assert_eq!(
        actor.apply_batch(HintBatch {
            hints: vec![hint],
            headroom: open_headroom(),
        }),
        0
    );
}

#[test]
fn xcrdapi_registers_slots_emits_when_attached_and_skips_when_disabled() {
    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(
        store.all::<ProfileObserverConsumerSlot>().map(|v| v.len()),
        Ok(1)
    );
    assert_eq!(store.all::<ProfileActuatorSlot>().map(|v| v.len()), Ok(1));

    let encoded = encode_file_region_locator("assets/chunk_01.bin", 65_536, 131_072);
    assert_eq!(
        decode_file_region_locator(&encoded),
        Some(("assets/chunk_01.bin", 65_536, 131_072))
    );
    assert_eq!(decode_file_region_locator(&[0u8; 8]), None);

    let game_dir = TempDir::new("observe_rel");
    let nested = game_dir.root.join("level");
    if let Err(err) = fs::create_dir_all(&nested) {
        panic!("create_dir_all failed: {err}");
    }
    let file_path = nested.join("tile.dat");
    if let Err(err) = fs::write(&file_path, vec![0x11u8; 4096]) {
        panic!("write failed: {err}");
    }
    let canon_root = match fs::canonicalize(&game_dir.root) {
        Ok(p) => p,
        Err(err) => panic!("canonicalize failed: {err}"),
    };
    let rel = relative_path_under_canonical_root(&file_path, &canon_root);
    assert_eq!(rel.as_deref(), Some("level/tile.dat"));

    let slot: LateSlot<dyn ProfileObserver> = LateSlot::new();
    assert!(!slot.is_attached());
    emit_file_read_observation(&slot, rel.as_deref(), 128, 2048, std::time::Instant::now());

    let recorder = Arc::new(RecordingObserver::new());
    assert!(slot.set(Arc::clone(&recorder) as Arc<dyn ProfileObserver>));
    assert!(slot.is_attached());
    emit_file_read_observation(&slot, rel.as_deref(), 128, 2048, std::time::Instant::now());
    let events = recorder.snapshot();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].stream.name, FILE_REGION_STREAM_NAME);
    assert_eq!(events[0].work_bytes, 2048);
    assert!(events[0].locator.is_some());
}
