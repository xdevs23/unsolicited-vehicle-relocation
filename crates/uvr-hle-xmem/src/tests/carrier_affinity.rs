// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::thread::{self, ThreadId};

use uvr_actor::ConsistentCell;
use uvr_runtime_core::{
    ApiModule, ApiStatus, CarrierHost, CarrierHostConsumer, CarrierVmError, EventLane,
    VaReserveMode,
};

use crate::abi::{
    MEM_COMMIT, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
    PAGE_READWRITE,
};
use crate::sys::{VaBacking, release_va, replace_va_placeholder, reserve_va_aligned};
use crate::{XMemAddressSpace, XMemModule};

use super::sym;

const PAGE_64K: u64 = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CarrierCallKind {
    Reserve(VaReserveMode),
    Release,
}

struct RecordingCarrierHost {
    calls: ConsistentCell<Vec<(CarrierCallKind, ThreadId)>>,
}

impl RecordingCarrierHost {
    fn new() -> Self {
        Self {
            calls: ConsistentCell::new(Vec::new()),
        }
    }

    fn record(&self, kind: CarrierCallKind) {
        let tid = thread::current().id();
        self.calls.modify(|current| {
            let mut next = current.clone();
            next.push((kind, tid));
            (next, ())
        });
    }

    fn snapshot(&self) -> Vec<(CarrierCallKind, ThreadId)> {
        (*self.calls.read()).clone()
    }
}

impl CarrierHost for RecordingCarrierHost {
    fn reserve_va(
        &self,
        preferred_base: u64,
        size: usize,
        mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError> {
        self.record(CarrierCallKind::Reserve(mode));
        let size_u64 = u64::try_from(size).map_err(|_| CarrierVmError::InvalidSize)?;
        let reservation = if mode == VaReserveMode::ReplacePlaceholder {
            replace_va_placeholder(None, preferred_base, size_u64)
                .map_err(|_| CarrierVmError::InvalidAddress)?
        } else {
            let preferred = (preferred_base != 0).then_some(preferred_base);
            reserve_va_aligned(None, preferred, size_u64, PAGE_64K)
                .map_err(|_| CarrierVmError::OutOfMemory)?
        };
        Ok(reservation.aligned_base)
    }

    fn release_va(&self, base: u64, size: usize) -> Result<(), CarrierVmError> {
        self.record(CarrierCallKind::Release);
        let size_u64 = u64::try_from(size).map_err(|_| CarrierVmError::InvalidSize)?;
        release_va(None, base, size_u64, VaBacking::Mmap)
            .map_err(|_| CarrierVmError::InvalidAddress)
    }

    fn signal_event(&self, _: EventLane, _handle: NonZeroU64) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn create_event(
        &self,
        _manual_reset: bool,
        _initial: bool,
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

fn replace_and_free_on_worker(
    space: XMemAddressSpace,
    ph_base: u64,
    base: u64,
    heap_base: u64,
) -> ThreadId {
    let module = XMemModule::new(space);
    let worker_tid = thread::current().id();
    let replaced = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            ph_base,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_REPLACE_PLACEHOLDER),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(replaced.status, ApiStatus::Ok);
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[ph_base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[heap_base, 0]).status,
        ApiStatus::Ok
    );
    worker_tid
}

#[test]
fn carrier_va_callbacks_execute_on_calling_thread_not_actor_thread() {
    let space = match XMemAddressSpace::try_new() {
        Ok(space) => space,
        Err(err) => panic!("XMemAddressSpace::try_new failed: {err}"),
    };
    let carrier = Arc::new(RecordingCarrierHost::new());
    space.attach_carrier_host(Arc::clone(&carrier) as Arc<dyn CarrierHost>);
    let module = XMemModule::new(space);
    let main_tid = thread::current().id();

    let alloc = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    let base = alloc.return_value;
    assert_ne!(base, 0);

    let heap = module.invoke(&sym("XMemAlloc"), &[PAGE_64K, 0]);
    assert_eq!(heap.status, ApiStatus::Ok);
    assert_ne!(heap.return_value, 0);

    let placeholder = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(placeholder.status, ApiStatus::Ok);
    let ph_base = placeholder.return_value;
    assert_ne!(ph_base, 0);

    let main_calls = carrier.snapshot();
    assert!(main_calls.len() >= 3);
    assert!(
        main_calls.iter().all(|(_, tid)| *tid == main_tid),
        "all reserve callbacks must run on main calling thread"
    );

    let worker_space = module.space.clone();
    let heap_base = heap.return_value;
    let worker_handle =
        thread::spawn(move || replace_and_free_on_worker(worker_space, ph_base, base, heap_base));
    let worker_tid = match worker_handle.join() {
        Ok(tid) => tid,
        Err(err) => panic!("worker thread panicked: {err:?}"),
    };
    assert_ne!(worker_tid, main_tid);

    let all_calls = carrier.snapshot();
    let worker_calls = &all_calls[main_calls.len()..];
    assert!(
        worker_calls
            .iter()
            .any(|(kind, _)| *kind == CarrierCallKind::Reserve(VaReserveMode::ReplacePlaceholder))
    );
    assert!(
        worker_calls
            .iter()
            .filter(|(kind, _)| *kind == CarrierCallKind::Release)
            .count()
            >= 3
    );
    assert!(
        worker_calls.iter().all(|(_, tid)| *tid == worker_tid),
        "all worker reserve/release callbacks must run on worker calling thread"
    );
}
