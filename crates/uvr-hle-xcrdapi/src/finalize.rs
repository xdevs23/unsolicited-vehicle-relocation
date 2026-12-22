// SPDX-License-Identifier: MIT

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};

use uvr_actor::{PriorityPool, ReactorWaker, SpawnError};
use uvr_guest_mem::write_slice;
use uvr_runtime_core::{
    ApiStatus, DecompressionCodec, IoMetricKind, PhysicalPageStore, StreamCompletion,
};

use crate::coordinator::CoordinatorCommand;
use crate::decompress::decompress;
use crate::error::{HRESULT_S_OK, XcrdError};
use crate::factory::log_xcrd_error;
use crate::status::{CompletionHub, LateSlot};
use crate::uring_actor::{JobCompletionMeta, JobDestination};
use crate::uring_ring::EventFdWaker;

pub(crate) fn complete_job_outcome(
    meta: &JobCompletionMeta,
    result: Result<u64, (u64, ApiStatus)>,
    is_cancelled: bool,
    completions: &CompletionHub,
) {
    let (hresult, status, bytes_written) = match result {
        Ok(written) => (HRESULT_S_OK, ApiStatus::Ok, written),
        Err((hr, st)) => (hr, st, 0),
    };
    if let Some(target) = meta.queue_target.as_ref()
        && target
            .coordinator
            .tell(CoordinatorCommand::CompleteJob {
                queue_handle: target.queue_handle,
                seq: meta.seq,
                hresult,
                is_cancelled,
            })
            .is_err()
    {
        eprintln!("uvr-hle-xcrdapi: coordinator stopped before recording job completion");
    }
    if meta.inflight_recorded
        && let Some(sink) = meta.telemetry.get()
    {
        sink.record_io(IoMetricKind::InflightDone, 1, 0);
    }
    if meta.notify_hub {
        completions.push(StreamCompletion {
            request_id: meta.request_id,
            bytes_written,
            status,
        });
    }
}

pub(crate) fn complete_job(
    meta: &JobCompletionMeta,
    result: Result<u64, XcrdError>,
    completions: &CompletionHub,
) {
    let is_cancelled = matches!(result, Err(XcrdError::Cancelled));
    let mapped = result.map_err(|err| (err.to_hresult(), err.to_api_status()));
    complete_job_outcome(meta, mapped, is_cancelled, completions);
}

pub(crate) fn finalize_payload(
    meta: &JobCompletionMeta,
    raw: &[u8],
    completions: &CompletionHub,
    page_store: &LateSlot<dyn PhysicalPageStore>,
) {
    if meta.cancelled.load(Ordering::Acquire) {
        complete_job(meta, Err(XcrdError::Cancelled), completions);
        return;
    }
    let decoded = match decompress(raw, meta.uncompressed_len, meta.codec) {
        Ok(bytes) => bytes,
        Err(err) => {
            log_xcrd_error(&err);
            complete_job(meta, Err(err), completions);
            return;
        }
    };
    if meta.codec != DecompressionCodec::None
        && let Some(sink) = meta.telemetry.get()
        && sink.metrics_enabled()
    {
        let in_bytes = u64::try_from(raw.len()).unwrap_or(u64::MAX);
        let out_bytes = u64::try_from(decoded.len()).unwrap_or(u64::MAX);
        sink.record_io(IoMetricKind::DecompressIn, 1, in_bytes);
        sink.record_io(IoMetricKind::DecompressOut, 1, out_bytes);
    }
    if meta.cancelled.load(Ordering::Acquire) {
        complete_job(meta, Err(XcrdError::Cancelled), completions);
        return;
    }
    if !decoded.is_empty() {
        let write_res = match &meta.destination {
            JobDestination::VirtualAddress(addr) => {
                // SAFETY: The caller submitted `addr` as the target buffer for `uncompressed_len` writable bytes, kept valid until completion is signaled.
                unsafe { write_slice(*addr, &decoded) }.map_err(|_| XcrdError::Io {
                    operation: "destination buffer write",
                    source: io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid destination buffer",
                    ),
                })
            }
            JobDestination::PhysicalPages {
                pfns,
                first_page_offset,
            } => match page_store.get() {
                Some(store) => store
                    .write_pages(pfns, *first_page_offset, &decoded)
                    .map_err(|source| XcrdError::PhysicalPageIo {
                        operation: "physical page destination write",
                        source,
                    }),
                None => Err(XcrdError::PhysicalPageStoreUnavailable),
            },
        };
        if let Err(err) = write_res {
            log_xcrd_error(&err);
            complete_job(meta, Err(err), completions);
            return;
        }
    }
    let written = u64::try_from(decoded.len()).unwrap_or(u64::MAX);
    complete_job(meta, Ok(written), completions);
}

struct FinalizeSlotGuard {
    in_flight: Arc<AtomicUsize>,
    wake_on_release: Arc<AtomicBool>,
    wake: EventFdWaker,
}

impl Drop for FinalizeSlotGuard {
    fn drop(&mut self) {
        if self.in_flight.fetch_sub(1, Ordering::AcqRel) == 0 {
            self.in_flight.store(0, Ordering::Release);
        }
        fence(Ordering::SeqCst);
        if self.wake_on_release.swap(false, Ordering::AcqRel) {
            self.wake.wake();
        }
    }
}

pub(crate) struct FinalizePool {
    pool: PriorityPool,
    completions: CompletionHub,
    page_store: LateSlot<dyn PhysicalPageStore>,
    in_flight: Arc<AtomicUsize>,
    wake_on_release: Arc<AtomicBool>,
    wake: EventFdWaker,
}

impl FinalizePool {
    pub(crate) fn spawn(
        completions: CompletionHub,
        page_store: LateSlot<dyn PhysicalPageStore>,
        wake_on_release: Arc<AtomicBool>,
        wake: EventFdWaker,
    ) -> Result<Self, XcrdError> {
        let pool = PriorityPool::new("uvr-xcrd-decomp").map_err(|err| match err {
            SpawnError::InvalidName => XcrdError::InvalidArgument,
            SpawnError::ThreadSpawn { source } => XcrdError::Io {
                operation: "spawn finalize pool",
                source,
            },
        })?;
        Ok(Self {
            pool,
            completions,
            page_store,
            in_flight: Arc::new(AtomicUsize::new(0)),
            wake_on_release,
            wake,
        })
    }

    #[must_use]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    pub(crate) fn submit(&self, meta: JobCompletionMeta, raw: Box<[u8]>) {
        if self.in_flight.fetch_add(1, Ordering::AcqRel) == usize::MAX {
            self.in_flight.store(usize::MAX, Ordering::Release);
        }
        let guard = FinalizeSlotGuard {
            in_flight: Arc::clone(&self.in_flight),
            wake_on_release: Arc::clone(&self.wake_on_release),
            wake: self.wake.clone(),
        };
        let completions = self.completions.clone();
        let page_store = self.page_store.clone();
        if self
            .pool
            .submit(meta.priority.decompression_priority(), move || {
                let slot_guard = guard;
                finalize_payload(&meta, &raw, &completions, &page_store);
                drop(slot_guard);
            })
            .is_err()
        {
            eprintln!("uvr-hle-xcrdapi: finalize pool shut down before accepting task");
        }
    }

    pub(crate) fn shutdown(self) {
        self.pool.drain_and_shutdown();
    }
}
