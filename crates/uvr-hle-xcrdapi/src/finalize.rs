// SPDX-License-Identifier: MIT

use std::io;
use std::num::NonZeroUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use uvr_guest_mem::write_slice;
use uvr_runtime_core::{
    ApiStatus, DecompressionCodec, IoMetricKind, PhysicalPageStore, StreamCompletion,
};

use crate::abi::DSTORAGE_COMMAND_TYPE_REQUEST;
use crate::decompress::decompress;
use crate::error::{HRESULT_S_OK, XcrdError};
use crate::factory::log_xcrd_error;
use crate::status::CompletionHub;
use crate::uring_actor::{JobCompletionMeta, JobDestination};

struct FinalizeTask {
    meta: JobCompletionMeta,
    raw: Box<[u8]>,
}

pub(crate) fn complete_job_outcome(
    meta: &JobCompletionMeta,
    result: Result<u64, (u64, ApiStatus)>,
    completions: &CompletionHub,
) {
    complete_job_outcome_inner(meta, result, false, completions);
}

fn complete_job_outcome_inner(
    meta: &JobCompletionMeta,
    result: Result<u64, (u64, ApiStatus)>,
    is_cancelled: bool,
    completions: &CompletionHub,
) {
    let (hresult, status, bytes_written) = match result {
        Ok(written) => (HRESULT_S_OK, ApiStatus::Ok, written),
        Err((hr, st)) => (hr, st, 0),
    };
    if hresult != HRESULT_S_OK
        && !is_cancelled
        && let Some(errors) = meta.queue_errors.as_ref()
    {
        errors.record_failure(hresult, DSTORAGE_COMMAND_TYPE_REQUEST);
    }
    if let Some(barriers) = meta.queue_barriers.as_ref() {
        barriers.complete_seq(meta.seq, hresult);
    }
    if let Some(gate) = meta.queue_in_flight.as_ref() {
        gate.finish_one();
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
    complete_job_outcome_inner(meta, mapped, is_cancelled, completions);
}

pub(crate) fn finalize_payload(
    meta: &JobCompletionMeta,
    raw: &[u8],
    completions: &CompletionHub,
    page_store: &OnceLock<Arc<dyn PhysicalPageStore>>,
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

fn run_finalize_worker(
    rx: &Mutex<Receiver<FinalizeTask>>,
    completions: &CompletionHub,
    page_store: &OnceLock<Arc<dyn PhysicalPageStore>>,
) {
    loop {
        let task = {
            let Ok(guard) = rx.lock() else {
                break;
            };
            guard.recv().ok()
        };
        let Some(task) = task else {
            break;
        };
        finalize_payload(&task.meta, &task.raw, completions, page_store);
    }
}

pub(crate) struct FinalizePool {
    tx: Option<SyncSender<FinalizeTask>>,
    workers: Vec<JoinHandle<()>>,
    completions: Arc<CompletionHub>,
    page_store: Arc<OnceLock<Arc<dyn PhysicalPageStore>>>,
}

impl FinalizePool {
    pub(crate) fn spawn(
        queue_depth: usize,
        completions: &Arc<CompletionHub>,
        page_store: &Arc<OnceLock<Arc<dyn PhysicalPageStore>>>,
    ) -> Result<Self, XcrdError> {
        let worker_count = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let (tx, rx) = mpsc::sync_channel::<FinalizeTask>(queue_depth.max(1));
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut pool = Self {
            tx: Some(tx),
            workers: Vec::with_capacity(worker_count),
            completions: Arc::clone(completions),
            page_store: Arc::clone(page_store),
        };
        for _ in 0..worker_count {
            let worker_rx = Arc::clone(&shared_rx);
            let worker_hub = Arc::clone(completions);
            let worker_store = Arc::clone(page_store);
            let handle = thread::Builder::new()
                .name(String::from("uvr-xcrd-decomp"))
                .spawn(move || run_finalize_worker(&worker_rx, &worker_hub, &worker_store))
                .map_err(|source| XcrdError::Io {
                    operation: "spawn finalize worker",
                    source,
                })?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    pub(crate) fn submit(&self, meta: JobCompletionMeta, raw: Box<[u8]>) {
        if let Some(sender) = self.tx.as_ref() {
            if let Err(err) = sender.send(FinalizeTask { meta, raw }) {
                let task = err.0;
                finalize_payload(&task.meta, &task.raw, &self.completions, &self.page_store);
            }
        } else {
            finalize_payload(&meta, &raw, &self.completions, &self.page_store);
        }
    }

    pub(crate) fn shutdown(mut self) {
        self.join_all();
    }

    fn join_all(&mut self) {
        if let Some(sender) = self.tx.take() {
            drop(sender);
        }
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                eprintln!("uvr-hle-xcrdapi: finalize worker panicked during shutdown");
            }
        }
    }
}

impl Drop for FinalizePool {
    fn drop(&mut self) {
        self.join_all();
    }
}
