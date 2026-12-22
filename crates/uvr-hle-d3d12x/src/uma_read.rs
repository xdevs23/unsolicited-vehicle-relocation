// SPDX-License-Identifier: MIT

use uvr_guest_mem::{
    GuestMemError, ReadableVmaMap, try_read_into, try_read_prefix, try_read_slice, validate_range,
};
use uvr_runtime_core::{ApiStatus, PhysicalPageStore, RuntimeError};

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_LEN;
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};

fn filter_unreadable<T>(err: GuestMemError, unreadable_value: T) -> Result<T, D3D12XError> {
    match err {
        GuestMemError::UnreadableMemory => Ok(unreadable_value),
        other => Err(D3D12XError::from(other)),
    }
}

fn map_page_store_read_err(addr: u64, err: &RuntimeError) -> D3D12XError {
    eprintln!("uvr-hle-d3d12x: physical page store read failed for va=0x{addr:x}: {err}");
    if matches!(
        err,
        RuntimeError::Api {
            status: ApiStatus::Fault,
            ..
        }
    ) {
        D3D12XError::RuntimeFault
    } else {
        D3D12XError::InvalidArgument
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LiveUmaSource {
    PageStore,
    HostProcess,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LiveUmaBatchRead {
    Complete,
    FallbackPerPage,
    Unreadable,
}

fn probe_page_store_endpoints(
    store: &dyn PhysicalPageStore,
    addr: u64,
    last_addr: u64,
) -> Result<Option<bool>, D3D12XError> {
    let mut probe = [0u8; 1];
    if !store
        .read_virtual_range(addr, &mut probe)
        .map_err(|err| map_page_store_read_err(addr, &err))?
    {
        return Ok(None);
    }
    if last_addr != addr
        && !store
            .read_virtual_range(last_addr, &mut probe)
            .map_err(|err| map_page_store_read_err(last_addr, &err))?
    {
        return Ok(Some(false));
    }
    Ok(Some(true))
}

pub(crate) fn probe_live_uma_region(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<LiveUmaSource>, D3D12XError> {
    if len == 0 {
        return Ok(None);
    }
    if let Err(err) = validate_range(addr, len) {
        return filter_unreadable(err, None);
    }
    let Some(last_addr) = u64::try_from(len - 1)
        .ok()
        .and_then(|off| addr.checked_add(off))
    else {
        return Ok(None);
    };
    if let Some(store) = page_store
        && let Some(readable) = probe_page_store_endpoints(store, addr, last_addr)?
    {
        return Ok(readable.then_some(LiveUmaSource::PageStore));
    }
    let mut probe = [0u8; 1];
    // SAFETY: `try_read_into` performs kernel-validated reading (`process_vm_readv` on Linux) on guest UMA address `addr` without faulting on unmapped pages.
    if let Err(err) = unsafe { try_read_into(addr, &mut probe) } {
        return filter_unreadable(err, None);
    }
    if last_addr != addr {
        // SAFETY: `try_read_into` performs kernel-validated reading (`process_vm_readv` on Linux) on guest UMA tail address `last_addr` without faulting on unmapped pages.
        if let Err(err) = unsafe { try_read_into(last_addr, &mut probe) } {
            return filter_unreadable(err, None);
        }
    }
    Ok(Some(LiveUmaSource::HostProcess))
}

struct LiveUmaReadabilityMap {
    page_store_map: Option<ReadableVmaMap>,
    host_vma_map: Option<ReadableVmaMap>,
}

impl LiveUmaReadabilityMap {
    fn snapshot(page_store: Option<&dyn PhysicalPageStore>) -> Result<Self, D3D12XError> {
        let page_store_map = match page_store {
            Some(store) => store
                .snapshot_mapped_virtual_ranges()
                .map_err(|err| map_page_store_read_err(0, &err))?
                .map(ReadableVmaMap::from_intervals),
            None => None,
        };
        let host_vma_map = ReadableVmaMap::snapshot_current_process();
        Ok(Self {
            page_store_map,
            host_vma_map,
        })
    }
}

fn probe_live_uma_range(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
    readability: &LiveUmaReadabilityMap,
) -> Result<bool, D3D12XError> {
    if len == 0 {
        return Ok(false);
    }
    if let Err(err) = validate_range(addr, len) {
        return filter_unreadable(err, false);
    }
    let Ok(len_u64) = u64::try_from(len) else {
        return Ok(false);
    };
    if let Some(ps_map) = readability.page_store_map.as_ref() {
        if ps_map.contains_range(addr, len_u64) {
            return Ok(true);
        }
        if ps_map.overlaps_range(addr, 1) {
            return Ok(false);
        }
    } else if let Some(store) = page_store {
        let Some(last_addr) = u64::try_from(len - 1)
            .ok()
            .and_then(|off| addr.checked_add(off))
        else {
            return Ok(false);
        };
        if let Some(readable) = probe_page_store_endpoints(store, addr, last_addr)? {
            return Ok(readable);
        }
    }
    if let Some(map) = readability.host_vma_map.as_ref() {
        return Ok(map.contains_range(addr, len_u64));
    }
    probe_live_uma_endpoints(addr, len, None)
}

enum LazyHostVmaMap {
    Unloaded,
    Unavailable,
    Loaded(ReadableVmaMap),
}

impl LazyHostVmaMap {
    fn get_or_load(&mut self) -> Option<&ReadableVmaMap> {
        if matches!(self, Self::Unloaded) {
            *self = match ReadableVmaMap::snapshot_current_process() {
                Some(map) => Self::Loaded(map),
                None => Self::Unavailable,
            };
        }
        match self {
            Self::Loaded(map) => Some(map),
            Self::Unloaded | Self::Unavailable => None,
        }
    }
}

fn probe_live_uma_range_without_ps_snapshot(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
    host_vma_map: &mut LazyHostVmaMap,
) -> Result<bool, D3D12XError> {
    if len == 0 {
        return Ok(false);
    }
    if let Err(err) = validate_range(addr, len) {
        return filter_unreadable(err, false);
    }
    let Ok(len_u64) = u64::try_from(len) else {
        return Ok(false);
    };
    if let Some(store) = page_store {
        let Some(last_addr) = u64::try_from(len - 1)
            .ok()
            .and_then(|off| addr.checked_add(off))
        else {
            return Ok(false);
        };
        if let Some(readable) = probe_page_store_endpoints(store, addr, last_addr)? {
            return Ok(readable);
        }
    }
    if let Some(map) = host_vma_map.get_or_load() {
        return Ok(map.contains_range(addr, len_u64));
    }
    probe_live_uma_endpoints(addr, len, None)
}

pub(crate) fn probe_live_uma_endpoints(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<bool, D3D12XError> {
    Ok(probe_live_uma_region(addr, len, page_store)?.is_some())
}

pub(crate) fn probe_live_uma_ranges<T, F>(
    items: &[T],
    page_store: Option<&dyn PhysicalPageStore>,
    range_of: F,
) -> Result<Vec<bool>, D3D12XError>
where
    T: Sync,
    F: Fn(&T) -> (u64, usize) + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = worker_count().get();
    let snapshot_threshold = workers.saturating_mul(2).max(64);
    if items.len() <= snapshot_threshold {
        let mut host_vma_map = LazyHostVmaMap::Unloaded;
        let mut flags = Vec::with_capacity(items.len());
        for item in items {
            let (addr, len) = range_of(item);
            flags.push(probe_live_uma_range_without_ps_snapshot(
                addr,
                len,
                page_store,
                &mut host_vma_map,
            )?);
        }
        return Ok(flags);
    }
    let readability = LiveUmaReadabilityMap::snapshot(page_store)?;
    let chunk_size = items.len().div_ceil(workers).max(1);
    let chunks: Vec<&[T]> = items.chunks(chunk_size).collect();
    let readable_chunks = run_indexed_parallel(&chunks, |chunk| {
        let mut flags = Vec::with_capacity(chunk.len());
        for item in *chunk {
            let (addr, len) = range_of(item);
            flags.push(probe_live_uma_range(addr, len, page_store, &readability)?);
        }
        Ok(flags)
    })?;
    let mut flags = Vec::with_capacity(items.len());
    for chunk_flags in readable_chunks {
        flags.extend(chunk_flags);
    }
    Ok(flags)
}

pub(crate) fn read_live_uma_batch(
    source: LiveUmaSource,
    addr: u64,
    dst: &mut [u8],
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<LiveUmaBatchRead, D3D12XError> {
    if dst.is_empty() {
        return Ok(LiveUmaBatchRead::Unreadable);
    }
    if let Err(err) = validate_range(addr, dst.len()) {
        return filter_unreadable(err, LiveUmaBatchRead::FallbackPerPage);
    }
    match source {
        LiveUmaSource::PageStore => {
            let Some(store) = page_store else {
                return Ok(LiveUmaBatchRead::Unreadable);
            };
            if !store
                .read_virtual_range(addr, dst)
                .map_err(|err| map_page_store_read_err(addr, &err))?
            {
                dst.fill(0);
            }
            Ok(LiveUmaBatchRead::Complete)
        }
        LiveUmaSource::HostProcess => {
            // SAFETY: Unavoidable because guest UMA memory lives in the guest address space outside Rust ownership; `addr` is a guest VA in this process, `dst` is a caller-owned host buffer disjoint from guest virtual memory, CPU writes are synchronized at the D3D12 submission boundary, and `try_read_into` uses kernel-validated `process_vm_readv` so unmapped pages return `UnreadableMemory` instead of faulting.
            match unsafe { try_read_into(addr, dst) } {
                Ok(()) => Ok(LiveUmaBatchRead::Complete),
                Err(err) => filter_unreadable(err, LiveUmaBatchRead::FallbackPerPage),
            }
        }
    }
}

pub(crate) fn read_live_uma_page(
    source: LiveUmaSource,
    addr: u64,
    dst: &mut [u8],
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<bool, D3D12XError> {
    Ok(matches!(
        read_live_uma_batch(source, addr, dst, page_store)?,
        LiveUmaBatchRead::Complete
    ))
}

fn find_readable_chunk_prefix(
    store: &dyn PhysicalPageStore,
    chunk_va: u64,
    dst: &mut [u8],
) -> Result<usize, D3D12XError> {
    if dst.len() <= 1
        || !store
            .read_virtual_range(chunk_va, &mut dst[..1])
            .map_err(|err| map_page_store_read_err(chunk_va, &err))?
    {
        return Ok(0);
    }
    let mut lo = 1usize;
    let mut hi = dst.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if store
            .read_virtual_range(chunk_va, &mut dst[..mid])
            .map_err(|err| map_page_store_read_err(chunk_va, &err))?
        {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    if store
        .read_virtual_range(chunk_va, &mut dst[..lo])
        .map_err(|err| map_page_store_read_err(chunk_va, &err))?
    {
        Ok(lo)
    } else {
        Ok(0)
    }
}

fn read_page_store_chunked(
    store: &dyn PhysicalPageStore,
    addr: u64,
    len: usize,
    allow_partial: bool,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    if allow_partial {
        let mut probe = [0u8; 1];
        if !store
            .read_virtual_range(addr, &mut probe)
            .map_err(|err| map_page_store_read_err(addr, &err))?
        {
            return Ok(None);
        }
    }
    let mut buf = Vec::new();
    let mut chunk_cap = BUFFER_SYNC_PAGE_LEN;
    while buf.len() < len {
        let done = buf.len();
        let remaining = len - done;
        let chunk = chunk_cap.min(remaining);
        let chunk_va = u64::try_from(done)
            .ok()
            .and_then(|off| addr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        buf.try_reserve(chunk)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        buf.resize(done + chunk, 0);
        if store
            .read_virtual_range(chunk_va, &mut buf[done..done + chunk])
            .map_err(|err| map_page_store_read_err(chunk_va, &err))?
        {
            chunk_cap = chunk.saturating_mul(2);
            continue;
        }
        if !allow_partial {
            return Ok(None);
        }
        let readable = find_readable_chunk_prefix(store, chunk_va, &mut buf[done..done + chunk])?;
        buf.truncate(done + readable);
        return Ok((!buf.is_empty()).then_some(buf));
    }
    Ok((!buf.is_empty()).then_some(buf))
}

pub(crate) fn read_live_uma_bytes(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    match probe_live_uma_region(addr, len, page_store)? {
        None => Ok(None),
        Some(LiveUmaSource::PageStore) => {
            let Some(store) = page_store else {
                return Ok(None);
            };
            read_page_store_chunked(store, addr, len, false)
        }
        Some(LiveUmaSource::HostProcess) => {
            // SAFETY: `try_read_slice` performs kernel-validated reading (`process_vm_readv` on Linux) on guest UMA range `[addr, addr + len)`.
            match unsafe { try_read_slice(addr, len) } {
                Ok(bytes) if !bytes.is_empty() => Ok(Some(bytes)),
                Ok(_) => Ok(None),
                Err(err) => filter_unreadable(err, None),
            }
        }
    }
}

pub(crate) fn read_live_uma_bounded(
    addr: u64,
    max_len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    if addr == 0 || max_len == 0 {
        return Ok(None);
    }
    if let Err(err) = validate_range(addr, 1) {
        return filter_unreadable(err, None);
    }
    let max_span = usize::try_from(u64::MAX - addr)
        .map_or(max_len, |rem| max_len.min(rem))
        .min(isize::MAX as usize);
    if max_span == 0 {
        return Ok(None);
    }
    if let Some(store) = page_store
        && let Some(bytes) = read_page_store_chunked(store, addr, max_span, true)?
    {
        return Ok(Some(bytes));
    }
    // SAFETY: `try_read_prefix` performs kernel-validated streaming reads (`process_vm_readv` on Linux) on guest UMA address `addr` without faulting on unmapped trailing pages.
    match unsafe { try_read_prefix(addr, max_span) } {
        Ok(bytes) if !bytes.is_empty() => Ok(Some(bytes)),
        Ok(_) => Ok(None),
        Err(err) => filter_unreadable(err, None),
    }
}

pub(crate) fn append_aligned_uma_slice(
    bytes: &mut Vec<u8>,
    align: usize,
    src: &[u8],
) -> Result<u64, D3D12XError> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    let aligned_offset = bytes
        .len()
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(D3D12XError::OutOfMemory)?;
    let final_len = aligned_offset
        .checked_add(src.len())
        .ok_or(D3D12XError::OutOfMemory)?;
    let offset_u64 = u64::try_from(aligned_offset).map_err(|_| D3D12XError::OutOfMemory)?;
    bytes
        .try_reserve(final_len - bytes.len())
        .map_err(|_| D3D12XError::OutOfMemory)?;
    bytes.resize(aligned_offset, 0);
    bytes.extend_from_slice(src);
    Ok(offset_u64)
}
