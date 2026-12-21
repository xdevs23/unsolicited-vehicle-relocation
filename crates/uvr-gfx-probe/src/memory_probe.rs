// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::ConsistentCell;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GpuPressureObserver, GraphicsDevice,
    MemoryPoolStats, MemoryPressure, MemoryRole, ObserverId, PressureCause, PressureReport,
    ReclaimOutcome, StagingUploadResult,
};

const PROBE_CASES: [(u64, u8); 4] = [(6144, 37), (2048, 74), (1024, 111), (4096, 148)];

pub struct MemoryProbeSummary {
    pub uploads: Vec<StagingUploadResult>,
    pub active_stats: MemoryPoolStats,
    pub reclaim: ReclaimOutcome,
    pub post_reclaim_stats: MemoryPoolStats,
    pub pressure_notifications: u32,
    pub last_pressure: Option<(MemoryPressure, PressureCause)>,
}

#[derive(Clone, Copy)]
struct ObserverState {
    count: u32,
    last: Option<(MemoryPressure, PressureCause)>,
}

struct ProbePressureObserver {
    state: ConsistentCell<ObserverState>,
}

impl ProbePressureObserver {
    fn new() -> Self {
        Self {
            state: ConsistentCell::new(ObserverState {
                count: 0,
                last: None,
            }),
        }
    }

    fn snapshot(&self) -> (u32, Option<(MemoryPressure, PressureCause)>) {
        let current = self.state.read();
        (current.count, current.last)
    }
}

impl GpuPressureObserver for ProbePressureObserver {
    fn report_pressure(&self, report: &PressureReport) {
        self.state.modify(|prev| {
            (
                ObserverState {
                    count: prev.count.saturating_add(1),
                    last: Some((report.level, report.cause)),
                },
                (),
            )
        });
    }
}

struct BufferCleanupGuard<'a> {
    device: &'a dyn GraphicsDevice,
    handles: Vec<BufferHandle>,
}

impl Drop for BufferCleanupGuard<'_> {
    fn drop(&mut self) {
        for handle in self.handles.drain(..) {
            if self.device.destroy_buffer(handle).is_err() {
                break;
            }
        }
    }
}

struct ObserverCleanupGuard<'a> {
    device: &'a dyn GraphicsDevice,
    id: Option<ObserverId>,
}

impl Drop for ObserverCleanupGuard<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id.take()
            && self.device.unregister_pressure_observer(id).is_err()
        {
            self.id = None;
        }
    }
}

pub fn run_memory_and_staging_probe(
    device: &dyn GraphicsDevice,
) -> Result<MemoryProbeSummary, GfxError> {
    let observer = Arc::new(ProbePressureObserver::new());
    let observer_handle = Arc::clone(&observer);
    let trait_observer: Arc<dyn GpuPressureObserver> = observer_handle;
    let observer_id = device.register_pressure_observer(trait_observer)?;
    let mut observer_guard = ObserverCleanupGuard {
        device,
        id: Some(observer_id),
    };

    let mut buffer_guard = BufferCleanupGuard {
        device,
        handles: Vec::with_capacity(PROBE_CASES.len()),
    };
    let mut uploads = Vec::with_capacity(PROBE_CASES.len());

    for (size, seed) in PROBE_CASES {
        let non_zero = NonZeroU64::new(size).ok_or(GfxError::InvalidBufferSize)?;
        let handle = device.create_buffer(&BufferDesc {
            size: non_zero,
            usage: BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::STORAGE,
            role: MemoryRole::GpuOnly,
        })?;
        buffer_guard.handles.push(handle);

        let payload_len = usize::try_from(size).map_err(|_| GfxError::UploadOutOfBounds {
            offset: 0,
            len: size,
            buffer_size: size,
        })?;
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| seed.wrapping_add((i % 251).to_le_bytes()[0]))
            .collect();

        let upload = device.upload_buffer(handle, 0, &payload)?;
        uploads.push(upload);
    }

    for upload in &uploads {
        if let Some(ticket) = upload.ticket {
            device.wait_ticket(ticket)?;
        }
    }

    let active_stats = device.memory_stats()?;

    while let Some(handle) = buffer_guard.handles.pop() {
        device.destroy_buffer(handle)?;
    }

    let reclaim = device.reclaim_memory(u64::MAX)?;
    let post_reclaim_stats = device.memory_stats()?;

    if let Some(id) = observer_guard.id.take() {
        device.unregister_pressure_observer(id)?;
    }

    let (pressure_notifications, last_pressure) = observer.snapshot();
    Ok(MemoryProbeSummary {
        uploads,
        active_stats,
        reclaim,
        post_reclaim_stats,
        pressure_notifications,
        last_pressure,
    })
}
