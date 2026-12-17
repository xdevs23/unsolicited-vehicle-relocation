// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ApiModule, AudioBackend, AudioBackendConsumer, AudioBuffer, AudioFormat, CarrierHost,
    CarrierHostConsumer, CarrierVmError, ComCallOutcome, ComCallbackRequest, ComDispatcher,
    ComInvokeContext, ComInvokeOutcome, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ, RuntimeError,
    SymbolKey, VaReserveMode,
};

use crate::error::HRESULT_S_OK;
use crate::sink::SilentAudioSink;
use crate::tests::ptr_u64;
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::DataFlow;
use crate::wasapi_guids::{CLSID_MMDEVICEENUMERATOR, IID_ICLASSFACTORY, IID_IMMDEVICEENUMERATOR};

pub(crate) struct RecordingBackend {
    submitted: Mutex<Vec<(u64, AudioBuffer)>>,
    removed: Mutex<Vec<u64>>,
    queued: AtomicU64,
}

impl RecordingBackend {
    pub(crate) fn new() -> Self {
        Self {
            submitted: Mutex::new(Vec::new()),
            removed: Mutex::new(Vec::new()),
            queued: AtomicU64::new(0),
        }
    }

    pub(crate) fn set_queued_frames(&self, frames: u64) {
        self.queued.store(frames, Ordering::Release);
    }

    pub(crate) fn take_buffers(&self) -> Vec<AudioBuffer> {
        match self.submitted.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard)
                .into_iter()
                .map(|(_, buf)| buf)
                .collect(),
            Err(err) => panic!("recording backend lock poisoned: {err}"),
        }
    }

    pub(crate) fn take_voice_buffers(&self) -> Vec<(u64, AudioBuffer)> {
        match self.submitted.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(err) => panic!("recording backend lock poisoned: {err}"),
        }
    }

    pub(crate) fn take_removed_voices(&self) -> Vec<u64> {
        match self.removed.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(err) => panic!("recording backend lock poisoned: {err}"),
        }
    }
}

impl AudioBackend for RecordingBackend {
    fn submit_buffer(&self, buffer: AudioBuffer) -> Result<(), RuntimeError> {
        if let Ok(mut guard) = self.submitted.lock() {
            guard.push((0, buffer));
        }
        Ok(())
    }

    fn submit_voice_frames(
        &self,
        voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        let frames =
            u32::try_from(stereo_48k_f32.len() / usize::from(OUTPUT_CHANNELS)).unwrap_or(u32::MAX);
        let mut samples = Vec::with_capacity(stereo_48k_f32.len().saturating_mul(4));
        for &sample in stereo_48k_f32 {
            samples.extend_from_slice(&sample.to_le_bytes());
        }
        let buffer = AudioBuffer {
            format: AudioFormat {
                sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
                channels: OUTPUT_CHANNELS,
                bits_per_sample: 32,
            },
            frames,
            samples,
        };
        if let Ok(mut guard) = self.submitted.lock() {
            guard.push((voice_id, buffer));
        }
        Ok(())
    }

    fn remove_voice(&self, voice_id: u64) -> Result<(), RuntimeError> {
        if let Ok(mut guard) = self.removed.lock() {
            guard.push(voice_id);
        }
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        self.queued.store(0, Ordering::Release);
        Ok(())
    }

    fn queued_frames(&self) -> Result<u64, RuntimeError> {
        Ok(self.queued.load(Ordering::Acquire))
    }
}

pub(crate) const DUP_HANDLE_OFFSET: u64 = 0x1000_0000;

struct HostLog {
    signals: Vec<NonZeroU64>,
    closed: Vec<NonZeroU64>,
}

pub(crate) struct RecordingCarrierHost {
    log: Mutex<HostLog>,
    wakeup: Condvar,
}

impl RecordingCarrierHost {
    pub(crate) fn new() -> Self {
        Self {
            log: Mutex::new(HostLog {
                signals: Vec::new(),
                closed: Vec::new(),
            }),
            wakeup: Condvar::new(),
        }
    }

    pub(crate) fn signal_count(&self) -> usize {
        match self.log.lock() {
            Ok(guard) => guard.signals.len(),
            Err(err) => panic!("carrier host lock poisoned: {err}"),
        }
    }

    pub(crate) fn signaled_handles(&self) -> Vec<NonZeroU64> {
        match self.log.lock() {
            Ok(guard) => guard.signals.clone(),
            Err(err) => panic!("carrier host lock poisoned: {err}"),
        }
    }

    pub(crate) fn closed_handles(&self) -> Vec<NonZeroU64> {
        match self.log.lock() {
            Ok(guard) => guard.closed.clone(),
            Err(err) => panic!("carrier host lock poisoned: {err}"),
        }
    }

    pub(crate) fn wait_for_signals(&self, target_handle: NonZeroU64, min_count: usize) -> usize {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut guard = match self.log.lock() {
            Ok(g) => g,
            Err(err) => panic!("carrier host lock poisoned: {err}"),
        };
        loop {
            let count = guard
                .signals
                .iter()
                .filter(|&&h| h == target_handle)
                .count();
            if count >= min_count {
                return count;
            }
            let now = Instant::now();
            if now >= deadline {
                return count;
            }
            let remaining = deadline.saturating_duration_since(now);
            guard = match self.wakeup.wait_timeout(guard, remaining) {
                Ok((g, _)) => g,
                Err(err) => panic!("carrier host wait poisoned: {err}"),
            };
        }
    }
}

impl CarrierHost for RecordingCarrierHost {
    fn reserve_va(
        &self,
        _base_hint: u64,
        _size: usize,
        _mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn release_va(&self, _base: u64, _size: usize) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn signal_event(&self, event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
        if let Ok(mut guard) = self.log.lock() {
            guard.signals.push(event_handle);
            self.wakeup.notify_all();
        }
        Ok(())
    }

    fn duplicate_handle(&self, handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        NonZeroU64::new(handle.get().saturating_add(DUP_HANDLE_OFFSET))
            .ok_or(CarrierVmError::InvalidAddress)
    }

    fn close_handle(&self, handle: NonZeroU64) -> Result<(), CarrierVmError> {
        if let Ok(mut guard) = self.log.lock() {
            guard.closed.push(handle);
        }
        Ok(())
    }
}

pub(crate) fn new_test_wasapi() -> (
    WasapiModule,
    Arc<RecordingBackend>,
    Arc<RecordingCarrierHost>,
) {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let module = WasapiModule::new(fallback);
    let recorder = Arc::new(RecordingBackend::new());
    let host = Arc::new(RecordingCarrierHost::new());
    module.attach_audio_backend(Arc::clone(&recorder) as Arc<dyn AudioBackend>);
    module.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);
    (module, recorder, host)
}

pub(crate) fn invoke_com_alloc(
    wasapi: &WasapiModule,
    iface_id: u32,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> (ComCallOutcome, Option<GuestBuffer>) {
    match wasapi.invoke_com_with_context(iface_id, handle, slot, args, ComInvokeContext::default())
    {
        ComInvokeOutcome::Completed(outcome) => (outcome, None),
        ComInvokeOutcome::Callback(ComCallbackRequest::AllocateComTaskMemory { size }) => {
            let len = match usize::try_from(size) {
                Ok(n) => n,
                Err(err) => panic!("CoTaskMemAlloc size overflow: {err}"),
            };
            let buf = match GuestBuffer::new_zeroed(len) {
                Ok(b) => b,
                Err(err) => panic!("CoTaskMemAlloc test buffer failed: {err}"),
            };
            let ctx = ComInvokeContext {
                com_alloc_result: Some(buf.addr()),
                ..ComInvokeContext::default()
            };
            match wasapi.invoke_com_with_context(iface_id, handle, slot, args, ctx) {
                ComInvokeOutcome::Completed(outcome) => (outcome, Some(buf)),
                ComInvokeOutcome::Callback(cb) => {
                    panic!("unexpected second callback after CoTaskMemAlloc: {cb:?}");
                }
            }
        }
        ComInvokeOutcome::Callback(cb) => {
            panic!("unexpected callback in invoke_com_alloc: {cb:?}");
        }
    }
}

pub(crate) fn invoke_start(
    wasapi: &WasapiModule,
    iface_id: u32,
    handle: u64,
    slot: u16,
) -> (u64, bool) {
    match wasapi.invoke_com_with_context(iface_id, handle, slot, &[], ComInvokeContext::default()) {
        ComInvokeOutcome::Completed(outcome) => (outcome.return_value, false),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureEventWorker { return_value }) => {
            (return_value, true)
        }
        ComInvokeOutcome::Callback(cb) => panic!("unexpected callback from Start: {cb:?}"),
    }
}

pub(crate) fn create_default_device(wasapi: &WasapiModule) -> (u64, u64, u64) {
    let clsid = CLSID_MMDEVICEENUMERATOR;
    let iid_cf = IID_ICLASSFACTORY;
    let mut out_cf: u64 = 0;
    let cf_res = wasapi.invoke(
        &SymbolKey::Name(String::from("DllGetClassObject")),
        &[
            ptr_u64(&raw const clsid),
            ptr_u64(&raw const iid_cf),
            ptr_u64(&raw mut out_cf),
        ],
    );
    assert_eq!(cf_res.return_value, HRESULT_S_OK);
    let Some(cf_obj) = cf_res.created_object else {
        panic!("expected class factory object");
    };
    assert_eq!(cf_obj.iface_id, ComInterfaceId::WasapiClassFactory.as_u32());

    let iid_enum = IID_IMMDEVICEENUMERATOR;
    let mut out_enum: u64 = 0;
    let enum_res = wasapi.invoke_com(
        cf_obj.iface_id,
        cf_obj.handle,
        3,
        &[0, ptr_u64(&raw const iid_enum), ptr_u64(&raw mut out_enum)],
    );
    assert_eq!(enum_res.return_value, HRESULT_S_OK);
    let Some(enum_obj) = enum_res.created_object else {
        panic!("expected device enumerator object");
    };
    assert_eq!(
        enum_obj.iface_id,
        ComInterfaceId::MMDeviceEnumerator.as_u32()
    );

    let mut out_dev: u64 = 0;
    let dev_res = wasapi.invoke_com(
        enum_obj.iface_id,
        enum_obj.handle,
        4,
        &[
            u64::from(DataFlow::Render as u32),
            0,
            ptr_u64(&raw mut out_dev),
        ],
    );
    assert_eq!(dev_res.return_value, HRESULT_S_OK);
    let Some(dev_obj) = dev_res.created_object else {
        panic!("expected MMDevice object");
    };
    assert_eq!(dev_obj.iface_id, ComInterfaceId::MMDevice.as_u32());
    (cf_obj.handle, enum_obj.handle, dev_obj.handle)
}

pub(crate) fn write_f32_to_guest(addr: u64, samples: &[f32]) {
    let raw_addr = match usize::try_from(addr) {
        Ok(v) => v,
        Err(err) => panic!("guest addr overflow: {err}"),
    };
    // SAFETY: `addr` was returned by `GetBuffer` on a live `GuestBuffer` large enough for `samples`.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(raw_addr),
            samples.len() * 4,
        )
    };
    for (idx, &sample) in samples.iter().enumerate() {
        dst[idx * 4..idx * 4 + 4].copy_from_slice(&sample.to_le_bytes());
    }
}
