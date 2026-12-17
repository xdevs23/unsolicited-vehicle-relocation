// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ApiModule, ApiStatus, AudioBackend, AudioBackendConsumer, CallOutcome, CarrierHost,
    CarrierHostConsumer, ComCallOutcome, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    SymbolKey,
};

use crate::error::{AudioError, HRESULT_E_NOTIMPL, report_error};
use crate::wasapi_client_state::AudioClientInner;
use crate::wasapi_constants::{HRESULT_S_FALSE, MMDEVAPI_DLL_NAME};
use crate::wasapi_io::{call_hresult, com_not_impl, completed};
use crate::wasapi_pacer::QuantumPacer;
use crate::wasapi_spatial_mix::SpatialStreamInner;
use crate::wasapi_spatial_object::SpatialObjectInner;

const WASAPI_HANDLE_PREFIX: u64 = 0x5741_0000_0000_0000;

const fn is_wasapi_interface(iface: ComInterfaceId) -> bool {
    matches!(
        iface,
        ComInterfaceId::WasapiClassFactory
            | ComInterfaceId::MMDeviceEnumerator
            | ComInterfaceId::MMDeviceCollection
            | ComInterfaceId::MMDevice
            | ComInterfaceId::AudioFormatEnumerator
            | ComInterfaceId::SpatialAudioClient
            | ComInterfaceId::SpatialAudioObjectRenderStream
            | ComInterfaceId::SpatialAudioObject
            | ComInterfaceId::AudioClient
            | ComInterfaceId::AudioRenderClient
            | ComInterfaceId::PropertyStore
    )
}

pub(crate) struct WasapiTables {
    pub(crate) class_factories: HashSet<u64>,
    pub(crate) enumerators: HashSet<u64>,
    pub(crate) collections: HashMap<u64, u32>,
    pub(crate) devices: HashSet<u64>,
    pub(crate) property_stores: HashSet<u64>,
    pub(crate) format_enumerators: HashMap<u64, GuestBuffer>,
    pub(crate) spatial_clients: HashSet<u64>,
    pub(crate) spatial_streams: HashMap<u64, Arc<Mutex<SpatialStreamInner>>>,
    pub(crate) spatial_objects: HashMap<u64, Arc<Mutex<SpatialObjectInner>>>,
    pub(crate) audio_clients: HashMap<u64, Arc<Mutex<AudioClientInner>>>,
    pub(crate) render_clients: HashMap<u64, Arc<Mutex<AudioClientInner>>>,
}

impl WasapiTables {
    fn new() -> Self {
        Self {
            class_factories: HashSet::new(),
            enumerators: HashSet::new(),
            collections: HashMap::new(),
            devices: HashSet::new(),
            property_stores: HashSet::new(),
            format_enumerators: HashMap::new(),
            spatial_clients: HashSet::new(),
            spatial_streams: HashMap::new(),
            spatial_objects: HashMap::new(),
            audio_clients: HashMap::new(),
            render_clients: HashMap::new(),
        }
    }
}

pub(crate) struct WasapiInner {
    next_handle: AtomicU64,
    shutting_down: AtomicBool,
    tables: Mutex<WasapiTables>,
    backend: RwLock<Arc<dyn AudioBackend>>,
    fallback: Arc<dyn AudioBackend>,
    carrier_host: RwLock<Option<Arc<dyn CarrierHost>>>,
}

impl WasapiInner {
    fn new(fallback: Arc<dyn AudioBackend>) -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            shutting_down: AtomicBool::new(false),
            tables: Mutex::new(WasapiTables::new()),
            backend: RwLock::new(Arc::clone(&fallback)),
            fallback,
            carrier_host: RwLock::new(None),
        }
    }

    pub(crate) fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    pub(crate) fn alloc_handle(&self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        WASAPI_HANDLE_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }

    pub(crate) fn lock_tables(&self) -> Result<MutexGuard<'_, WasapiTables>, AudioError> {
        match self.tables.lock() {
            Ok(guard) => Ok(guard),
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI tables lock poisoned: {err}");
                Err(AudioError::StatePoisoned)
            }
        }
    }

    pub(crate) fn backend(&self) -> Result<Arc<dyn AudioBackend>, AudioError> {
        match self.backend.read() {
            Ok(guard) => Ok(Arc::clone(&guard)),
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI audio backend lock poisoned: {err}");
                Err(AudioError::StatePoisoned)
            }
        }
    }

    pub(crate) fn carrier_host(&self) -> Result<Option<Arc<dyn CarrierHost>>, AudioError> {
        match self.carrier_host.read() {
            Ok(guard) => Ok(guard.clone()),
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI carrier host lock poisoned: {err}");
                Err(AudioError::StatePoisoned)
            }
        }
    }

    fn shutdown_all(&self) {
        self.shutting_down.store(true, Ordering::Release);
        let (streams, clients) = match self.tables.lock() {
            Ok(tables) => {
                let streams: Vec<Arc<Mutex<SpatialStreamInner>>> =
                    tables.spatial_streams.values().map(Arc::clone).collect();
                let mut clients: Vec<Arc<Mutex<AudioClientInner>>> =
                    tables.audio_clients.values().map(Arc::clone).collect();
                clients.extend(tables.render_clients.values().map(Arc::clone));
                (streams, clients)
            }
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI tables lock poisoned during shutdown: {err}");
                (Vec::new(), Vec::new())
            }
        };

        let mut pacers: Vec<Arc<QuantumPacer>> = Vec::new();
        for stream in &streams {
            match stream.lock() {
                Ok(mut inner) => {
                    inner.started = false;
                    if let Some(pacer) = inner.pacer.take() {
                        pacers.push(pacer);
                    }
                }
                Err(err) => {
                    eprintln!("uvr-hle-audio: spatial stream lock poisoned during shutdown: {err}");
                }
            }
        }
        for client in &clients {
            match client.lock() {
                Ok(mut inner) => {
                    inner.started = false;
                    if let Some(pacer) = inner.pacer.take() {
                        pacers.push(pacer);
                    }
                }
                Err(err) => {
                    eprintln!("uvr-hle-audio: audio client lock poisoned during shutdown: {err}");
                }
            }
        }
        for pacer in pacers {
            pacer.shutdown();
        }
        let mut voice_ids: Vec<u64> = Vec::new();
        for stream in &streams {
            if let Ok(mut inner) = stream.lock() {
                voice_ids.push(inner.voice_id);
                let old_ev = inner.event_handle.take();
                drop(inner);
                drop(old_ev);
            }
        }
        for client in &clients {
            if let Ok(mut inner) = client.lock() {
                voice_ids.push(inner.voice_id);
                let old_ev = inner.event_handle.take();
                drop(inner);
                drop(old_ev);
            }
        }

        let prev = match self.backend.write() {
            Ok(mut slot) => Some(std::mem::replace(&mut *slot, Arc::clone(&self.fallback))),
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI backend lock poisoned during shutdown: {err}");
                None
            }
        };
        if let Some(active) = prev {
            for voice_id in voice_ids {
                if let Err(err) = active.remove_voice(voice_id) {
                    eprintln!(
                        "uvr-hle-audio: WASAPI remove_voice on shutdown failed (0x{voice_id:x}): {err}"
                    );
                }
            }
            if let Err(err) = active.flush() {
                eprintln!("uvr-hle-audio: WASAPI audio backend flush on shutdown failed: {err}");
            }
        }
    }
}

impl Drop for WasapiInner {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

#[derive(Clone)]
pub(crate) struct WasapiModule {
    pub(crate) inner: Arc<WasapiInner>,
}

impl WasapiModule {
    #[must_use]
    pub(crate) fn new(fallback: Arc<dyn AudioBackend>) -> Self {
        Self {
            inner: Arc::new(WasapiInner::new(fallback)),
        }
    }
}

impl ApiModule for WasapiModule {
    fn dll_name(&self) -> &'static str {
        MMDEVAPI_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        };
        match name.as_str() {
            "DllGetClassObject" => self.dll_get_class_object(args),
            "DllCanUnloadNow" => call_hresult(HRESULT_S_FALSE),
            "ActivateAudioInterfaceAsync" => call_hresult(HRESULT_E_NOTIMPL),
            _ => CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            },
        }
    }
}

impl ComDispatcher for WasapiModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        ComInterfaceId::from_u32(iface_id).is_some_and(is_wasapi_interface)
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match self.invoke_com_with_context(
            iface_id,
            handle,
            slot,
            args,
            ComInvokeContext::default(),
        ) {
            ComInvokeOutcome::Completed(outcome) => outcome,
            ComInvokeOutcome::Callback(_) => com_not_impl(),
        }
    }

    fn invoke_com_with_context(
        &self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.host_alloc_result.is_some() || ctx.guest_callback_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let Some(iface) = ComInterfaceId::from_u32(iface_id) else {
            return completed(com_not_impl());
        };
        match iface {
            ComInterfaceId::MMDevice => return self.invoke_device(handle, slot, args, ctx),
            ComInterfaceId::PropertyStore => {
                return self.invoke_property_store(handle, slot, args, ctx);
            }
            ComInterfaceId::AudioClient => {
                return self.invoke_audio_client(handle, slot, args, ctx);
            }
            ComInterfaceId::SpatialAudioObjectRenderStream => {
                return self.invoke_spatial_stream(handle, slot, args, ctx);
            }
            _ => {}
        }
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let outcome = match iface {
            ComInterfaceId::WasapiClassFactory => self.invoke_class_factory(handle, slot, args),
            ComInterfaceId::MMDeviceEnumerator => self.invoke_enumerator(handle, slot, args),
            ComInterfaceId::MMDeviceCollection => self.invoke_collection(handle, slot, args),
            ComInterfaceId::AudioFormatEnumerator => {
                self.invoke_format_enumerator(handle, slot, args)
            }
            ComInterfaceId::SpatialAudioClient => self.invoke_spatial_client(handle, slot, args),
            ComInterfaceId::SpatialAudioObject => self.invoke_spatial_object(handle, slot, args),
            ComInterfaceId::AudioRenderClient => self.invoke_render_client(handle, slot, args),
            _ => com_not_impl(),
        };
        completed(outcome)
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        let Some(iface) = ComInterfaceId::from_u32(iface_id) else {
            return;
        };
        let mut released_stream: Option<Arc<Mutex<SpatialStreamInner>>> = None;
        let mut released_object: Option<Arc<Mutex<SpatialObjectInner>>> = None;
        let mut released_client: Option<Arc<Mutex<AudioClientInner>>> = None;
        let mut released_fmt_buf: Option<GuestBuffer> = None;
        match self.inner.lock_tables() {
            Ok(mut tables) => match iface {
                ComInterfaceId::WasapiClassFactory => {
                    tables.class_factories.retain(|&id| id != handle);
                }
                ComInterfaceId::MMDeviceEnumerator => {
                    tables.enumerators.retain(|&id| id != handle);
                }
                ComInterfaceId::MMDeviceCollection => {
                    tables.collections.retain(|&id, _| id != handle);
                }
                ComInterfaceId::MMDevice => {
                    tables.devices.retain(|&id| id != handle);
                }
                ComInterfaceId::PropertyStore => {
                    tables.property_stores.retain(|&id| id != handle);
                }
                ComInterfaceId::AudioFormatEnumerator => {
                    released_fmt_buf = tables.format_enumerators.remove(&handle);
                }
                ComInterfaceId::SpatialAudioClient => {
                    tables.spatial_clients.retain(|&id| id != handle);
                }
                ComInterfaceId::SpatialAudioObjectRenderStream => {
                    released_stream = tables.spatial_streams.remove(&handle);
                }
                ComInterfaceId::SpatialAudioObject => {
                    released_object = tables.spatial_objects.remove(&handle);
                }
                ComInterfaceId::AudioClient => {
                    released_client = tables.audio_clients.remove(&handle);
                }
                ComInterfaceId::AudioRenderClient => {
                    released_client = tables.render_clients.remove(&handle);
                }
                _ => {}
            },
            Err(err) => report_error(&err),
        }
        drop(released_fmt_buf);
        drop(released_object);
        drop(released_stream);
        drop(released_client);
    }

    fn shutdown(&self) {
        self.inner.shutdown_all();
    }
}

impl AudioBackendConsumer for WasapiModule {
    fn attach_audio_backend(&self, backend: Arc<dyn AudioBackend>) {
        match self.inner.backend.write() {
            Ok(mut slot) => *slot = backend,
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI backend lock poisoned on attach: {err}");
            }
        }
    }
}

impl CarrierHostConsumer for WasapiModule {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        match self.inner.carrier_host.write() {
            Ok(mut slot) => *slot = Some(host),
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI carrier host lock poisoned on attach: {err}");
            }
        }
    }
}
