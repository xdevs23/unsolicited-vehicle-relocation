// SPDX-License-Identifier: MIT

use std::env;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::{BridgeStatus, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumerSlot, GraphicsBackendSlot, HudOverlayConsumerSlot, HudOverlayProvider,
    PipelineResolverFactoryConsumerSlot, PresentSurfaceProviderConsumerSlot,
    PresentSurfaceProviderSlot, ShaderTelemetryConsumerSlot, ShaderTelemetrySourceSlot,
    WindowKeySink, WindowKeySinkConsumerSlot,
};
use uvr_registry_core::{LayerStore, RegistryError};
use uvr_runtime_core::{
    ApiModule, ApiModuleSlot, AudioBackendConsumerSlot, AudioBackendSlot, CarrierHost,
    CarrierHostConsumerSlot, ComDispatcher, ComDispatcherSlot, FenceSignalSinkConsumerSlot,
    FenceSignalSinkSlot, KeyboardInputSlot, PhysicalPageStoreConsumerSlot, PhysicalPageStoreSlot,
    RuntimeError, SurfaceLayoutCalculatorConsumerSlot, SurfaceLayoutCalculatorSlot,
    TelemetryConsumerSlot, TelemetrySink,
};
use uvr_shader_core::{PipelineCompilerSlot, ShaderStageTools};

use crate::keyboard_bridge::RuntimeKeyboardBridge;
use crate::monitor::LiveMonitor;
use crate::wine_host::WineCarrierHost;

pub struct RuntimeState {
    pub hle_modules: Vec<Box<dyn ApiModule>>,
    pub com_dispatchers: Vec<Box<dyn ComDispatcher>>,
    pub monitor: Arc<LiveMonitor>,
    pub carrier_host: Arc<WineCarrierHost>,
    trace_file: Option<File>,
}

static RUNTIME_STATE: Mutex<Option<Arc<RuntimeState>>> = Mutex::new(None);
static RUNTIME_LIFECYCLE: Mutex<()> = Mutex::new(());

fn lock_state() -> Result<MutexGuard<'static, Option<Arc<RuntimeState>>>, BridgeStatus> {
    RUNTIME_STATE.lock().map_err(|_| {
        eprintln!("uvr-runtime: global runtime state lock poisoned");
        BridgeStatus::Unsuccessful
    })
}

fn lock_lifecycle() -> Result<MutexGuard<'static, ()>, BridgeStatus> {
    RUNTIME_LIFECYCLE.lock().map_err(|_| {
        eprintln!("uvr-runtime: global runtime lifecycle lock poisoned");
        BridgeStatus::Unsuccessful
    })
}

fn shutdown_runtime_state(state: &RuntimeState) {
    for dispatcher in &state.com_dispatchers {
        dispatcher.shutdown();
    }
    state.monitor.shutdown();
    state.carrier_host.shutdown_event_worker();
}

fn report_runtime_error(err: &RuntimeError) {
    if let Some(source) = err.source() {
        eprintln!("uvr-runtime: {err} (cause: {source})");
    } else {
        eprintln!("uvr-runtime: {err}");
    }
}

fn open_trace_log() -> Result<Option<File>, RuntimeError> {
    let Some(path) = env::var_os("UVR_TRACE_LOG") else {
        return Ok(None);
    };
    if path.is_empty() {
        return Ok(None);
    }
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(RuntimeError::from)?;
    Ok(Some(file))
}

fn wire_keyboard_input(
    hle_store: &mut LayerStore,
    gfx_store: &LayerStore,
) -> Result<(), RegistryError> {
    let keyboard_sinks = hle_store.take_all::<KeyboardInputSlot>()?;
    if !keyboard_sinks.is_empty() {
        let key_sink: Arc<dyn WindowKeySink> = Arc::new(RuntimeKeyboardBridge::new(keyboard_sinks));
        let key_consumers = gfx_store.all::<WindowKeySinkConsumerSlot>()?;
        for consumer in key_consumers {
            consumer.attach_window_key_sink(Arc::clone(&key_sink));
        }
    }
    Ok(())
}

fn wire_audio_backend(hle_store: &mut LayerStore) -> Result<(), RegistryError> {
    let audio_backend = hle_store
        .all::<AudioBackendSlot>()?
        .into_iter()
        .next()
        .cloned();
    let audio_consumers = hle_store.take_all::<AudioBackendConsumerSlot>()?;
    if let Some(backend) = audio_backend {
        for consumer in audio_consumers {
            consumer.attach_audio_backend(Arc::clone(&backend));
        }
    }
    Ok(())
}

fn wire_fence_signal_sink(hle_store: &mut LayerStore) -> Result<(), RegistryError> {
    let fence_sink = hle_store
        .all::<FenceSignalSinkSlot>()?
        .into_iter()
        .next()
        .cloned();
    let fence_consumers = hle_store.take_all::<FenceSignalSinkConsumerSlot>()?;
    if let Some(sink) = fence_sink {
        for consumer in fence_consumers {
            consumer.attach_fence_signal_sink(Arc::clone(&sink));
        }
    }
    Ok(())
}

fn wire_carrier_host(hle_store: &mut LayerStore) -> Result<Arc<WineCarrierHost>, RegistryError> {
    let wine_host = Arc::new(WineCarrierHost::new());
    let carrier_host: Arc<dyn CarrierHost> = Arc::clone(&wine_host) as Arc<dyn CarrierHost>;
    let carrier_consumers = hle_store.take_all::<CarrierHostConsumerSlot>()?;
    for consumer in carrier_consumers {
        consumer.attach_carrier_host(Arc::clone(&carrier_host));
    }
    Ok(wine_host)
}

impl RuntimeState {
    pub fn initialize() -> Result<Self, RegistryError> {
        let mut hle_store = uvr_hle_registry::build_store();
        let gfx_store = uvr_gfx_registry::build_store();
        let mut shader_store = uvr_shader_registry::build_store();
        let available_backend = gfx_store
            .all::<GraphicsBackendSlot>()?
            .into_iter()
            .find(|backend| backend.is_available())
            .cloned();
        let consumers = hle_store.take_all::<GraphicsBackendConsumerSlot>()?;
        if let Some(backend) = available_backend {
            for consumer in consumers {
                consumer.attach_graphics_backend(Arc::clone(&backend));
            }
        }
        let present_provider = gfx_store
            .all::<PresentSurfaceProviderSlot>()?
            .into_iter()
            .next()
            .cloned();
        let present_consumers = hle_store.take_all::<PresentSurfaceProviderConsumerSlot>()?;
        if let Some(provider) = present_provider {
            for consumer in present_consumers {
                consumer.attach_present_surface_provider(Arc::clone(&provider));
            }
        }
        let resolver_consumers = hle_store.take_all::<PipelineResolverFactoryConsumerSlot>()?;
        if !resolver_consumers.is_empty() {
            let tools = ShaderStageTools::from_store(&mut shader_store)?;
            let factory = shader_store
                .one::<PipelineCompilerSlot>()?
                .build_resolver_factory(tools);
            for consumer in resolver_consumers {
                consumer.attach_pipeline_resolver_factory(Arc::clone(&factory));
            }
        }
        let telemetry_consumers = gfx_store.all::<ShaderTelemetryConsumerSlot>()?;
        let telemetry_sources = hle_store.take_all::<ShaderTelemetrySourceSlot>()?;
        for source in telemetry_sources {
            for consumer in &telemetry_consumers {
                source.attach_telemetry_consumer(Arc::clone(consumer));
            }
        }
        let wine_host = wire_carrier_host(&mut hle_store)?;
        wire_fence_signal_sink(&mut hle_store)?;
        let page_store = hle_store
            .all::<PhysicalPageStoreSlot>()?
            .into_iter()
            .next()
            .cloned();
        let page_store_consumers = hle_store.take_all::<PhysicalPageStoreConsumerSlot>()?;
        if let Some(store) = page_store {
            for consumer in page_store_consumers {
                consumer.attach_physical_page_store(Arc::clone(&store));
            }
        }
        let surface_layout_calc = hle_store
            .all::<SurfaceLayoutCalculatorSlot>()?
            .into_iter()
            .next()
            .cloned();
        let surface_layout_consumers =
            hle_store.take_all::<SurfaceLayoutCalculatorConsumerSlot>()?;
        if let Some(calc) = surface_layout_calc {
            for consumer in surface_layout_consumers {
                consumer.attach_surface_layout_calculator(Arc::clone(&calc));
            }
        }
        wire_audio_backend(&mut hle_store)?;
        let monitor = LiveMonitor::start_from_env();
        let hud_provider: Arc<dyn HudOverlayProvider> =
            Arc::clone(&monitor) as Arc<dyn HudOverlayProvider>;
        let hud_consumers = gfx_store.all::<HudOverlayConsumerSlot>()?;
        for consumer in hud_consumers {
            consumer.attach_hud_overlay_provider(Arc::clone(&hud_provider));
        }
        wire_keyboard_input(&mut hle_store, &gfx_store)?;
        let telemetry_sink: Arc<dyn TelemetrySink> = Arc::clone(&monitor) as Arc<dyn TelemetrySink>;
        let monitor_consumers = hle_store.take_all::<TelemetryConsumerSlot>()?;
        for consumer in monitor_consumers {
            consumer.attach_telemetry(Arc::clone(&telemetry_sink));
        }
        let hle_modules = hle_store.take_all::<ApiModuleSlot>()?;
        let com_dispatchers = hle_store.take_all::<ComDispatcherSlot>()?;

        let trace_file = match open_trace_log() {
            Ok(file) => file,
            Err(err) => {
                report_runtime_error(&err);
                None
            }
        };

        Ok(Self {
            hle_modules,
            com_dispatchers,
            monitor,
            carrier_host: wine_host,
            trace_file,
        })
    }

    #[must_use]
    pub fn loaded_module_count(&self) -> usize {
        self.hle_modules.len()
    }

    pub fn log_line(&self, line: &str) {
        eprintln!("{line}");
        if let Some(mut file) = self.trace_file.as_ref() {
            let mut buf = Vec::with_capacity(line.len() + 1);
            buf.extend_from_slice(line.as_bytes());
            buf.push(b'\n');
            if let Err(io_err) = file.write_all(&buf) {
                let err = RuntimeError::from(io_err);
                report_runtime_error(&err);
            }
        }
    }
}

fn initialize_state() -> Result<Arc<RuntimeState>, BridgeStatus> {
    RuntimeState::initialize().map(Arc::new).map_err(|err| {
        eprintln!("uvr-runtime: initialization failed: {err}");
        BridgeStatus::Unsuccessful
    })
}

pub fn current_runtime() -> Result<Option<Arc<RuntimeState>>, BridgeStatus> {
    let guard = lock_state()?;
    Ok(guard.as_ref().map(Arc::clone))
}

pub fn get_or_init_runtime() -> Result<Arc<RuntimeState>, BridgeStatus> {
    {
        let guard = lock_state()?;
        if let Some(state) = guard.as_ref() {
            return Ok(Arc::clone(state));
        }
    }

    let lifecycle_guard = lock_lifecycle()?;
    {
        let guard = lock_state()?;
        if let Some(existing) = guard.as_ref().map(Arc::clone) {
            drop(guard);
            drop(lifecycle_guard);
            return Ok(existing);
        }
    }

    let created = initialize_state()?;
    let mut guard = lock_state()?;
    *guard = Some(Arc::clone(&created));
    drop(guard);
    drop(lifecycle_guard);
    Ok(created)
}

pub fn reinit_runtime() -> Result<Arc<RuntimeState>, BridgeStatus> {
    let lifecycle_guard = lock_lifecycle()?;
    let prev = {
        let mut guard = lock_state()?;
        guard.take()
    };
    if let Some(state) = prev {
        shutdown_runtime_state(&state);
        drop(state);
    }
    let fresh = initialize_state()?;
    let mut guard = lock_state()?;
    *guard = Some(Arc::clone(&fresh));
    drop(guard);
    drop(lifecycle_guard);
    Ok(fresh)
}

pub fn reset_runtime() -> BridgeStatus {
    let Ok(lifecycle_guard) = lock_lifecycle() else {
        return BridgeStatus::Unsuccessful;
    };
    clear_com_vtables();
    let prev = {
        let Ok(mut guard) = lock_state() else {
            drop(lifecycle_guard);
            return BridgeStatus::Unsuccessful;
        };
        guard.take()
    };
    if let Some(state) = prev {
        shutdown_runtime_state(&state);
    }
    drop(lifecycle_guard);
    BridgeStatus::Success
}
