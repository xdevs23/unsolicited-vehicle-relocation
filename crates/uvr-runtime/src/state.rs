// SPDX-License-Identifier: MIT

use std::env;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::Arc;

use uvr_actor::{
    Actor, ActorHandle, Flow, Intake, Latest, LatestReader, OnceInit, ReplySender, spawn,
};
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

use crate::guest_clock::{CARRIER_GUEST_CLOCK, wire_guest_clock};
use crate::keyboard_bridge::RuntimeKeyboardBridge;
use crate::monitor::LiveMonitor;
use crate::profile_actor::ProfileActorHandle;
use crate::profile_wiring::wire_adaptive_profile;
use crate::wine_host::WineCarrierHost;

pub struct RuntimeState {
    pub hle_modules: Vec<Box<dyn ApiModule>>,
    pub com_dispatchers: Vec<Box<dyn ComDispatcher>>,
    pub monitor: Arc<LiveMonitor>,
    pub carrier_host: Arc<WineCarrierHost>,
    profile: Option<Arc<ProfileActorHandle>>,
    trace_file: Option<File>,
}

struct ReinitReply {
    previous: Option<Arc<RuntimeState>>,
    next: Result<Arc<RuntimeState>, BridgeStatus>,
}

enum RuntimeLifecycleCmd {
    GetOrInit {
        reply: ReplySender<Result<Arc<RuntimeState>, BridgeStatus>>,
    },
    Reinit {
        reply: ReplySender<ReinitReply>,
    },
    Reset {
        reply: ReplySender<Option<Arc<RuntimeState>>>,
    },
}

struct RuntimeLifecycleActor {
    current: Option<Arc<RuntimeState>>,
    published: Latest<Option<Arc<RuntimeState>>>,
}

impl RuntimeLifecycleActor {
    fn publish_state(&mut self, next: Option<Arc<RuntimeState>>) {
        if self.published.publish(next) == 0 {
            eprintln!("uvr-runtime: runtime state publish version wrapped to zero");
        }
    }
}

impl Actor for RuntimeLifecycleActor {
    type Message = RuntimeLifecycleCmd;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            RuntimeLifecycleCmd::GetOrInit { reply } => {
                if let Some(existing) = self.current.as_ref() {
                    reply.send(Ok(Arc::clone(existing)));
                    return Flow::Continue;
                }
                match initialize_state() {
                    Ok(created) => {
                        self.publish_state(Some(Arc::clone(&created)));
                        self.current = Some(Arc::clone(&created));
                        reply.send(Ok(created));
                    }
                    Err(status) => reply.send(Err(status)),
                }
            }
            RuntimeLifecycleCmd::Reinit { reply } => {
                self.publish_state(None);
                let previous = self.current.take();
                match initialize_state() {
                    Ok(fresh) => {
                        self.publish_state(Some(Arc::clone(&fresh)));
                        self.current = Some(Arc::clone(&fresh));
                        reply.send(ReinitReply {
                            previous,
                            next: Ok(fresh),
                        });
                    }
                    Err(status) => reply.send(ReinitReply {
                        previous,
                        next: Err(status),
                    }),
                }
            }
            RuntimeLifecycleCmd::Reset { reply } => {
                clear_com_vtables();
                CARRIER_GUEST_CLOCK.clear();
                self.publish_state(None);
                let previous = self.current.take();
                reply.send(previous);
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.publish_state(None);
        drop(self.current.take());
    }
}

struct RuntimeManager {
    published: LatestReader<Option<Arc<RuntimeState>>>,
    actor: ActorHandle<RuntimeLifecycleCmd>,
}

impl RuntimeManager {
    fn try_new() -> Result<Self, BridgeStatus> {
        let published = Latest::new(None);
        let reader = published.reader();
        let actor = spawn(
            "uvr-rt-lifecycle",
            Intake::unbounded(),
            RuntimeLifecycleActor {
                current: None,
                published,
            },
        )
        .map_err(|err| {
            eprintln!("uvr-runtime: failed spawning lifecycle actor: {err}");
            BridgeStatus::Unsuccessful
        })?;
        Ok(Self {
            published: reader,
            actor,
        })
    }
}

static RUNTIME_MANAGER: OnceInit<RuntimeManager> = OnceInit::new();

fn runtime_manager() -> Result<&'static RuntimeManager, BridgeStatus> {
    RUNTIME_MANAGER.get_or_try_init(RuntimeManager::try_new)
}

fn shutdown_runtime_state(state: &RuntimeState) {
    if let Some(profile) = state.profile.as_ref() {
        profile.shutdown();
    }
    for dispatcher in &state.com_dispatchers {
        dispatcher.shutdown();
    }
    state.monitor.shutdown();
    state.carrier_host.shutdown_event_workers();
}

impl Drop for RuntimeState {
    fn drop(&mut self) {
        if let Some(profile) = self.profile.as_ref() {
            profile.shutdown();
        }
    }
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

fn wire_page_and_surface_services(hle_store: &mut LayerStore) -> Result<(), RegistryError> {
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
    let surface_layout_consumers = hle_store.take_all::<SurfaceLayoutCalculatorConsumerSlot>()?;
    if let Some(calc) = surface_layout_calc {
        for consumer in surface_layout_consumers {
            consumer.attach_surface_layout_calculator(Arc::clone(&calc));
        }
    }
    Ok(())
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
        for source in &telemetry_sources {
            for consumer in &telemetry_consumers {
                source.attach_telemetry_consumer(Arc::clone(consumer));
            }
        }
        let wine_host = wire_carrier_host(&mut hle_store)?;
        wire_fence_signal_sink(&mut hle_store)?;
        wire_page_and_surface_services(&mut hle_store)?;
        wire_audio_backend(&mut hle_store)?;
        let monitor = LiveMonitor::start_from_env();
        let hud_provider: Arc<dyn HudOverlayProvider> =
            Arc::clone(&monitor) as Arc<dyn HudOverlayProvider>;
        let hud_consumers = gfx_store.all::<HudOverlayConsumerSlot>()?;
        for consumer in hud_consumers {
            consumer.attach_hud_overlay_provider(Arc::clone(&hud_provider));
        }
        wire_keyboard_input(&mut hle_store, &gfx_store)?;
        wire_guest_clock(&mut hle_store, monitor.client.guest_clock_counters())?;
        let telemetry_sink: Arc<dyn TelemetrySink> = Arc::clone(&monitor) as Arc<dyn TelemetrySink>;
        let monitor_consumers = hle_store.take_all::<TelemetryConsumerSlot>()?;
        for consumer in monitor_consumers {
            consumer.attach_telemetry(Arc::clone(&telemetry_sink));
        }
        let shader_monitor_consumers = shader_store.take_all::<TelemetryConsumerSlot>()?;
        for consumer in shader_monitor_consumers {
            consumer.attach_telemetry(Arc::clone(&telemetry_sink));
        }
        let profile = wire_adaptive_profile(
            &mut hle_store,
            &mut shader_store,
            &telemetry_sources,
            &monitor,
        )?;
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
            profile,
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

#[must_use]
pub fn current_runtime() -> Option<Arc<RuntimeState>> {
    let manager = RUNTIME_MANAGER.get()?;
    manager.published.load().as_ref().clone()
}

pub fn get_or_init_runtime() -> Result<Arc<RuntimeState>, BridgeStatus> {
    let manager = runtime_manager()?;
    if let Some(state) = manager.published.load().as_ref() {
        return Ok(Arc::clone(state));
    }
    match manager
        .actor
        .ask(|reply| RuntimeLifecycleCmd::GetOrInit { reply })
    {
        Ok(result) => result,
        Err(err) => {
            eprintln!("uvr-runtime: lifecycle get_or_init failed: {err}");
            Err(BridgeStatus::Unsuccessful)
        }
    }
}

pub fn reinit_runtime() -> Result<Arc<RuntimeState>, BridgeStatus> {
    let manager = runtime_manager()?;
    match manager
        .actor
        .ask(|reply| RuntimeLifecycleCmd::Reinit { reply })
    {
        Ok(ReinitReply { previous, next }) => {
            if let Some(prev) = previous {
                shutdown_runtime_state(&prev);
                drop(prev);
            }
            next
        }
        Err(err) => {
            eprintln!("uvr-runtime: lifecycle reinit failed: {err}");
            Err(BridgeStatus::Unsuccessful)
        }
    }
}

pub fn reset_runtime() -> BridgeStatus {
    let Some(manager) = RUNTIME_MANAGER.get() else {
        clear_com_vtables();
        CARRIER_GUEST_CLOCK.clear();
        return BridgeStatus::Success;
    };
    match manager
        .actor
        .ask(|reply| RuntimeLifecycleCmd::Reset { reply })
    {
        Ok(previous) => {
            if let Some(prev) = previous {
                shutdown_runtime_state(&prev);
                drop(prev);
            }
            BridgeStatus::Success
        }
        Err(err) => {
            eprintln!("uvr-runtime: lifecycle reset failed: {err}");
            BridgeStatus::Unsuccessful
        }
    }
}
