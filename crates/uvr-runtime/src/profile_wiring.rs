// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::sync::Arc;

use uvr_gfx_core::{ShaderTelemetryConsumerSlot, ShaderTelemetrySource};
use uvr_profile_core::{ProfileActuatorSlot, ProfileObserver, ProfileObserverConsumerSlot};
use uvr_registry_core::{LayerStore, RegistryError};

use crate::monitor::LiveMonitor;
use crate::profile_actor::{ProfileActorHandle, ProfileActorInit};
use crate::profile_store::resolve_persistence_config;

#[must_use]
pub(crate) fn feature_enabled_for_disable_env(value: Option<&str>) -> bool {
    !value.is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    })
}

#[must_use]
pub(crate) fn profile_enabled_from_env() -> bool {
    let raw = env::var("UVR_DISABLE_PROFILE").ok();
    feature_enabled_for_disable_env(raw.as_deref())
}

pub(crate) fn wire_adaptive_profile(
    hle_store: &mut LayerStore,
    shader_store: &mut LayerStore,
    telemetry_sources: &[Box<dyn ShaderTelemetrySource>],
    monitor: &LiveMonitor,
) -> Result<Option<Arc<ProfileActorHandle>>, RegistryError> {
    wire_adaptive_profile_with_enabled(
        profile_enabled_from_env(),
        hle_store,
        shader_store,
        telemetry_sources,
        monitor,
    )
}

pub(crate) fn wire_adaptive_profile_with_enabled(
    enabled: bool,
    hle_store: &mut LayerStore,
    shader_store: &mut LayerStore,
    telemetry_sources: &[Box<dyn ShaderTelemetrySource>],
    monitor: &LiveMonitor,
) -> Result<Option<Arc<ProfileActorHandle>>, RegistryError> {
    if !enabled {
        return Ok(None);
    }

    let mut observer_consumers = hle_store.take_all::<ProfileObserverConsumerSlot>()?;
    observer_consumers.extend(shader_store.take_all::<ProfileObserverConsumerSlot>()?);

    let mut actuators = hle_store.take_all::<ProfileActuatorSlot>()?;
    actuators.extend(shader_store.take_all::<ProfileActuatorSlot>()?);

    let shader_telemetry_consumers = shader_store.take_all::<ShaderTelemetryConsumerSlot>()?;

    let persistence = resolve_persistence_config();
    let profile = match ProfileActorHandle::spawn(ProfileActorInit {
        persistence,
        actuators,
        phase_counters: Some(monitor.phase_counters()),
    }) {
        Ok(handle) => handle,
        Err(err) => {
            eprintln!("uvr-runtime: failed spawning adaptive profile actor: {err}");
            return Ok(None);
        }
    };

    let observer: Arc<dyn ProfileObserver> = Arc::clone(&profile) as Arc<dyn ProfileObserver>;
    for consumer in observer_consumers {
        consumer.attach_profile_observer(Arc::clone(&observer));
    }

    for source in telemetry_sources {
        for consumer in &shader_telemetry_consumers {
            source.attach_telemetry_consumer(Arc::clone(consumer));
        }
    }

    Ok(Some(profile))
}
