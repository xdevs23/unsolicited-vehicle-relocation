// SPDX-License-Identifier: MIT

mod acphal;
mod apu_mmap;
mod chad;
#[forbid(unsafe_code)]
mod error;
mod shape;
mod shape_cmd;
mod shape_xma;
mod shape_xma_ctx;
#[forbid(unsafe_code)]
mod sink;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_audio_pipeline;
#[cfg(test)]
mod tests_chad;
#[cfg(test)]
mod tests_shape_xma;
#[cfg(test)]
mod tests_shape_xma_edges;
#[cfg(test)]
mod tests_wasapi;
#[cfg(test)]
mod tests_wasapi_client;
#[cfg(test)]
mod tests_wasapi_harness;
#[cfg(test)]
mod tests_wasapi_lifecycle;
#[cfg(test)]
mod tests_wasapi_spatial_lifecycle;
#[cfg(test)]
mod tests_xapu;
#[cfg(test)]
mod tests_xapu_pcm;
#[cfg(test)]
mod tests_xaudio2;
#[cfg(test)]
mod tests_xaudio2_codec;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_xaudio2_filter;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_xaudio2_submix;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_xaudio2_submix_edges;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_xaudio2_submix_filters;
mod wasapi;
mod wasapi_abi;
mod wasapi_client;
mod wasapi_client_state;
mod wasapi_constants;
mod wasapi_device;
mod wasapi_endpoint;
mod wasapi_guids;
mod wasapi_io;
mod wasapi_pacer;
mod wasapi_render;
mod wasapi_spatial_abi;
mod wasapi_spatial_client;
mod wasapi_spatial_mix;
mod wasapi_spatial_object;
mod wasapi_spatial_stream;
mod xapu;
#[forbid(unsafe_code)]
mod xapu_abi;
mod xapu_exec;
mod xaudio2;
#[forbid(unsafe_code)]
mod xaudio2_abi;
#[forbid(unsafe_code)]
mod xaudio2_buffer;
#[forbid(unsafe_code)]
mod xaudio2_filter;
#[forbid(unsafe_code)]
mod xaudio2_graph;
#[forbid(unsafe_code)]
mod xaudio2_mixer;
mod xaudio2_perf;
#[forbid(unsafe_code)]
mod xaudio2_routing;
mod xaudio2_source;
#[forbid(unsafe_code)]
mod xaudio2_state;
mod xaudio2_submix;
mod xaudio2_voice_filter;
mod xaudio2_voices;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModuleSlot, AudioBackend, AudioBackendConsumerSlot, CarrierHostConsumerSlot,
    ComDispatcherSlot,
};

use acphal::AcpHalModule;
use chad::ChadModule;
pub use error::AudioError;
use sink::SilentAudioSink;
use wasapi::WasapiModule;
use xapu::XApuModule;
use xaudio2::XAudio2Module;

pub fn register(store: &mut LayerStore) {
    let fallback: Arc<dyn AudioBackend> = Arc::new(SilentAudioSink::new());
    let xaudio2 = XAudio2Module::new(Arc::clone(&fallback));
    let wasapi = WasapiModule::new(fallback);
    let acphal = AcpHalModule::new();
    let xapu = XApuModule::new();
    store.register::<ApiModuleSlot>(Box::new(acphal.clone()));
    store.register::<ComDispatcherSlot>(Box::new(acphal));
    store.register::<ApiModuleSlot>(Box::new(xapu.clone()));
    store.register::<CarrierHostConsumerSlot>(Box::new(xapu));
    store.register::<ApiModuleSlot>(Box::new(ChadModule::new()));
    store.register::<ApiModuleSlot>(Box::new(xaudio2.clone()));
    store.register::<ComDispatcherSlot>(Box::new(xaudio2.clone()));
    store.register::<AudioBackendConsumerSlot>(Box::new(xaudio2));
    store.register::<ApiModuleSlot>(Box::new(wasapi.clone()));
    store.register::<ComDispatcherSlot>(Box::new(wasapi.clone()));
    store.register::<AudioBackendConsumerSlot>(Box::new(wasapi.clone()));
    store.register::<CarrierHostConsumerSlot>(Box::new(wasapi));
}
