// SPDX-License-Identifier: MIT

mod acphal;
mod apu_mmap;
mod chad;
#[forbid(unsafe_code)]
mod error;
mod shape;
#[forbid(unsafe_code)]
mod sink;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_xaudio2;
#[cfg(test)]
mod tests_xaudio2_codec;
mod xapu;
mod xaudio2;
#[forbid(unsafe_code)]
mod xaudio2_abi;
mod xaudio2_source;
#[forbid(unsafe_code)]
mod xaudio2_state;
mod xaudio2_voices;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{ApiModuleSlot, AudioBackendSlot, ComDispatcherSlot};

use acphal::AcpHalModule;
use chad::ChadModule;
pub use error::AudioError;
use sink::SilentAudioSink;
use xapu::XApuModule;
use xaudio2::XAudio2Module;

pub fn register(store: &mut LayerStore) {
    let sink = SilentAudioSink::new();
    let xaudio2 = XAudio2Module::new(sink.clone());
    let acphal = AcpHalModule::new();
    store.register::<ApiModuleSlot>(Box::new(acphal.clone()));
    store.register::<ComDispatcherSlot>(Box::new(acphal));
    store.register::<ApiModuleSlot>(Box::new(XApuModule::new()));
    store.register::<ApiModuleSlot>(Box::new(ChadModule::new()));
    store.register::<ApiModuleSlot>(Box::new(xaudio2.clone()));
    store.register::<ComDispatcherSlot>(Box::new(xaudio2));
    store.register::<AudioBackendSlot>(Box::new(sink));
}
