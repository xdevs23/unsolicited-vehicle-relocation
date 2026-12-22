// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod backend;
#[forbid(unsafe_code)]
mod error;
mod ffi_abi;
mod ffi_callbacks;
mod ffi_stream;
#[forbid(unsafe_code)]
mod reactor;
#[forbid(unsafe_code)]
mod ring;
mod rt_process;
#[forbid(unsafe_code)]
mod spa;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_rt;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::AudioBackendSlot;

pub use backend::PipeWireAudioSink;
pub use error::PipeWireError;

pub fn register(store: &mut LayerStore) {
    let sink: Arc<dyn uvr_runtime_core::AudioBackend> = Arc::new(PipeWireAudioSink::new());
    store.register::<AudioBackendSlot>(sink);
}
