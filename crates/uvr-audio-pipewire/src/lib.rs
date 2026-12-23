// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod backend;
#[forbid(unsafe_code)]
mod cushion;
#[forbid(unsafe_code)]
mod demand;
#[forbid(unsafe_code)]
mod error;
#[forbid(unsafe_code)]
mod feeder;
mod ffi_abi;
mod ffi_callbacks;
mod ffi_stream;
#[forbid(unsafe_code)]
mod meters;
#[forbid(unsafe_code)]
mod reactor;
#[forbid(unsafe_code)]
mod ring;
mod rt_process;
#[forbid(unsafe_code)]
mod silent_gaps;
#[forbid(unsafe_code)]
mod spa;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_demand;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_demand_regressions;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_demand_sim;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_paced_mixer;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_rt;
#[forbid(unsafe_code)]
mod tick_pacer;
#[forbid(unsafe_code)]
mod transport;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{AudioBackendSlot, TelemetryConsumer, TelemetryConsumerSlot};

pub use backend::PipeWireAudioSink;
pub use error::PipeWireError;

pub fn register(store: &mut LayerStore) {
    let sink = Arc::new(PipeWireAudioSink::new());
    store.register::<TelemetryConsumerSlot>(Arc::clone(&sink) as Arc<dyn TelemetryConsumer>);
    store.register::<AudioBackendSlot>(sink);
}
