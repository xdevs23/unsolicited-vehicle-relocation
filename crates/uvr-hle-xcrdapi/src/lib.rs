// SPDX-License-Identifier: MIT

mod abi;
mod com;
mod com_iid;
mod coordinator;
mod coordinator_queue;
mod decompress;
mod error;
mod factory;
mod file_prefetch;
mod finalize;
mod profile_observe;
mod queue;
mod queue_barrier;
mod queue_priority;
mod queue_request;
mod staged_transfer;
mod status;
#[cfg(test)]
mod tests;
mod uring_actor;
mod uring_ring;

use std::sync::Arc;

use uvr_profile_core::{
    ProfileActuatorSlot, ProfileObserver, ProfileObserverConsumer, ProfileObserverConsumerSlot,
};
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModuleSlot, CarrierHost, CarrierHostConsumer, CarrierHostConsumerSlot, ComDispatcherSlot,
    FenceSignalSink, FenceSignalSinkConsumer, FenceSignalSinkConsumerSlot, PhysicalPageStore,
    PhysicalPageStoreConsumer, PhysicalPageStoreConsumerSlot, TelemetryConsumer,
    TelemetryConsumerSlot, TelemetrySink,
};

pub use com::{XCRDAPI_DLL_NAME, XcrdModule};
pub use error::{DecompressErrorKind, XcrdError};
pub use file_prefetch::FilePrefetchActuator;

impl PhysicalPageStoreConsumer for XcrdModule {
    fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        if !self.inner.page_store.set(store) {
            eprintln!("uvr-hle-xcrdapi: physical page store already attached");
        }
    }
}

impl CarrierHostConsumer for XcrdModule {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        if !self.inner.carrier_host.set(host) {
            eprintln!("uvr-hle-xcrdapi: carrier host already attached");
        }
    }
}

impl FenceSignalSinkConsumer for XcrdModule {
    fn attach_fence_signal_sink(&self, sink: Arc<dyn FenceSignalSink>) {
        if !self.inner.fence_sink.set(sink) {
            eprintln!("uvr-hle-xcrdapi: fence signal sink already attached");
        }
    }
}

impl TelemetryConsumer for XcrdModule {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        if !self.inner.telemetry.set(sink) {
            eprintln!("uvr-hle-xcrdapi: telemetry sink already attached");
        }
    }
}

impl ProfileObserverConsumer for XcrdModule {
    fn attach_profile_observer(&self, observer: Arc<dyn ProfileObserver>) {
        if !self.inner.profile_observer.set(observer) {
            eprintln!("uvr-hle-xcrdapi: profile observer already attached");
        }
    }
}

pub fn register(store: &mut LayerStore) {
    let module = XcrdModule::new();
    store.register::<ApiModuleSlot>(Box::new(module.clone()));
    store.register::<ComDispatcherSlot>(Box::new(module.clone()));
    store.register::<PhysicalPageStoreConsumerSlot>(Box::new(module.clone()));
    store.register::<CarrierHostConsumerSlot>(Box::new(module.clone()));
    store.register::<FenceSignalSinkConsumerSlot>(Box::new(module.clone()));
    store.register::<TelemetryConsumerSlot>(Arc::new(module.clone()));
    store.register::<ProfileObserverConsumerSlot>(Arc::new(module));
    store.register::<ProfileActuatorSlot>(Arc::new(FilePrefetchActuator::new_from_env()));
}
