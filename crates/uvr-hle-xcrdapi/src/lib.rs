// SPDX-License-Identifier: MIT

mod abi;
mod com;
mod com_iid;
mod decompress;
mod error;
mod factory;
mod finalize;
mod queue;
mod queue_request;
mod status;
#[cfg(test)]
mod tests;
mod uring_actor;
mod uring_ring;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModuleSlot, ComDispatcherSlot, PhysicalPageStore, PhysicalPageStoreConsumer,
    PhysicalPageStoreConsumerSlot, TelemetryConsumer, TelemetryConsumerSlot, TelemetrySink,
};

pub use com::{XCRDAPI_DLL_NAME, XcrdModule};
pub use error::{DecompressErrorKind, XcrdError};

impl PhysicalPageStoreConsumer for XcrdModule {
    fn attach_physical_page_store(&self, store: Arc<dyn PhysicalPageStore>) {
        if self.inner.page_store.set(store).is_err() {
            eprintln!("uvr-hle-xcrdapi: physical page store already attached");
        }
    }
}

impl TelemetryConsumer for XcrdModule {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        if self.inner.telemetry.set(sink).is_err() {
            eprintln!("uvr-hle-xcrdapi: telemetry sink already attached");
        }
    }
}

pub fn register(store: &mut LayerStore) {
    let module = XcrdModule::new();
    store.register::<ApiModuleSlot>(Box::new(module.clone()));
    store.register::<ComDispatcherSlot>(Box::new(module.clone()));
    store.register::<PhysicalPageStoreConsumerSlot>(Box::new(module.clone()));
    store.register::<TelemetryConsumerSlot>(Arc::new(module));
}
