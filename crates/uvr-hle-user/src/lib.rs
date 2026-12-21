// SPDX-License-Identifier: MIT

mod appnotify;
#[forbid(unsafe_code)]
mod error;
#[forbid(unsafe_code)]
mod profile;
#[forbid(unsafe_code)]
mod reactor_wake;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_xasync;
#[cfg(test)]
mod tests_xasync_run;
#[cfg(test)]
mod tests_xasync_worker;
#[cfg(test)]
mod tests_xgamesave;
#[cfg(test)]
mod tests_xgamesave_disk;
#[cfg(test)]
mod tests_xgamesave_enum;
#[cfg(test)]
mod tests_xgamesave_manifest;
#[cfg(test)]
mod tests_xgr_apis;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_xgr_feature;
#[cfg(test)]
mod tests_xgr_offline;
#[cfg(test)]
mod tests_xgr_storage;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_xgr_support;
#[cfg(test)]
mod tests_xuser;
#[forbid(unsafe_code)]
mod title_config;
mod xasync_queue;
#[forbid(unsafe_code)]
mod xasync_reactor;
#[forbid(unsafe_code)]
mod xasync_reactor_cmd;
#[forbid(unsafe_code)]
mod xasync_reactor_ops;
#[forbid(unsafe_code)]
mod xasync_types;
mod xdisplay;
mod xgame;
mod xgameruntime;
mod xgamesave;
#[forbid(unsafe_code)]
mod xgamesave_actor;
mod xgamesave_callbacks;
#[forbid(unsafe_code)]
mod xgamesave_disk;
#[forbid(unsafe_code)]
mod xgamesave_fs;
mod xgamesave_io;
#[forbid(unsafe_code)]
mod xgamesave_manifest;
#[forbid(unsafe_code)]
mod xgamesave_ops;
#[forbid(unsafe_code)]
mod xgamesave_repo;
#[forbid(unsafe_code)]
mod xgamesave_store;
mod xgamesave_wire;
#[forbid(unsafe_code)]
mod xgr_feature;
mod xgr_wire;
mod xnetworking;
mod xpackage;
mod xspeech;
mod xstorage;
#[forbid(unsafe_code)]
mod xstorage_fs;
mod xstore;
#[forbid(unsafe_code)]
mod xtask_queue_enqueue;
mod xtask_queue_ops;
mod xtask_queue_worker;
mod xuser;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{ApiModuleSlot, ComDispatcherSlot, TelemetryConsumerSlot};

use appnotify::{AppNotifyInner, AppNotifyL110Module, AppNotifyL111Module, AppNotifyTwinApiModule};
pub use error::UserError;
use xgameruntime::XGameRuntimeModule;

pub fn register(store: &mut LayerStore) {
    profile::prepare_env_data_dirs();
    let inner = Arc::new(AppNotifyInner::new());
    store.register::<ApiModuleSlot>(Box::new(AppNotifyL110Module::from_inner(Arc::clone(
        &inner,
    ))));
    store.register::<ApiModuleSlot>(Box::new(AppNotifyL111Module::from_inner(Arc::clone(
        &inner,
    ))));
    store.register::<ApiModuleSlot>(Box::new(AppNotifyTwinApiModule::from_inner(inner)));
    let xgr = XGameRuntimeModule::new();
    store.register::<ApiModuleSlot>(Box::new(xgr.clone()));
    store.register::<ComDispatcherSlot>(Box::new(xgr.clone()));
    store.register::<TelemetryConsumerSlot>(Arc::new(xgr));
}
