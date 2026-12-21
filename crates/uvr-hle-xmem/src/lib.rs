// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod abi;
#[forbid(unsafe_code)]
mod arena;
#[forbid(unsafe_code)]
mod arena_copy_mappings;
#[forbid(unsafe_code)]
mod arena_heap;
#[forbid(unsafe_code)]
mod arena_map;
#[forbid(unsafe_code)]
mod arena_placeholder;
#[forbid(unsafe_code)]
mod arena_protect;
#[forbid(unsafe_code)]
mod arena_query;
#[forbid(unsafe_code)]
mod arena_region;
#[forbid(unsafe_code)]
mod arena_reset;
mod dispatch;
#[forbid(unsafe_code)]
mod error;
#[forbid(unsafe_code)]
mod phys_io;
#[forbid(unsafe_code)]
mod pressure;
#[forbid(unsafe_code)]
mod slab;
mod sys;
mod sys_read;
#[cfg(test)]
mod tests;

use std::sync::{Arc, Mutex, MutexGuard};

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    AddressSpace, AddressSpaceSlot, ApiModule, ApiModuleSlot, ApiStatus, CallOutcome, CarrierHost,
    CarrierHostConsumer, CarrierHostConsumerSlot, MemoryProtect, MemoryRegionInfo,
    PhysicalPageStoreSlot, RuntimeError, SymbolKey,
};

use crate::abi::memory_protect_to_win32;
use crate::arena::XMemArena;
use crate::dispatch::{XMemExport, err_outcome};

pub use crate::error::{CarrierOperation, MeminfoField, OsOperation, XmemError};

pub(crate) const XMEM_DLL_NAME: &str = "xmem.dll";

#[derive(Clone)]
pub struct XMemAddressSpace {
    arena: Arc<Mutex<XMemArena>>,
}

impl XMemAddressSpace {
    #[must_use]
    pub fn new() -> Self {
        Self {
            arena: Arc::new(Mutex::new(XMemArena::new())),
        }
    }

    pub(crate) fn lock_arena(&self) -> Result<MutexGuard<'_, XMemArena>, XmemError> {
        self.arena.lock().map_err(|_| XmemError::StatePoisoned)
    }

    pub(crate) fn with_arena<R>(
        &self,
        f: impl FnOnce(&mut XMemArena) -> Result<R, XmemError>,
    ) -> Result<R, XmemError> {
        let mut guard = self.lock_arena()?;
        f(&mut guard)
    }
}

impl Default for XMemAddressSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl AddressSpace for XMemAddressSpace {
    fn reserve(
        &mut self,
        preferred_base: Option<u64>,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<u64, RuntimeError> {
        self.with_arena(|arena| arena.reserve_default(preferred_base, size, protection))
            .map_err(XmemError::into_runtime_error)
    }

    fn commit(
        &mut self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<(), RuntimeError> {
        self.with_arena(|arena| {
            arena.commit_range(
                address,
                size,
                protection,
                memory_protect_to_win32(protection),
            )
        })
        .map_err(XmemError::into_runtime_error)
    }

    fn protect(
        &mut self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<MemoryProtect, RuntimeError> {
        self.with_arena(|arena| {
            arena.protect_range(
                address,
                size,
                protection,
                memory_protect_to_win32(protection),
            )
        })
        .map_err(XmemError::into_runtime_error)
    }

    fn release(&mut self, address: u64, size: u64) -> Result<(), RuntimeError> {
        self.with_arena(|arena| arena.release_region(address, size))
            .map_err(XmemError::into_runtime_error)
    }

    fn query(&self, address: u64) -> Result<MemoryRegionInfo, RuntimeError> {
        let guard = self.lock_arena().map_err(XmemError::into_runtime_error)?;
        guard
            .query_region_info(address)
            .map_err(XmemError::into_runtime_error)
    }
}

impl CarrierHostConsumer for XMemAddressSpace {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        match self.lock_arena() {
            Ok(mut arena) => arena.set_carrier_host(host),
            Err(err) => eprintln!("uvr-hle-xmem: failed to attach carrier host: {err}"),
        }
    }
}

pub struct XMemModule {
    pub(crate) space: XMemAddressSpace,
}

impl XMemModule {
    #[must_use]
    pub const fn new(space: XMemAddressSpace) -> Self {
        Self { space }
    }
}

impl ApiModule for XMemModule {
    fn dll_name(&self) -> &'static str {
        XMEM_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let Some(export) = XMemExport::from_symbol(symbol) else {
            return err_outcome(ApiStatus::NotImplemented);
        };
        self.dispatch_export(export, args)
    }
}

pub fn register(store: &mut LayerStore) {
    let space = XMemAddressSpace::default();
    store.register::<ApiModuleSlot>(Box::new(XMemModule::new(space.clone())));
    store.register::<AddressSpaceSlot>(Box::new(space.clone()));
    store.register::<CarrierHostConsumerSlot>(Box::new(space.clone()));
    store.register::<PhysicalPageStoreSlot>(Arc::new(space));
}
