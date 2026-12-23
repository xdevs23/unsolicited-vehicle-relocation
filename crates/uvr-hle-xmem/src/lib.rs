// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod abi;
#[forbid(unsafe_code)]
mod actor;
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
mod mapped_intervals;
#[forbid(unsafe_code)]
mod phys_io;
#[forbid(unsafe_code)]
mod phys_read_plan;
#[forbid(unsafe_code)]
mod pinned_store;
#[forbid(unsafe_code)]
mod pressure;
#[forbid(unsafe_code)]
mod slab;
mod sys;
mod sys_read;
#[cfg(test)]
mod tests;
#[forbid(unsafe_code)]
mod write_log;

use std::sync::Arc;

use uvr_actor::ReplySender;
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    AddressSpace, AddressSpaceSlot, ApiModule, ApiModuleSlot, ApiStatus, CallOutcome, CarrierHost,
    CarrierHostConsumer, CarrierHostConsumerSlot, MemoryProtect, MemoryRegionInfo,
    PhysicalPageStoreSlot, RuntimeError, SymbolKey,
};

use crate::abi::{PageGranule, XAllocAttributes, align_up, memory_protect_to_win32};
use crate::actor::{XMemArenaInner, XMemCommand, XMemQueryCommand, XMemVirtualCommand};
use crate::arena::{VirtualAllocParams, XMemArena, release_reservation_or_log};
use crate::arena_heap::TakenRelease;
use crate::dispatch::{XMemExport, err_outcome};
use crate::sys::{
    VaBacking, allocate_heap_va, host_page_size, release_va, replace_va_placeholder,
    reserve_va_aligned, reserve_va_placeholder,
};

pub use crate::error::{CarrierOperation, MeminfoField, OsOperation, XmemError};

pub(crate) const XMEM_DLL_NAME: &str = "xmem.dll";

#[derive(Clone)]
pub struct XMemAddressSpace {
    pub(crate) inner: Arc<XMemArenaInner>,
}

impl XMemAddressSpace {
    pub fn try_new() -> Result<Self, XmemError> {
        Ok(Self {
            inner: Arc::new(XMemArenaInner::try_new()?),
        })
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(XMemArenaInner::new()),
        }
    }

    pub fn shutdown(&self) -> Result<(), XmemError> {
        self.inner.stop_actor()
    }

    pub(crate) fn ask_arena<R, F>(&self, build: F) -> Result<R, XmemError>
    where
        F: FnOnce(ReplySender<Result<R, XmemError>>) -> XMemCommand,
        R: Send + 'static,
    {
        self.inner.ask(build)?
    }

    pub(crate) fn alloc_heap(&self, size: u64, attributes: u64) -> Result<u64, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let page_size = host_page_size()?;
        let attrs = XAllocAttributes::decode(attributes);
        let align = attrs.alignment.max(page_size);
        let alloc_size = align_up(size, page_size).ok_or(XmemError::OutOfMemory)?;
        let carrier = self.inner.carrier_host();
        let reservation = allocate_heap_va(carrier.as_deref(), alloc_size, align, attrs.zero_init)?;
        match self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::RecordHeap { reservation, reply })
        }) {
            Ok(base) => Ok(base),
            Err(err) => {
                release_reservation_or_log(carrier.as_deref(), reservation, "heap rollback");
                Err(err)
            }
        }
    }

    pub(crate) fn reserve_and_commit(
        &self,
        preferred: Option<u64>,
        size: u64,
        params: VirtualAllocParams,
        do_commit: bool,
    ) -> Result<u64, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let step_bytes = params.granule.bytes().max(host_page_size()?);
        let aligned_size = align_up(size, step_bytes).ok_or(XmemError::OutOfMemory)?;
        let pages = XMemArena::allocate_reserved_pages(aligned_size, step_bytes)?;
        let carrier = self.inner.carrier_host();
        let reservation =
            reserve_va_aligned(carrier.as_deref(), preferred, aligned_size, step_bytes)?;
        match self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::RecordRegionAndMaybeCommit {
                reservation,
                step_bytes,
                size,
                params,
                pages,
                do_commit,
                reply,
            })
        }) {
            Ok(base) => Ok(base),
            Err(err) => {
                release_reservation_or_log(carrier.as_deref(), reservation, "reservation rollback");
                Err(err)
            }
        }
    }

    pub(crate) fn reserve_placeholder(
        &self,
        preferred: Option<u64>,
        size: u64,
    ) -> Result<u64, XmemError> {
        if size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let align = PageGranule::Size64KiB.bytes().max(host_page_size()?);
        let aligned_size = align_up(size, align).ok_or(XmemError::OutOfMemory)?;
        if let Some(addr) = preferred {
            if !addr.is_multiple_of(align) {
                return Err(XmemError::InvalidArgument);
            }
            let end = addr
                .checked_add(aligned_size)
                .ok_or(XmemError::OutOfMemory)?;
            self.ask_arena(|reply| {
                XMemCommand::Virtual(XMemVirtualCommand::CheckPreferredAvailable {
                    address: addr,
                    end,
                    reply,
                })
            })?;
        }
        let carrier = self.inner.carrier_host();
        let reservation = reserve_va_placeholder(carrier.as_deref(), preferred, aligned_size)?;
        match self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::RecordPlaceholder { reservation, reply })
        }) {
            Ok(base) => Ok(base),
            Err(err) => {
                release_reservation_or_log(carrier.as_deref(), reservation, "placeholder rollback");
                Err(err)
            }
        }
    }

    pub(crate) fn replace_placeholder(
        &self,
        base_raw: u64,
        size: u64,
        params: VirtualAllocParams,
        do_commit: bool,
    ) -> Result<u64, XmemError> {
        if base_raw == 0 || size == 0 {
            return Err(XmemError::InvalidArgument);
        }
        let step_bytes = params.granule.bytes().max(host_page_size()?);
        if !base_raw.is_multiple_of(step_bytes) {
            return Err(XmemError::InvalidArgument);
        }
        let aligned_size = align_up(size, step_bytes).ok_or(XmemError::OutOfMemory)?;
        let end = base_raw
            .checked_add(aligned_size)
            .ok_or(XmemError::OutOfMemory)?;
        let pages = XMemArena::allocate_reserved_pages(aligned_size, step_bytes)?;
        let split = self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::ClaimPlaceholderSplit {
                base: base_raw,
                end,
                reply,
            })
        })?;
        let carrier = (split.original.backing == VaBacking::Carrier)
            .then(|| self.inner.carrier_host())
            .flatten();
        let reservation = match replace_va_placeholder(carrier.as_deref(), base_raw, aligned_size) {
            Ok(reservation) => reservation,
            Err(err) => {
                if let Err(restore_err) = self.inner.ask(|reply| {
                    XMemCommand::Virtual(XMemVirtualCommand::RestorePlaceholderSplit {
                        split,
                        reply,
                    })
                }) {
                    eprintln!("uvr-hle-xmem: placeholder split rollback failed: {restore_err}");
                }
                return Err(err);
            }
        };
        match self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::RecordRegionAndMaybeCommit {
                reservation,
                step_bytes,
                size,
                params,
                pages,
                do_commit,
                reply,
            })
        }) {
            Ok(base) => Ok(base),
            Err(err) => {
                release_reservation_or_log(
                    carrier.as_deref(),
                    reservation,
                    "placeholder replace rollback",
                );
                Err(err)
            }
        }
    }

    fn finish_taken_release(&self, taken: TakenRelease) -> Result<(), XmemError> {
        let reservation = taken.reservation();
        let mapped_pfns = taken.mapped_pfns();
        let carrier = self.inner.carrier_host();
        if let Err(err) = release_va(
            carrier.as_deref(),
            reservation.raw_base,
            reservation.raw_size,
            reservation.backing,
        ) {
            if let Err(restore_err) = self.inner.ask(|reply| {
                XMemCommand::Virtual(XMemVirtualCommand::RestoreTakenRelease { taken, reply })
            }) {
                eprintln!("uvr-hle-xmem: release rollback failed: {restore_err}");
            }
            return Err(err);
        }
        if !mapped_pfns.is_empty() {
            self.inner.ask(|reply| {
                XMemCommand::Virtual(XMemVirtualCommand::FinishReleaseMappings {
                    pfns: mapped_pfns,
                    reply,
                })
            })?;
        }
        Ok(())
    }

    pub(crate) fn release_region(&self, address: u64, expected_size: u64) -> Result<(), XmemError> {
        let taken = self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::TakeRegion {
                address,
                expected_size,
                reply,
            })
        })?;
        self.finish_taken_release(taken)
    }

    pub(crate) fn free_heap_or_region(&self, address: u64) -> Result<(), XmemError> {
        let taken = self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::TakeHeapOrRegion { address, reply })
        })?;
        self.finish_taken_release(taken)
    }

    pub(crate) fn protect_range(
        &self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
        raw_protect: u32,
    ) -> Result<MemoryProtect, XmemError> {
        self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::ProtectRange {
                address,
                size,
                protection,
                raw_protect,
                reply,
            })
        })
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
        let params = VirtualAllocParams {
            granule: PageGranule::Size64KiB,
            protect: protection,
            raw_protect: memory_protect_to_win32(protection),
            is_physical: false,
        };
        self.reserve_and_commit(preferred_base, size, params, false)
            .map_err(XmemError::into_runtime_error)
    }

    fn commit(
        &mut self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<(), RuntimeError> {
        let raw_protect = memory_protect_to_win32(protection);
        self.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::CommitRange {
                address,
                size,
                protection,
                raw_protect,
                reply,
            })
        })
        .map_err(XmemError::into_runtime_error)
    }

    fn protect(
        &mut self,
        address: u64,
        size: u64,
        protection: MemoryProtect,
    ) -> Result<MemoryProtect, RuntimeError> {
        let raw_protect = memory_protect_to_win32(protection);
        self.protect_range(address, size, protection, raw_protect)
            .map_err(XmemError::into_runtime_error)
    }

    fn release(&mut self, address: u64, size: u64) -> Result<(), RuntimeError> {
        self.release_region(address, size)
            .map_err(XmemError::into_runtime_error)
    }

    fn query(&self, address: u64) -> Result<MemoryRegionInfo, RuntimeError> {
        self.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::QueryRegionInfo { address, reply })
        })
        .map_err(XmemError::into_runtime_error)
    }
}

impl CarrierHostConsumer for XMemAddressSpace {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>) {
        self.inner.set_carrier_host(host);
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
