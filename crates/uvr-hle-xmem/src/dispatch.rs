// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_guest_mem::{
    GuestMemError, arg_u32, read_aligned, read_u64_slice, write_aligned, write_u64_slice,
};
use uvr_runtime_core::{ApiStatus, CallOutcome, SymbolKey};

use crate::XMemModule;
use crate::abi::{
    MEM_COMMIT, MEM_PHYSICAL, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEM_RESET, MEM_RESET_UNDO, MemoryBasicInformation, PageGranule,
    win32_to_memory_protect,
};
use crate::actor::{XMemCommand, XMemPhysicalCommand, XMemQueryCommand, XMemVirtualCommand};
use crate::arena::VirtualAllocParams;
use crate::pressure::sample_host_memory;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum XMemExport {
    Alloc = 0,
    AllocDefault = 1,
    AllocatePhysicalPages = 2,
    Free = 3,
    FreeDefault = 4,
    FreePhysicalPages = 5,
    GetWorkingSetStatistics = 6,
    IsToolsMemAvailable = 7,
    MapPhysicalPages = 8,
    MapPhysicalPagesScatter = 9,
    TransferMemory = 10,
    VirtualAlloc = 11,
    VirtualQuery = 12,
}

impl XMemExport {
    pub(crate) fn from_symbol(symbol: &SymbolKey) -> Option<Self> {
        let SymbolKey::Name(name) = symbol else {
            return None;
        };
        match name.as_str() {
            "XMemAlloc" => Some(Self::Alloc),
            "XMemAllocDefault" => Some(Self::AllocDefault),
            "XMemAllocatePhysicalPages" => Some(Self::AllocatePhysicalPages),
            "XMemFree" => Some(Self::Free),
            "XMemFreeDefault" => Some(Self::FreeDefault),
            "XMemFreePhysicalPages" => Some(Self::FreePhysicalPages),
            "XMemGetWorkingSetStatistics" => Some(Self::GetWorkingSetStatistics),
            "XMemIsToolsMemAvailable" => Some(Self::IsToolsMemAvailable),
            "XMemMapPhysicalPages" => Some(Self::MapPhysicalPages),
            "XMemMapPhysicalPagesScatter" => Some(Self::MapPhysicalPagesScatter),
            "XMemTransferMemory" => Some(Self::TransferMemory),
            "XMemVirtualAlloc" => Some(Self::VirtualAlloc),
            "XMemVirtualQuery" => Some(Self::VirtualQuery),
            _ => None,
        }
    }
}

pub(crate) const fn ok_outcome(return_value: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) const fn err_outcome(status: ApiStatus) -> CallOutcome {
    CallOutcome {
        status,
        return_value: 0,
        created_object: None,
    }
}

const fn guest_mem_status(err: GuestMemError) -> ApiStatus {
    match err {
        GuestMemError::AllocationFailed => ApiStatus::OutOfMemory,
        GuestMemError::UnreadableMemory
        | GuestMemError::UnwritableMemory
        | GuestMemError::SyscallFailed { .. } => ApiStatus::Fault,
        GuestMemError::NullPointer
        | GuestMemError::UnalignedPointer { .. }
        | GuestMemError::AddressOverflow
        | GuestMemError::SizeOverflow
        | GuestMemError::BufferTooLarge
        | GuestMemError::InvalidUtf16
        | GuestMemError::InvalidAscii
        | GuestMemError::InvalidComProxy => ApiStatus::InvalidArgument,
    }
}

impl XMemModule {
    pub(crate) fn dispatch_export(&self, export: XMemExport, args: &[u64]) -> CallOutcome {
        match export {
            XMemExport::Alloc | XMemExport::AllocDefault => self.handle_alloc(args),
            XMemExport::AllocatePhysicalPages => self.handle_allocate_physical_pages(args),
            XMemExport::Free | XMemExport::FreeDefault => self.handle_free(args),
            XMemExport::FreePhysicalPages => self.handle_free_physical_pages(args),
            XMemExport::GetWorkingSetStatistics => self.handle_working_set_statistics(args),
            XMemExport::IsToolsMemAvailable => {
                if args.is_empty() {
                    ok_outcome(0)
                } else {
                    err_outcome(ApiStatus::InvalidArgument)
                }
            }
            XMemExport::MapPhysicalPages => self.handle_map_physical_pages(args),
            XMemExport::MapPhysicalPagesScatter => self.handle_map_physical_pages_scatter(args),
            XMemExport::TransferMemory => Self::handle_transfer_memory(args),
            XMemExport::VirtualAlloc => self.handle_virtual_alloc(args),
            XMemExport::VirtualQuery => self.handle_virtual_query(args),
        }
    }

    fn handle_alloc(&self, args: &[u64]) -> CallOutcome {
        let [size, attributes] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        match self.space.alloc_heap(*size, *attributes) {
            Ok(base) => ok_outcome(base),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn handle_free(&self, args: &[u64]) -> CallOutcome {
        if args.len() != 2 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let address = args[0];
        if address == 0 {
            return ok_outcome(0);
        }
        match self.space.free_heap_or_region(address) {
            Ok(()) => ok_outcome(0),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn rollback_physical_pages(&self, pfns: &[u64]) {
        if let Err(err) = self.space.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::FreePhysicalPages {
                pfns: pfns.to_vec(),
                reply,
            })
        }) {
            eprintln!("uvr-hle-xmem: physical page rollback failed: {err}");
        }
    }

    fn handle_allocate_physical_pages(&self, args: &[u64]) -> CallOutcome {
        let [flags_raw, page_count_ptr, page_array_ptr] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        // SAFETY: Caller passes a valid Win64 `PULONG_PTR` pointer to the requested page count per `XMemAllocatePhysicalPages` ABI.
        let requested_u64 = match unsafe { read_aligned::<u64>(*page_count_ptr) } {
            Ok(count) => count,
            Err(err) => return err_outcome(guest_mem_status(err)),
        };
        let Ok(requested) = usize::try_from(requested_u64) else {
            return err_outcome(ApiStatus::OutOfMemory);
        };
        if requested == 0 {
            return ok_outcome(1);
        }
        let granule = PageGranule::from_flags(arg_u32(*flags_raw));
        let snapshot = match sample_host_memory() {
            Ok(snapshot) => Some(snapshot),
            Err(err) => {
                eprintln!("uvr-hle-xmem: host memory sampling unavailable: {err}");
                None
            }
        };
        let pfns = match self.space.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::AllocatePhysicalPages {
                granule,
                requested,
                snapshot,
                reply,
            })
        }) {
            Ok(pfns) => pfns,
            Err(err) => {
                // SAFETY: `page_count_ptr` was validated above as an 8-byte aligned writable `PULONG_PTR`.
                if let Err(mem_err) = unsafe { write_aligned::<u64>(*page_count_ptr, 0) } {
                    return err_outcome(guest_mem_status(mem_err));
                }
                return err_outcome(err.to_api_status());
            }
        };
        let Ok(allocated_u64) = u64::try_from(pfns.len()) else {
            self.rollback_physical_pages(&pfns);
            return err_outcome(ApiStatus::OutOfMemory);
        };
        // SAFETY: Caller passes a valid writable `PULONG_PTR` array of length `requested` per `XMemAllocatePhysicalPages` ABI.
        if let Err(err) = unsafe { write_u64_slice(*page_array_ptr, &pfns) } {
            self.rollback_physical_pages(&pfns);
            return err_outcome(guest_mem_status(err));
        }
        // SAFETY: `page_count_ptr` was validated above as an 8-byte aligned writable `PULONG_PTR`.
        if let Err(err) = unsafe { write_aligned::<u64>(*page_count_ptr, allocated_u64) } {
            self.rollback_physical_pages(&pfns);
            return err_outcome(guest_mem_status(err));
        }
        ok_outcome(1)
    }

    fn handle_free_physical_pages(&self, args: &[u64]) -> CallOutcome {
        let [page_count_raw, page_array_ptr] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        let Ok(page_count) = usize::try_from(*page_count_raw) else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        if page_count == 0 {
            return ok_outcome(1);
        }
        // SAFETY: Caller passes a valid readable `PULONG_PTR` array of length `page_count` per `XMemFreePhysicalPages` ABI.
        let pfns = match unsafe { read_u64_slice(*page_array_ptr, page_count) } {
            Ok(pfns) => pfns,
            Err(err) => return err_outcome(guest_mem_status(err)),
        };
        match self.space.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::FreePhysicalPages { pfns, reply })
        }) {
            Ok(()) => ok_outcome(1),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn handle_map_physical_pages(&self, args: &[u64]) -> CallOutcome {
        let [va, page_count_raw, page_array_ptr] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        if *va == 0 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let Ok(page_count) = usize::try_from(*page_count_raw) else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        let pfns = if *page_array_ptr == 0 {
            None
        } else {
            // SAFETY: Caller passes a readable `PULONG_PTR` array of length `page_count` per `XMemMapPhysicalPages` ABI.
            match unsafe { read_u64_slice(*page_array_ptr, page_count) } {
                Ok(vec) => Some(vec),
                Err(err) => return err_outcome(guest_mem_status(err)),
            }
        };
        match self.space.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::MapPhysicalPages {
                va: *va,
                page_count,
                pfns,
                reply,
            })
        }) {
            Ok(()) => ok_outcome(*va),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn handle_map_physical_pages_scatter(&self, args: &[u64]) -> CallOutcome {
        let [va_array_ptr, page_count_raw, page_array_ptr] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        let Ok(page_count) = usize::try_from(*page_count_raw) else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        if page_count == 0 {
            return ok_outcome(1);
        }
        // SAFETY: Caller passes a readable `PVOID*` array of length `page_count` per `XMemMapPhysicalPagesScatter` ABI.
        let vas = match unsafe { read_u64_slice(*va_array_ptr, page_count) } {
            Ok(vas) => vas,
            Err(err) => return err_outcome(guest_mem_status(err)),
        };
        let pfns = if *page_array_ptr == 0 {
            None
        } else {
            // SAFETY: Caller passes a readable `PULONG_PTR` array of length `page_count` per `XMemMapPhysicalPagesScatter` ABI.
            match unsafe { read_u64_slice(*page_array_ptr, page_count) } {
                Ok(vec) => Some(vec),
                Err(err) => return err_outcome(guest_mem_status(err)),
            }
        };
        match self.space.ask_arena(|reply| {
            XMemCommand::Physical(XMemPhysicalCommand::MapPhysicalPagesScatter { vas, pfns, reply })
        }) {
            Ok(()) => ok_outcome(1),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn handle_virtual_alloc(&self, args: &[u64]) -> CallOutcome {
        if args.len() != 5 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let (base_raw, size, alloc_type_raw, protect_raw) = (args[0], args[1], args[2], args[4]);
        if size == 0 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let alloc_type = arg_u32(alloc_type_raw);
        if (alloc_type & MEM_RELEASE) != 0 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let raw_protect = arg_u32(protect_raw);
        let Some(protect) = win32_to_memory_protect(raw_protect) else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        if (alloc_type & (MEM_RESET | MEM_RESET_UNDO)) != 0 {
            return self.handle_reset(base_raw, size, alloc_type);
        }
        let do_commit = (alloc_type & MEM_COMMIT) != 0;
        let is_physical = (alloc_type & MEM_PHYSICAL) != 0;
        if (alloc_type & MEM_RESERVE_PLACEHOLDER) != 0 {
            if (alloc_type & MEM_RESERVE) == 0
                || do_commit
                || (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0
            {
                return err_outcome(ApiStatus::InvalidArgument);
            }
            let preferred = (base_raw != 0).then_some(base_raw);
            return match self.space.reserve_placeholder(preferred, size) {
                Ok(base) => ok_outcome(base),
                Err(err) => err_outcome(err.to_api_status()),
            };
        }
        if (alloc_type & MEM_REPLACE_PLACEHOLDER) != 0 {
            if base_raw == 0 {
                return err_outcome(ApiStatus::InvalidArgument);
            }
            let params = VirtualAllocParams {
                granule: PageGranule::from_flags(alloc_type),
                protect,
                raw_protect,
                is_physical,
            };
            return match self
                .space
                .replace_placeholder(base_raw, size, params, do_commit)
            {
                Ok(base) => ok_outcome(base),
                Err(err) => err_outcome(err.to_api_status()),
            };
        }
        let do_reserve = (alloc_type & MEM_RESERVE) != 0 || (do_commit && base_raw == 0);
        if !do_reserve && !do_commit {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        if is_physical && !do_reserve {
            return err_outcome(ApiStatus::InvalidArgument);
        }

        if do_reserve {
            let preferred = (base_raw != 0).then_some(base_raw);
            let params = VirtualAllocParams {
                granule: PageGranule::from_flags(alloc_type),
                protect,
                raw_protect,
                is_physical,
            };
            return match self
                .space
                .reserve_and_commit(preferred, size, params, do_commit)
            {
                Ok(base) => ok_outcome(base),
                Err(err) => err_outcome(err.to_api_status()),
            };
        }

        match self.space.ask_arena(|reply| {
            XMemCommand::Virtual(XMemVirtualCommand::CommitOrProtect {
                base_raw,
                size,
                protect,
                raw_protect,
                reply,
            })
        }) {
            Ok(()) => ok_outcome(base_raw),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn handle_reset(&self, base_raw: u64, size: u64, alloc_type: u32) -> CallOutcome {
        let result = match alloc_type {
            MEM_RESET => self.space.ask_arena(|reply| {
                XMemCommand::Virtual(XMemVirtualCommand::ResetRange {
                    base_raw,
                    size,
                    reply,
                })
            }),
            MEM_RESET_UNDO => self.space.ask_arena(|reply| {
                XMemCommand::Virtual(XMemVirtualCommand::ResetUndoRange {
                    base_raw,
                    size,
                    reply,
                })
            }),
            _ => return err_outcome(ApiStatus::InvalidArgument),
        };
        match result {
            Ok(aligned_base) => ok_outcome(aligned_base),
            Err(err) => err_outcome(err.to_api_status()),
        }
    }

    fn handle_virtual_query(&self, args: &[u64]) -> CallOutcome {
        let [address, buffer_ptr, length] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        let Ok(required) = u64::try_from(size_of::<MemoryBasicInformation>()) else {
            return err_outcome(ApiStatus::Fault);
        };
        if *length < required {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let mbi = match self.space.ask_arena(|reply| {
            XMemCommand::Query(XMemQueryCommand::QueryBasicInfo {
                address: *address,
                reply,
            })
        }) {
            Ok(info) => info,
            Err(err) => return err_outcome(err.to_api_status()),
        };
        // SAFETY: Caller passes a writable `MEMORY_BASIC_INFORMATION` buffer of at least `size_of::<MemoryBasicInformation>()` bytes per `XMemVirtualQuery` ABI.
        if let Err(err) = unsafe { write_aligned(*buffer_ptr, mbi) } {
            return err_outcome(guest_mem_status(err));
        }
        ok_outcome(required)
    }

    fn handle_transfer_memory(args: &[u64]) -> CallOutcome {
        if args.len() != 2 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        ok_outcome(1)
    }

    fn handle_working_set_statistics(&self, args: &[u64]) -> CallOutcome {
        let [flags_raw, stats_ptr] = args else {
            return err_outcome(ApiStatus::InvalidArgument);
        };
        if *stats_ptr == 0 {
            return err_outcome(ApiStatus::InvalidArgument);
        }
        let snapshot = match sample_host_memory() {
            Ok(snapshot) => snapshot,
            Err(err) => return err_outcome(err.to_api_status()),
        };
        let stats = match self.space.inner.ask(|reply| {
            XMemCommand::Query(XMemQueryCommand::WorkingSetStatistics {
                flags_raw: *flags_raw,
                snapshot,
                reply,
            })
        }) {
            Ok(stats) => stats,
            Err(err) => return err_outcome(err.to_api_status()),
        };
        // SAFETY: Caller passes a writable `WorkingSetStatistics` buffer of `size_of::<WorkingSetStatistics>()` bytes per `XMemGetWorkingSetStatistics` ABI.
        if let Err(err) = unsafe { write_aligned(*stats_ptr, stats) } {
            return err_outcome(guest_mem_status(err));
        }
        ok_outcome(1)
    }
}
