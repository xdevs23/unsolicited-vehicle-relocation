// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment, write_aligned, write_u64};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, ComCallOutcome, ComDispatcher, CreatedComObject, SymbolKey,
};

use crate::apu_mmap::{ApuBlock, ApuHeap, MappedApuRegion};
use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, report_error,
};
use crate::shape::{allocate_shape_context_block, release_shape_context_block};

pub(crate) const ACPHAL_DLL_NAME: &str = "acphal.dll";
const ACP_HANDLE_PREFIX: u64 = 0x4143_5000_0000_0000;
const APU_ADDR_BASE: u32 = 0x0010_0000;
const DEFAULT_APU_ALIGNMENT: u64 = 64;

pub(crate) struct AcpHalState {
    pub(crate) hal_handles: HashSet<u64>,
    pub(crate) shape_regions: BTreeMap<u64, MappedApuRegion>,
    heaps: Vec<ApuHeap>,
    allocations: HashMap<u64, ApuBlock>,
    next_apu_base: u32,
}

pub(crate) struct AcpHalInner {
    next_handle: AtomicU64,
    state: Mutex<AcpHalState>,
}

impl AcpHalInner {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            state: Mutex::new(AcpHalState {
                hal_handles: HashSet::new(),
                shape_regions: BTreeMap::new(),
                heaps: Vec::new(),
                allocations: HashMap::new(),
                next_apu_base: APU_ADDR_BASE,
            }),
        }
    }

    pub(crate) fn lock_state(&self) -> Result<MutexGuard<'_, AcpHalState>, AudioError> {
        self.state.lock().map_err(|_| AudioError::StatePoisoned)
    }

    fn alloc_hal_handle(&self) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        ACP_HANDLE_PREFIX | (seq & 0x0000_00FF_FFFF_FFFF)
    }
}

#[derive(Clone)]
pub(crate) struct AcpHalModule {
    inner: Arc<AcpHalInner>,
}

impl AcpHalModule {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(AcpHalInner::new()),
        }
    }

    fn acp_hal_create(&self, args: &[u64]) -> CallOutcome {
        let Some(&out_ptr) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if out_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return call_error(&AudioError::from(err));
        }
        // SAFETY: Unavoidable across the C FFI boundary because the guest output pointer arrives as
        // a raw integer address. Non-null, 8-byte alignment, and non-overflowing bounds were
        // verified above; the caller guarantees writable `u64` storage for `AcpHalCreate`.
        if let Err(err) = unsafe { write_u64(out_ptr, 0) } {
            return call_error(&AudioError::from(err));
        }
        let handle = {
            let mut state = match self.inner.lock_state() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let candidate = self.inner.alloc_hal_handle();
            if state.hal_handles.insert(candidate) {
                candidate
            } else {
                return call_error(&AudioError::Overflow);
            }
        };
        CallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::AcpHal.as_u32(),
                handle,
                out_arg_index: 0,
                flags: 0,
            }),
        }
    }

    fn allocate_shape_contexts(&self, args: &[u64]) -> CallOutcome {
        let Some(&desc_ptr) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if desc_ptr == 0 {
            return call_error(&AudioError::NullPointer);
        }
        let mut state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let (region, next_apu_base) =
            match allocate_shape_context_block(desc_ptr, state.next_apu_base) {
                Ok(res) => res,
                Err(err) => return call_error(&err),
            };
        state.next_apu_base = next_apu_base;
        if let Some(mapped) = region {
            let base = mapped.base();
            if let Some(existing) = state.shape_regions.insert(base, mapped) {
                drop(existing);
                return call_error(&AudioError::Overflow);
            }
        }
        call_hresult(HRESULT_S_OK)
    }

    fn release_shape_contexts(&self, args: &[u64]) -> CallOutcome {
        let Some(&contexts_ptr) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let mut state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        if let Err(err) = release_shape_context_block(contexts_ptr, &mut state.shape_regions) {
            return call_error(&err);
        }
        call_hresult(HRESULT_S_OK)
    }

    fn apu_create_heap(&self, args: &[u64]) -> CallOutcome {
        let (Some(cached), Some(non_cached)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let Some(total) = u64::from(cached).checked_add(u64::from(non_cached)) else {
            return call_error(&AudioError::Overflow);
        };
        let region = match MappedApuRegion::allocate(total) {
            Ok(region) => region,
            Err(err) => return call_error(&err),
        };
        let Ok(size_u32) = u32::try_from(region.size()) else {
            return call_error(&AudioError::Overflow);
        };
        let mut state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let apu_base = state.next_apu_base;
        let Some(next_base) = apu_base.checked_add(size_u32) else {
            return call_error(&AudioError::OutOfMemory);
        };
        state.next_apu_base = next_base;
        state.heaps.push(ApuHeap::new(region, apu_base));
        call_hresult(HRESULT_S_OK)
    }

    fn apu_alloc(&self, args: &[u64]) -> CallOutcome {
        let (Some(&va_out_ptr), Some(&phys_out_ptr), Some(size_u32), Some(align_u32)) = (
            args.first(),
            args.get(1),
            arg_u32_at(args, 2),
            arg_u32_at(args, 3),
        ) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(va_out_ptr) {
            return call_error(&AudioError::from(err));
        }
        if phys_out_ptr != 0
            && let Err(err) = validate_ptr_alignment::<u32>(phys_out_ptr)
        {
            return call_error(&AudioError::from(err));
        }
        let size = u64::from(size_u32);
        if size == 0 {
            return call_error(&AudioError::InvalidArgument);
        }
        let alignment = if align_u32 == 0 {
            DEFAULT_APU_ALIGNMENT
        } else {
            u64::from(align_u32)
        };
        if !alignment.is_power_of_two() {
            return call_error(&AudioError::InvalidAlignment { alignment });
        }

        let (va, phys_u32) = {
            let mut state = match self.inner.lock_state() {
                Ok(guard) => guard,
                Err(err) => return call_error(&err),
            };
            let mut allocated = None;
            for (heap_index, heap) in state.heaps.iter_mut().enumerate() {
                if let Some((va, apu_addr)) = heap.allocate(size, alignment) {
                    allocated = Some((heap_index, va, apu_addr));
                    break;
                }
            }
            let Some((heap_index, va, apu_addr)) = allocated else {
                return call_error(&AudioError::OutOfMemory);
            };
            match state.allocations.entry(va) {
                Entry::Vacant(vacant) => {
                    let recorded_va = *vacant
                        .insert_entry(ApuBlock {
                            heap_index,
                            raw_start: va,
                            raw_size: size,
                        })
                        .key();
                    (recorded_va, apu_addr)
                }
                Entry::Occupied(_) => {
                    state.heaps[heap_index].release(va, size);
                    return call_error(&AudioError::Overflow);
                }
            }
        };

        // SAFETY: Unavoidable across the C FFI boundary because guest output pointers arrive as
        // raw integer addresses. `write_aligned` verifies non-null, alignment, and non-overflowing
        // bounds; the caller guarantees writable storage for `virtualAddress` and optional
        // `physicalAddress`.
        if let Err(err) = unsafe { write_aligned::<u64>(va_out_ptr, va) } {
            self.rollback_apu_alloc(va);
            return call_error(&AudioError::from(err));
        }
        if phys_out_ptr != 0 {
            // SAFETY: Validated non-null and 4-byte aligned above; caller guarantees writable `u32`.
            if let Err(err) = unsafe { write_aligned::<u32>(phys_out_ptr, phys_u32) } {
                self.rollback_apu_alloc(va);
                return call_error(&AudioError::from(err));
            }
        }
        call_hresult(HRESULT_S_OK)
    }

    fn rollback_apu_alloc(&self, va: u64) {
        if let Ok(mut state) = self.inner.lock_state()
            && let Some(block) = state.allocations.remove(&va)
            && let Some(heap) = state.heaps.get_mut(block.heap_index)
        {
            heap.release(block.raw_start, block.raw_size);
        }
    }

    fn apu_free(&self, args: &[u64]) -> CallOutcome {
        let Some(&va) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if va == 0 {
            return call_error(&AudioError::NullPointer);
        }
        let mut state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let Some(block) = state.allocations.remove(&va) else {
            return call_error(&AudioError::InvalidHandle);
        };
        if let Some(heap) = state.heaps.get_mut(block.heap_index) {
            heap.release(block.raw_start, block.raw_size);
        }
        call_hresult(HRESULT_S_OK)
    }

    fn apu_map_virtual_address(&self, args: &[u64]) -> CallOutcome {
        let Some(&va) = args.first() else {
            return call_hresult(0);
        };
        let state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_fault_zero(&err),
        };
        for heap in &state.heaps {
            if let Some(apu_addr) = heap.va_to_apu(va) {
                return call_hresult(u64::from(apu_addr));
            }
        }
        call_hresult(0)
    }

    fn apu_map_apu_address(&self, args: &[u64]) -> CallOutcome {
        let Some(&raw_apu) = args.first() else {
            return call_hresult(0);
        };
        let Ok(apu_addr) = u32::try_from(raw_apu) else {
            return call_hresult(0);
        };
        let state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_fault_zero(&err),
        };
        for heap in &state.heaps {
            if let Some(va) = heap.apu_to_va(apu_addr) {
                return call_hresult(va);
            }
        }
        call_hresult(0)
    }

    fn apu_is_virtual_address_valid(&self, args: &[u64]) -> CallOutcome {
        let (Some(&va), Some(size_u32)) = (args.first(), arg_u32_at(args, 1)) else {
            return call_hresult(0);
        };
        if va == 0 {
            return call_hresult(0);
        }
        let state = match self.inner.lock_state() {
            Ok(guard) => guard,
            Err(err) => return call_fault_zero(&err),
        };
        let valid = state
            .heaps
            .iter()
            .any(|heap| heap.region.contains_range(va, u64::from(size_u32)));
        call_hresult(u64::from(valid))
    }
}

impl ApiModule for AcpHalModule {
    fn dll_name(&self) -> &'static str {
        ACPHAL_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let SymbolKey::Name(name) = symbol else {
            return call_not_impl();
        };
        match name.as_str() {
            "AcpHalCreate" => self.acp_hal_create(args),
            "AcpHalAllocateShapeContexts" => self.allocate_shape_contexts(args),
            "AcpHalReleaseShapeContexts" => self.release_shape_contexts(args),
            "ApuCreateHeap" => self.apu_create_heap(args),
            "ApuAlloc" => self.apu_alloc(args),
            "ApuFree" => self.apu_free(args),
            "ApuMapVirtualAddress" => self.apu_map_virtual_address(args),
            "ApuMapApuAddress" => self.apu_map_apu_address(args),
            "ApuIsVirtualAddressValid" => self.apu_is_virtual_address_valid(args),
            _ => call_not_impl(),
        }
    }
}

impl ComDispatcher for AcpHalModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        iface_id == ComInterfaceId::AcpHal.as_u32()
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        if iface_id != ComInterfaceId::AcpHal.as_u32() {
            return ComCallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        }
        crate::shape::dispatch_acphal_com(&self.inner, handle, slot, args)
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        if iface_id == ComInterfaceId::AcpHal.as_u32()
            && let Ok(mut state) = self.inner.lock_state()
        {
            state.hal_handles.retain(|&id| id != handle);
        }
    }
}

fn call_fault_zero(err: &AudioError) -> CallOutcome {
    report_error(err);
    CallOutcome {
        status: ApiStatus::Fault,
        return_value: 0,
        created_object: None,
    }
}

fn call_error(err: &AudioError) -> CallOutcome {
    report_error(err);
    CallOutcome {
        status: err.api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

const fn call_hresult(return_value: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

const fn call_not_impl() -> CallOutcome {
    CallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}
