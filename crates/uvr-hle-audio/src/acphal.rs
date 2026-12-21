// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment, write_aligned, write_u64};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, ComCallOutcome, ComDispatcher, CreatedComObject, SymbolKey,
};

use crate::acphal_actor::{AcpHalCommand, AcpHalInner};
use crate::apu_mmap::{MappedApuRegion, PowerOfTwoAlignment};
use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK, report_error,
};
use crate::shape_cmd::dispatch_acphal_com;

pub(crate) const ACPHAL_DLL_NAME: &str = "acphal.dll";
const DEFAULT_APU_ALIGNMENT: u64 = 64;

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
        let handle = match self.inner.ask(|reply| AcpHalCommand::CreateHal { reply }) {
            Ok(Ok(handle)) => handle,
            Ok(Err(err)) | Err(err) => return call_error(&err),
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
        match self
            .inner
            .ask(|reply| AcpHalCommand::AllocateShapeContexts { desc_ptr, reply })
        {
            Ok(Ok(())) => call_hresult(HRESULT_S_OK),
            Ok(Err(err)) | Err(err) => call_error(&err),
        }
    }

    fn release_shape_contexts(&self, args: &[u64]) -> CallOutcome {
        let Some(&contexts_ptr) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        match self.inner.ask(|reply| AcpHalCommand::ReleaseShapeContexts {
            contexts_ptr,
            reply,
        }) {
            Ok(Ok(())) => call_hresult(HRESULT_S_OK),
            Ok(Err(err)) | Err(err) => call_error(&err),
        }
    }

    fn apu_create_heap(&self, args: &[u64]) -> CallOutcome {
        let (Some(cached), Some(non_cached)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        let Some(total) = u64::from(cached).checked_add(u64::from(non_cached)) else {
            return call_error(&AudioError::Overflow);
        };
        if total == 0 {
            return call_error(&AudioError::InvalidArgument);
        }
        let region = match MappedApuRegion::allocate(total) {
            Ok(region) => region,
            Err(err) => return call_error(&err),
        };
        let Ok(size_u32) = u32::try_from(region.size()) else {
            return call_error(&AudioError::Overflow);
        };
        match self.inner.ask(|reply| AcpHalCommand::CreateHeap {
            region,
            size_u32,
            reply,
        }) {
            Ok(Ok(())) => call_hresult(HRESULT_S_OK),
            Ok(Err(err)) | Err(err) => call_error(&err),
        }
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
        let Some(size) = NonZeroU64::new(u64::from(size_u32)) else {
            return call_error(&AudioError::InvalidArgument);
        };
        let alignment_raw = if align_u32 == 0 {
            DEFAULT_APU_ALIGNMENT
        } else {
            u64::from(align_u32)
        };
        let Some(alignment) = PowerOfTwoAlignment::new(alignment_raw) else {
            return call_error(&AudioError::InvalidAlignment {
                alignment: alignment_raw,
            });
        };

        let (va, phys_u32) = match self.inner.ask(|reply| AcpHalCommand::ApuAlloc {
            size,
            alignment,
            reply,
        }) {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) | Err(err) => return call_error(&err),
        };

        // SAFETY: Unavoidable across the C FFI boundary because guest output pointers arrive as
        // raw integer addresses. `write_aligned` verifies non-null, alignment, and non-overflowing
        // bounds; the caller guarantees writable storage for `virtualAddress` and optional
        // `physicalAddress`.
        if let Err(err) = unsafe { write_aligned::<u64>(va_out_ptr, va) } {
            self.inner.tell(AcpHalCommand::RollbackApuAlloc { va });
            return call_error(&AudioError::from(err));
        }
        if phys_out_ptr != 0 {
            // SAFETY: Validated non-null and 4-byte aligned above; caller guarantees writable `u32`.
            if let Err(err) = unsafe { write_aligned::<u32>(phys_out_ptr, phys_u32) } {
                self.inner.tell(AcpHalCommand::RollbackApuAlloc { va });
                return call_error(&AudioError::from(err));
            }
        }
        call_hresult(HRESULT_S_OK)
    }

    fn apu_free(&self, args: &[u64]) -> CallOutcome {
        let Some(&va) = args.first() else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if va == 0 {
            return call_error(&AudioError::NullPointer);
        }
        match self.inner.ask(|reply| AcpHalCommand::ApuFree { va, reply }) {
            Ok(Ok(())) => call_hresult(HRESULT_S_OK),
            Ok(Err(err)) | Err(err) => call_error(&err),
        }
    }

    fn apu_map_virtual_address(&self, args: &[u64]) -> CallOutcome {
        let Some(&va) = args.first() else {
            return call_hresult(0);
        };
        match self
            .inner
            .ask(|reply| AcpHalCommand::MapVirtualAddress { va, reply })
        {
            Ok(apu) => call_hresult(apu),
            Err(err) => call_fault_zero(&err),
        }
    }

    fn apu_map_apu_address(&self, args: &[u64]) -> CallOutcome {
        let Some(&raw_apu) = args.first() else {
            return call_hresult(0);
        };
        let Ok(apu_addr) = u32::try_from(raw_apu) else {
            return call_hresult(0);
        };
        match self
            .inner
            .ask(|reply| AcpHalCommand::MapApuAddress { apu_addr, reply })
        {
            Ok(va) => call_hresult(va),
            Err(err) => call_fault_zero(&err),
        }
    }

    fn apu_is_virtual_address_valid(&self, args: &[u64]) -> CallOutcome {
        let (Some(&va), Some(align_u32)) = (args.first(), arg_u32_at(args, 1)) else {
            return call_hresult(0);
        };
        if va == 0 {
            return call_hresult(0);
        }
        if align_u32 > 0
            && (!align_u32.is_power_of_two() || !va.is_multiple_of(u64::from(align_u32)))
        {
            return call_hresult(0);
        }
        match self
            .inner
            .ask(|reply| AcpHalCommand::IsVirtualAddressValid {
                va,
                align_u32,
                reply,
            }) {
            Ok(valid) => call_hresult(u64::from(valid)),
            Err(err) => call_fault_zero(&err),
        }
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
        dispatch_acphal_com(&self.inner, handle, slot, args)
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        if iface_id != ComInterfaceId::AcpHal.as_u32() {
            return;
        }
        if let Err(err) = self
            .inner
            .ask(|reply| AcpHalCommand::ReleaseCom { handle, reply })
        {
            report_error(&err);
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
