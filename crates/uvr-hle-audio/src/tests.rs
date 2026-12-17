// SPDX-License-Identifier: MIT

use std::ptr;

use uvr_runtime_core::{
    ApiModule, AudioBackend, AudioBuffer, AudioFormat, ComDispatcher, SymbolKey,
};

use crate::acphal::{ACPHAL_DLL_NAME, AcpHalModule};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::shape::{SHAPE_CONTEXT_STRIDES, ShapeContextsAbi};
use crate::sink::SilentAudioSink;
use crate::xapu::XApuModule;
use crate::xapu_abi::{
    XAPU_CMD_NOTIFY, XAPU_DLL_NAME, XAPU_E_PENDING_RESULTS, XAPU_PROCESS_DECODE_OPUS,
    XAPU_RESULT_WIRE_SIZE, XApuCommandId, XApuConnectInput, XApuConnectOutput,
};

pub(crate) fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn guest_addr_usize(addr: u64) -> usize {
    let Ok(raw) = usize::try_from(addr) else {
        panic!("guest address {addr:#x} does not fit in usize");
    };
    assert_ne!(raw, 0);
    raw
}

fn shape_byte_len(kind: usize, count: u32) -> usize {
    let Some(bytes) = u64::from(count).checked_mul(SHAPE_CONTEXT_STRIDES[kind]) else {
        panic!("shape context byte count overflowed u64");
    };
    let Ok(len) = usize::try_from(bytes) else {
        panic!("shape context byte count does not fit in usize");
    };
    len
}

#[test]
fn acphal_create_and_shape_contexts_succeed() {
    let acphal = AcpHalModule::new();
    assert_eq!(acphal.dll_name(), ACPHAL_DLL_NAME);

    let mut hal_handle: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let create = acphal.invoke(
        &SymbolKey::Name(String::from("AcpHalCreate")),
        &[ptr_u64(&raw mut hal_handle)],
    );
    assert_eq!(create.return_value, HRESULT_S_OK);
    assert_eq!(hal_handle, 0);
    let Some(created) = create.created_object else {
        panic!("AcpHalCreate returned no COM object");
    };
    assert_ne!(created.handle, 0);

    let mut queue_capacity = 0u32;
    let query_capacity = acphal.invoke_com(
        created.iface_id,
        created.handle,
        6,
        &[ptr_u64(&raw mut queue_capacity)],
    );
    assert_eq!(query_capacity.return_value, HRESULT_S_OK);
    assert_eq!(queue_capacity, 4096);

    let mut shape_desc = ShapeContextsAbi::default();
    shape_desc.counts[4] = 350;
    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("AcpHalAllocateShapeContexts")),
                &[ptr_u64(&raw mut shape_desc)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_ne!(shape_desc.virtual_ptrs[4], 0);
    assert_ne!(shape_desc.apu_addrs[4], 0);
    let xma_bytes = shape_byte_len(4, 350);
    let xma_addr = guest_addr_usize(shape_desc.virtual_ptrs[4]);
    assert_eq!(
        invoke_acphal(
            &acphal,
            "ApuMapVirtualAddress",
            &[shape_desc.virtual_ptrs[4]]
        ),
        u64::from(shape_desc.apu_addrs[4])
    );
    assert_eq!(
        invoke_acphal(
            &acphal,
            "ApuMapApuAddress",
            &[u64::from(shape_desc.apu_addrs[4])]
        ),
        shape_desc.virtual_ptrs[4]
    );
    assert_eq!(
        invoke_acphal(
            &acphal,
            "ApuIsVirtualAddressValid",
            &[shape_desc.virtual_ptrs[4], 64]
        ),
        1
    );
    // SAFETY: `AcpHalAllocateShapeContexts` mapped `350 * 64` writable bytes at `xma_addr`, which
    // was verified non-null above.
    let xma_slice = unsafe {
        std::slice::from_raw_parts_mut(ptr::with_exposed_provenance_mut::<u8>(xma_addr), xma_bytes)
    };
    xma_slice.fill(0x5A);
    assert_eq!(xma_slice[xma_bytes - 1], 0x5A);
    assert_eq!(
        acphal
            .invoke(
                &SymbolKey::Name(String::from("AcpHalReleaseShapeContexts")),
                &[ptr_u64(&raw mut shape_desc)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(shape_desc.virtual_ptrs, [0; 6]);
    assert_eq!(shape_desc.apu_addrs, [0; 6]);
}

#[test]
fn acphal_release_single_shape_context_preserves_other_active_set() {
    let acphal = AcpHalModule::new();
    let mut first_desc = ShapeContextsAbi::default();
    first_desc.counts[1] = 16;
    assert_eq!(
        invoke_acphal(
            &acphal,
            "AcpHalAllocateShapeContexts",
            &[ptr_u64(&raw mut first_desc)],
        ),
        HRESULT_S_OK
    );

    let mut second_desc = ShapeContextsAbi::default();
    second_desc.counts[4] = 64;
    assert_eq!(
        invoke_acphal(
            &acphal,
            "AcpHalAllocateShapeContexts",
            &[ptr_u64(&raw mut second_desc)],
        ),
        HRESULT_S_OK
    );

    let first_va = first_desc.virtual_ptrs[1];
    let second_va = second_desc.virtual_ptrs[4];
    assert_ne!(first_va, 0);
    assert_ne!(second_va, 0);
    assert_ne!(first_va, second_va);

    let first_len = shape_byte_len(1, 16);
    let second_len = shape_byte_len(4, 64);
    let first_addr = guest_addr_usize(first_va);
    let second_addr = guest_addr_usize(second_va);

    // SAFETY: `AcpHalAllocateShapeContexts` mapped `16 * 64` writable bytes at `first_addr`.
    let first_slice = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(first_addr),
            first_len,
        )
    };
    first_slice.fill(0x3C);

    // SAFETY: `AcpHalAllocateShapeContexts` mapped `64 * 64` writable bytes at `second_addr`.
    let second_slice = unsafe {
        std::slice::from_raw_parts_mut(
            ptr::with_exposed_provenance_mut::<u8>(second_addr),
            second_len,
        )
    };
    second_slice.fill(0xA5);

    assert_eq!(
        invoke_acphal(
            &acphal,
            "AcpHalReleaseShapeContexts",
            &[ptr_u64(&raw mut first_desc)],
        ),
        HRESULT_S_OK
    );
    assert_eq!(first_desc.virtual_ptrs, [0; 6]);
    assert_eq!(first_desc.apu_addrs, [0; 6]);

    assert_eq!(second_desc.virtual_ptrs[4], second_va);
    assert!(second_slice.iter().all(|&byte| byte == 0xA5));
    second_slice.fill(0x7E);
    assert_eq!(second_slice[0], 0x7E);
    assert_eq!(second_slice[second_len - 1], 0x7E);

    assert_eq!(
        invoke_acphal(
            &acphal,
            "AcpHalReleaseShapeContexts",
            &[ptr_u64(&raw mut second_desc)],
        ),
        HRESULT_S_OK
    );
    assert_eq!(second_desc.virtual_ptrs, [0; 6]);
    assert_eq!(second_desc.apu_addrs, [0; 6]);

    assert_eq!(
        invoke_acphal(&acphal, "AcpHalReleaseShapeContexts", &[]),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        invoke_acphal(&acphal, "AcpHalReleaseShapeContexts", &[0]),
        HRESULT_E_POINTER
    );
}

#[test]
fn acphal_create_rejects_bad_out_ptr_without_leaking_handle() {
    let acphal = AcpHalModule::new();

    let null_res = acphal.invoke(&SymbolKey::Name(String::from("AcpHalCreate")), &[0]);
    assert_eq!(null_res.return_value, HRESULT_E_POINTER);
    assert!(null_res.created_object.is_none());

    let unaligned_res = acphal.invoke(&SymbolKey::Name(String::from("AcpHalCreate")), &[3]);
    assert_eq!(unaligned_res.return_value, HRESULT_E_INVALIDARG);
    assert!(unaligned_res.created_object.is_none());

    let mut hal_out: u64 = 0x1234_5678_9ABC_DEF0;
    let ok_res = acphal.invoke(
        &SymbolKey::Name(String::from("AcpHalCreate")),
        &[ptr_u64(&raw mut hal_out)],
    );
    assert_eq!(ok_res.return_value, HRESULT_S_OK);
    assert_eq!(hal_out, 0);
    let Some(created) = ok_res.created_object else {
        panic!("AcpHalCreate returned no COM object");
    };
    assert_eq!(created.handle & 0x0000_00FF_FFFF_FFFF, 1);
}

fn invoke_acphal(acphal: &AcpHalModule, name: &str, args: &[u64]) -> u64 {
    acphal
        .invoke(&SymbolKey::Name(String::from(name)), args)
        .return_value
}

#[test]
fn acphal_apu_heap_alloc_bijective_mapping_interior_offsets_and_free() {
    let acphal = AcpHalModule::new();
    let mut va_before: u64 = 0;
    assert_eq!(
        invoke_acphal(
            &acphal,
            "ApuAlloc",
            &[ptr_u64(&raw mut va_before), 0, 256, 64]
        ),
        HRESULT_E_OUTOFMEMORY
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuCreateHeap", &[65536, 65536]),
        HRESULT_S_OK
    );

    let mut va: u64 = 0;
    let mut phys: u32 = 0;
    assert_eq!(
        invoke_acphal(
            &acphal,
            "ApuAlloc",
            &[ptr_u64(&raw mut va), ptr_u64(&raw mut phys), 4096, 256],
        ),
        HRESULT_S_OK
    );
    assert_ne!(va, 0);
    assert_eq!(va % 256, 0);
    assert_ne!(phys, 0);
    assert_eq!(phys % 256, 0);

    let raw_ptr = ptr::with_exposed_provenance_mut::<u32>(match usize::try_from(va) {
        Ok(addr) => addr,
        Err(err) => panic!("address conversion failed: {err}"),
    });
    // SAFETY: `va` is a 4096-byte writable APU allocation returned by `ApuAlloc` above.
    unsafe {
        ptr::write(raw_ptr, 0xA0D1_0BEE);
        assert_eq!(ptr::read(raw_ptr), 0xA0D1_0BEE);
    }

    assert_eq!(
        invoke_acphal(&acphal, "ApuIsVirtualAddressValid", &[va, 256]),
        1
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuIsVirtualAddressValid", &[va + 4, 64]),
        0
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuIsVirtualAddressValid", &[0x1234, 64]),
        0
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuMapVirtualAddress", &[va]),
        u64::from(phys)
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuMapApuAddress", &[u64::from(phys)]),
        va
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuMapVirtualAddress", &[va + 128]),
        u64::from(phys + 128)
    );
    assert_eq!(
        invoke_acphal(&acphal, "ApuMapApuAddress", &[u64::from(phys + 128)]),
        va + 128
    );
    assert_eq!(invoke_acphal(&acphal, "ApuFree", &[va]), HRESULT_S_OK);
    assert_eq!(
        invoke_acphal(&acphal, "ApuFree", &[va]),
        HRESULT_E_INVALIDARG
    );
}

#[test]
fn xapu_enqueue_immediately_completes_and_dequeues_without_blocking() {
    let xapu = XApuModule::new();
    assert_eq!(xapu.dll_name(), XAPU_DLL_NAME);

    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuGetResultCount")),
            &[0x9999],
        )
        .return_value,
        HRESULT_E_INVALIDARG
    );

    let connect_in = XApuConnectInput {
        process: XAPU_PROCESS_DECODE_OPUS,
        streams: 4,
        commands_per_stream: 4,
        memory: 65_536,
        frames_per_output: 0,
        options: 0,
    };
    let mut connect_in_bytes = [0u8; 24];
    connect_in_bytes[0..4].copy_from_slice(&connect_in.process.to_le_bytes());
    connect_in_bytes[4..8].copy_from_slice(&connect_in.streams.to_le_bytes());
    connect_in_bytes[8..12].copy_from_slice(&connect_in.commands_per_stream.to_le_bytes());
    connect_in_bytes[12..16].copy_from_slice(&connect_in.memory.to_le_bytes());
    connect_in_bytes[16..20].copy_from_slice(&connect_in.frames_per_output.to_le_bytes());
    connect_in_bytes[20..24].copy_from_slice(&connect_in.options.to_le_bytes());
    let mut connect_out = XApuConnectOutput::default();
    let mut conn: u64 = 0;
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuConnect")),
            &[
                ptr_u64(connect_in_bytes.as_ptr()),
                ptr_u64(&raw mut connect_out),
                ptr_u64(&raw mut conn),
            ],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_ne!(conn, 0);
    assert_ne!(connect_out.memory, 0);

    let notify_cmd = XApuCommandId {
        kind: XAPU_CMD_NOTIFY,
        stream: 0,
        sequence: 7,
        options: 0,
        context: 0xCAFE_BABE,
    }
    .to_le_bytes();
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuEnqueueCommand")),
            &[conn, ptr_u64(notify_cmd.as_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuGetResultCount")),
            &[conn],
        )
        .return_value,
        1
    );

    let mut result_raw = [0xFFu8; XAPU_RESULT_WIRE_SIZE];
    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[conn, ptr_u64(result_raw.as_mut_ptr())],
        )
        .return_value,
        HRESULT_S_OK
    );
    let echoed_kind =
        u32::from_le_bytes([result_raw[0], result_raw[1], result_raw[2], result_raw[3]]);
    let echoed_seq =
        u32::from_le_bytes([result_raw[8], result_raw[9], result_raw[10], result_raw[11]]);
    let result_err = u32::from_le_bytes([
        result_raw[44],
        result_raw[45],
        result_raw[46],
        result_raw[47],
    ]);
    assert_eq!(echoed_kind, XAPU_CMD_NOTIFY);
    assert_eq!(echoed_seq, 7);
    assert_eq!(result_err, 0);

    assert_eq!(
        xapu.invoke(
            &SymbolKey::Name(String::from("XApuDequeueResult")),
            &[conn, ptr_u64(result_raw.as_mut_ptr())],
        )
        .return_value,
        XAPU_E_PENDING_RESULTS
    );
    assert_eq!(
        xapu.invoke(&SymbolKey::Name(String::from("XApuDisconnect")), &[conn])
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn silent_audio_backend_is_callable_through_shared_trait_ref() {
    let sink = SilentAudioSink::new();
    let backend: &dyn AudioBackend = &sink;
    let submit = backend.submit_buffer(AudioBuffer {
        format: AudioFormat {
            sample_rate_hz: 48_000,
            channels: 2,
            bits_per_sample: 16,
        },
        frames: 512,
        samples: Vec::new(),
    });
    assert!(submit.is_ok());
    assert!(backend.flush().is_ok());
    assert!(matches!(backend.queued_frames(), Ok(0)));
}
