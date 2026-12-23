// SPDX-License-Identifier: MIT

pub mod bridge;
mod bridge_event;
mod bridge_guest_clock;
#[forbid(unsafe_code)]
mod bridge_packet;
#[forbid(unsafe_code)]
mod dispatch;
#[forbid(unsafe_code)]
mod event_worker;
mod guest_clock;
mod keyboard_bridge;
mod monitor;
mod monitor_actor;
mod monitor_audio;
mod monitor_client;
mod monitor_hud;
mod monitor_metrics;
mod monitor_missing;
mod monitor_socket;
mod monitor_socket_client;
mod monitor_submit;
mod monitor_submit_detail;
mod monitor_uma;
mod profile_actor;
mod profile_headroom;
mod profile_phase;
mod profile_store;
mod profile_wiring;
mod reactor_wake;
#[forbid(unsafe_code)]
mod state;
mod wine_host;
mod wine_vm;

pub use bridge::{__wine_unix_call_funcs, WineUnixCallEntry, uvr_runtime_dispatch};

#[cfg(test)]
mod tests_com_callback;
#[cfg(test)]
mod tests_event_lanes;
#[cfg(test)]
mod tests_gate;
#[cfg(test)]
mod tests_guest_clock;
#[cfg(test)]
mod tests_monitor;
#[cfg(test)]
mod tests_monitor_audio;
#[cfg(test)]
mod tests_monitor_hud;
#[cfg(test)]
mod tests_monitor_socket;
#[cfg(test)]
mod tests_profile;
#[cfg(test)]
#[forbid(unsafe_code)]
mod tests_surface_alloc;
#[cfg(test)]
mod tests_wasapi_bridge;

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::ptr;

    use uvr_bridge_abi::{
        BRIDGE_ABI_VERSION, BridgeOp, BridgeStatus, CONSOLE_SHIM_MANIFEST, ComInterfaceId,
        ComInvokeArgs, ComReleaseArgs, ComVtblEntry, ComVtblTableArgs, HealthArgs,
        INVOKE_FLAG_HAS_ORDINAL, INVOKE_FLAG_USE_DLL_NAME, InitArgs, InvokeArgs, MAX_CALLBACK_ARGS,
        MAX_INVOKE_ARGS, registered_com_vtbl,
    };

    use crate::tests_gate::{TestGate, TestLease};
    use crate::uvr_runtime_dispatch;

    static TEST_RUNTIME_GATE: TestGate = TestGate::new("uvr-test-rt");

    pub(super) fn lock_runtime_tests() -> TestLease {
        TEST_RUNTIME_GATE.acquire()
    }

    pub(super) fn addr_u64(ptr: *const u8) -> u64 {
        match u64::try_from(ptr.addr()) {
            Ok(val) => val,
            Err(err) => panic!("pointer address does not fit in u64: {err}"),
        }
    }

    fn len_u32(len: usize) -> u32 {
        match u32::try_from(len) {
            Ok(val) => val,
            Err(err) => panic!("length does not fit in u32: {err}"),
        }
    }

    #[test]
    fn runtime_dispatch_enforces_abi_version_and_lifecycle() {
        let guard = lock_runtime_tests();
        let mut zero_version = InitArgs {
            abi_version: 0,
            flags: 0,
            loaded_modules: 99,
            reserved: 0,
        };
        // SAFETY: `zero_version` is a valid aligned stack-owned `InitArgs` for this synchronous call.
        let zero_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::Init.as_u32(),
                (&raw mut zero_version).cast::<c_void>(),
            )
        };
        assert_eq!(zero_status, BridgeStatus::InvalidParameter.code());

        let mut stale_version = InitArgs {
            abi_version: BRIDGE_ABI_VERSION - 1,
            flags: 0,
            loaded_modules: 0,
            reserved: 0,
        };
        // SAFETY: `stale_version` is a valid aligned stack-owned `InitArgs` for this synchronous call.
        let stale_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::Init.as_u32(),
                (&raw mut stale_version).cast::<c_void>(),
            )
        };
        assert_eq!(stale_status, BridgeStatus::InvalidParameter.code());

        // SAFETY: Null pointer is rejected by `wine_op_init` before dereferencing.
        let null_init = unsafe { uvr_runtime_dispatch(BridgeOp::Init.as_u32(), ptr::null_mut()) };
        assert_eq!(null_init, BridgeStatus::InvalidParameter.code());

        let mut init = InitArgs {
            abi_version: BRIDGE_ABI_VERSION,
            flags: 0,
            loaded_modules: 99,
            reserved: 0,
        };
        // SAFETY: `init` is a valid aligned stack-owned `InitArgs` for this synchronous call.
        let init_status = unsafe {
            uvr_runtime_dispatch(BridgeOp::Init.as_u32(), (&raw mut init).cast::<c_void>())
        };
        let expected_modules = len_u32(CONSOLE_SHIM_MANIFEST.len());
        assert_eq!(init_status, BridgeStatus::Success.code());
        assert_eq!(init.abi_version, BRIDGE_ABI_VERSION);
        assert_eq!(init.loaded_modules, expected_modules);

        let mut health = HealthArgs {
            abi_version: BRIDGE_ABI_VERSION,
            loaded_modules: 77,
            initialized: 0,
            reserved: 0,
        };
        // SAFETY: `health` is a valid aligned stack-owned `HealthArgs` for this synchronous call.
        let health_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::QueryHealth.as_u32(),
                (&raw mut health).cast::<c_void>(),
            )
        };
        assert_eq!(health_status, BridgeStatus::Success.code());
        assert_eq!(health.abi_version, BRIDGE_ABI_VERSION);
        assert_eq!(health.loaded_modules, expected_modules);
        assert_eq!(health.initialized, 1);

        // SAFETY: Unknown opcode does not dereference `args`.
        let bad_op = unsafe { uvr_runtime_dispatch(99, ptr::null_mut()) };
        assert_eq!(bad_op, BridgeStatus::InvalidParameter.code());

        // SAFETY: Null pointer is rejected by `wine_op_query_health` before dereferencing.
        let null_health =
            unsafe { uvr_runtime_dispatch(BridgeOp::QueryHealth.as_u32(), ptr::null_mut()) };
        assert_eq!(null_health, BridgeStatus::InvalidParameter.code());

        // SAFETY: `Shutdown` ignores `args` and accepts null.
        let shutdown_status =
            unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
        assert_eq!(shutdown_status, BridgeStatus::Success.code());

        let mut lazy_health = HealthArgs {
            abi_version: BRIDGE_ABI_VERSION,
            loaded_modules: 99,
            initialized: 0,
            reserved: 0,
        };
        // SAFETY: `lazy_health` is a valid aligned stack-owned `HealthArgs` for lazy re-init.
        let lazy_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::QueryHealth.as_u32(),
                (&raw mut lazy_health).cast::<c_void>(),
            )
        };
        assert_eq!(lazy_status, BridgeStatus::Success.code());
        assert_eq!(lazy_health.initialized, 1);
        // SAFETY: `Shutdown` clears runtime state after this test.
        let cleanup_status =
            unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
        assert_eq!(cleanup_status, BridgeStatus::Success.code());
        drop(guard);
    }

    pub(super) fn invoke_by_dll_index(
        dll_index: u16,
        sym_name: &str,
        args: &[u64],
    ) -> (i32, InvokeArgs) {
        let mut raw_args = [0u64; MAX_INVOKE_ARGS];
        raw_args[..args.len()].copy_from_slice(args);
        let mut packet = InvokeArgs {
            dll_name_ptr: 0,
            symbol_name_ptr: addr_u64(sym_name.as_ptr()),
            args: raw_args,
            return_value: 123,
            dll_name_len: 0,
            symbol_name_len: len_u32(sym_name.len()),
            arg_count: len_u32(args.len()),
            status: 0,
            dll_index,
            ordinal: 0,
            flags: 0,
            out_com_iface_id: 0,
            out_com_arg_index: 0,
            out_com_flags: 0,
            out_com_handle: 0,
        };
        // SAFETY: `packet` is valid and `sym_name` outlives the synchronous call.
        let status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::InvokeSymbol.as_u32(),
                (&raw mut packet).cast::<c_void>(),
            )
        };
        (status, packet)
    }

    #[test]
    fn runtime_dispatch_resolves_invoke_targets() {
        let guard = lock_runtime_tests();
        let (invoke_status, invoke_by_index) =
            invoke_by_dll_index(1, "XMemVirtualAlloc", &[0, 0x1000, 0x3000, 0, 4]);
        assert_eq!(invoke_status, BridgeStatus::Success.code());
        assert_eq!(invoke_by_index.status, BridgeStatus::Success.code());
        assert_ne!(invoke_by_index.return_value, 0);

        let (free_status, invoke_free) =
            invoke_by_dll_index(1, "XMemFree", &[invoke_by_index.return_value, 0]);
        assert_eq!(free_status, BridgeStatus::Success.code());
        assert_eq!(invoke_free.return_value, 0);

        let cfg_word = 1u32;
        let (d3d_status, invoke_d3d) = invoke_by_dll_index(
            0,
            "D3D12ConfigureVirtualMemoryX",
            &[addr_u64((&raw const cfg_word).cast::<u8>())],
        );
        assert_eq!(d3d_status, BridgeStatus::Success.code());
        assert_eq!(invoke_d3d.status, BridgeStatus::Success.code());
        assert_eq!(invoke_d3d.return_value, 0);

        let dll_name = "custom_title.dll";
        let mut invoke_by_name_and_zero_ordinal = InvokeArgs {
            dll_name_ptr: addr_u64(dll_name.as_ptr()),
            symbol_name_ptr: 0,
            args: [0; MAX_INVOKE_ARGS],
            return_value: 9,
            dll_name_len: len_u32(dll_name.len()),
            symbol_name_len: 0,
            arg_count: 0,
            status: 0,
            dll_index: 0,
            ordinal: 0,
            flags: INVOKE_FLAG_USE_DLL_NAME | INVOKE_FLAG_HAS_ORDINAL,
            out_com_iface_id: 0,
            out_com_arg_index: 0,
            out_com_flags: 0,
            out_com_handle: 0,
        };
        // SAFETY: `invoke_by_name_and_zero_ordinal` is valid and `dll_name` outlives the call.
        let ord_zero_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::InvokeSymbol.as_u32(),
                (&raw mut invoke_by_name_and_zero_ordinal).cast::<c_void>(),
            )
        };
        assert_eq!(ord_zero_status, BridgeStatus::NotImplemented.code());
        assert_eq!(invoke_by_name_and_zero_ordinal.return_value, 0);
        // SAFETY: `Shutdown` clears runtime state after this test.
        let cleanup_status =
            unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
        assert_eq!(cleanup_status, BridgeStatus::Success.code());
        drop(guard);
    }

    #[test]
    fn runtime_dispatch_rejects_invalid_invoke_packets() {
        let guard = lock_runtime_tests();
        let sym_name = "XMemVirtualAlloc";
        let mut bad_flag_invoke = InvokeArgs {
            dll_name_ptr: 0,
            symbol_name_ptr: addr_u64(sym_name.as_ptr()),
            args: [0; MAX_INVOKE_ARGS],
            return_value: 0,
            dll_name_len: 0,
            symbol_name_len: len_u32(sym_name.len()),
            arg_count: 0,
            status: 0,
            dll_index: 1,
            ordinal: 0,
            flags: 1 << 8,
            out_com_iface_id: 0,
            out_com_arg_index: 0,
            out_com_flags: 0,
            out_com_handle: 0,
        };
        // SAFETY: `bad_flag_invoke` is valid and `sym_name` outlives the call.
        let bad_flag_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::InvokeSymbol.as_u32(),
                (&raw mut bad_flag_invoke).cast::<c_void>(),
            )
        };
        assert_eq!(bad_flag_status, BridgeStatus::InvalidParameter.code());

        let mut unflagged_ordinal = InvokeArgs {
            dll_name_ptr: 0,
            symbol_name_ptr: 0,
            args: [0; MAX_INVOKE_ARGS],
            return_value: 0,
            dll_name_len: 0,
            symbol_name_len: 0,
            arg_count: 0,
            status: 0,
            dll_index: 1,
            ordinal: 1,
            flags: 0,
            out_com_iface_id: 0,
            out_com_arg_index: 0,
            out_com_flags: 0,
            out_com_handle: 0,
        };
        // SAFETY: `unflagged_ordinal` is a valid aligned stack-owned `InvokeArgs`.
        let unflagged_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::InvokeSymbol.as_u32(),
                (&raw mut unflagged_ordinal).cast::<c_void>(),
            )
        };
        assert_eq!(unflagged_status, BridgeStatus::InvalidParameter.code());

        let mut bad_arg_count = InvokeArgs {
            dll_name_ptr: 0,
            symbol_name_ptr: 0,
            args: [0; MAX_INVOKE_ARGS],
            return_value: 0,
            dll_name_len: 0,
            symbol_name_len: 0,
            arg_count: len_u32(MAX_INVOKE_ARGS + 1),
            status: 0,
            dll_index: 0,
            ordinal: 0,
            flags: 0,
            out_com_iface_id: 0,
            out_com_arg_index: 0,
            out_com_flags: 0,
            out_com_handle: 0,
        };
        // SAFETY: `bad_arg_count` is a valid aligned stack-owned `InvokeArgs`.
        let bad_count_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::InvokeSymbol.as_u32(),
                (&raw mut bad_arg_count).cast::<c_void>(),
            )
        };
        assert_eq!(bad_count_status, BridgeStatus::InvalidParameter.code());

        // SAFETY: Null pointer is rejected by `wine_op_com_invoke` and `wine_op_com_release`.
        let null_com_inv =
            unsafe { uvr_runtime_dispatch(BridgeOp::ComInvoke.as_u32(), ptr::null_mut()) };
        assert_eq!(null_com_inv, BridgeStatus::InvalidParameter.code());
        // SAFETY: Null pointer is rejected by `wine_op_com_release`.
        let null_com_rel =
            unsafe { uvr_runtime_dispatch(BridgeOp::ComRelease.as_u32(), ptr::null_mut()) };
        assert_eq!(null_com_rel, BridgeStatus::InvalidParameter.code());
        drop(guard);
    }

    #[test]
    fn runtime_dispatch_routes_com_factory_invoke_and_release() {
        let guard = lock_runtime_tests();
        let iid_factory: [u8; 16] = [
            0x0C, 0xEA, 0x24, 0x69, 0xCD, 0xC3, 0x26, 0x48, 0xB1, 0x0A, 0xF6, 0x4F, 0x4E, 0xD9,
            0x27, 0xC1,
        ];
        let mut out_slot: u64 = 0;
        let (st, pkt) = invoke_by_dll_index(
            3,
            "DStorageGetFactory",
            &[
                addr_u64(iid_factory.as_ptr()),
                addr_u64((&raw mut out_slot).cast::<u8>()),
            ],
        );
        assert_eq!(st, BridgeStatus::Success.code());
        assert_eq!(pkt.return_value, 0);
        assert_eq!(
            pkt.out_com_iface_id,
            ComInterfaceId::DStorageFactory.as_u32()
        );
        assert_eq!(pkt.out_com_arg_index, 1);
        assert_ne!(pkt.out_com_handle, 0);

        let mut com_pkt = ComInvokeArgs {
            iface_id: ComInterfaceId::DStorageFactory.as_u32(),
            slot: 7,
            arg_count: 1,
            handle: pkt.out_com_handle,
            args: [64 * 1024 * 1024, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            return_value: 99,
            out_com_iface_id: 0,
            out_com_arg_index: 0,
            out_com_flags: 0,
            out_com_handle: 0,
            status: 0,
            flags: 0,
            callback_size: 0,
            callback_attributes: 0,
            callback_result: 0,
            callback_fn: 0,
            callback_args: [0; MAX_CALLBACK_ARGS],
        };
        // SAFETY: `com_pkt` is a valid aligned stack-owned `ComInvokeArgs` for this call.
        let com_st = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::ComInvoke.as_u32(),
                (&raw mut com_pkt).cast::<c_void>(),
            )
        };
        assert_eq!(com_st, BridgeStatus::Success.code());
        assert_eq!(com_pkt.return_value, 0);

        let mut rel_pkt = ComReleaseArgs {
            iface_id: ComInterfaceId::DStorageFactory.as_u32(),
            status: 0,
            handle: pkt.out_com_handle,
            free_ptr: 0,
            free_attributes: 0,
        };
        // SAFETY: `rel_pkt` is a valid aligned stack-owned `ComReleaseArgs` for this call.
        let rel_st = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::ComRelease.as_u32(),
                (&raw mut rel_pkt).cast::<c_void>(),
            )
        };
        assert_eq!(rel_st, BridgeStatus::Success.code());

        let vtbl_entries = [ComVtblEntry {
            iface_id: ComInterfaceId::DStorageFactory.as_u32(),
            reserved: 0,
            vtbl: 0x10_0000,
        }];
        let mut vtbl_pkt = ComVtblTableArgs {
            entries_ptr: addr_u64(vtbl_entries.as_ptr().cast::<u8>()),
            entry_count: 1,
            status: 0,
        };
        // SAFETY: `vtbl_pkt` and `vtbl_entries` are valid aligned stack values for this synchronous call.
        let vtbl_status = unsafe {
            uvr_runtime_dispatch(
                BridgeOp::RegisterComVtables.as_u32(),
                (&raw mut vtbl_pkt).cast::<c_void>(),
            )
        };
        assert_eq!(vtbl_status, BridgeStatus::Success.code());
        assert_eq!(
            registered_com_vtbl(ComInterfaceId::DStorageFactory),
            Some(0x10_0000)
        );
        // SAFETY: Null pointer is rejected by `wine_op_register_com_vtables`.
        let null_reg =
            unsafe { uvr_runtime_dispatch(BridgeOp::RegisterComVtables.as_u32(), ptr::null_mut()) };
        assert_eq!(null_reg, BridgeStatus::InvalidParameter.code());
        // SAFETY: `Shutdown` clears runtime state and registered vtables.
        let shut_st = unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
        assert_eq!(shut_st, BridgeStatus::Success.code());
        assert_eq!(registered_com_vtbl(ComInterfaceId::DStorageFactory), None);
        drop(guard);
    }
}
