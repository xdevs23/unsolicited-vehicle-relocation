// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

pub mod abi;
pub mod com;
mod com_d3d12;
mod com_gdk;
mod com_gdk_ext;
mod com_methods;
mod com_specs;
mod com_vtbl;
pub mod manifest;

pub use abi::{
    BRIDGE_ABI_VERSION, BRIDGE_OP_COUNT, BridgeOp, BridgeStatus, COM_INVOKE_FLAG_GUEST_CALL_DONE,
    COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR, COM_INVOKE_FLAG_HOST_ALLOC_DONE, COM_INVOKE_KNOWN_FLAGS,
    COM_OUT_FLAG_CALLBACK_CONTINUE, COM_OUT_FLAG_CALLBACK_GUEST_CALL,
    COM_OUT_FLAG_CALLBACK_HOST_ALLOC, COM_OUT_FLAG_ENSURE_ASYNC_WORKER, ComInvokeArgs,
    ComReleaseArgs, ComVtblTableArgs, HealthArgs, INVOKE_FLAG_HAS_ORDINAL,
    INVOKE_FLAG_USE_DLL_NAME, INVOKE_KNOWN_FLAGS, InitArgs, InvokeArgs, MAX_CALLBACK_ARGS,
    MAX_INVOKE_ARGS, XASYNC_WORKER_WAIT_SLOT,
};
pub use com::{
    COM_INTERFACE_SPECS, ComInterfaceId, ComInterfaceSpec, ComLifetimeModel, ComMethodSpec,
    ComReturnConvention,
};
pub use com_d3d12::D3D12_COMMAND_LIST_PROXY_BYTES;
pub use com_vtbl::{
    ComProxyHeader, ComVtblEntry, clear_com_vtables, register_com_vtables, registered_com_vtbl,
};
pub use manifest::{
    CARRIER_DLL_NAME, CONSOLE_SHIM_MANIFEST, ConsoleDllSpec, ConsoleExportSpec, HRESULT_E_NOTIMPL,
    strip_dll_suffix, wine_dll_overrides,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::mem::{align_of, offset_of, size_of};

    use crate::{
        BRIDGE_OP_COUNT, BridgeOp, BridgeStatus, COM_INTERFACE_SPECS,
        COM_INVOKE_FLAG_GUEST_CALL_DONE, COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR,
        COM_INVOKE_FLAG_HOST_ALLOC_DONE, COM_INVOKE_KNOWN_FLAGS, COM_OUT_FLAG_CALLBACK_CONTINUE,
        COM_OUT_FLAG_CALLBACK_GUEST_CALL, COM_OUT_FLAG_CALLBACK_HOST_ALLOC,
        COM_OUT_FLAG_ENSURE_ASYNC_WORKER, CONSOLE_SHIM_MANIFEST, ComInterfaceId, ComInvokeArgs,
        ComLifetimeModel, ComMethodSpec, ComProxyHeader, ComReleaseArgs, ComReturnConvention,
        ComVtblEntry, ComVtblTableArgs, HealthArgs, INVOKE_FLAG_HAS_ORDINAL,
        INVOKE_FLAG_USE_DLL_NAME, INVOKE_KNOWN_FLAGS, InitArgs, InvokeArgs, MAX_INVOKE_ARGS,
        XASYNC_WORKER_WAIT_SLOT, clear_com_vtables, register_com_vtables, registered_com_vtbl,
        strip_dll_suffix, wine_dll_overrides,
    };

    #[test]
    fn bridge_ops_round_trip_and_reject_unknown_codes() {
        let ops = [
            BridgeOp::Init,
            BridgeOp::Shutdown,
            BridgeOp::InvokeSymbol,
            BridgeOp::QueryHealth,
            BridgeOp::ComInvoke,
            BridgeOp::ComRelease,
            BridgeOp::RegisterComVtables,
        ];
        assert_eq!(ops.len(), BRIDGE_OP_COUNT);
        for (expected_idx, op) in ops.into_iter().enumerate() {
            let expected = match u32::try_from(expected_idx) {
                Ok(val) => val,
                Err(err) => panic!("index conversion failed: {err}"),
            };
            assert_eq!(op.as_u32(), expected);
            assert_eq!(BridgeOp::from_u32(expected), Some(op));
        }
        assert_eq!(BridgeOp::from_u32(99), None);
        assert_eq!(
            INVOKE_KNOWN_FLAGS,
            INVOKE_FLAG_HAS_ORDINAL | INVOKE_FLAG_USE_DLL_NAME
        );
        assert_eq!(
            COM_INVOKE_KNOWN_FLAGS,
            COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR
                | COM_INVOKE_FLAG_HOST_ALLOC_DONE
                | COM_INVOKE_FLAG_GUEST_CALL_DONE
        );
        assert_eq!(COM_OUT_FLAG_CALLBACK_HOST_ALLOC, 1);
        assert_eq!(COM_OUT_FLAG_CALLBACK_GUEST_CALL, 2);
        assert_eq!(COM_OUT_FLAG_ENSURE_ASYNC_WORKER, 4);
        assert_eq!(COM_OUT_FLAG_CALLBACK_CONTINUE, 8);
        assert_eq!(XASYNC_WORKER_WAIT_SLOT, 0xFFFF);
    }

    #[test]
    fn bridge_status_codes_match_ntstatus_values() {
        assert_eq!(BridgeStatus::Success.code(), 0);
        assert_eq!(
            BridgeStatus::Unsuccessful.code().cast_unsigned(),
            0xC000_0001
        );
        assert_eq!(
            BridgeStatus::NotImplemented.code().cast_unsigned(),
            0xC000_0002
        );
        assert_eq!(
            BridgeStatus::InvalidParameter.code().cast_unsigned(),
            0xC000_000D
        );
        assert_eq!(BridgeStatus::NoMemory.code().cast_unsigned(), 0xC000_0017);
        assert_eq!(
            BridgeStatus::UnhandledException.code().cast_unsigned(),
            0xC000_0144
        );
        assert!(
            BridgeStatus::UnhandledException
                .to_string()
                .contains("c0000144")
        );
    }

    #[test]
    fn repr_c_packets_have_fixed_abi_sizes_alignment_and_offsets() {
        assert_eq!(size_of::<InitArgs>(), 16);
        assert_eq!(align_of::<InitArgs>(), 4);
        assert_eq!(offset_of!(InitArgs, abi_version), 0);
        assert_eq!(offset_of!(InitArgs, flags), 4);
        assert_eq!(offset_of!(InitArgs, loaded_modules), 8);
        assert_eq!(offset_of!(InitArgs, reserved), 12);

        assert_eq!(size_of::<InvokeArgs>(), 160);
        assert_eq!(align_of::<InvokeArgs>(), 8);
        assert_eq!(offset_of!(InvokeArgs, dll_name_ptr), 0);
        assert_eq!(offset_of!(InvokeArgs, symbol_name_ptr), 8);
        assert_eq!(offset_of!(InvokeArgs, args), 16);
        assert_eq!(offset_of!(InvokeArgs, return_value), 112);
        assert_eq!(offset_of!(InvokeArgs, dll_name_len), 120);
        assert_eq!(offset_of!(InvokeArgs, symbol_name_len), 124);
        assert_eq!(offset_of!(InvokeArgs, arg_count), 128);
        assert_eq!(offset_of!(InvokeArgs, status), 132);
        assert_eq!(offset_of!(InvokeArgs, dll_index), 136);
        assert_eq!(offset_of!(InvokeArgs, ordinal), 138);
        assert_eq!(offset_of!(InvokeArgs, flags), 140);
        assert_eq!(offset_of!(InvokeArgs, out_com_iface_id), 144);
        assert_eq!(offset_of!(InvokeArgs, out_com_arg_index), 148);
        assert_eq!(offset_of!(InvokeArgs, out_com_flags), 150);
        assert_eq!(offset_of!(InvokeArgs, out_com_handle), 152);

        assert_eq!(size_of::<ComInvokeArgs>(), 224);
        assert_eq!(align_of::<ComInvokeArgs>(), 8);
        assert_eq!(offset_of!(ComInvokeArgs, iface_id), 0);
        assert_eq!(offset_of!(ComInvokeArgs, slot), 4);
        assert_eq!(offset_of!(ComInvokeArgs, arg_count), 6);
        assert_eq!(offset_of!(ComInvokeArgs, handle), 8);
        assert_eq!(offset_of!(ComInvokeArgs, args), 16);
        assert_eq!(offset_of!(ComInvokeArgs, return_value), 112);
        assert_eq!(offset_of!(ComInvokeArgs, out_com_iface_id), 120);
        assert_eq!(offset_of!(ComInvokeArgs, out_com_arg_index), 124);
        assert_eq!(offset_of!(ComInvokeArgs, out_com_flags), 126);
        assert_eq!(offset_of!(ComInvokeArgs, out_com_handle), 128);
        assert_eq!(offset_of!(ComInvokeArgs, status), 136);
        assert_eq!(offset_of!(ComInvokeArgs, flags), 140);
        assert_eq!(offset_of!(ComInvokeArgs, callback_size), 144);
        assert_eq!(offset_of!(ComInvokeArgs, callback_attributes), 152);
        assert_eq!(offset_of!(ComInvokeArgs, callback_result), 160);
        assert_eq!(offset_of!(ComInvokeArgs, callback_fn), 168);
        assert_eq!(offset_of!(ComInvokeArgs, callback_args), 176);

        assert_eq!(size_of::<ComReleaseArgs>(), 32);
        assert_eq!(align_of::<ComReleaseArgs>(), 8);
        assert_eq!(offset_of!(ComReleaseArgs, iface_id), 0);
        assert_eq!(offset_of!(ComReleaseArgs, status), 4);
        assert_eq!(offset_of!(ComReleaseArgs, handle), 8);
        assert_eq!(offset_of!(ComReleaseArgs, free_ptr), 16);
        assert_eq!(offset_of!(ComReleaseArgs, free_attributes), 24);

        assert_eq!(size_of::<ComVtblTableArgs>(), 16);
        assert_eq!(align_of::<ComVtblTableArgs>(), 8);
        assert_eq!(offset_of!(ComVtblTableArgs, entries_ptr), 0);
        assert_eq!(offset_of!(ComVtblTableArgs, entry_count), 8);
        assert_eq!(offset_of!(ComVtblTableArgs, status), 12);

        assert_eq!(size_of::<ComProxyHeader>(), 24);
        assert_eq!(align_of::<ComProxyHeader>(), 8);
        assert_eq!(offset_of!(ComProxyHeader, vtbl), 0);
        assert_eq!(offset_of!(ComProxyHeader, refs), 8);
        assert_eq!(offset_of!(ComProxyHeader, iface_id), 12);
        assert_eq!(offset_of!(ComProxyHeader, handle), 16);

        assert_eq!(size_of::<ComVtblEntry>(), 16);
        assert_eq!(align_of::<ComVtblEntry>(), 8);
        assert_eq!(offset_of!(ComVtblEntry, iface_id), 0);
        assert_eq!(offset_of!(ComVtblEntry, reserved), 4);
        assert_eq!(offset_of!(ComVtblEntry, vtbl), 8);

        assert_eq!(size_of::<HealthArgs>(), 16);
        assert_eq!(align_of::<HealthArgs>(), 4);
        assert_eq!(offset_of!(HealthArgs, abi_version), 0);
        assert_eq!(offset_of!(HealthArgs, loaded_modules), 4);
        assert_eq!(offset_of!(HealthArgs, initialized), 8);
        assert_eq!(offset_of!(HealthArgs, reserved), 12);
    }

    #[test]
    fn console_manifest_has_unique_dlls_valid_arities_and_wine_overrides() {
        assert_eq!(CONSOLE_SHIM_MANIFEST.len(), 13);
        assert_eq!(strip_dll_suffix("xmem.dll"), "xmem");
        assert_eq!(strip_dll_suffix("XMEM.DLL"), "XMEM");
        assert_eq!(strip_dll_suffix("plain"), "plain");

        let mut dll_names = BTreeSet::new();
        for dll in CONSOLE_SHIM_MANIFEST {
            assert!(
                std::path::Path::new(dll.dll_name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
            );
            assert!(dll_names.insert(dll.dll_name.to_ascii_lowercase()));
            assert_ne!(dll.exports, []);
            assert!(dll.matches_dll(&dll.dll_name.to_ascii_uppercase()));
            for export in dll.exports {
                assert!(usize::from(export.arg_count) <= MAX_INVOKE_ARGS);
                assert!(dll.exports_name(export.name));
                if let Some(ordinal) = export.ordinal {
                    assert!(dll.exports_ordinal(ordinal));
                }
            }
        }

        let overrides = wine_dll_overrides();
        assert!(overrides.ends_with("=n;uvr_carrier=b"));
        for dll in CONSOLE_SHIM_MANIFEST {
            assert!(overrides.contains(dll.stem()));
        }
    }

    #[test]
    fn com_interface_specs_are_unique_and_consistent() {
        let mut ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        for spec in COM_INTERFACE_SPECS {
            assert!(ids.insert(spec.id.as_u32()));
            assert!(names.insert(spec.name));
            assert_eq!(ComInterfaceId::from_u32(spec.id.as_u32()), Some(spec.id));
            assert_eq!(spec.methods.len(), usize::from(spec.slot_count));
            match spec.lifetime {
                ComLifetimeModel::IUnknown => {
                    assert!(spec.slot_count >= 3);
                    assert_eq!(
                        &spec.methods[..3],
                        &[
                            ComMethodSpec::int_args(2),
                            ComMethodSpec::int_args(0),
                            ComMethodSpec::int_args(0),
                        ]
                    );
                }
                ComLifetimeModel::RefCounted => {
                    assert!(spec.slot_count >= 2);
                    assert_eq!(
                        &spec.methods[..2],
                        &[ComMethodSpec::int_args(0), ComMethodSpec::int_args(0)]
                    );
                }
                ComLifetimeModel::DestroySlot(slot) => {
                    assert!(slot < spec.slot_count);
                    assert_eq!(spec.methods[usize::from(slot)], ComMethodSpec::int_args(0));
                }
            }
            for method in spec.methods {
                let extra = usize::from(method.return_convention.has_hidden_pointer());
                assert!(usize::from(method.arg_count) + extra <= MAX_INVOKE_ARGS);
                assert_eq!(method.float_arg_mask >> method.arg_count, 0);
            }
        }
        let find_spec = |id: ComInterfaceId| {
            let Some(spec) = COM_INTERFACE_SPECS.iter().find(|s| s.id == id) else {
                panic!("missing interface spec {id:?}");
            };
            spec
        };
        let dev = find_spec(ComInterfaceId::D3D12Device);
        for slot in [25usize, 26, 56, 68, 108] {
            assert_eq!(
                dev.methods[slot].return_convention,
                ComReturnConvention::HiddenPointerFirst
            );
        }
        assert_eq!(
            dev.methods[43].return_convention,
            ComReturnConvention::HiddenPointerAfterThis
        );
        assert_eq!(dev.methods[61], ComMethodSpec::int_args(2));
        assert_eq!(dev.methods[62], ComMethodSpec::int_args(5));
        assert_eq!(dev.methods[70], ComMethodSpec::int_args(3));
        assert_eq!(dev.methods[80], ComMethodSpec::int_args(5));
        assert_eq!(dev.methods[81], ComMethodSpec::int_args(4));
        assert_eq!(
            find_spec(ComInterfaceId::D3D12Fence).methods[12],
            ComMethodSpec::int_args(0)
        );
        let queue = find_spec(ComInterfaceId::D3D12CommandQueue);
        assert_eq!(
            queue.methods[20].return_convention,
            ComReturnConvention::HiddenPointerAfterThis
        );
        assert_eq!(queue.methods[32], ComMethodSpec::int_args(3));
        assert_eq!(queue.methods[35], ComMethodSpec::int_args(4));
        let res = find_spec(ComInterfaceId::D3D12Resource);
        assert_eq!(
            res.methods[10].return_convention,
            ComReturnConvention::HiddenPointerAfterThis
        );
        assert_eq!(
            res.methods[16].return_convention,
            ComReturnConvention::HiddenPointerAfterThis
        );
        assert_eq!(
            find_spec(ComInterfaceId::D3D12Heap).methods[8].return_convention,
            ComReturnConvention::HiddenPointerAfterThis
        );
        assert_eq!(
            find_spec(ComInterfaceId::D3D12DescriptorHeap).methods[8].return_convention,
            ComReturnConvention::HiddenPointerAfterThis
        );
        let xg = find_spec(ComInterfaceId::XgTextureComputer);
        assert_eq!(xg.lifetime, ComLifetimeModel::RefCounted);
        assert_eq!(xg.slot_count, 12);
        assert_eq!(xg.methods[2], ComMethodSpec::int_args(1));
        assert_eq!(xg.methods[7], ComMethodSpec::int_args(7));
        assert_eq!(xg.methods[10], ComMethodSpec::int_args(6));
        assert_eq!(xg.methods[11], ComMethodSpec::int_args(2));
        assert_eq!(ComInterfaceId::from_u32(0), None);
        assert_eq!(ComInterfaceId::from_u32(999), None);
    }

    #[test]
    fn gdk_com_interface_specs_match_expected_arities() {
        let find_spec = |id: ComInterfaceId| {
            let Some(spec) = COM_INTERFACE_SPECS.iter().find(|s| s.id == id) else {
                panic!("missing interface spec {id:?}");
            };
            spec
        };
        let xasync = find_spec(ComInterfaceId::XAsyncTaskQueueApi);
        assert_eq!(xasync.slot_count, 30);
        assert_eq!(xasync.methods[13], ComMethodSpec::int_args(3));
        assert_eq!(xasync.methods[14], ComMethodSpec::int_args(3));
        assert_eq!(xasync.methods[16], ComMethodSpec::int_args(3));
        assert_eq!(xasync.methods[18], ComMethodSpec::int_args(4));
        assert_eq!(xasync.methods[19], ComMethodSpec::int_args(5));
        assert_eq!(xasync.methods[22], ComMethodSpec::int_args(4));
        assert_eq!(xasync.methods[23], ComMethodSpec::int_args(4));
        assert_eq!(xasync.methods[24], ComMethodSpec::int_args(2));
        assert_eq!(xasync.methods[25], ComMethodSpec::int_args(1));
        let xuser = find_spec(ComInterfaceId::XUserApi);
        assert_eq!(xuser.slot_count, 35);
        assert_eq!(xuser.methods[7], ComMethodSpec::int_args(2));
        assert_eq!(xuser.methods[23], ComMethodSpec::int_args(9));
        let xtag = find_spec(ComInterfaceId::XUserGamertagApi);
        assert_eq!(xtag.slot_count, 4);
        assert_eq!(xtag.methods[3], ComMethodSpec::int_args(5));
        let xsave = find_spec(ComInterfaceId::XGameSaveApi);
        assert_eq!(xsave.name, "IXGameSaveApi");
        assert_eq!(xsave.slot_count, 30);
        assert_eq!(xsave.methods[3], ComMethodSpec::int_args(4));
        assert_eq!(xsave.methods[13], ComMethodSpec::int_args(4));
        assert_eq!(xsave.methods[14], ComMethodSpec::int_args(3));
        assert_eq!(xsave.methods[15], ComMethodSpec::int_args(4));
        assert_eq!(xsave.methods[20], ComMethodSpec::int_args(5));
        assert_eq!(xsave.methods[21], ComMethodSpec::int_args(4));
        assert_eq!(xsave.methods[22], ComMethodSpec::int_args(4));
        assert_eq!(xsave.methods[25], ComMethodSpec::int_args(4));
        assert_eq!(xsave.methods[29], ComMethodSpec::int_args(1));
        let dev = find_spec(ComInterfaceId::GameInputDevice);
        assert_eq!(dev.name, "IGameInputDevice");
        assert_eq!(dev.slot_count, 19);
        assert_eq!(dev.methods[3], ComMethodSpec::int_args(0));
        assert_eq!(dev.methods[4], ComMethodSpec::int_args(0));
        assert_eq!(dev.methods[5], ComMethodSpec::int_args(1));
        assert_eq!(dev.methods[8], ComMethodSpec::with_float_args(2, 1 << 1));
        assert_eq!(dev.methods[18], ComMethodSpec::int_args(6));
        let xnet = find_spec(ComInterfaceId::XNetworkingApi);
        assert_eq!(xnet.name, "IXNetworkingApi");
        assert_eq!(xnet.slot_count, 18);
        assert_eq!(xnet.methods[3], ComMethodSpec::int_args(1));
        assert_eq!(xnet.methods[10], ComMethodSpec::int_args(5));
        assert_eq!(xnet.methods[15], ComMethodSpec::int_args(1));
        let xpkg = find_spec(ComInterfaceId::XPackageApi);
        assert_eq!(xpkg.name, "IXPackageApi");
        assert_eq!(xpkg.slot_count, 40);
        assert_eq!(xpkg.methods[4], ComMethodSpec::int_args(0));
        assert_eq!(xpkg.methods[5], ComMethodSpec::int_args(6));
        assert_eq!(xpkg.methods[39], ComMethodSpec::int_args(4));
        let xstore = find_spec(ComInterfaceId::XStoreApi);
        assert_eq!(xstore.name, "IXStoreApi");
        assert_eq!(xstore.slot_count, 76);
        assert_eq!(xstore.methods[3], ComMethodSpec::int_args(2));
        assert_eq!(xstore.methods[53], ComMethodSpec::int_args(6));
        assert_eq!(xstore.methods[65], ComMethodSpec::int_args(3));
        assert_eq!(xstore.methods[75], ComMethodSpec::int_args(3));
        let xgame = find_spec(ComInterfaceId::XGameApi);
        assert_eq!(xgame.name, "IXGameApi");
        assert_eq!(xgame.slot_count, 5);
        assert_eq!(xgame.methods[3], ComMethodSpec::int_args(1));
        assert_eq!(xgame.methods[4], ComMethodSpec::int_args(3));
        let xpls = find_spec(ComInterfaceId::XPersistentLocalStorageApi);
        assert_eq!(xpls.name, "IXPersistentLocalStorageApi");
        assert_eq!(xpls.slot_count, 8);
        assert_eq!(xpls.methods[4], ComMethodSpec::int_args(3));
        let xhdr = find_spec(ComInterfaceId::XDisplayHdrApi);
        assert_eq!(xhdr.name, "IXDisplayHdrApi");
        assert_eq!(xhdr.slot_count, 5);
        assert_eq!(xhdr.methods[4], ComMethodSpec::int_args(2));
        let xspeech = find_spec(ComInterfaceId::XSpeechSynthesizerApi);
        assert_eq!(xspeech.name, "IXSpeechSynthesizerApi");
        assert_eq!(xspeech.slot_count, 22);
        assert_eq!(xspeech.methods[16], ComMethodSpec::int_args(4));
        assert_eq!(xspeech.methods[21], ComMethodSpec::int_args(3));
    }

    #[test]
    fn com_vtable_registry_validates_and_tracks_entries() {
        clear_com_vtables();
        assert_eq!(registered_com_vtbl(ComInterfaceId::DStorageFactory), None);
        assert!(!register_com_vtables(&[]));
        assert!(!register_com_vtables(&[ComVtblEntry {
            iface_id: ComInterfaceId::DStorageFactory.as_u32(),
            reserved: 1,
            vtbl: 0x1000,
        }]));
        assert!(!register_com_vtables(&[ComVtblEntry {
            iface_id: 99,
            reserved: 0,
            vtbl: 0x1000,
        }]));
        assert!(!register_com_vtables(&[
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFile.as_u32(),
                reserved: 0,
                vtbl: 0x1000,
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFile.as_u32(),
                reserved: 0,
                vtbl: 0x2000,
            },
        ]));
        assert!(register_com_vtables(&[
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFactory.as_u32(),
                reserved: 0,
                vtbl: 0x1000,
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFile.as_u32(),
                reserved: 0,
                vtbl: 0x3000,
            },
        ]));
        assert_eq!(
            registered_com_vtbl(ComInterfaceId::DStorageFactory),
            Some(0x1000)
        );
        assert_eq!(
            registered_com_vtbl(ComInterfaceId::DStorageFile),
            Some(0x3000)
        );
        assert_eq!(registered_com_vtbl(ComInterfaceId::DStorageQueue), None);
        clear_com_vtables();
        assert_eq!(registered_com_vtbl(ComInterfaceId::DStorageFactory), None);
    }
}
