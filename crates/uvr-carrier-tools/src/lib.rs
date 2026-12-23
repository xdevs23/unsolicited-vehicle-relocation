// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod carrier_gen;
mod com_asserts;
mod com_async_worker;
mod com_gen;
mod guest_clock_gen;
mod guest_clock_import_gen;
mod guest_clock_sleep_gen;
pub mod shim_gen;
#[cfg(test)]
mod tests_guest_clock_c;

pub use shim_gen::{GeneratedShims, ShimGenError, generate_shim_sources};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use uvr_bridge_abi::{BRIDGE_ABI_VERSION, CONSOLE_SHIM_MANIFEST};

    use crate::generate_shim_sources;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        root: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "uvr-carrier-tools-test-{label}-{}-{seq}",
                std::process::id()
            ));
            if let Err(err) = fs::create_dir_all(&root) {
                panic!("failed to create temp dir {}: {err}", root.display());
            }
            Self { root }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            if self.root.exists()
                && let Err(err) = fs::remove_dir_all(&self.root)
            {
                eprintln!("failed to remove temp dir {}: {err}", self.root.display());
            }
        }
    }

    fn assert_carrier_c_com_sections(carrier_c: &str) {
        assert!(carrier_c.contains("offsetof(struct uvr_invoke_args, flags)"));
        assert!(carrier_c.contains("offsetof(struct uvr_invoke_args, out_com_handle)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, out_com_handle)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, flags)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, callback_size)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, callback_attributes)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, callback_result)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, callback_fn)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_invoke_args, callback_args)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_release_args, handle)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_release_args, free_ptr)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_release_args, free_attributes)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_proxy, handle)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_vtbl_entry, vtbl)"));
        assert!(carrier_c.contains("offsetof(struct uvr_com_vtbl_table_args, entry_count)"));
        assert!(carrier_c.contains("UVR_OP_REGISTER_COM_VTABLES"));
        assert!(carrier_c.contains("uvr_com_ensure_vtables_registered()"));
        assert!(carrier_c.contains("g_com_vtbl_IDStorageFactory[8]"));
        assert!(carrier_c.contains("g_com_vtbl_IDStorageQueue[24]"));
        assert!(carrier_c.contains("g_com_vtbl_IDStorageFile[5]"));
        assert!(carrier_c.contains("g_com_vtbl_IDStorageStatusArray[5]"));
        assert!(carrier_c.contains(
            "g_com_vtbl_IXGTextureAddressComputer[12] = {\n    (const void *)(uintptr_t)uvr_com_add_ref,\n    (const void *)(uintptr_t)uvr_com_release,\n    (const void *)(uintptr_t)uvr_com_thunk_s2_a1,"
        ));
        assert!(carrier_c.contains("g_com_vtbl_IGameInput[22]"));
        assert!(carrier_c.contains("g_com_vtbl_IGameInputReading[25]"));
        assert!(carrier_c.contains("g_com_vtbl_IGameInputDevice[19]"));
        assert!(carrier_c.contains("g_com_vtbl_ID3DBlob[5]"));
        assert!(carrier_c.contains("g_com_vtbl_ID3D12Device[160]"));
        assert!(carrier_c.contains("g_com_vtbl_ID3D12Resource[32]"));
        assert!(carrier_c.contains("g_com_vtbl_ID3D12DescriptorHeap[16]"));
        assert!(carrier_c.contains("g_com_vtbl_ID3D12Fence[24]"));
        assert!(carrier_c.contains("g_com_vtbl_ID3D12GraphicsCommandList[160]"));
        assert!(carrier_c.contains("g_com_vtbl_IXAsyncTaskQueueApi[30]"));
        assert!(carrier_c.contains("g_com_vtbl_IXUserApi[35]"));
        assert!(carrier_c.contains("g_com_vtbl_IXUserGamertagApi[4]"));
        assert!(carrier_c.contains("g_com_vtbl_IXGameSaveApi[30]"));
        assert!(carrier_c.contains("g_com_vtbl_IXNetworkingApi[18]"));
        assert!(carrier_c.contains("g_com_vtbl_IXPackageApi[40]"));
        assert!(carrier_c.contains("g_com_vtbl_IXStoreApi[76]"));
        assert!(carrier_c.contains("g_com_vtbl_IXGameApi[5]"));
        assert!(carrier_c.contains("g_com_vtbl_IXPersistentLocalStorageApi[8]"));
        assert!(carrier_c.contains("g_com_vtbl_IXDisplayHdrApi[5]"));
        assert!(carrier_c.contains("g_com_vtbl_IXSpeechSynthesizerApi[22]"));
        assert!(carrier_c.contains("g_com_vtbl_IXGameRuntimeFeatureApi[4]"));
        assert!(carrier_c.contains("uvr_com_thunk_s43_a0_sret(void *self, void *ret_ptr)"));
        assert!(carrier_c.contains("uvr_com_thunk_s10_a0_sret(void *self, void *ret_ptr)"));
        assert!(carrier_c.contains("return (uint64_t)(uintptr_t)ret_ptr;"));
        assert!(
            carrier_c
                .contains("uvr_com_thunk_s25_a3_sret_first(void *ret_ptr, void *self, uint64_t a0")
        );
        assert!(carrier_c.contains("uvr_com_thunk_s12_a0(void *self)"));
        assert!(carrier_c.contains("uvr_com_thunk_s80_a5(void *self, uint64_t a0"));
        assert!(carrier_c.contains("uvr_com_thunk_s81_a4(void *self, uint64_t a0"));
        assert!(carrier_c.contains("uvr_com_thunk_s32_a3(void *self, uint64_t a0"));
        assert!(carrier_c.contains("uvr_com_thunk_s35_a4(void *self, uint64_t a0"));
        assert!(carrier_c.contains("uvr_com_thunk_s9_a0(void *self)"));
        assert!(carrier_c.contains("uvr_com_thunk_s10_a0(void *self)"));
        assert!(!carrier_c.contains("uvr_com_thunk_s9_a0_sret"));
        assert!(carrier_c.contains("UVR_HEAP_ZERO_MEMORY"));
        assert!(carrier_c.contains("\"__XMemAllocationHooks__\""));
        assert!(carrier_c.contains("UVR_COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR"));
        assert!(carrier_c.contains("UVR_COM_INVOKE_FLAG_HOST_ALLOC_DONE"));
        assert!(carrier_c.contains("UVR_COM_INVOKE_FLAG_GUEST_CALL_DONE"));
        assert!(carrier_c.contains("UVR_COM_OUT_FLAG_CALLBACK_HOST_ALLOC"));
        assert!(carrier_c.contains("UVR_COM_OUT_FLAG_CALLBACK_GUEST_CALL"));
        assert!(carrier_c.contains("UVR_COM_OUT_FLAG_ENSURE_ASYNC_WORKER"));
        assert!(carrier_c.contains("UVR_COM_OUT_FLAG_CALLBACK_CONTINUE"));
        assert!(carrier_c.contains("UVR_XASYNC_WORKER_WAIT_SLOT"));
        assert!(carrier_c.contains("UVR_COM_IFACE_XASYNC_TASK_QUEUE_API"));
        assert!(carrier_c.contains("uvr_async_worker_proc"));
        assert!(carrier_c.contains("uvr_ensure_async_worker()"));
        assert!(carrier_c.contains("UVR_MAX_ASYNC_WORKERS"));
        assert!(!carrier_c.contains("g_uvr_async_busy_workers"));
        assert!(carrier_c.contains("host_alloc_attempted == 0"));
        assert!(carrier_c.contains("typedef uint64_t (__stdcall *uvr_guest_callback6_fn)("));
        assert!(carrier_c.contains("cb_res = uvr_invoke_guest_callback(&pkt);"));
        assert!(
            carrier_c.contains("uvr_com_proxy_create(pkt->out_com_iface_id, pkt->out_com_handle)")
        );
        assert!(carrier_c.contains("(void)uvr_com_release((void *)temp_proxy);"));
        assert!(
            carrier_c
                .contains("hooks->free_fn((void *)(uintptr_t)pkt.free_ptr, pkt.free_attributes)")
        );
        assert!(carrier_c.contains("uvr_com_destroy_proxy"));
        assert!(carrier_c.contains("uvr_com_is_iunknown(self->iface_id)"));
        assert!(!carrier_c.contains("case 5u:"));
        assert!(carrier_c.contains("case 8u:"));
        assert!(!carrier_c.contains("case 9u:"));
        assert!(!carrier_c.contains("case 10u:"));
        assert!(carrier_c.contains("uvr_carrier_validate_com_proxy("));
        assert!(carrier_c.contains("offsetof(struct uvr_health_args, initialized)"));
        assert!(carrier_c.contains("if (reserved != NULL)"));
        assert!(!carrier_c.contains("UVR_OP_LOG_UNRESOLVED"));
        assert!(!carrier_c.contains("uvr_carrier_log_unresolved"));
        assert!(!carrier_c.contains("g_dispatch(g_handle, UVR_OP_INIT"));
    }

    fn assert_carrier_c_dxgi_sections(carrier_c: &str) {
        assert!(carrier_c.contains("g_com_vtbl_IDXGIDevice[14]"));
        assert!(carrier_c.contains("g_com_vtbl_IDXGIAdapter[11]"));
        assert!(carrier_c.contains("g_com_vtbl_IDXGIOutput[23]"));
    }

    fn assert_carrier_c_xaudio2_sections(carrier_c: &str) {
        assert!(carrier_c.contains("g_com_vtbl_IXAudio2[13]"));
        assert!(carrier_c.contains("g_com_vtbl_IXAudio2MasteringVoice[20]"));
        assert!(carrier_c.contains("g_com_vtbl_IXAudio2SubmixVoice[19]"));
        assert!(carrier_c.contains("g_com_vtbl_IXAudio2SourceVoice[29]"));
    }

    fn assert_carrier_c_wasapi_sections(carrier_c: &str) {
        assert!(carrier_c.contains("g_com_vtbl_IWasapiClassFactory[5]"));
        assert!(carrier_c.contains("g_com_vtbl_IMMDeviceEnumerator[8]"));
        assert!(carrier_c.contains("g_com_vtbl_IMMDevice[7]"));
        assert!(carrier_c.contains("g_com_vtbl_ISpatialAudioClient[11]"));
        assert!(carrier_c.contains("g_com_vtbl_ISpatialAudioObjectRenderStream[11]"));
        assert!(carrier_c.contains("g_com_vtbl_ISpatialAudioObject[9]"));
        assert!(carrier_c.contains("g_com_vtbl_IAudioClient[15]"));
        assert!(carrier_c.contains("g_com_vtbl_IAudioRenderClient[5]"));
        assert!(carrier_c.contains("g_com_vtbl_IPropertyStore[8]"));
        assert!(
            carrier_c.contains("uvr_com_thunk_s7_a3_f7(void *self, float a0, float a1, float a2)")
        );
        assert!(carrier_c.contains("uvr_com_thunk_s8_a1_f1(void *self, float a0)"));
        assert!(carrier_c.contains("UVR_COM_INVOKE_FLAG_COM_ALLOC_DONE"));
        assert!(carrier_c.contains("UVR_COM_OUT_FLAG_ENSURE_EVENT_WORKER"));
        assert!(carrier_c.contains("UVR_COM_OUT_FLAG_CALLBACK_COM_ALLOC"));
        assert!(carrier_c.contains("UVR_OP_WAIT_EVENT_SIGNAL"));
        assert!(carrier_c.contains("offsetof(struct uvr_event_signal_args, action)"));
        assert!(carrier_c.contains("uvr_event_worker_proc"));
        assert!(carrier_c.contains("{ 0, UVR_OP_WAIT_EVENT_SIGNAL }"));
        assert!(carrier_c.contains("{ 0, UVR_OP_WAIT_AUDIO_EVENT_SIGNAL }"));
        assert!(carrier_c.contains("uvr_ensure_event_worker(&g_uvr_general_event_lane)"));
        assert!(carrier_c.contains("uvr_ensure_event_worker(&g_uvr_audio_event_lane)"));
        let Some(worker_start) = carrier_c.find("uvr_async_worker_proc(void *param)") else {
            panic!("missing uvr_async_worker_proc");
        };
        let Some(worker_end) = carrier_c[worker_start..].find("uvr_ensure_async_worker(void)")
        else {
            panic!("missing end of uvr_async_worker_proc");
        };
        let worker_body = &carrier_c[worker_start..worker_start + worker_end];
        assert_eq!(
            worker_body
                .matches("uvr_ensure_requested_event_workers(pkt.out_com_flags);")
                .count(),
            2
        );
        assert!(carrier_c.contains("uvr_resolve_co_task_mem_alloc()"));
        assert!(carrier_c.contains("\"CoTaskMemAlloc\""));
        assert!(carrier_c.contains("\"ole32.dll\""));
        assert!(carrier_c.contains("SetEvent((HANDLE)(uintptr_t)pkt.event_handle)"));
    }

    #[test]
    fn generates_carrier_and_console_shim_sources_with_exact_arities_and_layout_asserts() {
        let dir = TempDir::new("shimgen");
        let generated = match generate_shim_sources(&dir.root) {
            Ok(res) => res,
            Err(err) => panic!("generate_shim_sources failed: {err}"),
        };
        assert_eq!(
            generated.files.len(),
            3 + CONSOLE_SHIM_MANIFEST.len() * 2 + 2
        );

        let carrier_h = match fs::read_to_string(dir.root.join("uvr_carrier.h")) {
            Ok(text) => text,
            Err(err) => panic!("failed to read uvr_carrier.h: {err}"),
        };
        assert_eq!(BRIDGE_ABI_VERSION, 3);
        assert!(carrier_h.contains(&format!(
            "#define UVR_BRIDGE_ABI_VERSION {BRIDGE_ABI_VERSION}u"
        )));
        assert!(carrier_h.contains("uvr_carrier_query_health("));
        assert!(carrier_h.contains("uvr_carrier_invoke("));
        assert!(carrier_h.contains("uvr_carrier_validate_com_proxy("));

        let carrier_c = match fs::read_to_string(dir.root.join("uvr_carrier.c")) {
            Ok(text) => text,
            Err(err) => panic!("failed to read uvr_carrier.c: {err}"),
        };
        assert_carrier_c_com_sections(&carrier_c);
        assert_carrier_c_dxgi_sections(&carrier_c);
        assert_carrier_c_xaudio2_sections(&carrier_c);
        assert_carrier_c_wasapi_sections(&carrier_c);

        let xmem_c = match fs::read_to_string(dir.root.join("xmem.c")) {
            Ok(text) => text,
            Err(err) => panic!("failed to read xmem.c: {err}"),
        };
        assert!(xmem_c.contains("XMemIsToolsMemAvailable(void)"));
        assert!(xmem_c.contains(
            "XMemVirtualAlloc(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4)"
        ));
        assert!(xmem_c.contains("XMemMapPhysicalPages(uint64_t a0, uint64_t a1, uint64_t a2)"));
        assert!(
            xmem_c.contains("XMemMapPhysicalPagesScatter(uint64_t a0, uint64_t a1, uint64_t a2)")
        );
        assert!(xmem_c.contains("XMemFreePhysicalPages(uint64_t a0, uint64_t a1)"));
        assert!(xmem_c.contains("XMemTransferMemory(uint64_t a0, uint64_t a1)"));
        assert!(xmem_c.contains("XMemGetWorkingSetStatistics(uint64_t a0, uint64_t a1)"));
        assert!(!xmem_c.contains("a11"));

        let d3d_c = match fs::read_to_string(dir.root.join("d3d12_xs.c")) {
            Ok(text) => text,
            Err(err) => panic!("failed to read d3d12_xs.c: {err}"),
        };
        assert!(
            d3d_c.contains(
                "D3D12XboxCreateDevice(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)"
            )
        );
        assert!(d3d_c.contains("0x0000000080004001ull"));

        for spec in CONSOLE_SHIM_MANIFEST {
            let def_path = dir.root.join(format!("{}.def", spec.stem()));
            let def_text = match fs::read_to_string(&def_path) {
                Ok(text) => text,
                Err(err) => panic!("failed to read {}: {err}", def_path.display()),
            };
            for export in spec.exports {
                assert!(def_text.contains(export.name));
            }
        }
    }
}
