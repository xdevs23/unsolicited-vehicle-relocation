// SPDX-License-Identifier: MIT

use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{DeviceOpenRequest, GraphicsDevice, PipelineResolver, PipelineResolverConfig};
use uvr_guest_mem::{GuestBuffer, read_slice, read_u32, read_unaligned, write_u64};
use uvr_runtime_core::{ApiStatus, CallOutcome, CreatedComObject, MissingApiEvent, MissingApiKind};

use crate::error::{
    D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::guids::{
    DEVICE_IIDS, Guid, IID_ID3D12ROOT_SIGNATURE_DESERIALIZER,
    IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER,
};
use crate::queue_present::create_eager_swapchain;
use crate::rootsig::{RootSignatureModel, RootSignatureVersion};
use crate::rootsig_guest::read_versioned_root_sig_from_guest;
use crate::state::{
    BlobState, D3D12XInner, DeserializerState, DeviceState, VersionedDeserializerState,
    alloc_guest_arena, insert_unique,
};

fn export_ok(return_value: u64) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

fn export_created(iface: ComInterfaceId, handle: u64, out_arg_index: u16) -> CallOutcome {
    CallOutcome {
        status: ApiStatus::Ok,
        return_value: HRESULT_S_OK,
        created_object: Some(CreatedComObject {
            iface_id: iface.as_u32(),
            handle,
            out_arg_index,
            flags: 0,
        }),
    }
}

fn export_err(err: &D3D12XError) -> CallOutcome {
    if !matches!(err, D3D12XError::NoInterface | D3D12XError::NotImplemented) {
        eprintln!("uvr-hle-d3d12x: export error: {err}");
    }
    CallOutcome {
        status: err.to_api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

pub fn export_configure_virtual_memory_x(inner: &D3D12XInner, args: &[u64]) -> CallOutcome {
    let config_ptr = args.first().copied().unwrap_or(0);
    if config_ptr == 0 {
        return export_ok(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Caller guarantees `config_ptr` points to a readable configuration structure with a leading `UINT32` header word.
    let first_word = unsafe { read_u32(config_ptr) }.unwrap_or(0);
    eprintln!(
        "uvr-hle-d3d12x: D3D12ConfigureVirtualMemoryX ptr=0x{config_ptr:x} word0=0x{first_word:x}"
    );
    match inner.lock_tables() {
        Ok(mut tables) => {
            tables.virtual_memory_configured = true;
            export_ok(HRESULT_S_OK)
        }
        Err(err) => export_err(&err),
    }
}

pub(crate) fn tier2_enabled_for_disable_env(value: Option<&str>) -> bool {
    !value.is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

fn pipeline_resolver_config_from_env() -> PipelineResolverConfig {
    let disable_env = env::var("UVR_DISABLE_TIER2").ok();
    let enable_tier2 = tier2_enabled_for_disable_env(disable_env.as_deref());
    let cache_dir = env::var_os("UVR_STATE_DIR")
        .filter(|v| !v.is_empty())
        .map(|p| PathBuf::from(p).join("cache").join("pipelines"));
    PipelineResolverConfig {
        enable_tier2,
        cache_dir,
    }
}

fn open_gpu_device_for_create(
    inner: &D3D12XInner,
) -> Result<(Option<Arc<dyn GraphicsDevice>>, bool), D3D12XError> {
    let Some(backend) = inner.current_backend()? else {
        return Ok((None, false));
    };
    let present_request = DeviceOpenRequest {
        preferred_device_uuid: None,
        enable_presentation: true,
        run_pipeline_cache_probe: false,
    };
    match backend.open_device(&present_request) {
        Ok(dev) => {
            eprintln!(
                "uvr-hle-d3d12x: opened live graphics device '{}' (presentation=true)",
                dev.capabilities().device_name
            );
            Ok((Some(dev), true))
        }
        Err(present_err) => {
            let fallback_request = DeviceOpenRequest {
                preferred_device_uuid: None,
                enable_presentation: false,
                run_pipeline_cache_probe: false,
            };
            match backend.open_device(&fallback_request) {
                Ok(dev) => {
                    eprintln!(
                        "uvr-hle-d3d12x: opened live graphics device '{}' (presentation=false; fallback after: {present_err})",
                        dev.capabilities().device_name
                    );
                    Ok((Some(dev), false))
                }
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: live graphics device unavailable ({err}); using software tracking"
                    );
                    Ok((None, false))
                }
            }
        }
    }
}

pub fn export_console_create_device(inner: &D3D12XInner, args: &[u64]) -> CallOutcome {
    let adapter_ptr = args.first().copied().unwrap_or(0);
    let params_ptr = args.get(1).copied().unwrap_or(0);
    let riid_ptr = args.get(2).copied().unwrap_or(0);
    let out_ptr = args.get(3).copied().unwrap_or(0);

    if out_ptr == 0 {
        return export_ok(HRESULT_E_POINTER);
    }
    // SAFETY: `out_ptr` is non-null per the COM device-creation out-pointer contract.
    if unsafe { write_u64(out_ptr, 0) }.is_err() {
        return export_ok(HRESULT_E_POINTER);
    }
    if riid_ptr == 0 {
        return export_ok(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Caller passed `riid_ptr` as a `REFIID` pointer for device creation.
    let Ok(riid) = (unsafe { read_unaligned::<Guid>(riid_ptr) }) else {
        return export_ok(HRESULT_E_INVALIDARG);
    };
    if !DEVICE_IIDS.contains(&riid) {
        eprintln!(
            "uvr-hle-d3d12x: D3D12XboxCreateDevice unrecognized riid={riid} adapter=0x{adapter_ptr:x} params=0x{params_ptr:x}"
        );
    }

    let (gpu_device, presentation_enabled) = match open_gpu_device_for_create(inner) {
        Ok(pair) => pair,
        Err(err) => return export_err(&err),
    };

    let (eager_swapchain, swapchain_init_failed) = if presentation_enabled {
        match gpu_device.as_ref() {
            Some(dev) => match create_eager_swapchain(inner, dev) {
                Some(created) => (Some(created), false),
                None => (None, true),
            },
            None => (None, false),
        }
    } else {
        (None, true)
    };

    let resolver_config = pipeline_resolver_config_from_env();
    let pipeline_resolver: Option<Arc<dyn PipelineResolver>> = match (
        &gpu_device,
        inner.current_pipeline_resolver_factory(),
    ) {
        (Some(dev), Ok(Some(factory))) => {
            match factory.create_resolver(Arc::clone(dev), &resolver_config) {
                Ok(resolver) => Some(resolver),
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: lazy pipeline resolver unavailable ({err}); continuing without GPU shader compilation"
                    );
                    None
                }
            }
        }
        (_, Ok(_)) => None,
        (_, Err(err)) => return export_err(&err),
    };

    let mut device_state = DeviceState::new(gpu_device, pipeline_resolver);
    device_state.swapchain_init_failed = swapchain_init_failed;
    if let Some(created) = eager_swapchain {
        device_state.swapchain = Some(created.swapchain);
        device_state.swapchain_owner = Some(created.surface_owner);
        device_state.eager_fallback_extent = created.used_fallback_extent;
    }

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return export_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return export_err(&err),
    };
    if let Err(err) = insert_unique(&mut tables.devices, handle, device_state) {
        return export_err(&err);
    }
    export_created(ComInterfaceId::D3D12Device, handle, 3)
}

pub fn export_serialize_versioned_root_signature(inner: &D3D12XInner, args: &[u64]) -> CallOutcome {
    let desc_ptr = args.first().copied().unwrap_or(0);
    let out_blob_ptr = args.get(1).copied().unwrap_or(0);
    let err_blob_ptr = args.get(2).copied().unwrap_or(0);

    if out_blob_ptr == 0 {
        return export_ok(HRESULT_E_POINTER);
    }
    // SAFETY: `out_blob_ptr` is non-null per D3D12 out-pointer contract.
    if unsafe { write_u64(out_blob_ptr, 0) }.is_err() {
        return export_ok(HRESULT_E_POINTER);
    }
    if err_blob_ptr != 0 {
        // SAFETY: `err_blob_ptr` is non-null when caller supplies `ppErrorBlob`.
        if unsafe { write_u64(err_blob_ptr, 0) }.is_err() {
            return export_ok(HRESULT_E_POINTER);
        }
    }

    // SAFETY: Caller passed `desc_ptr` as `const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *`.
    let parsed = unsafe { read_versioned_root_sig_from_guest(desc_ptr) };
    let serialized = parsed.and_then(|model| model.serialize_dxbc().map_err(D3D12XError::from));

    match serialized {
        Ok(bytes) => {
            let buffer = match GuestBuffer::from_bytes(&bytes) {
                Ok(buf) => buf,
                Err(err) => return export_err(&D3D12XError::from(err)),
            };
            let mut tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return export_err(&err),
            };
            let handle = match tables.alloc_handle() {
                Ok(h) => h,
                Err(err) => return export_err(&err),
            };
            if let Err(err) = insert_unique(&mut tables.blobs, handle, BlobState { buffer }) {
                return export_err(&err);
            }
            export_created(ComInterfaceId::D3DBlob, handle, 1)
        }
        Err(err) => {
            if err_blob_ptr != 0 {
                let mut msg = err.to_string().into_bytes();
                msg.push(0);
                if let Ok(buffer) = GuestBuffer::from_bytes(&msg)
                    && let Ok(mut tables) = inner.lock_tables()
                    && let Ok(err_handle) = tables.alloc_handle()
                    && insert_unique(&mut tables.blobs, err_handle, BlobState { buffer }).is_ok()
                {
                    return CallOutcome {
                        status: ApiStatus::Ok,
                        return_value: HRESULT_E_INVALIDARG,
                        created_object: Some(CreatedComObject {
                            iface_id: ComInterfaceId::D3DBlob.as_u32(),
                            handle: err_handle,
                            out_arg_index: 2,
                            flags: 0,
                        }),
                    };
                }
            }
            export_ok(HRESULT_E_INVALIDARG)
        }
    }
}

pub fn export_create_root_signature_deserializer(inner: &D3D12XInner, args: &[u64]) -> CallOutcome {
    let data_ptr = args.first().copied().unwrap_or(0);
    let data_len_u64 = args.get(1).copied().unwrap_or(0);
    let riid_ptr = args.get(2).copied().unwrap_or(0);
    let out_ptr = args.get(3).copied().unwrap_or(0);

    if out_ptr == 0 {
        return export_ok(HRESULT_E_POINTER);
    }
    // SAFETY: `out_ptr` is non-null per COM out-pointer contract.
    if unsafe { write_u64(out_ptr, 0) }.is_err() {
        return export_ok(HRESULT_E_POINTER);
    }
    if data_ptr == 0 || data_len_u64 == 0 || riid_ptr == 0 {
        return export_ok(HRESULT_E_INVALIDARG);
    }
    let Ok(data_len) = usize::try_from(data_len_u64) else {
        return export_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `riid_ptr` as `REFIID`.
    let Ok(riid) = (unsafe { read_unaligned::<Guid>(riid_ptr) }) else {
        return export_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller guarantees `data_ptr` points to `data_len` readable DXBC bytes.
    let bytes = match unsafe { read_slice(data_ptr, data_len) } {
        Ok(b) => b,
        Err(err) => return export_err(&D3D12XError::from(err)),
    };
    let model = match RootSignatureModel::deserialize_dxbc(&bytes) {
        Ok(m) => m,
        Err(err) => return export_err(&D3D12XError::from(err)),
    };

    if riid == IID_ID3D12ROOT_SIGNATURE_DESERIALIZER {
        let v10 = model.convert_version(RootSignatureVersion::V1_0);
        let arena_v10 = match alloc_guest_arena(&v10, false) {
            Ok(arena) => arena,
            Err(err) => return export_err(&err),
        };
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return export_err(&err),
        };
        let handle = match tables.alloc_handle() {
            Ok(h) => h,
            Err(err) => return export_err(&err),
        };
        if let Err(err) = insert_unique(
            &mut tables.deserializers,
            handle,
            DeserializerState { arena_v10 },
        ) {
            return export_err(&err);
        }
        return export_created(ComInterfaceId::D3D12RootSignatureDeserializer, handle, 3);
    }

    if riid == IID_ID3D12VERSIONED_ROOT_SIGNATURE_DESERIALIZER {
        let unconverted_arena = match alloc_guest_arena(&model, true) {
            Ok(arena) => arena,
            Err(err) => return export_err(&err),
        };
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return export_err(&err),
        };
        let handle = match tables.alloc_handle() {
            Ok(h) => h,
            Err(err) => return export_err(&err),
        };
        if let Err(err) = insert_unique(
            &mut tables.versioned_deserializers,
            handle,
            VersionedDeserializerState {
                model,
                unconverted_arena,
                v10_arena: None,
                v11_arena: None,
            },
        ) {
            return export_err(&err);
        }
        return export_created(
            ComInterfaceId::D3D12VersionedRootSignatureDeserializer,
            handle,
            3,
        );
    }

    if inner.metrics_enabled() {
        let iid_str = riid.to_string();
        inner.record_missing_api(MissingApiEvent {
            module: "uvr-hle-d3d12x",
            kind: MissingApiKind::QueryInterface,
            api_id: None,
            iid: Some(&iid_str),
            symbol: Some("D3D12CreateRootSignatureDeserializer"),
        });
    }
    export_ok(HRESULT_E_NOINTERFACE)
}
