// SPDX-License-Identifier: MIT

pub const CARRIER_DLL_NAME: &str = "uvr_carrier.dll";
pub const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;

#[must_use]
pub fn strip_dll_suffix(name: &str) -> &str {
    let bytes = name.as_bytes();
    if bytes.len() >= 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".dll") {
        &name[..name.len() - 4]
    } else {
        name
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleExportSpec {
    pub name: &'static str,
    pub ordinal: Option<u16>,
    pub arg_count: u8,
    pub unimplemented_return: u64,
}

impl ConsoleExportSpec {
    #[must_use]
    pub const fn named(name: &'static str, arg_count: u8, unimplemented_return: u64) -> Self {
        Self {
            name,
            ordinal: None,
            arg_count,
            unimplemented_return,
        }
    }

    #[must_use]
    pub const fn with_ordinal(
        name: &'static str,
        ordinal: u16,
        arg_count: u8,
        unimplemented_return: u64,
    ) -> Self {
        Self {
            name,
            ordinal: Some(ordinal),
            arg_count,
            unimplemented_return,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleDllSpec {
    pub dll_name: &'static str,
    pub exports: &'static [ConsoleExportSpec],
}

impl ConsoleDllSpec {
    #[must_use]
    pub fn stem(&self) -> &'static str {
        strip_dll_suffix(self.dll_name)
    }

    #[must_use]
    pub fn matches_dll(&self, candidate: &str) -> bool {
        self.dll_name.eq_ignore_ascii_case(candidate)
    }

    #[must_use]
    pub fn exports_name(&self, name: &str) -> bool {
        self.exports.iter().any(|spec| spec.name == name)
    }

    #[must_use]
    pub fn exports_ordinal(&self, ordinal: u16) -> bool {
        self.exports
            .iter()
            .any(|spec| spec.ordinal == Some(ordinal))
    }
}

pub const CONSOLE_SHIM_MANIFEST: &[ConsoleDllSpec] = &[
    ConsoleDllSpec {
        dll_name: "d3d12_xs.dll",
        exports: &[
            ConsoleExportSpec::named("D3D12ConfigureVirtualMemoryX", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("D3D12CreateRootSignatureDeserializer", 4, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("D3D12SerializeVersionedRootSignature", 3, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("D3D12XboxCreateDevice", 4, HRESULT_E_NOTIMPL),
        ],
    },
    ConsoleDllSpec {
        dll_name: "xmem.dll",
        exports: &[
            ConsoleExportSpec::named("XMemAlloc", 2, 0),
            ConsoleExportSpec::named("XMemAllocDefault", 2, 0),
            ConsoleExportSpec::named("XMemAllocatePhysicalPages", 3, 0),
            ConsoleExportSpec::named("XMemFree", 2, 0),
            ConsoleExportSpec::named("XMemFreeDefault", 2, 0),
            ConsoleExportSpec::named("XMemFreePhysicalPages", 2, 0),
            ConsoleExportSpec::named("XMemGetWorkingSetStatistics", 2, 0),
            ConsoleExportSpec::named("XMemIsToolsMemAvailable", 0, 0),
            ConsoleExportSpec::named("XMemMapPhysicalPages", 3, 0),
            ConsoleExportSpec::named("XMemMapPhysicalPagesScatter", 3, 0),
            ConsoleExportSpec::named("XMemTransferMemory", 2, 0),
            ConsoleExportSpec::named("XMemVirtualAlloc", 5, 0),
            ConsoleExportSpec::named("XMemVirtualQuery", 3, 0),
        ],
    },
    ConsoleDllSpec {
        dll_name: "xg_xs.dll",
        exports: &[
            ConsoleExportSpec::named("XGCreateTextureComputer", 2, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XGSuggestSwizzleMode", 3, HRESULT_E_NOTIMPL),
        ],
    },
    ConsoleDllSpec {
        dll_name: "xcrdapi.dll",
        exports: &[ConsoleExportSpec::named(
            "DStorageGetFactory",
            2,
            HRESULT_E_NOTIMPL,
        )],
    },
    ConsoleDllSpec {
        dll_name: "gameinput.dll",
        exports: &[ConsoleExportSpec::with_ordinal(
            "GameInputCreate",
            1,
            1,
            HRESULT_E_NOTIMPL,
        )],
    },
    ConsoleDllSpec {
        dll_name: "acphal.dll",
        exports: &[
            ConsoleExportSpec::named("AcpHalAllocateShapeContexts", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("AcpHalCreate", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("AcpHalReleaseShapeContexts", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("ApuAlloc", 4, 0),
            ConsoleExportSpec::named("ApuCreateHeap", 2, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("ApuFree", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("ApuIsVirtualAddressValid", 2, 0),
            ConsoleExportSpec::named("ApuMapApuAddress", 1, 0),
            ConsoleExportSpec::named("ApuMapVirtualAddress", 1, 0),
        ],
    },
    ConsoleDllSpec {
        dll_name: "xapu.dll",
        exports: &[
            ConsoleExportSpec::named("XApuConnect", 3, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XApuDequeueResult", 2, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XApuDisconnect", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XApuEnqueueCommand", 3, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XApuGetResultCount", 2, 0),
        ],
    },
    ConsoleDllSpec {
        dll_name: "chad.dll",
        exports: &[
            ConsoleExportSpec::named("XDspActivate", 4, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XDspConnectWithMaximumStreamLimit", 6, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XDspDeactivate", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XDspDisconnect", 1, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("XDspSubmitCommand", 3, HRESULT_E_NOTIMPL),
        ],
    },
    ConsoleDllSpec {
        dll_name: "xaudio2_9.dll",
        exports: &[ConsoleExportSpec::with_ordinal(
            "XAudio2Create",
            1,
            3,
            HRESULT_E_NOTIMPL,
        )],
    },
    ConsoleDllSpec {
        dll_name: "api-ms-win-core-psm-appnotify-l1-1-0.dll",
        exports: &[
            ConsoleExportSpec::named("RegisterAppStateChangeNotification", 3, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("UnregisterAppStateChangeNotification", 1, 0),
        ],
    },
    ConsoleDllSpec {
        dll_name: "api-ms-win-core-psm-appnotify-l1-1-1.dll",
        exports: &[
            ConsoleExportSpec::named(
                "RegisterAppConstrainedChangeNotification",
                3,
                HRESULT_E_NOTIMPL,
            ),
            ConsoleExportSpec::named("UnregisterAppConstrainedChangeNotification", 1, 0),
        ],
    },
    ConsoleDllSpec {
        dll_name: "twinapi.appcore.dll",
        exports: &[
            ConsoleExportSpec::named("RegisterAppStateChangeNotification", 3, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("UnregisterAppStateChangeNotification", 1, 0),
            ConsoleExportSpec::named(
                "RegisterAppConstrainedChangeNotification",
                3,
                HRESULT_E_NOTIMPL,
            ),
            ConsoleExportSpec::named("UnregisterAppConstrainedChangeNotification", 1, 0),
        ],
    },
    ConsoleDllSpec {
        dll_name: "xgameruntime.dll",
        exports: &[
            ConsoleExportSpec::named("InitializeApiImpl", 2, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("InitializeApiImplEx", 3, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("InitializeApiImplEx2", 4, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("UninitializeApiImpl", 0, 0),
            ConsoleExportSpec::named("XErrorReport", 2, 0),
            ConsoleExportSpec::named("QueryApiImpl", 3, HRESULT_E_NOTIMPL),
        ],
    },
    ConsoleDllSpec {
        dll_name: "mmdevapi.dll",
        exports: &[
            ConsoleExportSpec::named("ActivateAudioInterfaceAsync", 5, HRESULT_E_NOTIMPL),
            ConsoleExportSpec::named("DllCanUnloadNow", 0, 1),
            ConsoleExportSpec::named("DllGetClassObject", 3, HRESULT_E_NOTIMPL),
        ],
    },
];

#[must_use]
pub fn wine_dll_overrides() -> String {
    let mut out = String::new();
    for (idx, spec) in CONSOLE_SHIM_MANIFEST.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(spec.stem());
    }
    out.push_str("=n;");
    out.push_str(strip_dll_suffix(CARRIER_DLL_NAME));
    out.push_str("=b");
    out
}
