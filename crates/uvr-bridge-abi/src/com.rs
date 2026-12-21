// SPDX-License-Identifier: MIT

pub use crate::com_specs::COM_INTERFACE_SPECS;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ComInterfaceId {
    DStorageFactory = 1,
    DStorageQueue = 2,
    DStorageFile = 3,
    DStorageStatusArray = 4,
    XgTextureComputer = 5,
    GameInput = 6,
    GameInputReading = 7,
    XAudio2 = 8,
    XAudio2MasteringVoice = 9,
    XAudio2SourceVoice = 10,
    D3DBlob = 11,
    D3D12RootSignatureDeserializer = 12,
    D3D12VersionedRootSignatureDeserializer = 13,
    D3D12Device = 14,
    D3D12Heap = 15,
    D3D12Resource = 16,
    D3D12DescriptorHeap = 17,
    D3D12CommandQueue = 18,
    D3D12CommandAllocator = 19,
    D3D12GraphicsCommandList = 20,
    D3D12Fence = 21,
    D3D12RootSignature = 22,
    D3D12PipelineState = 23,
    DStorageFactoryX = 24,
    D3D12QueryHeap = 25,
    D3D12CommandSignature = 26,
    XSystemSandboxApi = 27,
    AcpHal = 28,
    XAsyncTaskQueueApi = 29,
    XUserApi = 30,
    XUserGamertagApi = 31,
    XGameSaveApi = 32,
    GameInputDevice = 33,
    XNetworkingApi = 34,
    XPackageApi = 35,
    XStoreApi = 36,
    XGameApi = 37,
    XPersistentLocalStorageApi = 38,
    XDisplayHdrApi = 39,
    XSpeechSynthesizerApi = 40,
    WasapiClassFactory = 41,
    MMDeviceEnumerator = 42,
    MMDeviceCollection = 43,
    MMDevice = 44,
    AudioFormatEnumerator = 45,
    SpatialAudioClient = 46,
    SpatialAudioObjectRenderStream = 47,
    SpatialAudioObject = 48,
    AudioClient = 49,
    AudioRenderClient = 50,
    PropertyStore = 51,
    XAudio2SubmixVoice = 52,
    XGameRuntimeFeatureApi = 53,
    DxgiDevice = 54,
    DxgiAdapter = 55,
    DxgiOutput = 56,
}

impl ComInterfaceId {
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::DStorageFactory),
            2 => Some(Self::DStorageQueue),
            3 => Some(Self::DStorageFile),
            4 => Some(Self::DStorageStatusArray),
            5 => Some(Self::XgTextureComputer),
            6 => Some(Self::GameInput),
            7 => Some(Self::GameInputReading),
            8 => Some(Self::XAudio2),
            9 => Some(Self::XAudio2MasteringVoice),
            10 => Some(Self::XAudio2SourceVoice),
            11 => Some(Self::D3DBlob),
            12 => Some(Self::D3D12RootSignatureDeserializer),
            13 => Some(Self::D3D12VersionedRootSignatureDeserializer),
            14 => Some(Self::D3D12Device),
            15 => Some(Self::D3D12Heap),
            16 => Some(Self::D3D12Resource),
            17 => Some(Self::D3D12DescriptorHeap),
            18 => Some(Self::D3D12CommandQueue),
            19 => Some(Self::D3D12CommandAllocator),
            20 => Some(Self::D3D12GraphicsCommandList),
            21 => Some(Self::D3D12Fence),
            22 => Some(Self::D3D12RootSignature),
            23 => Some(Self::D3D12PipelineState),
            24 => Some(Self::DStorageFactoryX),
            25 => Some(Self::D3D12QueryHeap),
            26 => Some(Self::D3D12CommandSignature),
            27 => Some(Self::XSystemSandboxApi),
            28 => Some(Self::AcpHal),
            29 => Some(Self::XAsyncTaskQueueApi),
            30 => Some(Self::XUserApi),
            31 => Some(Self::XUserGamertagApi),
            32 => Some(Self::XGameSaveApi),
            33 => Some(Self::GameInputDevice),
            34 => Some(Self::XNetworkingApi),
            35 => Some(Self::XPackageApi),
            36 => Some(Self::XStoreApi),
            37 => Some(Self::XGameApi),
            38 => Some(Self::XPersistentLocalStorageApi),
            39 => Some(Self::XDisplayHdrApi),
            40 => Some(Self::XSpeechSynthesizerApi),
            41 => Some(Self::WasapiClassFactory),
            42 => Some(Self::MMDeviceEnumerator),
            43 => Some(Self::MMDeviceCollection),
            44 => Some(Self::MMDevice),
            45 => Some(Self::AudioFormatEnumerator),
            46 => Some(Self::SpatialAudioClient),
            47 => Some(Self::SpatialAudioObjectRenderStream),
            48 => Some(Self::SpatialAudioObject),
            49 => Some(Self::AudioClient),
            50 => Some(Self::AudioRenderClient),
            51 => Some(Self::PropertyStore),
            52 => Some(Self::XAudio2SubmixVoice),
            53 => Some(Self::XGameRuntimeFeatureApi),
            54 => Some(Self::DxgiDevice),
            55 => Some(Self::DxgiAdapter),
            56 => Some(Self::DxgiOutput),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub(crate) const fn registry_index(self) -> usize {
        (self as usize) - 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComLifetimeModel {
    IUnknown,
    RefCounted,
    DestroySlot(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ComReturnConvention {
    Scalar,
    HiddenPointerAfterThis,
    HiddenPointerFirst,
}

impl ComReturnConvention {
    #[must_use]
    pub const fn has_hidden_pointer(self) -> bool {
        matches!(
            self,
            Self::HiddenPointerAfterThis | Self::HiddenPointerFirst
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComMethodSpec {
    pub arg_count: u8,
    pub float_arg_mask: u16,
    pub return_convention: ComReturnConvention,
}

impl ComMethodSpec {
    #[must_use]
    pub const fn int_args(arg_count: u8) -> Self {
        Self {
            arg_count,
            float_arg_mask: 0,
            return_convention: ComReturnConvention::Scalar,
        }
    }

    #[must_use]
    pub const fn with_float_args(arg_count: u8, float_arg_mask: u16) -> Self {
        Self {
            arg_count,
            float_arg_mask,
            return_convention: ComReturnConvention::Scalar,
        }
    }

    #[must_use]
    pub const fn hidden_ptr_args(arg_count: u8) -> Self {
        Self {
            arg_count,
            float_arg_mask: 0,
            return_convention: ComReturnConvention::HiddenPointerAfterThis,
        }
    }

    #[must_use]
    pub const fn hidden_ptr_first_args(arg_count: u8) -> Self {
        Self {
            arg_count,
            float_arg_mask: 0,
            return_convention: ComReturnConvention::HiddenPointerFirst,
        }
    }

    #[must_use]
    pub const fn hidden_ptr_float_args(arg_count: u8, float_arg_mask: u16) -> Self {
        Self {
            arg_count,
            float_arg_mask,
            return_convention: ComReturnConvention::HiddenPointerAfterThis,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComInterfaceSpec {
    pub id: ComInterfaceId,
    pub name: &'static str,
    pub lifetime: ComLifetimeModel,
    pub slot_count: u16,
    pub methods: &'static [ComMethodSpec],
}

pub(crate) const fn m(arg_count: u8) -> ComMethodSpec {
    ComMethodSpec::int_args(arg_count)
}

pub(crate) const fn mf(arg_count: u8, float_arg_mask: u16) -> ComMethodSpec {
    ComMethodSpec::with_float_args(arg_count, float_arg_mask)
}

pub(crate) const fn mr(arg_count: u8) -> ComMethodSpec {
    ComMethodSpec::hidden_ptr_args(arg_count)
}

pub(crate) const fn mrf(arg_count: u8) -> ComMethodSpec {
    ComMethodSpec::hidden_ptr_first_args(arg_count)
}

pub(crate) const fn join_methods<const A: usize, const B: usize, const N: usize>(
    first: [ComMethodSpec; A],
    second: [ComMethodSpec; B],
) -> [ComMethodSpec; N] {
    assert!(A + B == N);
    let mut out = [m(0); N];
    let mut i = 0;
    while i < A {
        out[i] = first[i];
        i += 1;
    }
    let mut j = 0;
    while j < B {
        out[A + j] = second[j];
        j += 1;
    }
    out
}

pub(crate) const fn join_and_pad_methods<const A: usize, const B: usize, const N: usize>(
    first: [ComMethodSpec; A],
    second: [ComMethodSpec; B],
    fill: ComMethodSpec,
) -> [ComMethodSpec; N] {
    assert!(A + B <= N);
    let mut out = [fill; N];
    let mut i = 0;
    while i < A {
        out[i] = first[i];
        i += 1;
    }
    let mut j = 0;
    while j < B {
        out[A + j] = second[j];
        j += 1;
    }
    out
}

pub(crate) const fn join_pad_with_slots<
    const A: usize,
    const B: usize,
    const K: usize,
    const N: usize,
>(
    first: [ComMethodSpec; A],
    second: [ComMethodSpec; B],
    fill: ComMethodSpec,
    overrides: [(usize, ComMethodSpec); K],
) -> [ComMethodSpec; N] {
    let defined_end = A + B;
    assert!(defined_end <= N);
    let mut out = join_and_pad_methods(first, second, fill);
    let mut i = 0;
    while i < K {
        let (slot, spec) = overrides[i];
        assert!(slot >= defined_end && slot < N);
        let mut prev = 0;
        while prev < i {
            assert!(overrides[prev].0 != slot);
            prev += 1;
        }
        out[slot] = spec;
        i += 1;
    }
    out
}

pub(crate) const IUNKNOWN_BASE_METHODS: [ComMethodSpec; 3] = [m(2), m(0), m(0)];
pub(crate) const REF_COUNTED_BASE_METHODS: [ComMethodSpec; 2] = [m(0), m(0)];
