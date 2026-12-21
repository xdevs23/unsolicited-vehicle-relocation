// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::arg_u32_at;
use uvr_runtime_core::ComCallOutcome;

use crate::error::HRESULT_E_NOTIMPL;
use crate::xgameruntime::com_outcome;
use crate::xgr_wire::query_single_interface;

pub(crate) const API_XGAMERUNTIME_FEATURE: [u8; 16] = [
    0x87, 0xfe, 0x36, 0x88, 0xb9, 0xed, 0xe3, 0x4f, 0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum XGameRuntimeFeature {
    XAccessibility = 0,
    XAppCapture = 1,
    XAsync = 2,
    XAsyncProvider = 3,
    XDisplay = 4,
    XGame = 5,
    XGameInvite = 6,
    XGameSave = 7,
    XGameUI = 8,
    XLauncher = 9,
    XNetworking = 10,
    XPackage = 11,
    XPersistentLocalStorage = 12,
    XSpeechSynthesizer = 13,
    XStore = 14,
    XSystem = 15,
    XTaskQueue = 16,
    XThread = 17,
    XUser = 18,
    XError = 19,
    XGameEvent = 20,
}

impl XGameRuntimeFeature {
    #[must_use]
    pub(crate) const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::XAccessibility),
            1 => Some(Self::XAppCapture),
            2 => Some(Self::XAsync),
            3 => Some(Self::XAsyncProvider),
            4 => Some(Self::XDisplay),
            5 => Some(Self::XGame),
            6 => Some(Self::XGameInvite),
            7 => Some(Self::XGameSave),
            8 => Some(Self::XGameUI),
            9 => Some(Self::XLauncher),
            10 => Some(Self::XNetworking),
            11 => Some(Self::XPackage),
            12 => Some(Self::XPersistentLocalStorage),
            13 => Some(Self::XSpeechSynthesizer),
            14 => Some(Self::XStore),
            15 => Some(Self::XSystem),
            16 => Some(Self::XTaskQueue),
            17 => Some(Self::XThread),
            18 => Some(Self::XUser),
            19 => Some(Self::XError),
            20 => Some(Self::XGameEvent),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn is_available(self) -> bool {
        matches!(
            self,
            Self::XAsync
                | Self::XAsyncProvider
                | Self::XDisplay
                | Self::XGame
                | Self::XGameSave
                | Self::XNetworking
                | Self::XPackage
                | Self::XPersistentLocalStorage
                | Self::XSpeechSynthesizer
                | Self::XStore
                | Self::XSystem
                | Self::XTaskQueue
                | Self::XUser
        )
    }
}

pub(crate) fn invoke_feature_com(handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
    match slot {
        0 => query_single_interface(
            handle,
            ComInterfaceId::XGameRuntimeFeatureApi,
            &[API_XGAMERUNTIME_FEATURE],
            args,
        ),
        3 => {
            let available = arg_u32_at(args, 0)
                .and_then(XGameRuntimeFeature::from_u32)
                .is_some_and(XGameRuntimeFeature::is_available);
            com_outcome(u64::from(available), None)
        }
        _ => com_outcome(HRESULT_E_NOTIMPL, None),
    }
}
