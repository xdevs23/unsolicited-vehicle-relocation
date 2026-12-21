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

macro_rules! define_xgr_features {
    ($($variant:ident = $value:literal => $available:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u32)]
        pub(crate) enum XGameRuntimeFeature {
            $($variant = $value),+
        }

        impl XGameRuntimeFeature {
            #[must_use]
            pub(crate) const fn from_u32(raw: u32) -> Option<Self> {
                match raw {
                    $($value => Some(Self::$variant),)+
                    _ => None,
                }
            }

            #[must_use]
            pub(crate) const fn is_available(self) -> bool {
                match self {
                    $(Self::$variant => $available,)+
                }
            }
        }
    };
}

define_xgr_features! {
    XAccessibility = 0 => false,
    XAppCapture = 1 => false,
    XAsync = 2 => true,
    XAsyncProvider = 3 => true,
    XDisplay = 4 => true,
    XGame = 5 => true,
    XGameInvite = 6 => false,
    XGameSave = 7 => true,
    XGameUI = 8 => false,
    XLauncher = 9 => false,
    XNetworking = 10 => true,
    XPackage = 11 => true,
    XPersistentLocalStorage = 12 => true,
    XSpeechSynthesizer = 13 => true,
    XStore = 14 => true,
    XSystem = 15 => true,
    XTaskQueue = 16 => true,
    XThread = 17 => false,
    XUser = 18 => true,
    XError = 19 => true,
    XGameEvent = 20 => false,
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
