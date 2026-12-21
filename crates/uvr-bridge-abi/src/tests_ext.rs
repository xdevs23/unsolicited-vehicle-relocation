// SPDX-License-Identifier: MIT

use crate::{COM_INTERFACE_SPECS, ComInterfaceId, ComLifetimeModel, ComMethodSpec};

#[test]
fn xgameruntime_feature_api_spec_matches_abi() {
    let Some(spec) = COM_INTERFACE_SPECS
        .iter()
        .find(|s| s.id == ComInterfaceId::XGameRuntimeFeatureApi)
    else {
        panic!("missing IXGameRuntimeFeatureApi interface spec");
    };
    assert_eq!(spec.name, "IXGameRuntimeFeatureApi");
    assert_eq!(spec.lifetime, ComLifetimeModel::IUnknown);
    assert_eq!(spec.slot_count, 4);
    assert_eq!(spec.methods[0], ComMethodSpec::int_args(2));
    assert_eq!(spec.methods[1], ComMethodSpec::int_args(0));
    assert_eq!(spec.methods[2], ComMethodSpec::int_args(0));
    assert_eq!(spec.methods[3], ComMethodSpec::int_args(1));
}
