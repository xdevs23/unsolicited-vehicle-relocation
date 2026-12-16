// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use controller_core::{
    GuestConfig, GuestModule, GuestModuleFactory, HostConfig, HostModule, HostModuleFactory,
};
use uvr_registry_core::RegistryError;

include!(concat!(env!("OUT_DIR"), "/registry.rs"));

pub fn host_modules(cfg: &HostConfig) -> Result<Vec<Box<dyn HostModule>>, RegistryError> {
    let store = build_store();
    let factories = store.all::<HostModuleFactory>()?;
    Ok(factories.into_iter().map(|factory| factory(cfg)).collect())
}

pub fn guest_modules(cfg: &GuestConfig) -> Result<Vec<Box<dyn GuestModule>>, RegistryError> {
    let store = build_store();
    let factories = store.all::<GuestModuleFactory>()?;
    Ok(factories.into_iter().map(|factory| factory(cfg)).collect())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use controller_core::{GuestConfig, HostConfig};

    use crate::{guest_modules, host_modules};

    #[test]
    fn registry_wires_matching_unique_host_and_guest_modules() {
        let host = match host_modules(&HostConfig::default()) {
            Ok(host) => host,
            Err(err) => panic!("unexpected error building host modules: {err}"),
        };
        let guest = match guest_modules(&GuestConfig::default()) {
            Ok(guest) => guest,
            Err(err) => panic!("unexpected error building guest modules: {err}"),
        };

        assert_eq!(host.len(), 2);
        assert_eq!(host.len(), guest.len());

        let mut host_ids = BTreeSet::new();
        let mut priorities = BTreeSet::new();
        for module in &host {
            assert_ne!(module.id(), "");
            assert!(host_ids.insert(module.id()));
            assert!(priorities.insert(module.priority()));
        }

        let mut guest_ids = BTreeSet::new();
        for module in &guest {
            assert_ne!(module.id(), "");
            assert!(guest_ids.insert(module.id()));
        }

        assert_eq!(host_ids, guest_ids);
    }
}
