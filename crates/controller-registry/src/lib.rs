// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/registry.rs"));

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use controller_core::{GuestConfig, HostConfig};

    use crate::{guest_modules, host_modules};

    #[test]
    fn registry_wires_matching_unique_host_and_guest_modules() {
        let host = host_modules(&HostConfig::default());
        let guest = guest_modules(&GuestConfig::default());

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
