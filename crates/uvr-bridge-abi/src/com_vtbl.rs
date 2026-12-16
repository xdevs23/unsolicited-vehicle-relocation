// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};

use crate::com::{COM_INTERFACE_SPECS, ComInterfaceId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ComProxyHeader {
    pub vtbl: u64,
    pub refs: i32,
    pub iface_id: u32,
    pub handle: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ComVtblEntry {
    pub iface_id: u32,
    pub reserved: u32,
    pub vtbl: u64,
}

const COM_INTERFACE_COUNT: usize = COM_INTERFACE_SPECS.len();

static REGISTERED_COM_VTBLS: [AtomicU64; COM_INTERFACE_COUNT] =
    [const { AtomicU64::new(0) }; COM_INTERFACE_COUNT];

#[must_use]
pub fn register_com_vtables(entries: &[ComVtblEntry]) -> bool {
    if entries.is_empty() || entries.len() > COM_INTERFACE_COUNT {
        return false;
    }
    let mut staged = [0u64; COM_INTERFACE_COUNT];
    for entry in entries {
        if entry.reserved != 0 || entry.vtbl == 0 {
            return false;
        }
        let Some(iface) = ComInterfaceId::from_u32(entry.iface_id) else {
            return false;
        };
        let slot = iface.registry_index();
        if staged[slot] != 0 {
            return false;
        }
        staged[slot] = entry.vtbl;
    }
    for (slot, addr) in staged.into_iter().enumerate() {
        REGISTERED_COM_VTBLS[slot].store(addr, Ordering::Release);
    }
    true
}

#[must_use]
pub fn registered_com_vtbl(iface: ComInterfaceId) -> Option<u64> {
    let addr = REGISTERED_COM_VTBLS[iface.registry_index()].load(Ordering::Acquire);
    if addr == 0 { None } else { Some(addr) }
}

pub fn clear_com_vtables() {
    for slot in &REGISTERED_COM_VTBLS {
        slot.store(0, Ordering::Release);
    }
}
