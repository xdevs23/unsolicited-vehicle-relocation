// SPDX-License-Identifier: MIT
use std::collections::HashSet;
use std::os::fd::RawFd;
use std::path::PathBuf;

use uvr_registry_core::Capability;

use crate::error::ModuleError;

#[derive(Debug, Clone)]
pub struct HostConfig {
    pub dev_root: PathBuf,
    pub sys_root: PathBuf,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            dev_root: PathBuf::from("/dev"),
            sys_root: PathBuf::from("/sys"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GuestConfig {
    pub dev_root: PathBuf,
}

impl Default for GuestConfig {
    fn default() -> Self {
        Self {
            dev_root: PathBuf::from("/dev"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostEvent {
    DeviceAdded {
        device_id: u32,
        fd: RawFd,
        physical_key: Option<String>,
        descriptor: Vec<u8>,
    },
    DeviceRemoved {
        device_id: u32,
    },
    Payload {
        device_id: u32,
        payload: Vec<u8>,
    },
}

pub trait HostModule {
    fn id(&self) -> &'static str;
    fn priority(&self) -> u32;
    fn watch_dirs(&self) -> Vec<PathBuf>;
    fn sync_devices(
        &mut self,
        claimed_keys: &HashSet<String>,
        alloc_id: &mut dyn FnMut() -> u32,
    ) -> Vec<HostEvent>;
    fn on_readable(&mut self, device_id: u32) -> Vec<HostEvent>;
    fn on_guest_payload(&mut self, device_id: u32, payload: &[u8]) -> Vec<HostEvent>;
    fn remove_device(&mut self, device_id: u32);
}

pub trait GuestModule {
    fn id(&self) -> &'static str;
    fn is_available(&self) -> bool;
    fn add_device(
        &mut self,
        device_id: u32,
        descriptor: &[u8],
    ) -> Result<Option<RawFd>, ModuleError>;
    fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError>;
    fn on_readable(&mut self, device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError>;
    fn remove_device(&mut self, device_id: u32);
}

pub type HostModuleBuilder = fn(&HostConfig) -> Box<dyn HostModule>;
pub type GuestModuleBuilder = fn(&GuestConfig) -> Box<dyn GuestModule>;

pub struct HostModuleFactory;

impl Capability for HostModuleFactory {
    type Object = HostModuleBuilder;
}

pub struct GuestModuleFactory;

impl Capability for GuestModuleFactory {
    type Object = GuestModuleBuilder;
}
