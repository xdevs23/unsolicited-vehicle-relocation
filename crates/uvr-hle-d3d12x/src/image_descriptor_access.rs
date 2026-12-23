// SPDX-License-Identifier: MIT

use crate::state::CbvSrvUavDescriptor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageDescriptorAccess {
    Srv,
    Uav,
    RawTSharp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct FixedImageBindings<'a> {
    pub sampled: &'a [u32],
    pub storage: &'a [u32],
}

impl FixedImageBindings<'static> {
    pub(crate) const EMPTY: Self = Self {
        sampled: &[],
        storage: &[],
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageTableRoute {
    pub sampled: bool,
    pub storage: bool,
}

impl ImageTableRoute {
    #[must_use]
    pub(crate) fn for_binding(
        access: ImageDescriptorAccess,
        binding: Option<u32>,
        bindings: FixedImageBindings<'_>,
    ) -> Self {
        let binds_sampled = binding.is_some_and(|b| bindings.sampled.binary_search(&b).is_ok());
        let binds_storage = binding.is_some_and(|b| bindings.storage.binary_search(&b).is_ok());
        match access {
            ImageDescriptorAccess::Srv => Self {
                sampled: true,
                storage: false,
            },
            ImageDescriptorAccess::Uav => {
                if binds_sampled || binds_storage {
                    Self {
                        sampled: binds_sampled,
                        storage: binds_storage,
                    }
                } else {
                    Self {
                        sampled: false,
                        storage: true,
                    }
                }
            }
            ImageDescriptorAccess::RawTSharp => {
                if binds_sampled || binds_storage {
                    Self {
                        sampled: binds_sampled,
                        storage: binds_storage,
                    }
                } else {
                    Self {
                        sampled: true,
                        storage: false,
                    }
                }
            }
        }
    }
}

impl CbvSrvUavDescriptor {
    pub(crate) fn route_at_binding(
        self,
        binding: Option<u32>,
        bindings: FixedImageBindings<'_>,
    ) -> impl Iterator<Item = Self> {
        let pair = match self {
            Self::Image {
                resource_handle,
                access,
                view,
            } => {
                let route = ImageTableRoute::for_binding(access, binding, bindings);
                let sampled = route.sampled.then_some(Self::Image {
                    resource_handle,
                    access: ImageDescriptorAccess::Srv,
                    view,
                });
                let storage = route.storage.then_some(Self::Image {
                    resource_handle,
                    access: ImageDescriptorAccess::Uav,
                    view,
                });
                [sampled, storage]
            }
            other => [Some(other), None],
        };
        pair.into_iter().flatten()
    }
}
