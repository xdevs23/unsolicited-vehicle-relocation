// SPDX-License-Identifier: MIT

use crate::state::CbvSrvUavDescriptor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageDescriptorAccess {
    Srv,
    Uav,
    RawTSharp,
}

impl CbvSrvUavDescriptor {
    #[must_use]
    pub(crate) fn resolve_raw_access_at_binding(
        self,
        binding: Option<u32>,
        storage_image_bindings: &[u32],
    ) -> Self {
        match self {
            Self::Image {
                resource_handle,
                access: ImageDescriptorAccess::RawTSharp,
                view,
            } => {
                let binds_storage =
                    binding.is_some_and(|b| storage_image_bindings.binary_search(&b).is_ok());
                Self::Image {
                    resource_handle,
                    access: if binds_storage {
                        ImageDescriptorAccess::Uav
                    } else {
                        ImageDescriptorAccess::Srv
                    },
                    view,
                }
            }
            other => other,
        }
    }
}
