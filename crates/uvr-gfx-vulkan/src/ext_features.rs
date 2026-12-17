// SPDX-License-Identifier: MIT

use std::ffi::{CStr, c_void};
use std::ptr;

use ash::vk;

pub const VK_KHR_MAINTENANCE_9_EXTENSION_NAME: &CStr = c"VK_KHR_maintenance9";
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_584_000);

pub const VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME: &CStr =
    c"VK_EXT_vertex_attribute_robustness";
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT:
    vk::StructureType = vk::StructureType::from_raw(1_000_608_000);

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct PhysicalDeviceMaintenance9FeaturesKHR {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub maintenance9: vk::Bool32,
}

impl Default for PhysicalDeviceMaintenance9FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR,
            p_next: ptr::null_mut(),
            maintenance9: vk::FALSE,
        }
    }
}

impl PhysicalDeviceMaintenance9FeaturesKHR {
    #[must_use]
    pub const fn maintenance9(mut self, enabled: bool) -> Self {
        self.maintenance9 = if enabled { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `PhysicalDeviceMaintenance9FeaturesKHR` is `#[repr(C)]` with `s_type` and `p_next` as its first two fields matching `vk::BaseOutStructure`, and `Default` initializes `s_type` to `STRUCTURE_TYPE`.
unsafe impl vk::TaggedStructure for PhysicalDeviceMaintenance9FeaturesKHR {
    const STRUCTURE_TYPE: vk::StructureType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR;
}

// SAFETY: `VkPhysicalDeviceMaintenance9FeaturesKHR` extends `VkPhysicalDeviceFeatures2` in `VK_KHR_maintenance9`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDeviceMaintenance9FeaturesKHR {}

// SAFETY: `VkPhysicalDeviceMaintenance9FeaturesKHR` extends `VkDeviceCreateInfo` in `VK_KHR_maintenance9`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceMaintenance9FeaturesKHR {}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct PhysicalDeviceVertexAttributeRobustnessFeaturesEXT {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub vertex_attribute_robustness: vk::Bool32,
}

impl Default for PhysicalDeviceVertexAttributeRobustnessFeaturesEXT {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT,
            p_next: ptr::null_mut(),
            vertex_attribute_robustness: vk::FALSE,
        }
    }
}

impl PhysicalDeviceVertexAttributeRobustnessFeaturesEXT {
    #[must_use]
    pub const fn vertex_attribute_robustness(mut self, enabled: bool) -> Self {
        self.vertex_attribute_robustness = if enabled { vk::TRUE } else { vk::FALSE };
        self
    }
}

// SAFETY: `PhysicalDeviceVertexAttributeRobustnessFeaturesEXT` is `#[repr(C)]` with `s_type` and `p_next` as its first two fields matching `vk::BaseOutStructure`, and `Default` initializes `s_type` to `STRUCTURE_TYPE`.
unsafe impl vk::TaggedStructure for PhysicalDeviceVertexAttributeRobustnessFeaturesEXT {
    const STRUCTURE_TYPE: vk::StructureType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT;
}

// SAFETY: `VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT` extends `VkPhysicalDeviceFeatures2` in `VK_EXT_vertex_attribute_robustness`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2
    for PhysicalDeviceVertexAttributeRobustnessFeaturesEXT
{
}

// SAFETY: `VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT` extends `VkDeviceCreateInfo` in `VK_EXT_vertex_attribute_robustness`.
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDeviceVertexAttributeRobustnessFeaturesEXT {}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, offset_of, size_of};
    use std::ptr;

    use ash::vk::{self, TaggedStructure};

    use super::{
        PhysicalDeviceMaintenance9FeaturesKHR, PhysicalDeviceVertexAttributeRobustnessFeaturesEXT,
        VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME, VK_KHR_MAINTENANCE_9_EXTENSION_NAME,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT,
    };

    #[test]
    fn extension_feature_structs_match_vulkan_c_abi_and_chain_on_features2() {
        assert_eq!(VK_KHR_MAINTENANCE_9_EXTENSION_NAME, c"VK_KHR_maintenance9");
        assert_eq!(
            VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME,
            c"VK_EXT_vertex_attribute_robustness"
        );
        assert_eq!(
            size_of::<PhysicalDeviceMaintenance9FeaturesKHR>(),
            size_of::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>>()
        );
        assert_eq!(
            align_of::<PhysicalDeviceMaintenance9FeaturesKHR>(),
            align_of::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>>()
        );
        assert_eq!(offset_of!(PhysicalDeviceMaintenance9FeaturesKHR, s_type), 0);
        assert_eq!(
            offset_of!(PhysicalDeviceMaintenance9FeaturesKHR, p_next),
            offset_of!(vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>, p_next)
        );
        assert_eq!(
            offset_of!(PhysicalDeviceMaintenance9FeaturesKHR, maintenance9),
            offset_of!(
                vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>,
                maintenance5
            )
        );
        assert_eq!(
            PhysicalDeviceMaintenance9FeaturesKHR::STRUCTURE_TYPE,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR
        );

        assert_eq!(
            size_of::<PhysicalDeviceVertexAttributeRobustnessFeaturesEXT>(),
            size_of::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>>()
        );
        assert_eq!(
            align_of::<PhysicalDeviceVertexAttributeRobustnessFeaturesEXT>(),
            align_of::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>>()
        );
        assert_eq!(
            offset_of!(PhysicalDeviceVertexAttributeRobustnessFeaturesEXT, s_type),
            0
        );
        assert_eq!(
            offset_of!(PhysicalDeviceVertexAttributeRobustnessFeaturesEXT, p_next),
            offset_of!(vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>, p_next)
        );
        assert_eq!(
            offset_of!(
                PhysicalDeviceVertexAttributeRobustnessFeaturesEXT,
                vertex_attribute_robustness
            ),
            offset_of!(
                vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>,
                maintenance5
            )
        );
        assert_eq!(
            PhysicalDeviceVertexAttributeRobustnessFeaturesEXT::STRUCTURE_TYPE,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT
        );

        let mut m9 = PhysicalDeviceMaintenance9FeaturesKHR::default().maintenance9(true);
        let mut var = PhysicalDeviceVertexAttributeRobustnessFeaturesEXT::default()
            .vertex_attribute_robustness(true);
        assert_eq!(
            m9.s_type,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR
        );
        assert_eq!(m9.maintenance9, vk::TRUE);
        assert_eq!(
            var.s_type,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT
        );
        assert_eq!(var.vertex_attribute_robustness, vk::TRUE);

        let m9_ptr = ptr::from_mut(&mut m9).cast();
        let var_ptr = ptr::from_mut(&mut var).cast();
        let features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut m9)
            .push_next(&mut var);
        assert_eq!(features2.p_next, var_ptr);
        assert_eq!(var.p_next, m9_ptr);
        assert!(m9.p_next.is_null());
    }
}
