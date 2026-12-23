// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{ImageHandle, PixelFormat};

use crate::abi::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12ResourceDesc, effective_mip_levels};
use crate::resource_image::decode_resource_format;
use crate::state::{evict_map_key, evict_set_key};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DepthTexelWidth {
    Bits16,
    Bits32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AliasAspect {
    Color,
    Depth,
}

#[must_use]
pub(crate) const fn classify_alias_format(
    format: PixelFormat,
) -> Option<(AliasAspect, DepthTexelWidth)> {
    match format {
        PixelFormat::R16Unorm | PixelFormat::R16Uint | PixelFormat::R16Sint => {
            Some((AliasAspect::Color, DepthTexelWidth::Bits16))
        }
        PixelFormat::D16Unorm | PixelFormat::D16UnormS8Uint => {
            Some((AliasAspect::Depth, DepthTexelWidth::Bits16))
        }
        PixelFormat::R32Float | PixelFormat::R32Uint | PixelFormat::R32Sint => {
            Some((AliasAspect::Color, DepthTexelWidth::Bits32))
        }
        PixelFormat::D32Float | PixelFormat::D32FloatS8X24Uint => {
            Some((AliasAspect::Depth, DepthTexelWidth::Bits32))
        }
        _ => None,
    }
}

#[must_use]
pub(crate) fn classify_alias_resource(
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
) -> Option<(AliasAspect, DepthTexelWidth)> {
    if desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.sample_desc.count > 1 {
        return None;
    }
    classify_alias_format(decode_resource_format(desc, used_as_dsv))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct AliasGroupKey {
    pub(crate) gpu_va: u64,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) array_layers: u32,
    pub(crate) mip_levels: u32,
    pub(crate) texel_width: DepthTexelWidth,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AliasIdentity {
    pub(crate) key: AliasGroupKey,
    pub(crate) aspect: AliasAspect,
}

impl AliasIdentity {
    #[must_use]
    pub(crate) fn from_resource(
        gpu_va: u64,
        desc: &D3D12ResourceDesc,
        used_as_dsv: bool,
    ) -> Option<Self> {
        if gpu_va == 0 {
            return None;
        }
        let (aspect, texel_width) = classify_alias_resource(desc, used_as_dsv)?;
        Some(Self {
            key: AliasGroupKey {
                gpu_va,
                width: desc.width,
                height: desc.height.max(1),
                array_layers: u32::from(desc.depth_or_array_size.max(1)),
                mip_levels: effective_mip_levels(desc).max(1),
                texel_width,
            },
            aspect,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AliasMember {
    image: ImageHandle,
    aspect: AliasAspect,
    content_version: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct AliasGroup {
    members: Vec<AliasMember>,
    latest_version: u64,
}

impl AliasGroup {
    fn member_mut(&mut self, image: ImageHandle) -> Option<&mut AliasMember> {
        self.members.iter_mut().find(|m| m.image == image)
    }

    fn pairs_color_with_depth(&self) -> bool {
        [AliasAspect::Color, AliasAspect::Depth]
            .iter()
            .all(|&aspect| self.members.iter().any(|m| m.aspect == aspect))
    }
}

struct MemberUndo {
    image: ImageHandle,
    before_version: u64,
    after_version: u64,
}

pub(crate) struct AliasGroupUndo {
    key: AliasGroupKey,
    members: Vec<MemberUndo>,
}

#[derive(Default)]
pub(crate) struct DepthColorAliasTracker {
    groups: HashMap<AliasGroupKey, AliasGroup>,
    keys: HashMap<ImageHandle, AliasGroupKey>,
    paired: HashSet<ImageHandle>,
    planned: HashMap<AliasGroupKey, AliasGroup>,
}

impl DepthColorAliasTracker {
    fn refresh_pairing(&mut self, key: &AliasGroupKey) {
        let Some(group) = self.groups.get(key) else {
            return;
        };
        let images = group.members.iter().map(|m| m.image);
        if group.pairs_color_with_depth() {
            self.paired.extend(images);
        } else {
            for image in images {
                evict_set_key(&mut self.paired, &image);
            }
        }
    }

    pub(crate) fn register(&mut self, image: ImageHandle, identity: AliasIdentity) {
        self.remove(image);
        self.keys.extend([(image, identity.key)]);
        self.groups
            .entry(identity.key)
            .or_default()
            .members
            .push(AliasMember {
                image,
                aspect: identity.aspect,
                content_version: 0,
            });
        self.refresh_pairing(&identity.key);
    }

    pub(crate) fn remove(&mut self, image: ImageHandle) {
        let Some(key) = self.keys.remove(&image) else {
            return;
        };
        evict_set_key(&mut self.paired, &image);
        if let Some(group) = self.groups.get_mut(&key) {
            group.members.retain(|m| m.image != image);
            group.latest_version = group
                .members
                .iter()
                .map(|m| m.content_version)
                .max()
                .unwrap_or(0);
            if group.members.is_empty() {
                evict_map_key(&mut self.groups, &key);
            }
        }
        self.refresh_pairing(&key);
    }

    #[must_use]
    pub(crate) fn content_version(&self, image: ImageHandle) -> Option<u64> {
        self.groups
            .get(self.keys.get(&image)?)?
            .members
            .iter()
            .find(|m| m.image == image)
            .map(|m| m.content_version)
    }

    pub(crate) fn set_content_version(&mut self, image: ImageHandle, version: u64) {
        if version == 0 {
            return;
        }
        let Some(key) = self.keys.get(&image) else {
            return;
        };
        let Some(group) = self.groups.get_mut(key) else {
            return;
        };
        if let Some(member) = group.member_mut(image) {
            let updated = member.content_version.max(version);
            member.content_version = updated;
            group.latest_version = group.latest_version.max(updated);
        }
    }

    pub(crate) fn inherit_contents(&mut self, from: ImageHandle, to: ImageHandle) {
        let Some(key) = self.keys.get(&to).filter(|key| {
            self.keys
                .get(&from)
                .is_some_and(|from_key| from_key == *key)
        }) else {
            return;
        };
        let Some(group) = self.groups.get_mut(key) else {
            return;
        };
        let inherited = group.member_mut(from).map(|m| m.content_version);
        if let (Some(version), Some(member)) = (inherited, group.member_mut(to)) {
            member.content_version = version;
        }
    }

    pub(crate) fn record_committed_write(&mut self, image: ImageHandle) {
        let is_paired = self.is_in_paired_group(image);
        let Some(key) = self.keys.get(&image) else {
            return;
        };
        let Some(group) = self.groups.get_mut(key) else {
            return;
        };
        let next = group.latest_version.saturating_add(1);
        if (!is_paired || group.latest_version == 0)
            && let Some(member) = group.member_mut(image)
        {
            member.content_version = next;
            group.latest_version = next;
        }
    }

    #[must_use]
    pub(crate) fn has_written_paired_sibling(&self, image: ImageHandle) -> bool {
        if !self.is_in_paired_group(image) {
            return false;
        }
        let Some(key) = self.keys.get(&image) else {
            return false;
        };
        self.groups.get(key).is_some_and(|group| {
            group
                .members
                .iter()
                .any(|m| m.image != image && m.content_version > 0)
        })
    }

    #[must_use]
    pub(crate) fn has_paired_groups(&self) -> bool {
        !self.paired.is_empty()
    }

    #[must_use]
    pub(crate) fn is_in_paired_group(&self, image: ImageHandle) -> bool {
        self.paired.contains(&image)
    }

    pub(crate) fn paired_images(&self) -> impl Iterator<Item = ImageHandle> + '_ {
        self.paired.iter().copied()
    }

    #[must_use]
    pub(crate) fn group_key(&self, image: ImageHandle) -> Option<AliasGroupKey> {
        self.keys.get(&image).copied()
    }

    #[must_use]
    pub(crate) fn aspect(&self, image: ImageHandle) -> Option<AliasAspect> {
        self.groups
            .get(self.keys.get(&image)?)?
            .members
            .iter()
            .find(|m| m.image == image)
            .map(|m| m.aspect)
    }

    pub(crate) fn paired_siblings(
        &self,
        image: ImageHandle,
    ) -> impl Iterator<Item = ImageHandle> + '_ {
        self.keys
            .get(&image)
            .filter(|_| self.is_in_paired_group(image))
            .and_then(|key| self.groups.get(key))
            .into_iter()
            .flat_map(|group| &group.members)
            .map(|m| m.image)
            .filter(move |&sibling| sibling != image)
    }

    fn plan_group_mut(&mut self, image: ImageHandle) -> Option<&mut AliasGroup> {
        let key = self.keys.get(&image)?;
        let group = self.groups.get_mut(key)?;
        if !self.planned.contains_key(key) {
            self.planned.extend([(*key, group.clone())]);
        }
        Some(group)
    }

    #[must_use]
    pub(crate) fn plan_refresh(&mut self, image: ImageHandle) -> Option<ImageHandle> {
        if !self.is_in_paired_group(image) {
            return None;
        }
        let group = self.plan_group_mut(image)?;
        let latest = group.latest_version;
        if group.member_mut(image)?.content_version == latest {
            return None;
        }
        let source = group
            .members
            .iter()
            .find(|m| m.content_version == latest)?
            .image;
        group.member_mut(image)?.content_version = latest;
        Some(source)
    }

    pub(crate) fn plan_write(&mut self, image: ImageHandle) {
        let Some(group) = self.plan_group_mut(image) else {
            return;
        };
        let next = group.latest_version.saturating_add(1);
        if let Some(member) = group.member_mut(image) {
            member.content_version = next;
            group.latest_version = next;
        }
    }

    #[must_use]
    pub(crate) fn finish_plan(&mut self) -> Vec<AliasGroupUndo> {
        self.planned
            .drain()
            .filter_map(|(key, before)| {
                let planned = self.groups.get(&key)?;
                let members: Vec<MemberUndo> = planned
                    .members
                    .iter()
                    .filter_map(|after| {
                        let prev = before
                            .members
                            .iter()
                            .find(|m| m.image == after.image)
                            .map_or(0, |m| m.content_version);
                        (prev != after.content_version).then_some(MemberUndo {
                            image: after.image,
                            before_version: prev,
                            after_version: after.content_version,
                        })
                    })
                    .collect();
                (!members.is_empty()).then_some(AliasGroupUndo { key, members })
            })
            .collect()
    }

    pub(crate) fn undo_plan(&mut self, undo: Vec<AliasGroupUndo>) {
        for AliasGroupUndo { key, members } in undo {
            let Some(group) = self.groups.get_mut(&key) else {
                continue;
            };
            let mut restored_any = false;
            for entry in members {
                if let Some(member) = group.member_mut(entry.image)
                    && member.content_version == entry.after_version
                {
                    member.content_version = entry.before_version;
                    restored_any = true;
                }
            }
            if restored_any {
                group.latest_version = group
                    .members
                    .iter()
                    .map(|m| m.content_version)
                    .max()
                    .unwrap_or(0);
            }
        }
    }
}

#[cfg(test)]
#[path = "tests_depth_color_alias.rs"]
mod tests;
