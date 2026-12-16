// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::xgamesave_repo::{ManifestCorruption, SaveKey, SaveStoreError};

const MANIFEST_MAGIC: &[u8; 4] = b"UVGS";
const MANIFEST_VERSION: u32 = 2;
const MANIFEST_HEADER_LEN: usize = 40;

pub(crate) struct ManifestData {
    pub(crate) display_name: String,
    pub(crate) last_modified_unix: i64,
    pub(crate) entries: BTreeMap<SaveKey, [u8; 32]>,
}

struct PayloadCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> PayloadCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }

    fn take_bytes(&mut self, len: usize) -> Result<&'a [u8], ManifestCorruption> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(ManifestCorruption::TruncatedPayload)?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or(ManifestCorruption::TruncatedPayload)?;
        self.offset = end;
        Ok(slice)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], ManifestCorruption> {
        let slice = self.take_bytes(N)?;
        slice
            .try_into()
            .map_err(|_| ManifestCorruption::TruncatedPayload)
    }

    fn take_u32(&mut self) -> Result<u32, ManifestCorruption> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }

    fn take_i64(&mut self) -> Result<i64, ManifestCorruption> {
        Ok(i64::from_le_bytes(self.take_array::<8>()?))
    }

    fn take_utf8(&mut self, len: u32) -> Result<String, ManifestCorruption> {
        let len_usize = usize::try_from(len).map_err(|_| ManifestCorruption::TruncatedPayload)?;
        let bytes = self.take_bytes(len_usize)?;
        std::str::from_utf8(bytes)
            .map(ToOwned::to_owned)
            .map_err(|_| ManifestCorruption::InvalidUtf8)
    }
}

pub(crate) fn encode_manifest(
    display_name: &str,
    last_modified_unix: i64,
    entries: &BTreeMap<SaveKey, [u8; 32]>,
) -> Result<Vec<u8>, SaveStoreError> {
    let display_bytes = display_name.as_bytes();
    let display_len =
        u32::try_from(display_bytes.len()).map_err(|_| SaveStoreError::LengthOverflow)?;
    let entry_count = u32::try_from(entries.len()).map_err(|_| SaveStoreError::LengthOverflow)?;

    let mut payload = Vec::new();
    payload.extend_from_slice(&last_modified_unix.to_le_bytes());
    payload.extend_from_slice(&display_len.to_le_bytes());
    payload.extend_from_slice(display_bytes);
    payload.extend_from_slice(&entry_count.to_le_bytes());
    for (blob_name, hash) in entries {
        let name_bytes = blob_name.as_str().as_bytes();
        let name_len =
            u32::try_from(name_bytes.len()).map_err(|_| SaveStoreError::LengthOverflow)?;
        payload.extend_from_slice(&name_len.to_le_bytes());
        payload.extend_from_slice(name_bytes);
        payload.extend_from_slice(hash);
    }

    let checksum = blake3::hash(&payload);
    let mut out = Vec::with_capacity(MANIFEST_HEADER_LEN.saturating_add(payload.len()));
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
    out.extend_from_slice(checksum.as_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

pub(crate) fn decode_manifest(bytes: &[u8]) -> Result<ManifestData, ManifestCorruption> {
    let header = bytes
        .get(0..MANIFEST_HEADER_LEN)
        .ok_or(ManifestCorruption::TruncatedHeader)?;
    if header.get(0..4) != Some(MANIFEST_MAGIC.as_slice()) {
        return Err(ManifestCorruption::InvalidMagic);
    }
    let version_bytes: [u8; 4] = header
        .get(4..8)
        .and_then(|slice| slice.try_into().ok())
        .ok_or(ManifestCorruption::TruncatedHeader)?;
    let version = u32::from_le_bytes(version_bytes);
    if version != MANIFEST_VERSION {
        return Err(ManifestCorruption::UnsupportedVersion(version));
    }
    let stored_checksum: [u8; 32] = header
        .get(8..40)
        .and_then(|slice| slice.try_into().ok())
        .ok_or(ManifestCorruption::TruncatedHeader)?;
    let payload = bytes
        .get(MANIFEST_HEADER_LEN..)
        .ok_or(ManifestCorruption::TruncatedHeader)?;
    if blake3::hash(payload).as_bytes() != &stored_checksum {
        return Err(ManifestCorruption::ChecksumMismatch);
    }

    let mut cursor = PayloadCursor::new(payload);
    let last_modified_unix = cursor.take_i64()?;
    let display_name_len = cursor.take_u32()?;
    let display_name = cursor.take_utf8(display_name_len)?;
    let entry_count = cursor.take_u32()?;

    let mut entries = BTreeMap::new();
    for _ in 0..entry_count {
        let blob_name_len = cursor.take_u32()?;
        let blob_name = SaveKey::new(cursor.take_utf8(blob_name_len)?)
            .map_err(|_| ManifestCorruption::EmptyBlobName)?;
        let hash = cursor.take_array::<32>()?;
        if entries.insert(blob_name, hash).is_some() {
            return Err(ManifestCorruption::DuplicateBlobName);
        }
    }
    if !cursor.is_empty() {
        return Err(ManifestCorruption::TrailingBytes);
    }

    Ok(ManifestData {
        display_name,
        last_modified_unix,
        entries,
    })
}
