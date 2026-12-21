// SPDX-License-Identifier: MIT

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;

use uvr_actor::ConsistentCell;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct SaveKey(String);

impl SaveKey {
    pub(crate) fn new(value: String) -> Result<Self, SaveStoreError> {
        if value.is_empty() {
            return Err(SaveStoreError::InvalidKey);
        }
        Ok(Self(value))
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn into_string(self) -> String {
        self.0
    }
}

impl Borrow<str> for SaveKey {
    fn borrow(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SaveContainerSummary {
    pub(crate) display_name: String,
    pub(crate) last_modified_unix: i64,
    pub(crate) blob_sizes: BTreeMap<SaveKey, u64>,
}

impl SaveContainerSummary {
    pub(crate) fn total_bytes(&self) -> u64 {
        self.blob_sizes
            .values()
            .fold(0u64, |acc, &len| acc.saturating_add(len))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SaveContainerRecord {
    pub(crate) display_name: String,
    pub(crate) last_modified_unix: i64,
    pub(crate) blobs: BTreeMap<SaveKey, Vec<u8>>,
}

impl SaveContainerRecord {
    fn summary(&self) -> SaveContainerSummary {
        let blob_sizes = self
            .blobs
            .iter()
            .map(|(name, data)| (name.clone(), u64::try_from(data.len()).unwrap_or(u64::MAX)))
            .collect();
        SaveContainerSummary {
            display_name: self.display_name.clone(),
            last_modified_unix: self.last_modified_unix,
            blob_sizes,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SaveUpdateOp {
    Write(Vec<u8>),
    Delete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ManifestCorruption {
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion(u32),
    ChecksumMismatch,
    TruncatedPayload,
    TrailingBytes,
    InvalidUtf8,
    EmptyBlobName,
    DuplicateBlobName,
    OversizedFile,
}

impl fmt::Display for ManifestCorruption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader => f.write_str("truncated header"),
            Self::InvalidMagic => f.write_str("invalid magic"),
            Self::UnsupportedVersion(ver) => write!(f, "unsupported version {ver}"),
            Self::ChecksumMismatch => f.write_str("checksum mismatch"),
            Self::TruncatedPayload => f.write_str("truncated payload"),
            Self::TrailingBytes => f.write_str("trailing bytes"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8"),
            Self::EmptyBlobName => f.write_str("empty blob name"),
            Self::DuplicateBlobName => f.write_str("duplicate blob name"),
            Self::OversizedFile => f.write_str("file exceeds quota"),
        }
    }
}

#[derive(Debug)]
pub(crate) enum SaveStoreError {
    InvalidKey,
    LengthOverflow,
    StorageFull {
        path: PathBuf,
        source: io::Error,
    },
    CorruptManifest {
        path: PathBuf,
        reason: ManifestCorruption,
    },
    MissingBlob {
        path: PathBuf,
        blob_name: String,
        expected_hash: [u8; 32],
    },
    CorruptBlob {
        path: PathBuf,
        blob_name: String,
        expected_hash: [u8; 32],
        actual_hash: [u8; 32],
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
}

impl fmt::Display for SaveStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey => f.write_str("invalid game save key"),
            Self::LengthOverflow => f.write_str("save metadata exceeds format limit"),
            Self::StorageFull { path, source } => {
                write!(f, "storage full accessing {}: {source}", path.display())
            }
            Self::CorruptManifest { path, reason } => {
                write!(f, "corrupt save manifest {}: {reason}", path.display())
            }
            Self::MissingBlob {
                path,
                blob_name,
                expected_hash,
            } => write!(
                f,
                "missing save blob {blob_name} ({}) at {}",
                blake3::Hash::from_bytes(*expected_hash),
                path.display()
            ),
            Self::CorruptBlob {
                path,
                blob_name,
                expected_hash,
                actual_hash,
            } => write!(
                f,
                "corrupt save blob {blob_name} at {} (expected {}, got {})",
                path.display(),
                blake3::Hash::from_bytes(*expected_hash),
                blake3::Hash::from_bytes(*actual_hash)
            ),
            Self::Io { path, source } => {
                write!(f, "save store I/O error at {}: {source}", path.display())
            }
        }
    }
}

impl Error for SaveStoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::StorageFull { source, .. } | Self::Io { source, .. } => Some(source),
            Self::InvalidKey
            | Self::LengthOverflow
            | Self::CorruptManifest { .. }
            | Self::MissingBlob { .. }
            | Self::CorruptBlob { .. } => None,
        }
    }
}

pub(crate) trait SaveStore: Send + Sync {
    fn list_container_summaries(
        &self,
        scid: &SaveKey,
    ) -> Result<BTreeMap<SaveKey, SaveContainerSummary>, SaveStoreError>;

    fn read_container_summary(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerSummary>, SaveStoreError>;

    fn get_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerRecord>, SaveStoreError>;

    fn commit_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
        display_name: Option<&str>,
        last_modified_unix: i64,
        ops: &BTreeMap<SaveKey, SaveUpdateOp>,
    ) -> Result<(), SaveStoreError>;

    fn delete_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<(), SaveStoreError>;

    fn available_storage_bytes(&self) -> Result<Option<u64>, SaveStoreError>;
}

pub(crate) struct MemorySaveStore {
    storage: ConsistentCell<BTreeMap<SaveKey, BTreeMap<SaveKey, SaveContainerRecord>>>,
}

impl Default for MemorySaveStore {
    fn default() -> Self {
        Self {
            storage: ConsistentCell::new(BTreeMap::new()),
        }
    }
}

impl SaveStore for MemorySaveStore {
    fn list_container_summaries(
        &self,
        scid: &SaveKey,
    ) -> Result<BTreeMap<SaveKey, SaveContainerSummary>, SaveStoreError> {
        let storage = self.storage.read();
        Ok(storage
            .get(scid)
            .map(|containers| {
                containers
                    .iter()
                    .map(|(name, record)| (name.clone(), record.summary()))
                    .collect()
            })
            .unwrap_or_default())
    }

    fn read_container_summary(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerSummary>, SaveStoreError> {
        let storage = self.storage.read();
        Ok(storage
            .get(scid)
            .and_then(|containers| containers.get(container_name))
            .map(SaveContainerRecord::summary))
    }

    fn get_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerRecord>, SaveStoreError> {
        let storage = self.storage.read();
        Ok(storage
            .get(scid)
            .and_then(|containers| containers.get(container_name))
            .cloned())
    }

    fn commit_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
        display_name: Option<&str>,
        last_modified_unix: i64,
        ops: &BTreeMap<SaveKey, SaveUpdateOp>,
    ) -> Result<(), SaveStoreError> {
        self.storage.modify(|current| {
            let mut next = current.clone();
            let containers = next.entry(scid.clone()).or_default();
            let resolved_display_name = display_name
                .map(ToOwned::to_owned)
                .or_else(|| {
                    containers
                        .get(container_name)
                        .map(|c| c.display_name.clone())
                })
                .unwrap_or_else(|| container_name.as_str().to_owned());
            let record =
                containers
                    .entry(container_name.clone())
                    .or_insert_with(|| SaveContainerRecord {
                        display_name: resolved_display_name.clone(),
                        last_modified_unix,
                        blobs: BTreeMap::new(),
                    });
            record.display_name = resolved_display_name;
            record.last_modified_unix = last_modified_unix;
            for (blob_name, op) in ops {
                match op {
                    SaveUpdateOp::Write(data) => {
                        record.blobs.extend([(blob_name.clone(), data.clone())]);
                    }
                    SaveUpdateOp::Delete => {
                        record.blobs.retain(|key, _| key != blob_name);
                    }
                }
            }
            (next, ())
        });
        Ok(())
    }

    fn delete_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<(), SaveStoreError> {
        self.storage.modify(|current| {
            let mut next = current.clone();
            if let Some(containers) = next.get_mut(scid) {
                containers.retain(|key, _| key != container_name);
            }
            (next, ())
        });
        Ok(())
    }

    fn available_storage_bytes(&self) -> Result<Option<u64>, SaveStoreError> {
        Ok(None)
    }
}
