// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::io::Errno;

use crate::tests_xgr_support::TestSaveTables;
use crate::xgamesave_disk::{FsSaveStore, decode_name, encode_name};
use crate::xgamesave_fs::map_io_error;
use crate::xgamesave_manifest::{decode_manifest, encode_manifest};
use crate::xgamesave_repo::{
    ManifestCorruption, MemorySaveStore, SaveContainerRecord, SaveContainerSummary, SaveKey,
    SaveStore, SaveStoreError, SaveUpdateOp,
};
use crate::xgamesave_store::{HRESULT_E_GS_OUT_OF_LOCAL_STORAGE, QUOTA_BYTES};

static MANIFEST_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct ManifestTempDir {
    root: PathBuf,
}

impl ManifestTempDir {
    fn new(label: &str) -> Self {
        let seq = MANIFEST_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-hle-user-manifest-{label}-{}-{seq}",
            std::process::id()
        ));
        ok(fs::create_dir_all(&root), "create temp dir");
        Self { root }
    }
}

impl Drop for ManifestTempDir {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!("failed to remove temp dir {}: {err}", self.root.display());
        }
    }
}

fn ok<T, E: std::fmt::Debug>(res: Result<T, E>, label: &str) -> T {
    match res {
        Ok(val) => val,
        Err(err) => panic!("{label} failed: {err:?}"),
    }
}

fn key(raw: &str) -> SaveKey {
    ok(SaveKey::new(raw.to_owned()), "valid key")
}

fn build_manifest_with_payload(version: u32, payload: &[u8]) -> Vec<u8> {
    let checksum = blake3::hash(payload);
    let mut out = Vec::with_capacity(40 + payload.len());
    out.extend_from_slice(b"UVGS");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(checksum.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    let len = ok(u32::try_from(bytes.len()), "u32 len");
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
}

#[test]
fn xgamesave_disk_filename_encoding_is_case_safe_and_rejects_corrupt_inputs() {
    for sample in [
        "Slot1",
        "Player",
        "player",
        "00000000-0000-0000-0000-000000000001",
        "alpha_beta-09",
        "~special.name/with\\slashes and spaces%",
        "../escape",
        "..",
        ".",
        "%2E",
        "slot/sub/日本語",
    ] {
        let encoded = encode_name(sample);
        assert_ne!(encoded, "");
        assert!(!encoded.contains('/') && !encoded.contains('\\') && !encoded.contains('.'));
        assert_eq!(decode_name(&encoded).as_deref(), Some(sample));
    }
    assert_eq!(
        (encode_name("Foo"), encode_name("foo")),
        (String::from("%46oo"), String::from("foo"))
    );
    assert_ne!(
        encode_name("Player").to_ascii_lowercase(),
        encode_name("player").to_ascii_lowercase()
    );
    for invalid in [
        "",
        ".tmp.123.0",
        ".del.123.0",
        "Upper",
        "bad%2",
        "bad%ZZ",
        "lower%2f",
        "redundant%61",
        "bad%FF",
    ] {
        assert_eq!(decode_name(invalid), None, "expected reject for {invalid}");
    }
}

#[test]
fn xgamesave_save_key_rejects_empty_and_preserves_valid_values() {
    assert!(matches!(
        SaveKey::new(String::new()),
        Err(SaveStoreError::InvalidKey)
    ));
    let k = key("SlotA");
    assert_eq!(k.as_str(), "SlotA");
    assert_eq!(k.into_string(), "SlotA");
}

#[test]
fn xgamesave_manifest_round_trip_and_all_corruption_variants() {
    let hash_a = *blake3::hash(b"alpha").as_bytes();
    let hash_b = *blake3::hash(b"beta").as_bytes();
    let entries = BTreeMap::from([(key("Alpha"), hash_a), (key("Beta"), hash_b)]);

    let encoded = ok(
        encode_manifest("My Save", 1_700_000_000, &entries),
        "encode",
    );
    let decoded = ok(decode_manifest(&encoded), "decode");
    assert_eq!(decoded.display_name, "My Save");
    assert_eq!(decoded.last_modified_unix, 1_700_000_000);
    assert_eq!(decoded.entries, entries);

    assert_eq!(
        decode_manifest(&encoded[..39]).err(),
        Some(ManifestCorruption::TruncatedHeader)
    );

    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        decode_manifest(&bad_magic).err(),
        Some(ManifestCorruption::InvalidMagic)
    );

    let bad_ver = build_manifest_with_payload(99, &encoded[40..]);
    assert_eq!(
        decode_manifest(&bad_ver).err(),
        Some(ManifestCorruption::UnsupportedVersion(99))
    );

    let mut bad_csum = encoded.clone();
    let last_idx = bad_csum.len().saturating_sub(1);
    bad_csum[last_idx] ^= 0x01;
    assert_eq!(
        decode_manifest(&bad_csum).err(),
        Some(ManifestCorruption::ChecksumMismatch)
    );

    let trunc_payload = build_manifest_with_payload(2, &encoded[40..encoded.len() - 5]);
    assert_eq!(
        decode_manifest(&trunc_payload).err(),
        Some(ManifestCorruption::TruncatedPayload)
    );

    let mut trailing_payload = encoded[40..].to_vec();
    trailing_payload.push(0xAA);
    let trailing = build_manifest_with_payload(2, &trailing_payload);
    assert_eq!(
        decode_manifest(&trailing).err(),
        Some(ManifestCorruption::TrailingBytes)
    );

    let mut invalid_utf8_payload = Vec::new();
    invalid_utf8_payload.extend_from_slice(&0i64.to_le_bytes());
    push_len_prefixed(&mut invalid_utf8_payload, &[0xFF, 0xFE]);
    invalid_utf8_payload.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        decode_manifest(&build_manifest_with_payload(2, &invalid_utf8_payload)).err(),
        Some(ManifestCorruption::InvalidUtf8)
    );

    let mut empty_blob_payload = Vec::new();
    empty_blob_payload.extend_from_slice(&0i64.to_le_bytes());
    push_len_prefixed(&mut empty_blob_payload, b"Disp");
    empty_blob_payload.extend_from_slice(&1u32.to_le_bytes());
    push_len_prefixed(&mut empty_blob_payload, b"");
    empty_blob_payload.extend_from_slice(&hash_a);
    assert_eq!(
        decode_manifest(&build_manifest_with_payload(2, &empty_blob_payload)).err(),
        Some(ManifestCorruption::EmptyBlobName)
    );

    let mut dup_payload = Vec::new();
    dup_payload.extend_from_slice(&0i64.to_le_bytes());
    push_len_prefixed(&mut dup_payload, b"Disp");
    dup_payload.extend_from_slice(&2u32.to_le_bytes());
    for hash in [hash_a, hash_b] {
        push_len_prefixed(&mut dup_payload, b"Dup");
        dup_payload.extend_from_slice(&hash);
    }
    assert_eq!(
        decode_manifest(&build_manifest_with_payload(2, &dup_payload)).err(),
        Some(ManifestCorruption::DuplicateBlobName)
    );
}

#[test]
fn xgamesave_map_io_error_detects_nospc_dquot_and_generic_io() {
    let path = PathBuf::from("slot");
    let nospc = io::Error::from_raw_os_error(Errno::NOSPC.raw_os_error());
    assert!(matches!(
        map_io_error(path.clone(), nospc),
        SaveStoreError::StorageFull { .. }
    ));

    let dquot = io::Error::from_raw_os_error(Errno::DQUOT.raw_os_error());
    assert!(matches!(
        map_io_error(path.clone(), dquot),
        SaveStoreError::StorageFull { .. }
    ));

    let storage_full = io::Error::from(io::ErrorKind::StorageFull);
    assert!(matches!(
        map_io_error(path.clone(), storage_full),
        SaveStoreError::StorageFull { .. }
    ));

    let generic = io::Error::from_raw_os_error(Errno::IO.raw_os_error());
    assert!(matches!(
        map_io_error(path, generic),
        SaveStoreError::Io { .. }
    ));
}

#[test]
fn xgamesave_oversized_sparse_manifest_and_blob_fail_without_reading() {
    let temp = ManifestTempDir::new("oversized");
    let save_root = temp.root.join("saves");
    let store = FsSaveStore::new(save_root.clone());
    let scid = key("scid-sparse");
    let big_manifest_cont = key("BigManifest");
    let big_blob_cont = key("BigBlob");

    let mut ops = BTreeMap::new();
    ops.extend([(key("Slot"), SaveUpdateOp::Write(b"small".to_vec()))]);
    ok(
        store.commit_container(&scid, &big_manifest_cont, None, 10, &ops),
        "commit BigManifest",
    );
    ok(
        store.commit_container(&scid, &big_blob_cont, None, 10, &ops),
        "commit BigBlob",
    );

    let over_quota = ok(u64::try_from(QUOTA_BYTES), "quota").saturating_add(1);
    let manifest_path = save_root
        .join(encode_name(scid.as_str()))
        .join(encode_name(big_manifest_cont.as_str()))
        .join("manifest.bin");
    let manifest_file = ok(File::create(&manifest_path), "create sparse manifest");
    ok(manifest_file.set_len(over_quota), "set sparse manifest len");

    assert!(matches!(
        store.read_container_summary(&scid, &big_manifest_cont),
        Err(SaveStoreError::CorruptManifest {
            reason: ManifestCorruption::OversizedFile,
            ..
        })
    ));
    assert!(matches!(
        store.get_container(&scid, &big_manifest_cont),
        Err(SaveStoreError::CorruptManifest {
            reason: ManifestCorruption::OversizedFile,
            ..
        })
    ));

    let blob_path = save_root
        .join(encode_name(scid.as_str()))
        .join(encode_name(big_blob_cont.as_str()))
        .join("blobs")
        .join(format!("{}.blob", blake3::hash(b"small").to_hex()));
    let blob_file = ok(File::create(&blob_path), "create sparse blob");
    ok(blob_file.set_len(over_quota), "set sparse blob len");

    assert!(matches!(
        store.read_container_summary(&scid, &big_blob_cont),
        Err(SaveStoreError::CorruptBlob { .. })
    ));
    assert!(matches!(
        store.get_container(&scid, &big_blob_cont),
        Err(SaveStoreError::CorruptBlob { .. })
    ));
}

struct FullStorageMockStore {
    inner: MemorySaveStore,
    avail_bytes: Option<u64>,
}

impl SaveStore for FullStorageMockStore {
    fn list_container_summaries(
        &self,
        scid: &SaveKey,
    ) -> Result<BTreeMap<SaveKey, SaveContainerSummary>, SaveStoreError> {
        self.inner.list_container_summaries(scid)
    }

    fn read_container_summary(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerSummary>, SaveStoreError> {
        self.inner.read_container_summary(scid, container_name)
    }

    fn get_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<Option<SaveContainerRecord>, SaveStoreError> {
        self.inner.get_container(scid, container_name)
    }

    fn commit_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
        display_name: Option<&str>,
        last_modified_unix: i64,
        ops: &BTreeMap<SaveKey, SaveUpdateOp>,
    ) -> Result<(), SaveStoreError> {
        if scid.as_str().is_empty()
            || ops.is_empty() && display_name.is_none() && last_modified_unix < 0
        {
            return Err(SaveStoreError::InvalidKey);
        }
        Err(SaveStoreError::StorageFull {
            path: PathBuf::from(container_name.as_str()),
            source: io::Error::from(io::ErrorKind::StorageFull),
        })
    }

    fn delete_container(
        &self,
        scid: &SaveKey,
        container_name: &SaveKey,
    ) -> Result<(), SaveStoreError> {
        self.inner.delete_container(scid, container_name)
    }

    fn available_storage_bytes(&self) -> Result<Option<u64>, SaveStoreError> {
        Ok(self.avail_bytes)
    }
}

#[test]
fn xgamesave_disk_statvfs_quota_and_storage_full_hresult_mapping() {
    let temp = ManifestTempDir::new("quota");
    let nested_root = temp.root.join("not-created-yet").join("saves");
    let store = FsSaveStore::new(nested_root.clone());
    let fs_avail = ok(store.available_storage_bytes(), "statvfs")
        .unwrap_or_else(|| panic!("expected Some(fs_avail) from FsSaveStore"));
    assert!(fs_avail > 0);

    let mut tables = TestSaveTables::with_save_root(Some(nested_root));
    let p = ok(tables.open_provider(String::from("scid-quota")), "open");
    let remaining = ok(tables.remaining_quota(p), "remaining_quota");
    assert!(remaining > 0 && remaining <= QUOTA_BYTES);

    let mut mocked = TestSaveTables::with_store(Box::new(FullStorageMockStore {
        inner: MemorySaveStore::default(),
        avail_bytes: Some(4096),
    }));
    let mp = ok(mocked.open_provider(String::from("scid-full")), "open mock");
    assert_eq!(mocked.remaining_quota(mp), Ok(4096));
    let mc = ok(mocked.create_container(mp, String::from("Slot")), "create");
    let mu = ok(mocked.create_update(mc, None), "update");
    ok(
        mocked.stage_op(
            mu,
            String::from("Blob"),
            SaveUpdateOp::Write(b"abc".to_vec()),
        ),
        "stage",
    );
    assert_eq!(
        mocked.commit_update(mu),
        Err(HRESULT_E_GS_OUT_OF_LOCAL_STORAGE)
    );
}
