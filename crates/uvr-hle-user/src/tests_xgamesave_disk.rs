// SPDX-License-Identifier: MIT

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::tests_xgr_support::TestSaveTables;
use crate::xgamesave_callbacks::ContainerInfoItem;
use crate::xgamesave_disk::{FsSaveStore, encode_name};
use crate::xgamesave_repo::{ManifestCorruption, SaveKey, SaveStore, SaveStoreError, SaveUpdateOp};
use crate::xgamesave_store::{HRESULT_E_FAIL, HRESULT_E_GS_BLOB_NOT_FOUND, QUOTA_BYTES};

static DISK_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = DISK_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-hle-user-save-disk-{label}-{}-{seq}",
            std::process::id()
        ));
        ok(fs::create_dir_all(&root), "create temp dir");
        Self { root }
    }
}

impl Drop for TempDir {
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

fn expect_container_info(
    res: Result<Option<ContainerInfoItem>, u64>,
    label: &str,
) -> (String, String, u32, u64) {
    let item = ok(res, label).unwrap_or_else(|| panic!("expected {label}"));
    (
        item.name,
        item.display_name,
        item.blob_count,
        item.total_size,
    )
}

fn write_op(data: &[u8]) -> SaveUpdateOp {
    SaveUpdateOp::Write(data.to_vec())
}

fn open_tables(save_root: &Path, scid: &str) -> (TestSaveTables, u64) {
    let mut tables = TestSaveTables::with_save_root(Some(save_root.to_path_buf()));
    let p = ok(tables.open_provider(scid.to_owned()), "open_provider");
    (tables, p)
}

fn try_commit(
    tables: &mut TestSaveTables,
    p: u64,
    cont: &str,
    disp: Option<&str>,
    ops: &[(&str, SaveUpdateOp)],
) -> Result<(), u64> {
    let c = ok(tables.create_container(p, cont.to_owned()), "create");
    let u = ok(tables.create_update(c, disp.map(ToOwned::to_owned)), "upd");
    for (name, op) in ops {
        ok(tables.stage_op(u, (*name).to_owned(), op.clone()), "stage");
    }
    tables.commit_update(u).map(|_| ())
}

fn commit(
    t: &mut TestSaveTables,
    p: u64,
    cont: &str,
    disp: Option<&str>,
    ops: &[(&str, SaveUpdateOp)],
) {
    ok(try_commit(t, p, cont, disp, ops), "commit");
}

fn blob_disk_path(root: &Path, scid: &str, cont: &str, data: &[u8]) -> PathBuf {
    let hex = blake3::hash(data).to_hex();
    root.join(encode_name(scid))
        .join(encode_name(cont))
        .join("blobs")
        .join(format!("{hex}.blob"))
}

fn flip_file_byte(path: &Path, from_end: bool, mask: u8) -> Vec<u8> {
    let mut bytes = ok(fs::read(path), "read file");
    let idx = usize::from(from_end) * bytes.len().saturating_sub(1);
    bytes[idx] ^= mask;
    ok(fs::write(path, &bytes), "write flipped file");
    bytes
}

fn assert_no_tmp_files_under(dir: &Path) {
    for entry_res in ok(fs::read_dir(dir), "read_dir") {
        let entry = ok(entry_res, "dir entry");
        let name = entry.file_name();
        let text = name.to_string_lossy();
        assert!(
            !text.starts_with(".tmp.")
                && !text.starts_with(".manifest.tmp.")
                && !text.starts_with(".del."),
            "leaked temp or tombstone entry: {text}"
        );
        if entry.path().is_dir() {
            assert_no_tmp_files_under(&entry.path());
        }
    }
}

#[test]
fn xgamesave_disk_case_distinct_keys_coexist_across_restart() {
    let temp = TempDir::new("case-keys");
    let save_root = temp.root.join("saves");
    let scid = "scid-001~Test";
    let profile_data = b"\x00\xDE\xAD\xBE\xEF\xFF\x42";

    let (mut writer, p) = open_tables(&save_root, scid);
    commit(
        &mut writer,
        p,
        "Player",
        Some("Upper Player"),
        &[
            ("BlobA", write_op(profile_data)),
            ("bloba", write_op(b"lower")),
        ],
    );
    commit(
        &mut writer,
        p,
        "player",
        Some("Lower Player"),
        &[("Slot", write_op(b"distinct"))],
    );
    assert_no_tmp_files_under(&save_root);

    let (mut reader, rp) = open_tables(&save_root, scid);
    assert_eq!(
        expect_container_info(reader.container_info(rp, "Player"), "Player"),
        (String::from("Player"), String::from("Upper Player"), 2, 12)
    );
    assert_eq!(
        expect_container_info(reader.container_info(rp, "player"), "player"),
        (String::from("player"), String::from("Lower Player"), 1, 8)
    );
    let rc = ok(reader.create_container(rp, String::from("Player")), "open");
    let (_, blobs) = ok(reader.list_blob_infos_by_prefix(rc, "Blob"), "BlobA");
    assert_eq!((blobs[0].name.as_str(), blobs[0].size), ("BlobA", 7));
    let snaps = ok(reader.snapshot_blobs(rc, None), "snapshot");
    let got: Vec<(&str, &[u8])> = snaps
        .iter()
        .map(|b| (b.name.as_str(), b.data.as_slice()))
        .collect();
    assert_eq!(
        got,
        vec![("BlobA", profile_data.as_slice()), ("bloba", b"lower")]
    );
}

#[test]
fn xgamesave_disk_blob_and_container_deletions_persist_and_restore_quota() {
    let temp = TempDir::new("deletes");
    let save_root = temp.root.join("saves");
    let scid = "scid-delete";

    let (mut writer, p) = open_tables(&save_root, scid);
    let quota_initial = ok(writer.remaining_quota(p), "initial quota");
    commit(
        &mut writer,
        p,
        "SlotA",
        Some("Slot A"),
        &[("Keep", write_op(b"stay")), ("Drop", write_op(b"gone!"))],
    );
    if quota_initial == QUOTA_BYTES {
        assert_eq!(
            ok(writer.remaining_quota(p), "after write"),
            QUOTA_BYTES - 9
        );
    }
    commit(
        &mut writer,
        p,
        "SlotA",
        None,
        &[("Drop", SaveUpdateOp::Delete)],
    );
    if quota_initial == QUOTA_BYTES {
        assert_eq!(
            ok(writer.remaining_quota(p), "after blob delete"),
            QUOTA_BYTES - 4
        );
    }

    let (mut after_del, p2) = open_tables(&save_root, scid);
    let c2 = ok(
        after_del.create_container(p2, String::from("SlotA")),
        "open",
    );
    assert_eq!(
        after_del
            .snapshot_blobs(c2, Some(&[String::from("Drop")]))
            .err(),
        Some(HRESULT_E_GS_BLOB_NOT_FOUND)
    );
    let rem = ok(after_del.snapshot_blobs(c2, None), "snapshot");
    assert_eq!(
        (rem.len(), rem[0].name.as_str(), rem[0].data.as_slice()),
        (1, "Keep", b"stay".as_slice())
    );
    ok(after_del.delete_container(p2, "SlotA"), "delete SlotA");
    ok(
        after_del.delete_container(p2, "NeverExisted"),
        "delete missing",
    );
    assert_no_tmp_files_under(&save_root);

    let (after_rm, p3) = open_tables(&save_root, scid);
    assert_eq!(after_rm.container_info(p3, "SlotA"), Ok(None));
    if quota_initial == QUOTA_BYTES {
        assert_eq!(
            ok(after_rm.remaining_quota(p3), "after container delete"),
            QUOTA_BYTES
        );
    }
}

#[test]
fn xgamesave_disk_traversal_pruning_and_reused_pid_tmp_retry() {
    let temp = TempDir::new("atomic");
    let save_root = temp.root.join("saves");
    let (scid, cont) = ("../scid/escape", "../escape");

    let (mut tables, p) = open_tables(&save_root, scid);
    commit(
        &mut tables,
        p,
        cont,
        Some("V1"),
        &[("a/b", write_op(b"v1-data"))],
    );
    assert!(!temp.root.join("escape").exists() && !temp.root.join("scid").exists());
    let cdir = save_root.join(encode_name(scid)).join(encode_name(cont));
    let blobs_dir = cdir.join("blobs");
    let v1_blob = blob_disk_path(&save_root, scid, cont, b"v1-data");
    assert!(cdir.join("manifest.bin").is_file() && v1_blob.is_file());

    let orphan_blob = blobs_dir.join("0000000000000000.blob");
    ok(fs::write(&orphan_blob, b"uncommitted"), "write orphan");
    let pid = std::process::id();
    for seq in 0..256u64 {
        if seq % 4 != 3 {
            ok(
                fs::write(blobs_dir.join(format!(".tmp.{pid}.{seq}")), b"stale"),
                "write colliding blob tmp",
            );
            ok(
                fs::write(cdir.join(format!(".manifest.tmp.{pid}.{seq}")), b"stale"),
                "write colliding manifest tmp",
            );
        }
    }

    let (mut reader, rp) = open_tables(&save_root, scid);
    let rc = ok(reader.create_container(rp, String::from(cont)), "open cont");
    let before = ok(reader.snapshot_blobs(rc, None), "snapshot crash");
    assert_eq!(
        (
            before.len(),
            before[0].name.as_str(),
            before[0].data.as_slice()
        ),
        (1, "a/b", b"v1-data".as_slice())
    );

    commit(
        &mut reader,
        rp,
        cont,
        Some("V2"),
        &[("a/b", write_op(b"v2-data")), ("c/d", write_op(b"v2-more"))],
    );
    assert!(blob_disk_path(&save_root, scid, cont, b"v2-data").is_file());
    assert!(blob_disk_path(&save_root, scid, cont, b"v2-more").is_file());
    assert!(!v1_blob.exists() && !orphan_blob.exists());
    assert!(cdir.join(".lock").is_file() && cdir.join("manifest.bin").is_file());
    assert_no_tmp_files_under(&save_root);
    let after = ok(reader.snapshot_blobs(rc, None), "snapshot v2");
    assert_eq!(
        (
            after.len(),
            after[0].data.as_slice(),
            after[1].data.as_slice()
        ),
        (2, b"v2-data".as_slice(), b"v2-more".as_slice())
    );
}

#[test]
fn xgamesave_disk_rollback_on_io_failure_cleans_staged_blobs_and_preserves_quota() {
    let temp = TempDir::new("rollback");
    let save_root = temp.root.join("saves");
    let scid = "scid-rollback";

    let (mut tables, p) = open_tables(&save_root, scid);
    let quota_before = ok(tables.remaining_quota(p), "quota before");
    let fail_blob_path = blob_disk_path(&save_root, scid, "NewFail", b"fail-dir-blob");
    ok(fs::create_dir_all(&fail_blob_path), "create blocker dir");

    assert_eq!(
        try_commit(
            &mut tables,
            p,
            "NewFail",
            None,
            &[
                ("A", write_op(b"staged-first")),
                ("B", write_op(b"fail-dir-blob")),
            ],
        ),
        Err(HRESULT_E_FAIL)
    );
    assert!(!blob_disk_path(&save_root, scid, "NewFail", b"staged-first").exists());
    assert_eq!(tables.container_info(p, "NewFail"), Ok(None));
    if quota_before == QUOTA_BYTES {
        assert_eq!(
            ok(tables.remaining_quota(p), "quota unchanged"),
            QUOTA_BYTES
        );
    }
    assert_no_tmp_files_under(&save_root);

    commit(
        &mut tables,
        p,
        "Existing",
        Some("KeepMe"),
        &[("Keep", write_op(b"prior-data"))],
    );
    let blocker = blob_disk_path(&save_root, scid, "Existing", b"second-fail");
    ok(fs::create_dir_all(&blocker), "create update blocker dir");
    assert_eq!(
        try_commit(
            &mut tables,
            p,
            "Existing",
            Some("ShouldRollback"),
            &[
                ("Added", write_op(b"rolled-back")),
                ("Same", write_op(b"prior-data")),
                ("ZFail", write_op(b"second-fail")),
            ],
        ),
        Err(HRESULT_E_FAIL)
    );
    assert!(!blob_disk_path(&save_root, scid, "Existing", b"rolled-back").exists());
    assert!(blob_disk_path(&save_root, scid, "Existing", b"prior-data").is_file());
    let c = ok(tables.create_container(p, String::from("Existing")), "open");
    let snaps = ok(tables.snapshot_blobs(c, None), "snapshot preserved");
    assert_eq!(
        (
            snaps.len(),
            snaps[0].name.as_str(),
            snaps[0].data.as_slice()
        ),
        (1, "Keep", b"prior-data".as_slice())
    );
}

#[test]
fn xgamesave_disk_corruption_returns_typed_errors_and_propagates_io_errors() {
    let temp = TempDir::new("corrupt");
    let save_root = temp.root.join("saves");
    let scid = "scid-corrupt";
    let scid_key = key(scid);

    let (mut writer, p) = open_tables(&save_root, scid);
    for (name, blob, data) in [
        ("Good", "Valid", b"ok".as_slice()),
        ("BadManifest", "Slot", b"manifest-data".as_slice()),
        ("BadBlob", "Slot", b"blob-data".as_slice()),
        ("MissingBlob", "Slot", b"gone-data".as_slice()),
    ] {
        commit(&mut writer, p, name, None, &[(blob, write_op(data))]);
    }

    let scid_dir = save_root.join(encode_name(scid));
    ok(
        fs::create_dir_all(scid_dir.join(".del.9999.0")),
        "create tombstone",
    );
    let bad_manifest = scid_dir
        .join(encode_name("BadManifest"))
        .join("manifest.bin");
    let corrupt_manifest_bytes = flip_file_byte(&bad_manifest, true, 0xFF);
    let bad_blob = blob_disk_path(&save_root, scid, "BadBlob", b"blob-data");
    drop(flip_file_byte(&bad_blob, false, 0xAA));
    let gone = blob_disk_path(&save_root, scid, "MissingBlob", b"gone-data");
    ok(fs::remove_file(gone), "remove blob");

    let store = FsSaveStore::new(save_root.clone());
    assert!(matches!(
        store.get_container(&scid_key, &key("BadManifest")),
        Err(SaveStoreError::CorruptManifest {
            reason: ManifestCorruption::ChecksumMismatch,
            ..
        })
    ));
    assert!(matches!(
        store.get_container(&scid_key, &key("BadBlob")),
        Err(SaveStoreError::CorruptBlob { .. })
    ));
    assert!(matches!(
        store.get_container(&scid_key, &key("MissingBlob")),
        Err(SaveStoreError::MissingBlob { .. })
    ));

    let listed = ok(store.list_container_summaries(&scid_key), "list summaries");
    assert!(
        listed.contains_key("Good")
            && !listed.contains_key("BadManifest")
            && !listed.contains_key("MissingBlob")
            && bad_manifest.is_file()
            && bad_blob.is_file()
    );

    let (mut reader, rp) = open_tables(&save_root, scid);
    let good = &ok(reader.list_container_infos_by_prefix(rp, "Good"), "sibling")[0];
    assert_eq!(good.name, "Good");
    assert_eq!(
        try_commit(
            &mut reader,
            rp,
            "BadManifest",
            None,
            &[("X", write_op(b"no"))]
        ),
        Err(HRESULT_E_FAIL)
    );
    assert_eq!(
        ok(fs::read(&bad_manifest), "re-read manifest"),
        corrupt_manifest_bytes
    );

    let io_err_manifest = scid_dir.join(encode_name("IoErr")).join("manifest.bin");
    ok(fs::create_dir_all(&io_err_manifest), "manifest dir");
    assert!(matches!(
        store.list_container_summaries(&scid_key),
        Err(SaveStoreError::Io { .. })
    ));
}
