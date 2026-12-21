// SPDX-License-Identifier: MIT

mod fixture;

use std::error::Error;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;

use uvr_bridge_abi::CONSOLE_SHIM_MANIFEST;

use crate::{
    ImportResolution, ImportSymbol, PeError, PeImage, analyze_title_directory,
    prepare_execution_root,
};

use self::fixture::{SyntheticPeBuilder, TempDir};

#[test]
fn parses_synthetic_pe32_plus_tables_and_maps_rvas() {
    let mut builder = SyntheticPeBuilder::new();
    builder.add_exports(
        &["AlphaExport"],
        &[(3, 0x1020)],
        Some(("ForwardedFn", "kernel32.ExitProcess")),
    );
    builder.add_imports(&[
        (
            "xmem.dll",
            &[ImportSymbol::Name(String::from("XMemVirtualAlloc"))],
        ),
        ("gameinput.dll", &[ImportSymbol::Ordinal(1)]),
    ]);
    builder.add_delay_imports(&[(
        "d3d12_xs.dll",
        &[ImportSymbol::Name(String::from("D3D12XboxCreateDevice"))],
    )]);
    builder.add_relocs(0x1000, &[(10, 0x0018), (0, 0)]);
    builder.add_pdata(3);
    builder.add_tls(&[0x1050, 0x1090]);

    let bytes = builder.build();
    let parsed = match PeImage::parse(&bytes) {
        Ok(image) => image,
        Err(err) => panic!("failed to parse synthetic PE32+: {err}"),
    };

    assert_eq!(parsed.header.machine, 0x8664);
    assert_eq!(parsed.header.entry_point_rva, 0x1000);
    assert_eq!(parsed.sections.len(), 2);
    assert_eq!(parsed.rva_to_offset(0x0040), Some(0x0040));
    assert_eq!(parsed.rva_to_offset(0x1010), Some(0x0210));
    assert_eq!(parsed.rva_to_offset(0x9000), None);
    assert_eq!(parsed.relocations.len(), 1);
    assert_eq!(parsed.relocations[0].entries.len(), 1);
    assert_eq!(parsed.relocations[0].entries[0].kind, 10);
    assert_eq!(parsed.relocations[0].entries[0].offset, 0x0018);
    assert_eq!(
        parsed.exception_directory.map(|d| d.function_count),
        Some(3)
    );
    assert_eq!(
        parsed
            .tls_directory
            .as_ref()
            .map(|d| d.callback_rvas.clone()),
        Some(vec![0x1050, 0x1090])
    );
    assert_eq!(parsed.exports.len(), 3);
    assert_eq!(
        parsed.exports[2].forwarded_to.as_deref(),
        Some("kernel32.ExitProcess")
    );
    assert_eq!(parsed.imports.len(), 2);
    assert_eq!(parsed.delay_imports.len(), 1);
}

#[test]
fn rejects_malformed_and_truncated_images_without_panicking() {
    assert!(matches!(
        PeImage::parse(&[0u8; 4]),
        Err(PeError::ParseObject { .. })
    ));
    assert!(matches!(
        PeImage::parse(&[0x4D, 0x5A]),
        Err(PeError::ParseObject { .. })
    ));

    let mut bad_pe = SyntheticPeBuilder::new().build();
    bad_pe[0x80] = 0;
    let Err(err) = PeImage::parse(&bad_pe) else {
        panic!("expected parse error for corrupted PE signature");
    };
    assert!(matches!(err, PeError::ParseObject { .. }));
    assert!(err.source().is_some());
}

#[test]
fn analyzes_transitive_closure_and_ignores_unimported_dlls() {
    let dir = TempDir::new("closure");
    let game_dir = dir.root.join("game");
    if let Err(err) = fs::create_dir_all(&game_dir) {
        panic!("failed to create {}: {err}", game_dir.display());
    }

    let mut helper_dll = SyntheticPeBuilder::new();
    helper_dll.add_exports(&["BundledInit"], &[], None);
    helper_dll.add_imports(&[(
        "kernel32.dll",
        &[ImportSymbol::Name(String::from("ExitProcess"))],
    )]);
    if let Err(err) = fs::write(game_dir.join("bundled_helper.dll"), helper_dll.build()) {
        panic!("failed to write bundled_helper.dll: {err}");
    }
    if let Err(err) = fs::write(game_dir.join("unrelated_unused.dll"), b"not-a-valid-pe") {
        panic!("failed to write unrelated_unused.dll: {err}");
    }

    let mut exe = SyntheticPeBuilder::new();
    exe.add_imports(&[
        (
            "bundled_helper.dll",
            &[
                ImportSymbol::Name(String::from("BundledInit")),
                ImportSymbol::Name(String::from("MissingExport")),
            ],
        ),
        ("xmem.dll", &[ImportSymbol::Name(String::from("XMemAlloc"))]),
        ("xaudio2_9.dll", &[ImportSymbol::Ordinal(1)]),
        (
            "kernel32.dll",
            &[ImportSymbol::Name(String::from("GetLastError"))],
        ),
        (
            "unknown_vendor.dll",
            &[ImportSymbol::Name(String::from("MysteryCall"))],
        ),
    ]);
    if let Err(err) = fs::write(game_dir.join("title.exe"), exe.build()) {
        panic!("failed to write title.exe: {err}");
    }

    assert!(matches!(
        analyze_title_directory(&game_dir, "../title.exe", CONSOLE_SHIM_MANIFEST),
        Err(PeError::InvalidExecutableName { .. })
    ));
    assert!(matches!(
        analyze_title_directory(&game_dir, "sub\\title.exe", CONSOLE_SHIM_MANIFEST),
        Err(PeError::InvalidExecutableName { .. })
    ));
    assert!(matches!(
        analyze_title_directory(&game_dir, "", CONSOLE_SHIM_MANIFEST),
        Err(PeError::InvalidExecutableName { .. })
    ));

    let report = match analyze_title_directory(&game_dir, "title.exe", CONSOLE_SHIM_MANIFEST) {
        Ok(report) => report,
        Err(err) => panic!("analyze_title_directory failed: {err}"),
    };
    assert_eq!(report.images.len(), 2);
    assert_eq!(report.bundled_count(), 1);
    assert_eq!(report.redirected_count(), 2);
    assert_eq!(report.carrier_os_count(), 2);
    let unresolved = report.unresolved_imports();
    assert_eq!(unresolved.len(), 2);
    assert!(
        unresolved
            .iter()
            .all(|item| item.resolution == ImportResolution::Unresolved)
    );
    assert_eq!(ImportSymbol::Ordinal(1).to_string(), "#1");
}

#[test]
fn stages_overlay_atomically_without_mutating_game_dir() {
    let dir = TempDir::new("staging");
    let game_dir = dir.root.join("game");
    let shim_dir = dir.root.join("shims");
    let staging_dir = dir.root.join("staging");
    for path in [&game_dir, &shim_dir, &staging_dir] {
        if let Err(err) = fs::create_dir_all(path) {
            panic!("failed to create {}: {err}", path.display());
        }
    }

    let original_xmem = b"game-original-xmem";
    if let Err(err) = fs::write(game_dir.join("xmem.dll"), original_xmem) {
        panic!("failed to write game xmem.dll: {err}");
    }
    if let Err(err) = fs::write(game_dir.join("title.exe"), b"exe-bytes") {
        panic!("failed to write title.exe: {err}");
    }
    if let Err(err) = fs::write(game_dir.join("data.pak"), b"payload") {
        panic!("failed to write data.pak: {err}");
    }
    if let Err(err) = fs::write(shim_dir.join("xmem.dll"), b"shim-xmem") {
        panic!("failed to write shim xmem.dll: {err}");
    }
    if let Err(err) = symlink(game_dir.join("data.pak"), staging_dir.join("stale.dll")) {
        panic!("failed to create stale symlink: {err}");
    }

    assert!(matches!(
        prepare_execution_root(&game_dir, &shim_dir, &game_dir),
        Err(PeError::StagingInsideGameDir { .. })
    ));
    assert!(matches!(
        prepare_execution_root(&game_dir, &shim_dir, &game_dir.join("nested-staging")),
        Err(PeError::StagingInsideGameDir { .. })
    ));
    assert!(!game_dir.join("nested-staging").exists());

    let prepared = match prepare_execution_root(&game_dir, &shim_dir, &staging_dir) {
        Ok(prepared) => prepared,
        Err(err) => panic!("prepare_execution_root failed: {err}"),
    };
    assert_eq!(prepared.overlaid_shims, vec![String::from("xmem.dll")]);
    assert!(
        prepared
            .linked_game_entries
            .contains(&String::from("title.exe"))
    );
    assert!(
        !prepared
            .linked_game_entries
            .contains(&String::from("xmem.dll"))
    );
    assert!(!staging_dir.join("stale.dll").exists());
    assert!(staging_dir.join("xmem.dll").is_symlink());

    let staged_xmem_bytes = match fs::read(staging_dir.join("xmem.dll")) {
        Ok(bytes) => bytes,
        Err(err) => panic!("failed to read staged xmem.dll: {err}"),
    };
    assert_eq!(staged_xmem_bytes, b"shim-xmem");

    let game_xmem_bytes = match fs::read(game_dir.join("xmem.dll")) {
        Ok(bytes) => bytes,
        Err(err) => panic!("failed to read original game xmem.dll: {err}"),
    };
    assert_eq!(game_xmem_bytes, original_xmem);
}

#[test]
fn rejects_non_utf8_file_names_in_game_dir() {
    let dir = TempDir::new("non-utf8");
    let game_dir = dir.root.join("game");
    if let Err(err) = fs::create_dir_all(&game_dir) {
        panic!("failed to create game dir: {err}");
    }
    let exe = SyntheticPeBuilder::new();
    if let Err(err) = fs::write(game_dir.join("title.exe"), exe.build()) {
        panic!("failed to write title.exe: {err}");
    }
    let bad_name = game_dir.join(OsStr::from_bytes(b"bad-\xff.dll"));
    if let Err(err) = fs::write(&bad_name, b"invalid") {
        panic!("failed to write non-utf8 file: {err}");
    }

    assert!(matches!(
        analyze_title_directory(&game_dir, "title.exe", CONSOLE_SHIM_MANIFEST),
        Err(PeError::NonUtf8FileName { .. })
    ));
}

#[test]
fn rva_to_offset_scans_past_higher_sections_and_respects_virtual_size() {
    let bytes = SyntheticPeBuilder::new().build();
    let mut parsed = match PeImage::parse(&bytes) {
        Ok(image) => image,
        Err(err) => panic!("failed to parse synthetic PE32+: {err}"),
    };
    parsed.sections.reverse();
    assert_eq!(parsed.rva_to_offset(0x1010), Some(0x0210));
    if let Some(text) = parsed
        .sections
        .iter_mut()
        .find(|s| s.virtual_address == 0x1000)
    {
        text.virtual_size = 0x10;
    }
    assert_eq!(parsed.rva_to_offset(0x100F), Some(0x020F));
    assert_eq!(parsed.rva_to_offset(0x1010), None);
}
