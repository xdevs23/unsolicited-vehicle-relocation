// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};

use uvr_bridge_abi::ConsoleDllSpec;

use crate::error::PeError;
use crate::parser::{ImportDescriptor, ImportSymbol, PeHeader, PeImage};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportResolution {
    Bundled { provider_dll: String },
    Redirected { shim_dll: &'static str },
    CarrierOs,
    Unresolved,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedImport {
    pub importer: String,
    pub dll_name: String,
    pub symbol: ImportSymbol,
    pub is_delay_load: bool,
    pub resolution: ImportResolution,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedImage {
    pub file_name: String,
    pub header: PeHeader,
    pub entry_file_offset: Option<usize>,
    pub section_count: usize,
    pub relocation_block_count: usize,
    pub relocation_entry_count: usize,
    pub exception_function_count: usize,
    pub tls_callback_count: usize,
    pub export_count: usize,
    pub import_count: usize,
    pub delay_import_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportClosureReport {
    pub entry_exe: String,
    pub images: Vec<AnalyzedImage>,
    pub imports: Vec<ResolvedImport>,
}

impl ImportClosureReport {
    #[must_use]
    pub fn bundled_count(&self) -> usize {
        self.imports
            .iter()
            .filter(|item| matches!(item.resolution, ImportResolution::Bundled { .. }))
            .count()
    }

    #[must_use]
    pub fn redirected_count(&self) -> usize {
        self.imports
            .iter()
            .filter(|item| matches!(item.resolution, ImportResolution::Redirected { .. }))
            .count()
    }

    #[must_use]
    pub fn carrier_os_count(&self) -> usize {
        self.imports
            .iter()
            .filter(|item| matches!(item.resolution, ImportResolution::CarrierOs))
            .count()
    }

    #[must_use]
    pub fn unresolved_imports(&self) -> Vec<&ResolvedImport> {
        self.imports
            .iter()
            .filter(|item| matches!(item.resolution, ImportResolution::Unresolved))
            .collect()
    }
}

struct BundledExportIndex {
    canonical_name: String,
    names: BTreeSet<String>,
    ordinals: BTreeSet<u16>,
}

impl BundledExportIndex {
    fn from_image(file_name: String, image: &PeImage) -> Self {
        let mut names = BTreeSet::new();
        let mut ordinals = BTreeSet::new();
        for export in &image.exports {
            ordinals.extend([export.ordinal]);
            if let Some(name) = &export.name {
                names.extend([name.clone()]);
            }
        }
        Self {
            canonical_name: file_name,
            names,
            ordinals,
        }
    }

    fn exports(&self, symbol: &ImportSymbol) -> bool {
        match symbol {
            ImportSymbol::Name(name) => self.names.contains(name),
            ImportSymbol::Ordinal(ordinal) => self.ordinals.contains(ordinal),
        }
    }
}

const CARRIER_OS_DLLS: &[&str] = &[
    "advapi32.dll",
    "avrt.dll",
    "bcrypt.dll",
    "bcryptprimitives.dll",
    "cfgmgr32.dll",
    "combase.dll",
    "crypt32.dll",
    "d2d1.dll",
    "d3d12.dll",
    "dbghelp.dll",
    "dwrite.dll",
    "dxgi.dll",
    "gdi32.dll",
    "hid.dll",
    "imm32.dll",
    "iphlpapi.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "mf.dll",
    "mfplat.dll",
    "mfreadwrite.dll",
    "ncrypt.dll",
    "netapi32.dll",
    "ntdll.dll",
    "ole32.dll",
    "oleaut32.dll",
    "powrprof.dll",
    "propsys.dll",
    "psapi.dll",
    "rpcrt4.dll",
    "sechost.dll",
    "secur32.dll",
    "setupapi.dll",
    "shell32.dll",
    "shlwapi.dll",
    "sspicli.dll",
    "ucrtbase.dll",
    "user32.dll",
    "userenv.dll",
    "version.dll",
    "windowscodecs.dll",
    "winhttp.dll",
    "winmm.dll",
    "wintrust.dll",
    "ws2_32.dll",
    "xinput1_4.dll",
    "xinput9_1_0.dll",
];

fn is_carrier_os_dll(dll_name: &str) -> bool {
    let lower = dll_name.to_ascii_lowercase();
    lower.starts_with("api-ms-win-")
        || lower.starts_with("ext-ms-win-")
        || CARRIER_OS_DLLS.binary_search(&lower.as_str()).is_ok()
}

fn validate_plain_file_name(name: &str) -> Result<(), PeError> {
    let mut components = Path::new(name).components();
    let is_plain = !name.is_empty()
        && !name.contains('\\')
        && matches!(components.next(), Some(Component::Normal(_)))
        && components.next().is_none();
    if !is_plain {
        return Err(PeError::InvalidExecutableName {
            name: name.to_owned(),
        });
    }
    Ok(())
}

fn summarize_image(file_name: String, image: &PeImage) -> AnalyzedImage {
    let relocation_entry_count = image
        .relocations
        .iter()
        .map(|block| block.entries.len())
        .sum();
    let import_count = image.imports.iter().map(|desc| desc.symbols.len()).sum();
    let delay_import_count = image
        .delay_imports
        .iter()
        .map(|desc| desc.symbols.len())
        .sum();

    AnalyzedImage {
        file_name,
        header: image.header,
        entry_file_offset: image.rva_to_offset(image.header.entry_point_rva),
        section_count: image.sections.len(),
        relocation_block_count: image.relocations.len(),
        relocation_entry_count,
        exception_function_count: image
            .exception_directory
            .map_or(0, |info| info.function_count),
        tls_callback_count: image
            .tls_directory
            .as_ref()
            .map_or(0, |info| info.callback_rvas.len()),
        export_count: image.exports.len(),
        import_count,
        delay_import_count,
    }
}

fn classify_import(
    dll_name: &str,
    symbol: &ImportSymbol,
    bundled: &BTreeMap<String, BundledExportIndex>,
    shim_dlls: &[ConsoleDllSpec],
) -> ImportResolution {
    let lower = dll_name.to_ascii_lowercase();
    if let Some(provider) = bundled.get(&lower) {
        return if provider.exports(symbol) {
            ImportResolution::Bundled {
                provider_dll: provider.canonical_name.clone(),
            }
        } else {
            ImportResolution::Unresolved
        };
    }

    if let Some(shim) = shim_dlls.iter().find(|spec| spec.matches_dll(dll_name)) {
        let matched = match symbol {
            ImportSymbol::Name(name) => shim.exports_name(name),
            ImportSymbol::Ordinal(ordinal) => shim.exports_ordinal(*ordinal),
        };
        return if matched {
            ImportResolution::Redirected {
                shim_dll: shim.dll_name,
            }
        } else {
            ImportResolution::Unresolved
        };
    }

    if is_carrier_os_dll(dll_name) {
        ImportResolution::CarrierOs
    } else {
        ImportResolution::Unresolved
    }
}

fn collect_resolved_imports(
    importer: &str,
    descriptors: &[ImportDescriptor],
    is_delay_load: bool,
    bundled: &BTreeMap<String, BundledExportIndex>,
    shim_dlls: &[ConsoleDllSpec],
    out: &mut Vec<ResolvedImport>,
) {
    for desc in descriptors {
        for symbol in &desc.symbols {
            let resolution = classify_import(&desc.dll_name, symbol, bundled, shim_dlls);
            out.push(ResolvedImport {
                importer: importer.to_owned(),
                dll_name: desc.dll_name.clone(),
                symbol: symbol.clone(),
                is_delay_load,
                resolution,
            });
        }
    }
}

fn parse_file(path: &Path) -> Result<PeImage, PeError> {
    let bytes = fs::read(path).map_err(|source| PeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    PeImage::parse(&bytes)
}

fn index_directory_dlls(game_dir: &Path) -> Result<BTreeMap<String, (String, PathBuf)>, PeError> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    let read_dir = fs::read_dir(game_dir).map_err(|source| PeError::Io {
        path: game_dir.to_path_buf(),
        source,
    })?;
    for entry_result in read_dir {
        let entry = entry_result.map_err(|source| PeError::Io {
            path: game_dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let file_name = entry
            .file_name()
            .into_string()
            .map_err(|_| PeError::NonUtf8FileName { path: path.clone() })?;
        if Path::new(&file_name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
        {
            entries.push((file_name, path));
        }
    }
    entries.sort_by(|left, right| {
        left.0
            .to_ascii_lowercase()
            .cmp(&right.0.to_ascii_lowercase())
            .then_with(|| left.0.cmp(&right.0))
    });

    let mut available = BTreeMap::new();
    for (file_name, path) in entries {
        let lower = file_name.to_ascii_lowercase();
        if !available.contains_key(&lower) {
            available.extend([(lower, (file_name, path))]);
        }
    }
    Ok(available)
}

fn enqueue_imported_dlls(image: &PeImage, queue: &mut VecDeque<String>) {
    for desc in image.imports.iter().chain(image.delay_imports.iter()) {
        queue.push_back(desc.dll_name.to_ascii_lowercase());
    }
}

pub fn analyze_title_directory(
    game_dir: &Path,
    exe_name: &str,
    shim_dlls: &[ConsoleDllSpec],
) -> Result<ImportClosureReport, PeError> {
    validate_plain_file_name(exe_name)?;
    let exe_path = game_dir.join(exe_name);
    if !exe_path.is_file() {
        return Err(PeError::MissingEntryExecutable { path: exe_path });
    }

    let available_dlls = index_directory_dlls(game_dir)?;
    let exe_image = parse_file(&exe_path)?;

    let mut queue = VecDeque::new();
    enqueue_imported_dlls(&exe_image, &mut queue);

    let mut visited = BTreeSet::new();
    visited.extend([exe_name.to_ascii_lowercase()]);

    let mut parsed_images: Vec<(String, PeImage)> = Vec::new();
    parsed_images.push((exe_name.to_owned(), exe_image));

    let mut bundled: BTreeMap<String, BundledExportIndex> = BTreeMap::new();

    while let Some(dll_lower) = queue.pop_front() {
        if !visited.insert(dll_lower.clone()) {
            continue;
        }
        let Some((canonical_name, dll_path)) = available_dlls.get(&dll_lower) else {
            continue;
        };
        let image = parse_file(dll_path)?;
        enqueue_imported_dlls(&image, &mut queue);
        let index = BundledExportIndex::from_image(canonical_name.clone(), &image);
        bundled.extend([(dll_lower, index)]);
        parsed_images.push((canonical_name.clone(), image));
    }

    let mut images = Vec::with_capacity(parsed_images.len());
    let mut imports = Vec::new();

    for (file_name, image) in &parsed_images {
        images.push(summarize_image(file_name.clone(), image));
        collect_resolved_imports(
            file_name,
            &image.imports,
            false,
            &bundled,
            shim_dlls,
            &mut imports,
        );
        collect_resolved_imports(
            file_name,
            &image.delay_imports,
            true,
            &bundled,
            shim_dlls,
            &mut imports,
        );
    }

    Ok(ImportClosureReport {
        entry_exe: exe_name.to_owned(),
        images,
        imports,
    })
}
