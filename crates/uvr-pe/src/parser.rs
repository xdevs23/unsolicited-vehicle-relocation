// SPDX-License-Identifier: MIT

use std::fmt;

use object::LittleEndian as LE;
use object::U64;
use object::pe;
use object::read::Bytes;
use object::read::pe::PeFile64;

use crate::error::PeError;
use crate::tables::{decode_utf8, parse_delay_imports, parse_exports, parse_imports};

const RUNTIME_FUNCTION_SIZE: u32 = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataDirectory {
    pub rva: u32,
    pub size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeHeader {
    pub machine: u16,
    pub section_count: u16,
    pub timestamp: u32,
    pub characteristics: u16,
    pub image_base: u64,
    pub entry_point_rva: u32,
    pub section_alignment: u32,
    pub file_alignment: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub subsystem: u16,
    pub dll_characteristics: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionHeader {
    pub name: String,
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub raw_size: u32,
    pub raw_offset: u32,
    pub characteristics: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelocationEntry {
    pub kind: u8,
    pub offset: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocationBlock {
    pub page_rva: u32,
    pub entries: Vec<RelocationEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExceptionDirectoryInfo {
    pub rva: u32,
    pub size: u32,
    pub function_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsDirectoryInfo {
    pub start_address_of_raw_data: u64,
    pub end_address_of_raw_data: u64,
    pub address_of_index: u64,
    pub address_of_callbacks: u64,
    pub size_of_zero_fill: u32,
    pub characteristics: u32,
    pub callback_rvas: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSymbol {
    pub ordinal: u16,
    pub name: Option<String>,
    pub rva: u32,
    pub forwarded_to: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImportSymbol {
    Name(String),
    Ordinal(u16),
}

impl fmt::Display for ImportSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => f.write_str(name),
            Self::Ordinal(ordinal) => write!(f, "#{ordinal}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDescriptor {
    pub dll_name: String,
    pub symbols: Vec<ImportSymbol>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeImage {
    pub header: PeHeader,
    pub sections: Vec<SectionHeader>,
    pub data_directories: Vec<DataDirectory>,
    pub relocations: Vec<RelocationBlock>,
    pub exception_directory: Option<ExceptionDirectoryInfo>,
    pub tls_directory: Option<TlsDirectoryInfo>,
    pub exports: Vec<ExportSymbol>,
    pub imports: Vec<ImportDescriptor>,
    pub delay_imports: Vec<ImportDescriptor>,
    file_len: usize,
}

fn decode_section_name(raw: [u8; 8]) -> Result<String, PeError> {
    let trimmed = raw
        .iter()
        .position(|&b| b == 0)
        .map_or(&raw[..], |end| &raw[..end]);
    decode_utf8(trimmed, "section name")
}

fn parse_relocations(pe: &PeFile64<'_>, bytes: &[u8]) -> Result<Vec<RelocationBlock>, PeError> {
    let sections = pe.section_table();
    let Some(blocks) = pe
        .data_directories()
        .relocation_blocks(bytes, &sections)
        .map_err(|source| PeError::ParseObject {
            context: "base relocation directory",
            source,
        })?
    else {
        return Ok(Vec::new());
    };

    let mut out = Vec::new();
    for block_res in blocks {
        let block = block_res.map_err(|source| PeError::ParseObject {
            context: "base relocation block",
            source,
        })?;
        let page_rva = block.virtual_address();
        let mut entries = Vec::new();
        for reloc in block {
            let offset_u32 = reloc.virtual_address.wrapping_sub(page_rva);
            let offset = u16::try_from(offset_u32).map_err(|_| PeError::UnmappedRva {
                context: "base relocation entry",
                rva: reloc.virtual_address,
            })?;
            let kind = u8::try_from(reloc.typ.0).map_err(|_| PeError::UnmappedRva {
                context: "base relocation type",
                rva: reloc.virtual_address,
            })?;
            entries.push(RelocationEntry { kind, offset });
        }
        out.push(RelocationBlock { page_rva, entries });
    }
    Ok(out)
}

fn parse_exception_directory(pe: &PeFile64<'_>) -> Result<Option<ExceptionDirectoryInfo>, PeError> {
    let Some(dir) = pe.data_directory(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION) else {
        return Ok(None);
    };
    let (rva, size) = dir.address_range();
    if rva == 0 || size == 0 {
        return Ok(None);
    }
    if !size.is_multiple_of(RUNTIME_FUNCTION_SIZE) {
        return Err(PeError::InvalidExceptionTableSize { size });
    }
    let function_count = usize::try_from(size / RUNTIME_FUNCTION_SIZE)
        .map_err(|_| PeError::InvalidExceptionTableSize { size })?;
    Ok(Some(ExceptionDirectoryInfo {
        rva,
        size,
        function_count,
    }))
}

fn parse_tls_directory(
    pe: &PeFile64<'_>,
    bytes: &[u8],
    image_base: u64,
) -> Result<Option<TlsDirectoryInfo>, PeError> {
    let Some(dir) = pe.data_directory(pe::IMAGE_DIRECTORY_ENTRY_TLS) else {
        return Ok(None);
    };
    let (rva, size) = dir.address_range();
    if rva == 0 || size == 0 {
        return Ok(None);
    }
    let sections = pe.section_table();
    let raw = dir
        .data(bytes, &sections)
        .map_err(|source| PeError::ParseObject {
            context: "TLS directory",
            source,
        })?;
    let mut cursor = Bytes(raw);
    let tls = cursor
        .read::<pe::ImageTlsDirectory64>()
        .map_err(|()| PeError::UnmappedRva {
            context: "TLS directory header",
            rva,
        })?;

    let address_of_callbacks = tls.address_of_call_backs.get(LE);
    let mut callback_rvas = Vec::new();
    if address_of_callbacks != 0 {
        let cb_rva_u64 =
            address_of_callbacks
                .checked_sub(image_base)
                .ok_or(PeError::InvalidTlsCallback {
                    va: address_of_callbacks,
                    image_base,
                })?;
        let cb_rva = u32::try_from(cb_rva_u64).map_err(|_| PeError::InvalidTlsCallback {
            va: address_of_callbacks,
            image_base,
        })?;
        let cb_slice = sections
            .pe_data_at(bytes, cb_rva)
            .ok_or(PeError::UnmappedRva {
                context: "TLS callback table",
                rva: cb_rva,
            })?;
        let mut cb_cursor = Bytes(cb_slice);
        while let Ok(entry) = cb_cursor.read::<U64<LE>>() {
            let va = entry.get(LE);
            if va == 0 {
                break;
            }
            let rva_u64 = va
                .checked_sub(image_base)
                .ok_or(PeError::InvalidTlsCallback { va, image_base })?;
            let cb_entry_rva = u32::try_from(rva_u64)
                .map_err(|_| PeError::InvalidTlsCallback { va, image_base })?;
            callback_rvas.push(cb_entry_rva);
        }
    }

    Ok(Some(TlsDirectoryInfo {
        start_address_of_raw_data: tls.start_address_of_raw_data.get(LE),
        end_address_of_raw_data: tls.end_address_of_raw_data.get(LE),
        address_of_index: tls.address_of_index.get(LE),
        address_of_callbacks,
        size_of_zero_fill: tls.size_of_zero_fill.get(LE),
        characteristics: tls.characteristics.get(LE),
        callback_rvas,
    }))
}

impl PeImage {
    pub fn parse(bytes: &[u8]) -> Result<Self, PeError> {
        let pe = PeFile64::parse(bytes).map_err(|source| PeError::ParseObject {
            context: "headers",
            source,
        })?;
        let nt = pe.nt_headers();
        let file_hdr = &nt.file_header;
        let opt_hdr = &nt.optional_header;

        let machine = file_hdr.machine.get(LE);
        if machine != pe::IMAGE_FILE_MACHINE_AMD64 {
            return Err(PeError::UnsupportedMachine { found: machine.0 });
        }

        let header = PeHeader {
            machine: machine.0,
            section_count: file_hdr.number_of_sections.get(LE),
            timestamp: file_hdr.time_date_stamp.get(LE),
            characteristics: file_hdr.characteristics.get(LE).0,
            image_base: opt_hdr.image_base.get(LE),
            entry_point_rva: opt_hdr.address_of_entry_point.get(LE),
            section_alignment: opt_hdr.section_alignment.get(LE),
            file_alignment: opt_hdr.file_alignment.get(LE),
            size_of_image: opt_hdr.size_of_image.get(LE),
            size_of_headers: opt_hdr.size_of_headers.get(LE),
            subsystem: opt_hdr.subsystem.get(LE).0,
            dll_characteristics: opt_hdr.dll_characteristics.get(LE).0,
        };

        let mut sections = Vec::with_capacity(usize::from(header.section_count));
        for sec in pe.section_table().iter() {
            sections.push(SectionHeader {
                name: decode_section_name(sec.name)?,
                virtual_size: sec.virtual_size.get(LE),
                virtual_address: sec.virtual_address.get(LE),
                raw_size: sec.size_of_raw_data.get(LE),
                raw_offset: sec.pointer_to_raw_data.get(LE),
                characteristics: sec.characteristics.get(LE).0,
            });
        }

        let data_directories = pe
            .data_directories()
            .iter()
            .map(|dir| DataDirectory {
                rva: dir.virtual_address.get(LE),
                size: dir.size.get(LE),
            })
            .collect();

        let relocations = parse_relocations(&pe, bytes)?;
        let exception_directory = parse_exception_directory(&pe)?;
        let tls_directory = parse_tls_directory(&pe, bytes, header.image_base)?;
        let exports = parse_exports(&pe)?;
        let imports = parse_imports(&pe)?;
        let delay_imports = parse_delay_imports(&pe)?;

        Ok(Self {
            header,
            sections,
            data_directories,
            relocations,
            exception_directory,
            tls_directory,
            exports,
            imports,
            delay_imports,
            file_len: bytes.len(),
        })
    }

    #[must_use]
    pub fn rva_to_offset(&self, rva: u32) -> Option<usize> {
        if rva < self.header.size_of_headers {
            let offset = usize::try_from(rva).ok()?;
            return (offset < self.file_len).then_some(offset);
        }
        for sec in &self.sections {
            let Some(rel) = rva.checked_sub(sec.virtual_address) else {
                continue;
            };
            let mapped_size = sec.virtual_size.min(sec.raw_size);
            if rel < mapped_size
                && let Some(raw_pos) = sec.raw_offset.checked_add(rel)
                && let Ok(offset) = usize::try_from(raw_pos)
                && offset < self.file_len
            {
                return Some(offset);
            }
        }
        None
    }
}
