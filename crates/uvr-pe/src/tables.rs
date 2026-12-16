// SPDX-License-Identifier: MIT

use object::LittleEndian as LE;
use object::pe;
use object::read::pe::{ExportTarget, Import, PeFile64};

use crate::error::PeError;
use crate::parser::{ExportSymbol, ImportDescriptor, ImportSymbol};

pub(crate) fn decode_utf8(bytes: &[u8], context: &'static str) -> Result<String, PeError> {
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| PeError::InvalidUtf8 { context })
}

pub(crate) fn parse_exports(pe: &PeFile64<'_>) -> Result<Vec<ExportSymbol>, PeError> {
    let Some(table) = pe.export_table().map_err(|source| PeError::ParseObject {
        context: "export table",
        source,
    })?
    else {
        return Ok(Vec::new());
    };
    let raw_exports = table.exports().map_err(|source| PeError::ParseObject {
        context: "export entries",
        source,
    })?;

    let mut out = Vec::with_capacity(raw_exports.len());
    for exp in raw_exports {
        if matches!(exp.target, ExportTarget::Address(0)) && exp.name.is_none() {
            continue;
        }
        let name = match exp.name {
            Some(raw) => Some(decode_utf8(raw, "export name")?),
            None => None,
        };
        let (rva, forwarded_to) = match exp.target {
            ExportTarget::Address(addr) => (addr, None),
            ExportTarget::ForwardByName(dll, sym) => {
                let dll_str = decode_utf8(dll, "export forwarder DLL")?;
                let sym_str = decode_utf8(sym, "export forwarder symbol")?;
                (0, Some(format!("{dll_str}.{sym_str}")))
            }
            ExportTarget::ForwardByOrdinal(dll, ord) => {
                let dll_str = decode_utf8(dll, "export forwarder DLL")?;
                (0, Some(format!("{dll_str}.#{}", ord.0)))
            }
        };
        out.push(ExportSymbol {
            ordinal: exp.ordinal.0,
            name,
            rva,
            forwarded_to,
        });
    }
    Ok(out)
}

pub(crate) fn parse_imports(pe: &PeFile64<'_>) -> Result<Vec<ImportDescriptor>, PeError> {
    let Some(table) = pe.import_table().map_err(|source| PeError::ParseObject {
        context: "import table",
        source,
    })?
    else {
        return Ok(Vec::new());
    };
    let descriptors = table.descriptors().map_err(|source| PeError::ParseObject {
        context: "import descriptors",
        source,
    })?;

    let mut out = Vec::new();
    for desc_res in descriptors {
        let desc = desc_res.map_err(|source| PeError::ParseObject {
            context: "import descriptor",
            source,
        })?;
        let raw_name = table
            .name(desc.name.get(LE))
            .map_err(|source| PeError::ParseObject {
                context: "import DLL name",
                source,
            })?;
        let dll_name = decode_utf8(raw_name, "import DLL name")?;

        let thunk_rva = {
            let oft = desc.original_first_thunk.get(LE);
            if oft != 0 {
                oft
            } else {
                desc.first_thunk.get(LE)
            }
        };
        let mut symbols = Vec::new();
        if thunk_rva != 0 {
            let mut thunks = table
                .thunks(thunk_rva)
                .map_err(|source| PeError::ParseObject {
                    context: "import thunk table",
                    source,
                })?;
            while let Some(thunk) =
                thunks
                    .next::<pe::ImageNtHeaders64>()
                    .map_err(|source| PeError::ParseObject {
                        context: "import thunk",
                        source,
                    })?
            {
                let imported = table
                    .import::<pe::ImageNtHeaders64>(thunk)
                    .map_err(|source| PeError::ParseObject {
                        context: "import symbol",
                        source,
                    })?;
                match imported {
                    Import::Ordinal(ord) => symbols.push(ImportSymbol::Ordinal(ord)),
                    Import::Name(_, raw_sym) => {
                        symbols.push(ImportSymbol::Name(decode_utf8(raw_sym, "import symbol")?));
                    }
                }
            }
        }
        out.push(ImportDescriptor { dll_name, symbols });
    }
    Ok(out)
}

pub(crate) fn parse_delay_imports(pe: &PeFile64<'_>) -> Result<Vec<ImportDescriptor>, PeError> {
    let Some(table) = pe
        .delay_load_import_table()
        .map_err(|source| PeError::ParseObject {
            context: "delay-load import table",
            source,
        })?
    else {
        return Ok(Vec::new());
    };
    let descriptors = table.descriptors().map_err(|source| PeError::ParseObject {
        context: "delay-load import descriptors",
        source,
    })?;

    let mut out = Vec::new();
    for desc_res in descriptors {
        let desc = desc_res.map_err(|source| PeError::ParseObject {
            context: "delay-load import descriptor",
            source,
        })?;
        let raw_name =
            table
                .name(desc.dll_name_rva.get(LE))
                .map_err(|source| PeError::ParseObject {
                    context: "delay-load DLL name",
                    source,
                })?;
        let dll_name = decode_utf8(raw_name, "delay-load DLL name")?;

        let int_rva = desc.import_name_table_rva.get(LE);
        let mut symbols = Vec::new();
        if int_rva != 0 {
            let mut thunks = table
                .thunks(int_rva)
                .map_err(|source| PeError::ParseObject {
                    context: "delay-load thunk table",
                    source,
                })?;
            while let Some(thunk) =
                thunks
                    .next::<pe::ImageNtHeaders64>()
                    .map_err(|source| PeError::ParseObject {
                        context: "delay-load thunk",
                        source,
                    })?
            {
                let imported = table
                    .import::<pe::ImageNtHeaders64>(thunk)
                    .map_err(|source| PeError::ParseObject {
                        context: "delay-load symbol",
                        source,
                    })?;
                match imported {
                    Import::Ordinal(ord) => symbols.push(ImportSymbol::Ordinal(ord)),
                    Import::Name(_, raw_sym) => {
                        symbols.push(ImportSymbol::Name(decode_utf8(
                            raw_sym,
                            "delay-load symbol",
                        )?));
                    }
                }
            }
        }
        out.push(ImportDescriptor { dll_name, symbols });
    }
    Ok(out)
}
