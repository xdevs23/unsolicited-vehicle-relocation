// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::PathBuf;

fn extract_json_strings(slice: &str) -> Result<Vec<String>, io::Error> {
    let mut out = Vec::new();
    let mut chars = slice.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            let mut item = String::new();
            let mut closed = false;
            for next in chars.by_ref() {
                if next == '"' {
                    closed = true;
                    break;
                }
                item.push(next);
            }
            if !closed {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unterminated JSON string",
                ));
            }
            out.push(item);
        }
    }
    Ok(out)
}

fn parse_hex_u16(text: &str) -> Result<u16, io::Error> {
    if text.len() != 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected 4-digit hex u16",
        ));
    }
    u16::from_str_radix(text, 16)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

fn find_json_field<'a>(content: &'a str, key: &str) -> Result<&'a str, io::Error> {
    let needle = format!("\"{key}\"");
    let Some(pos) = content.find(&needle) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing key {key}"),
        ));
    };
    let rest = &content[pos + needle.len()..];
    let Some((_, after_colon)) = rest.split_once(':') else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing ':' after {key}"),
        ));
    };
    Ok(after_colon.trim_start())
}

fn parse_string_field(content: &str, key: &str) -> Result<u16, io::Error> {
    let rest = find_json_field(content, key)?;
    let Some(after_quote) = rest.strip_prefix('"') else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected string value for {key}"),
        ));
    };
    let Some((hex, _)) = after_quote.split_once('"') else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unterminated string value for {key}"),
        ));
    };
    parse_hex_u16(hex)
}

fn parse_array_field(content: &str, key: &str) -> Result<Vec<u16>, io::Error> {
    let rest = find_json_field(content, key)?;
    let Some(after_open) = rest.strip_prefix('[') else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected array value for {key}"),
        ));
    };
    let Some((inner, _)) = after_open.split_once(']') else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unterminated array value for {key}"),
        ));
    };
    let strings = extract_json_strings(inner)?;
    if strings.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("empty array for {key}"),
        ));
    }
    strings.iter().map(|s| parse_hex_u16(s)).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=supported-products.json");
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    let content = fs::read_to_string(manifest_dir.join("supported-products.json"))?;

    let vendor_id = parse_string_field(&content, "vendor_id")?;
    let bus_ids = parse_array_field(&content, "bus_ids")?;
    let product_ids = parse_array_field(&content, "product_ids")?;

    let mut out = String::new();
    writeln!(out, "pub const VENDOR_ID: u16 = 0x{vendor_id:04X};")?;
    writeln!(out, "pub const SUPPORTED_BUS_IDS: &[u16] = &[")?;
    for id in &bus_ids {
        writeln!(out, "    0x{id:04X},")?;
    }
    writeln!(out, "];")?;
    writeln!(out, "pub const SUPPORTED_PRODUCT_IDS: &[u16] = &[")?;
    for id in &product_ids {
        writeln!(out, "    0x{id:04X},")?;
    }
    writeln!(out, "];")?;

    fs::write(out_dir.join("supported_products.rs"), out)?;
    Ok(())
}
