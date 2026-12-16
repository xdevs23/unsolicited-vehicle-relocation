// SPDX-License-Identifier: MIT

use std::fs;

use crate::abi::align_down;
use crate::error::{MeminfoField, OsOperation, XmemError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressure {
    Normal,
    Elevated,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostMemorySnapshot {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub psi_some_avg10: Option<f64>,
}

fn parse_meminfo_kib_line(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?;
    let number = rest.split_whitespace().next()?;
    let kib = number.parse::<u64>().ok()?;
    kib.checked_mul(1024)
}

pub fn parse_meminfo(contents: &str) -> Result<(u64, u64), XmemError> {
    let mut total = None;
    let mut available = None;

    for line in contents.lines() {
        if let Some(bytes) = parse_meminfo_kib_line(line, "MemTotal:") {
            total = Some(bytes);
        } else if let Some(bytes) = parse_meminfo_kib_line(line, "MemAvailable:") {
            available = Some(bytes);
        }
    }

    let total_bytes = total.ok_or(XmemError::MeminfoMissingField {
        field: MeminfoField::MemTotal,
    })?;
    let available_bytes = available.ok_or(XmemError::MeminfoMissingField {
        field: MeminfoField::MemAvailable,
    })?;
    Ok((total_bytes, available_bytes))
}

#[must_use]
pub fn parse_psi_some_avg10(contents: &str) -> Option<f64> {
    for line in contents.lines() {
        let Some(rest) = line.strip_prefix("some ") else {
            continue;
        };
        for token in rest.split_whitespace() {
            if let Some(raw) = token.strip_prefix("avg10=") {
                return raw.parse::<f64>().ok();
            }
        }
    }
    None
}

#[must_use]
pub fn classify_pressure(snapshot: &HostMemorySnapshot) -> MemoryPressure {
    if snapshot.total_bytes == 0 {
        return MemoryPressure::Critical;
    }
    if snapshot.psi_some_avg10.is_some_and(|avg| avg >= 25.0)
        || snapshot.available_bytes.saturating_mul(16) < snapshot.total_bytes
    {
        return MemoryPressure::Critical;
    }
    if snapshot.psi_some_avg10.is_some_and(|avg| avg >= 5.0)
        || snapshot.available_bytes.saturating_mul(8) < snapshot.total_bytes
    {
        return MemoryPressure::Elevated;
    }
    MemoryPressure::Normal
}

pub fn sample_host_memory() -> Result<HostMemorySnapshot, XmemError> {
    let meminfo = fs::read_to_string("/proc/meminfo").map_err(|source| XmemError::Os {
        operation: OsOperation::ReadMeminfo,
        source,
    })?;
    let (total_bytes, available_bytes) = parse_meminfo(&meminfo)?;
    let psi_some_avg10 = fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|text| parse_psi_some_avg10(&text));
    Ok(HostMemorySnapshot {
        total_bytes,
        available_bytes,
        psi_some_avg10,
    })
}

pub fn compute_slab_bytes(
    snapshot: &HostMemorySnapshot,
    granule_bytes: u64,
    requested_pages: usize,
) -> Result<u64, XmemError> {
    let requested_u64 = u64::try_from(requested_pages).map_err(|_| XmemError::OutOfMemory)?;
    let requested_bytes = requested_u64
        .checked_mul(granule_bytes)
        .ok_or(XmemError::OutOfMemory)?
        .max(granule_bytes);
    let target_chunk = match classify_pressure(snapshot) {
        MemoryPressure::Critical => granule_bytes,
        MemoryPressure::Elevated => align_down(snapshot.available_bytes >> 10, granule_bytes),
        MemoryPressure::Normal => align_down(snapshot.available_bytes >> 8, granule_bytes),
    };
    Ok(requested_bytes.max(target_chunk.max(granule_bytes)))
}
