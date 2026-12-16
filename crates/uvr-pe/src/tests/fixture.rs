// SPDX-License-Identifier: MIT

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ImportSymbol;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn u32_exact(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(num) => num,
        Err(err) => panic!("value {val} exceeds u32: {err}"),
    }
}

fn u16_exact(val: usize) -> u16 {
    match u16::try_from(val) {
        Ok(num) => num,
        Err(err) => panic!("value {val} exceeds u16: {err}"),
    }
}

pub(super) struct TempDir {
    pub(super) root: PathBuf,
}

impl TempDir {
    pub(super) fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("uvr-pe-test-{label}-{}-{seq}", std::process::id()));
        if let Err(err) = fs::create_dir_all(&root) {
            panic!("failed to create temp dir {}: {err}", root.display());
        }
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

pub(super) struct SyntheticPeBuilder {
    image_base: u64,
    rdata: Vec<u8>,
    dirs: [(u32, u32); 16],
}

impl SyntheticPeBuilder {
    const RDATA_RVA: u32 = 0x2000;
    const RDATA_RAW: u32 = 0x0400;

    pub(super) fn new() -> Self {
        Self {
            image_base: 0x0000_0001_4000_0000,
            rdata: Vec::new(),
            dirs: [(0, 0); 16],
        }
    }

    fn align(&mut self, alignment: usize) {
        while !self.rdata.len().is_multiple_of(alignment) {
            self.rdata.push(0);
        }
    }

    fn current_rva(&self) -> u32 {
        Self::RDATA_RVA + u32_exact(self.rdata.len())
    }

    fn push_bytes(&mut self, data: &[u8]) -> u32 {
        let rva = self.current_rva();
        self.rdata.extend_from_slice(data);
        rva
    }

    fn push_cstr(&mut self, text: &str) -> u32 {
        let rva = self.push_bytes(text.as_bytes());
        self.rdata.push(0);
        rva
    }

    fn set_dir(&mut self, index: usize, rva: u32, size: u32) {
        self.dirs[index] = (rva, size);
    }

    pub(super) fn add_exports(
        &mut self,
        named: &[&str],
        ordinal_only: &[(u16, u32)],
        forwarder: Option<(&str, &str)>,
    ) {
        self.align(4);
        let mut entries: Vec<(Option<String>, u32, Option<String>)> = Vec::new();
        for name in named {
            entries.push((Some((*name).to_owned()), 0x1010, None));
        }
        for &(ordinal, rva) in ordinal_only {
            let target_len = usize::from(ordinal);
            while entries.len() + 1 < target_len {
                entries.push((None, 0, None));
            }
            entries.push((None, rva, None));
        }
        if let Some((name, target)) = forwarder {
            entries.push((Some(name.to_owned()), 0, Some(target.to_owned())));
        }

        let dir_start = self.rdata.len();
        let dir_rva = self.push_bytes(&[0u8; 40]);

        let mut name_rvas = Vec::new();
        let mut name_ords = Vec::new();
        let mut func_rvas = Vec::new();

        for (idx, (name_opt, rva, fwd_opt)) in entries.into_iter().enumerate() {
            let actual_rva = match fwd_opt {
                Some(target) => self.push_cstr(&target),
                None => rva,
            };
            func_rvas.push(actual_rva);
            if let Some(name) = name_opt {
                name_rvas.push(self.push_cstr(&name));
                name_ords.push(u16_exact(idx));
            }
        }

        self.align(4);
        let fn_table_rva = self.current_rva();
        for rva in &func_rvas {
            self.rdata.extend_from_slice(&rva.to_le_bytes());
        }
        let name_table_rva = self.current_rva();
        for rva in &name_rvas {
            self.rdata.extend_from_slice(&rva.to_le_bytes());
        }
        let ord_table_rva = self.current_rva();
        for ord in &name_ords {
            self.rdata.extend_from_slice(&ord.to_le_bytes());
        }

        let dir_size = u32_exact(self.rdata.len() - dir_start);
        self.rdata[dir_start + 16..dir_start + 20].copy_from_slice(&1u32.to_le_bytes());
        self.rdata[dir_start + 20..dir_start + 24]
            .copy_from_slice(&u32_exact(func_rvas.len()).to_le_bytes());
        self.rdata[dir_start + 24..dir_start + 28]
            .copy_from_slice(&u32_exact(name_rvas.len()).to_le_bytes());
        self.rdata[dir_start + 28..dir_start + 32].copy_from_slice(&fn_table_rva.to_le_bytes());
        self.rdata[dir_start + 32..dir_start + 36].copy_from_slice(&name_table_rva.to_le_bytes());
        self.rdata[dir_start + 36..dir_start + 40].copy_from_slice(&ord_table_rva.to_le_bytes());

        self.set_dir(0, dir_rva, dir_size);
    }

    pub(super) fn add_imports(&mut self, imports: &[(&str, &[ImportSymbol])]) {
        let mut prepared = Vec::new();
        for (dll, syms) in imports {
            let dll_rva = self.push_cstr(dll);
            let mut thunks = Vec::new();
            for sym in *syms {
                match sym {
                    ImportSymbol::Name(name) => {
                        self.align(2);
                        let hint_rva = self.push_bytes(&0u16.to_le_bytes());
                        self.rdata.extend_from_slice(name.as_bytes());
                        self.rdata.push(0);
                        thunks.push(u64::from(hint_rva));
                    }
                    ImportSymbol::Ordinal(ordinal) => {
                        thunks.push((1u64 << 63) | u64::from(*ordinal));
                    }
                }
            }
            thunks.push(0);
            self.align(8);
            let ilt_rva = self.current_rva();
            for thunk in thunks {
                self.rdata.extend_from_slice(&thunk.to_le_bytes());
            }
            prepared.push((dll_rva, ilt_rva));
        }

        self.align(4);
        let dir_rva = self.current_rva();
        for (dll_rva, ilt_rva) in &prepared {
            self.rdata.extend_from_slice(&ilt_rva.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
            self.rdata.extend_from_slice(&dll_rva.to_le_bytes());
            self.rdata.extend_from_slice(&ilt_rva.to_le_bytes());
        }
        self.rdata.extend_from_slice(&[0u8; 20]);
        let dir_size = u32_exact((prepared.len() + 1) * 20);
        self.set_dir(1, dir_rva, dir_size);
    }

    pub(super) fn add_delay_imports(&mut self, imports: &[(&str, &[ImportSymbol])]) {
        let mut prepared = Vec::new();
        for (dll, syms) in imports {
            let dll_rva = self.push_cstr(dll);
            let mut thunks = Vec::new();
            for sym in *syms {
                match sym {
                    ImportSymbol::Name(name) => {
                        self.align(2);
                        let hint_rva = self.push_bytes(&0u16.to_le_bytes());
                        self.rdata.extend_from_slice(name.as_bytes());
                        self.rdata.push(0);
                        thunks.push(u64::from(hint_rva));
                    }
                    ImportSymbol::Ordinal(ordinal) => {
                        thunks.push((1u64 << 63) | u64::from(*ordinal));
                    }
                }
            }
            thunks.push(0);
            self.align(8);
            let int_rva = self.current_rva();
            for thunk in thunks {
                self.rdata.extend_from_slice(&thunk.to_le_bytes());
            }
            prepared.push((dll_rva, int_rva));
        }

        self.align(4);
        let dir_rva = self.current_rva();
        for (dll_rva, int_rva) in &prepared {
            self.rdata.extend_from_slice(&1u32.to_le_bytes());
            self.rdata.extend_from_slice(&dll_rva.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
            self.rdata.extend_from_slice(&int_rva.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
            self.rdata.extend_from_slice(&0u32.to_le_bytes());
        }
        self.rdata.extend_from_slice(&[0u8; 32]);
        let dir_size = u32_exact((prepared.len() + 1) * 32);
        self.set_dir(13, dir_rva, dir_size);
    }

    pub(super) fn add_relocs(&mut self, page_rva: u32, entries: &[(u8, u16)]) {
        self.align(4);
        let block_size = u32_exact(8 + entries.len() * 2);
        let dir_rva = self.current_rva();
        self.rdata.extend_from_slice(&page_rva.to_le_bytes());
        self.rdata.extend_from_slice(&block_size.to_le_bytes());
        for &(kind, offset) in entries {
            let raw = (u16::from(kind) << 12) | (offset & 0x0FFF);
            self.rdata.extend_from_slice(&raw.to_le_bytes());
        }
        self.set_dir(5, dir_rva, block_size);
    }

    pub(super) fn add_pdata(&mut self, function_count: usize) {
        self.align(4);
        let dir_rva = self.current_rva();
        let size = u32_exact(function_count * 12);
        self.rdata.resize(self.rdata.len() + function_count * 12, 0);
        self.set_dir(3, dir_rva, size);
    }

    pub(super) fn add_tls(&mut self, callback_rvas: &[u32]) {
        self.align(8);
        let cb_table_rva = self.current_rva();
        for &rva in callback_rvas {
            let va = self.image_base + u64::from(rva);
            self.rdata.extend_from_slice(&va.to_le_bytes());
        }
        self.rdata.extend_from_slice(&0u64.to_le_bytes());

        let dir_rva = self.current_rva();
        self.rdata
            .extend_from_slice(&(self.image_base + 0x1000).to_le_bytes());
        self.rdata
            .extend_from_slice(&(self.image_base + 0x1040).to_le_bytes());
        self.rdata
            .extend_from_slice(&(self.image_base + 0x1080).to_le_bytes());
        self.rdata
            .extend_from_slice(&(self.image_base + u64::from(cb_table_rva)).to_le_bytes());
        self.rdata.extend_from_slice(&16u32.to_le_bytes());
        self.rdata.extend_from_slice(&0u32.to_le_bytes());
        self.set_dir(9, dir_rva, 40);
    }

    pub(super) fn build(mut self) -> Vec<u8> {
        let rdata_vsize = u32_exact(self.rdata.len().max(1));
        let padded_rdata_len = self.rdata.len().max(0x200).next_multiple_of(0x200);
        self.rdata.resize(padded_rdata_len, 0);
        let rdata_raw_size = u32_exact(self.rdata.len());

        let mut out = vec![0u8; 0x0400];
        out[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        out[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

        let pe = 0x80usize;
        out[pe..pe + 4].copy_from_slice(&0x0000_4550u32.to_le_bytes());

        let coff = pe + 4;
        out[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
        out[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes());
        out[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        out[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());

        let opt = coff + 20;
        out[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        out[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        out[opt + 24..opt + 32].copy_from_slice(&self.image_base.to_le_bytes());
        out[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        out[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
        out[opt + 56..opt + 60].copy_from_slice(&0x6000u32.to_le_bytes());
        out[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
        out[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        out[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes());
        out[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        for (idx, &(rva, size)) in self.dirs.iter().enumerate() {
            let off = opt + 112 + idx * 8;
            out[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            out[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        }

        let sec0 = opt + 240;
        out[sec0..sec0 + 5].copy_from_slice(b".text");
        out[sec0 + 8..sec0 + 12].copy_from_slice(&0x0200u32.to_le_bytes());
        out[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        out[sec0 + 16..sec0 + 20].copy_from_slice(&0x0200u32.to_le_bytes());
        out[sec0 + 20..sec0 + 24].copy_from_slice(&0x0200u32.to_le_bytes());
        out[sec0 + 36..sec0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

        let sec1 = sec0 + 40;
        out[sec1..sec1 + 6].copy_from_slice(b".rdata");
        out[sec1 + 8..sec1 + 12].copy_from_slice(&rdata_vsize.to_le_bytes());
        out[sec1 + 12..sec1 + 16].copy_from_slice(&Self::RDATA_RVA.to_le_bytes());
        out[sec1 + 16..sec1 + 20].copy_from_slice(&rdata_raw_size.to_le_bytes());
        out[sec1 + 20..sec1 + 24].copy_from_slice(&Self::RDATA_RAW.to_le_bytes());
        out[sec1 + 36..sec1 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes());

        out.extend_from_slice(&self.rdata);
        out
    }
}
