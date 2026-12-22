// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const SOURCE_ROOTS: [&str; 5] = [
    "../uvr-gfx10-desc/src",
    "../uvr-shader-container/src",
    "../uvr-shader-core/src",
    "../uvr-shader-gfx10/src",
    "../uvr-shader-spirv/src",
];

const STAGE_SOURCE_FILES: [&str; 7] = [
    "../uvr-gfx-core/src/buffer_format.rs",
    "../uvr-gfx-core/src/buffer_stride_table.rs",
    "../uvr-gfx-core/src/global_va_table.rs",
    "../uvr-gfx-core/src/root_layout.rs",
    "src/bin_io.rs",
    "src/compile.rs",
    "src/stage_cache.rs",
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            block: [0; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(&mut self, chunk: &[u8; 64]) {
        let mut schedule = [0u32; 64];
        for (idx, bytes) in chunk.as_chunks::<4>().0.iter().enumerate() {
            schedule[idx] = u32::from_be_bytes(*bytes);
        }
        for idx in 16..64 {
            let s0 = schedule[idx - 15].rotate_right(7)
                ^ schedule[idx - 15].rotate_right(18)
                ^ (schedule[idx - 15] >> 3);
            let s1 = schedule[idx - 2].rotate_right(17)
                ^ schedule[idx - 2].rotate_right(19)
                ^ (schedule[idx - 2] >> 10);
            schedule[idx] = schedule[idx - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[idx - 7])
                .wrapping_add(s1);
        }
        let [
            mut va,
            mut vb,
            mut vc,
            mut vd,
            mut ve,
            mut vf,
            mut vg,
            mut vh,
        ] = self.state;
        for idx in 0..64 {
            let s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
            let ch = (ve & vf) ^ ((!ve) & vg);
            let temp1 = vh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[idx])
                .wrapping_add(schedule[idx]);
            let s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
            let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
            let temp2 = s0.wrapping_add(maj);

            vh = vg;
            vg = vf;
            vf = ve;
            ve = vd.wrapping_add(temp1);
            vd = vc;
            vc = vb;
            vb = va;
            va = temp1.wrapping_add(temp2);
        }
        let deltas = [va, vb, vc, vd, ve, vf, vg, vh];
        for (slot, delta) in self.state.iter_mut().zip(deltas) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self
            .total_bytes
            .saturating_add(u64::try_from(data.len()).unwrap_or(u64::MAX));
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            if data.len() < need {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            let (head, tail) = data.split_at(need);
            self.block[self.block_len..64].copy_from_slice(head);
            let block = self.block;
            self.compress(&block);
            self.block_len = 0;
            data = tail;
        }
        let (chunks, remainder) = data.as_chunks::<64>();
        for chunk in chunks {
            self.compress(chunk);
        }
        if !remainder.is_empty() {
            self.block[..remainder.len()].copy_from_slice(remainder);
            self.block_len = remainder.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *chunk = word.to_be_bytes();
        }
        out
    }
}

fn collect_source_files(
    dir: &Path,
    rel_prefix: &str,
    out: &mut Vec<(String, PathBuf)>,
) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries = Vec::new();
    for entry_res in fs::read_dir(dir)? {
        entries.push(entry_res?);
    }
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-utf8 source file name",
            ));
        };
        let rel = format!("{rel_prefix}/{name_str}");
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_source_files(&path, &rel, out)?;
        } else if file_type.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
            out.push((rel, path));
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "CARGO_MANIFEST_DIR not set"))?;
    let out_dir = env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "OUT_DIR not set"))?;

    let mut files = Vec::new();
    for root in SOURCE_ROOTS {
        let root_path = manifest_dir.join(root);
        collect_source_files(&root_path, root, &mut files)?;
    }
    for rel in STAGE_SOURCE_FILES {
        let path = manifest_dir.join(rel);
        println!("cargo:rerun-if-changed={}", path.display());
        files.push((String::from(rel), path));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    hasher.update(b"uvr-stage-compiler-fingerprint-v3");
    for (rel, path) in &files {
        let content = fs::read(path)?;
        let path_len = u64::try_from(rel.len()).unwrap_or(u64::MAX);
        let content_len = u64::try_from(content.len()).unwrap_or(u64::MAX);
        hasher.update(&path_len.to_le_bytes());
        hasher.update(rel.as_bytes());
        hasher.update(&content_len.to_le_bytes());
        hasher.update(&content);
    }
    let digest = hasher.finalize();

    let mut generated = String::from("pub const STAGE_COMPILER_FINGERPRINT: [u8; 32] = [\n    ");
    for (idx, byte) in digest.iter().enumerate() {
        if idx > 0 && idx % 8 == 0 {
            generated.push_str("\n    ");
        }
        write!(&mut generated, "0x{byte:02x}, ")
            .map_err(|err| io::Error::other(err.to_string()))?;
    }
    generated.push_str("\n];\n");

    let target_file = out_dir.join("compiler_fingerprint.rs");
    fs::write(target_file, generated)
}
