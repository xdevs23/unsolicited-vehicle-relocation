// SPDX-License-Identifier: MIT

const WORD_BYTES: usize = size_of::<u32>();

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeDataTable {
    base_byte: u32,
    words: Vec<u32>,
}

impl CodeDataTable {
    #[must_use]
    pub fn from_bytecode(bytecode: &[u8], lowest_byte: u32) -> Option<Self> {
        let start = usize::try_from(lowest_byte).ok()? / WORD_BYTES * WORD_BYTES;
        let words: Vec<u32> = bytecode
            .get(start..)?
            .chunks(WORD_BYTES)
            .map(|chunk| {
                let mut word = [0u8; WORD_BYTES];
                word[..chunk.len()].copy_from_slice(chunk);
                u32::from_le_bytes(word)
            })
            .collect();
        if words.is_empty() {
            return None;
        }
        Some(Self {
            base_byte: u32::try_from(start).ok()?,
            words,
        })
    }

    #[must_use]
    pub const fn base_byte(&self) -> u32 {
        self.base_byte
    }

    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    #[must_use]
    pub fn load(&self, byte_offset: u32) -> u32 {
        byte_offset
            .checked_sub(self.base_byte)
            .and_then(|relative| usize::try_from(relative).ok())
            .and_then(|relative| self.words.get(relative / WORD_BYTES))
            .copied()
            .unwrap_or(0)
    }
}
