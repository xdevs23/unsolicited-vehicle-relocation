// SPDX-License-Identifier: MIT

use std::path::Path;

use super::violations::{ForbiddenClippyLint, SuppressionAttribute, Violation};

#[derive(Debug, PartialEq, Eq)]
enum AttrToken<'a> {
    Ident(&'a str),
    PathSep,
    LParen,
    RParen,
    Comma,
    Other,
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

struct Scanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Scanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        if byte == b'\n' {
            self.line += 1;
        }
        Some(byte)
    }

    fn step(&mut self) {
        if let Some(byte) = self.peek() {
            self.pos += 1;
            if byte == b'\n' {
                self.line += 1;
            }
        }
    }

    fn skip_whitespace_and_comments(&mut self) {
        loop {
            while let Some(byte) = self.peek() {
                if byte.is_ascii_whitespace() {
                    self.step();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
                while let Some(byte) = self.advance() {
                    if byte == b'\n' {
                        break;
                    }
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
                self.skip_block_comment();
                continue;
            }
            break;
        }
    }

    fn skip_block_comment(&mut self) {
        self.step();
        self.step();
        let mut depth = 1_usize;
        while depth > 0 {
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
                self.step();
                self.step();
                depth += 1;
            } else if self.peek() == Some(b'*') && self.peek_at(1) == Some(b'/') {
                self.step();
                self.step();
                depth -= 1;
            } else if self.advance().is_none() {
                break;
            }
        }
    }

    fn try_skip_raw_string(&mut self) -> bool {
        let offset = if matches!(self.peek(), Some(b'b' | b'c')) && self.peek_at(1) == Some(b'r') {
            2
        } else if self.peek() == Some(b'r') {
            1
        } else {
            return false;
        };

        let mut hashes = 0_usize;
        while self.peek_at(offset + hashes) == Some(b'#') {
            hashes += 1;
        }
        if self.peek_at(offset + hashes) != Some(b'"') {
            return false;
        }

        for _ in 0..=(offset + hashes) {
            self.step();
        }

        while let Some(byte) = self.advance() {
            if byte == b'"' {
                let mut matched = 0_usize;
                while matched < hashes && self.peek_at(matched) == Some(b'#') {
                    matched += 1;
                }
                if matched == hashes {
                    for _ in 0..hashes {
                        self.step();
                    }
                    return true;
                }
            }
        }
        true
    }

    fn skip_quoted_string(&mut self) {
        self.step();
        while let Some(byte) = self.advance() {
            if byte == b'\\' {
                self.step();
            } else if byte == b'"' {
                break;
            }
        }
    }

    fn char_literal_len_at(&self, base: usize) -> Option<usize> {
        if self.peek_at(base) != Some(b'\'') {
            return None;
        }
        if self.peek_at(base + 1) == Some(b'\\') {
            let escaped = self.peek_at(base + 2)?;
            let close_offset = match escaped {
                b'n' | b'r' | b't' | b'\\' | b'0' | b'\'' | b'"' => {
                    (self.peek_at(base + 3) == Some(b'\'')).then_some(4)
                }
                b'x' => (self
                    .peek_at(base + 3)
                    .is_some_and(|b| b.is_ascii_hexdigit())
                    && self
                        .peek_at(base + 4)
                        .is_some_and(|b| b.is_ascii_hexdigit())
                    && self.peek_at(base + 5) == Some(b'\''))
                .then_some(6),
                b'u' if self.peek_at(base + 3) == Some(b'{') => {
                    let mut offset = 4_usize;
                    while let Some(byte) = self.peek_at(base + offset) {
                        if byte == b'}' {
                            break;
                        }
                        if !byte.is_ascii_hexdigit() && byte != b'_' {
                            return None;
                        }
                        offset += 1;
                    }
                    (self.peek_at(base + offset) == Some(b'}')
                        && self.peek_at(base + offset + 1) == Some(b'\''))
                    .then_some(offset + 2)
                }
                _ => None,
            };
            return close_offset;
        }
        let rest = self.src.get(self.pos + base + 1..)?;
        let ch = rest.chars().next()?;
        if ch != '\'' && ch != '\n' && self.peek_at(base + 1 + ch.len_utf8()) == Some(b'\'') {
            return Some(2 + ch.len_utf8());
        }
        None
    }

    fn try_skip_char_literal(&mut self) -> bool {
        if let Some(len) = self.char_literal_len_at(0) {
            for _ in 0..len {
                self.step();
            }
            return true;
        }
        false
    }

    fn try_skip_byte_char_literal(&mut self) -> bool {
        if self.peek() == Some(b'b')
            && let Some(len) = self.char_literal_len_at(1)
        {
            for _ in 0..=len {
                self.step();
            }
            return true;
        }
        false
    }

    fn skip_non_code_if_present(&mut self) -> bool {
        if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
            while let Some(byte) = self.advance() {
                if byte == b'\n' {
                    break;
                }
            }
            return true;
        }
        if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
            self.skip_block_comment();
            return true;
        }
        if self.try_skip_raw_string() {
            return true;
        }
        if self.peek() == Some(b'"') {
            self.skip_quoted_string();
            return true;
        }
        if matches!(self.peek(), Some(b'b' | b'c')) && self.peek_at(1) == Some(b'"') {
            self.step();
            self.skip_quoted_string();
            return true;
        }
        if self.try_skip_byte_char_literal() {
            return true;
        }
        self.try_skip_char_literal()
    }

    fn read_ident(&mut self) -> Option<&'a str> {
        let start = self.pos;
        self.step();
        while let Some(next) = self.peek() {
            if is_ident_continue(next) {
                self.step();
            } else {
                break;
            }
        }
        self.src.get(start..self.pos)
    }

    fn read_attribute_tokens(&mut self) -> Vec<AttrToken<'a>> {
        let mut tokens = Vec::new();
        let mut bracket_depth = 1_usize;

        while bracket_depth > 0 {
            self.skip_whitespace_and_comments();
            let Some(byte) = self.peek() else {
                break;
            };
            if self.skip_non_code_if_present() {
                tokens.push(AttrToken::Other);
                continue;
            }
            match byte {
                b'[' => {
                    self.step();
                    bracket_depth += 1;
                    tokens.push(AttrToken::Other);
                }
                b']' => {
                    self.step();
                    bracket_depth -= 1;
                    if bracket_depth > 0 {
                        tokens.push(AttrToken::Other);
                    }
                }
                b'(' => {
                    self.step();
                    tokens.push(AttrToken::LParen);
                }
                b')' => {
                    self.step();
                    tokens.push(AttrToken::RParen);
                }
                b',' => {
                    self.step();
                    tokens.push(AttrToken::Comma);
                }
                b':' if self.peek_at(1) == Some(b':') => {
                    self.step();
                    self.step();
                    tokens.push(AttrToken::PathSep);
                }
                b'r' if self.peek_at(1) == Some(b'#')
                    && self.peek_at(2).is_some_and(is_ident_start) =>
                {
                    self.step();
                    self.step();
                    if let Some(ident) = self.read_ident() {
                        tokens.push(AttrToken::Ident(ident));
                    }
                }
                other if is_ident_start(other) => {
                    if let Some(ident) = self.read_ident() {
                        tokens.push(AttrToken::Ident(ident));
                    }
                }
                _ => {
                    self.step();
                    tokens.push(AttrToken::Other);
                }
            }
        }
        tokens
    }
}

fn find_matching_rparen(tokens: &[AttrToken<'_>], open_index: usize) -> Option<usize> {
    let mut depth = 0_usize;
    for (idx, token) in tokens.iter().enumerate().skip(open_index) {
        match token {
            AttrToken::LParen => depth += 1,
            AttrToken::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
            AttrToken::Ident(_) | AttrToken::PathSep | AttrToken::Comma | AttrToken::Other => {}
        }
    }
    None
}

fn match_clippy_lint(name: &str) -> Option<ForbiddenClippyLint> {
    match name {
        "disallowed_types" => Some(ForbiddenClippyLint::DisallowedTypes),
        "disallowed_methods" => Some(ForbiddenClippyLint::DisallowedMethods),
        "disallowed_type" => Some(ForbiddenClippyLint::DisallowedType),
        "disallowed_method" => Some(ForbiddenClippyLint::DisallowedMethod),
        "all" => Some(ForbiddenClippyLint::ClippyAll),
        "style" => Some(ForbiddenClippyLint::ClippyStyle),
        "restriction" => Some(ForbiddenClippyLint::ClippyRestriction),
        "pedantic" => Some(ForbiddenClippyLint::ClippyPedantic),
        _ => None,
    }
}

fn inspect_lint_list(
    tokens: &[AttrToken<'_>],
    attribute: SuppressionAttribute,
    rel_path: &Path,
    line_number: usize,
    violations: &mut Vec<Violation>,
) {
    let mut idx = 0;
    while idx < tokens.len() {
        if idx + 2 < tokens.len()
            && tokens[idx] == AttrToken::Ident("clippy")
            && tokens[idx + 1] == AttrToken::PathSep
            && let AttrToken::Ident(name) = tokens[idx + 2]
            && let Some(lint) = match_clippy_lint(name)
        {
            violations.push(Violation::ForbiddenLockBanSuppression {
                path: rel_path.to_path_buf(),
                line: line_number,
                attribute,
                lint,
            });
            idx += 3;
            continue;
        }
        let preceded_by_sep = idx > 0 && tokens[idx - 1] == AttrToken::PathSep;
        let followed_by_sep = tokens.get(idx + 1) == Some(&AttrToken::PathSep);
        if !preceded_by_sep
            && !followed_by_sep
            && let AttrToken::Ident(bare) = tokens[idx]
        {
            let bare_lint = match bare {
                "warnings" => Some(ForbiddenClippyLint::Warnings),
                "deprecated" => Some(ForbiddenClippyLint::Deprecated),
                _ => None,
            };
            if let Some(lint) = bare_lint {
                violations.push(Violation::ForbiddenLockBanSuppression {
                    path: rel_path.to_path_buf(),
                    line: line_number,
                    attribute,
                    lint,
                });
            }
        }
        idx += 1;
    }
}

fn inspect_attribute_tokens(
    tokens: &[AttrToken<'_>],
    rel_path: &Path,
    line_number: usize,
    violations: &mut Vec<Violation>,
) {
    let mut idx = 0;
    while idx < tokens.len() {
        match tokens[idx] {
            AttrToken::Ident("allow") if tokens.get(idx + 1) == Some(&AttrToken::LParen) => {
                if let Some(end) = find_matching_rparen(tokens, idx + 1) {
                    inspect_lint_list(
                        &tokens[idx + 2..end],
                        SuppressionAttribute::Allow,
                        rel_path,
                        line_number,
                        violations,
                    );
                    idx = end + 1;
                    continue;
                }
            }
            AttrToken::Ident("expect") if tokens.get(idx + 1) == Some(&AttrToken::LParen) => {
                if let Some(end) = find_matching_rparen(tokens, idx + 1) {
                    inspect_lint_list(
                        &tokens[idx + 2..end],
                        SuppressionAttribute::Expect,
                        rel_path,
                        line_number,
                        violations,
                    );
                    idx = end + 1;
                    continue;
                }
            }
            AttrToken::Ident("cfg_attr") if tokens.get(idx + 1) == Some(&AttrToken::LParen) => {
                if let Some(end) = find_matching_rparen(tokens, idx + 1) {
                    inspect_attribute_tokens(
                        &tokens[idx + 2..end],
                        rel_path,
                        line_number,
                        violations,
                    );
                    idx = end + 1;
                    continue;
                }
            }
            _ => {}
        }
        idx += 1;
    }
}

pub(super) fn scan_forbidden_suppressions(
    rel_path: &Path,
    content: &str,
    violations: &mut Vec<Violation>,
) {
    let mut scanner = Scanner::new(content);
    while let Some(byte) = scanner.peek() {
        if scanner.skip_non_code_if_present() {
            continue;
        }
        if byte == b'#' {
            let attr_line = scanner.line;
            scanner.step();
            scanner.skip_whitespace_and_comments();
            if scanner.peek() == Some(b'!') {
                scanner.step();
                scanner.skip_whitespace_and_comments();
            }
            if scanner.peek() == Some(b'[') {
                scanner.step();
                let tokens = scanner.read_attribute_tokens();
                inspect_attribute_tokens(&tokens, rel_path, attr_line, violations);
            }
            continue;
        }
        scanner.step();
    }
}
