// SPDX-License-Identifier: MIT
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::os::fd::RawFd;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    UnexpectedArgument(OsString),
    UnknownOption(String),
    MissingValue(&'static str),
    EmptyValue(&'static str),
    InvalidUtf8(&'static str),
    InvalidValue {
        flag: &'static str,
        detail: &'static str,
    },
    MissingRequired(&'static str),
    MissingOneOf(&'static str, &'static str),
    ConflictingOptions(&'static str, &'static str),
    ReservedDescriptor {
        flag: &'static str,
        fd: RawFd,
    },
    ClosedDescriptor {
        flag: &'static str,
        fd: RawFd,
    },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedArgument(arg) => {
                write!(f, "unexpected argument: {}", arg.to_string_lossy())
            }
            Self::UnknownOption(flag) => write!(f, "unknown option: {flag}"),
            Self::MissingValue(flag) => write!(f, "{flag} requires a value"),
            Self::EmptyValue(flag) => write!(f, "{flag} requires a non-empty value"),
            Self::InvalidUtf8(flag) => write!(f, "{flag} must be valid UTF-8"),
            Self::InvalidValue { flag, detail } => write!(f, "invalid {flag}: {detail}"),
            Self::MissingRequired(flag) => write!(f, "{flag} is required"),
            Self::MissingOneOf(first, second) => {
                write!(f, "one of {first} or {second} is required")
            }
            Self::ConflictingOptions(first, second) => {
                write!(f, "{first} and {second} are mutually exclusive")
            }
            Self::ReservedDescriptor { flag, fd } => {
                write!(f, "{flag} {fd} is reserved; must be >= 3")
            }
            Self::ClosedDescriptor { flag, fd } => {
                write!(f, "{flag} {fd} is not an open descriptor")
            }
        }
    }
}

impl Error for CliError {}

#[must_use]
pub fn split_flag(arg: &OsString) -> Option<(String, Option<OsString>)> {
    let text = arg.to_str()?;
    if !text.starts_with("--") {
        return None;
    }
    if let Some((flag, val)) = text.split_once('=') {
        Some((flag.to_owned(), Some(OsString::from(val))))
    } else {
        Some((text.to_owned(), None))
    }
}

pub fn next_value(
    inline: Option<OsString>,
    iter: &mut impl Iterator<Item = OsString>,
    flag: &'static str,
) -> Result<OsString, CliError> {
    let val = match inline {
        Some(v) => v,
        None => iter.next().ok_or(CliError::MissingValue(flag))?,
    };
    if val.is_empty() {
        return Err(CliError::EmptyValue(flag));
    }
    Ok(val)
}
