// SPDX-License-Identifier: MIT

use std::fmt;

use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CrateRole {
    Core,
    Implementation,
    Registry,
    Composition,
    Tool,
    TestSupport,
}

impl fmt::Display for CrateRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Core => "core",
            Self::Implementation => "implementation",
            Self::Registry => "registry",
            Self::Composition => "composition",
            Self::Tool => "tool",
            Self::TestSupport => "test-support",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CrateLayer {
    Controller,
    Registry,
    Runtime,
    Hle,
    Graphics,
    Shader,
    Tooling,
}

impl fmt::Display for CrateLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Controller => "controller",
            Self::Registry => "registry",
            Self::Runtime => "runtime",
            Self::Hle => "hle",
            Self::Graphics => "graphics",
            Self::Shader => "shader",
            Self::Tooling => "tooling",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UvrMetadata {
    pub role: CrateRole,
    pub layer: CrateLayer,
}
