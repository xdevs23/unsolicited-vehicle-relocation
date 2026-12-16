// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use cargo_metadata::semver::Version;
use serde::Deserialize;

use crate::error::ArchCheckError;

#[derive(Debug, Deserialize)]
pub struct WorkspaceManifest {
    #[serde(default)]
    pub workspace: Option<WorkspaceSection>,
}

#[derive(Debug, Deserialize)]
pub struct WorkspaceSection {
    #[serde(default)]
    pub dependencies: BTreeMap<String, WorkspaceDependencySpec>,
    #[serde(default)]
    pub exclude: Vec<PathBuf>,
    #[serde(default)]
    pub lints: Option<ExplicitLintsSection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LintLevel {
    Allow,
    Warn,
    Deny,
    Forbid,
}

impl fmt::Display for LintLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Allow => "allow",
            Self::Warn => "warn",
            Self::Deny => "deny",
            Self::Forbid => "forbid",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormalizedLintConfig {
    pub level: LintLevel,
    pub priority: i8,
}

impl fmt::Display for NormalizedLintConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.priority == 0 {
            write!(f, "\"{}\"", self.level)
        } else {
            write!(
                f,
                "{{ level = \"{}\", priority = {} }}",
                self.level, self.priority
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum LintConfig {
    Level(LintLevel),
    Detailed(DetailedLintConfig),
}

impl LintConfig {
    #[must_use]
    pub fn normalize(&self) -> NormalizedLintConfig {
        match self {
            Self::Level(level) => NormalizedLintConfig {
                level: *level,
                priority: 0,
            },
            Self::Detailed(detail) => NormalizedLintConfig {
                level: detail.level,
                priority: detail.priority,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetailedLintConfig {
    pub level: LintLevel,
    #[serde(default)]
    pub priority: i8,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
pub struct ExplicitLintsSection {
    #[serde(default)]
    pub rust: BTreeMap<String, LintConfig>,
    #[serde(default)]
    pub clippy: BTreeMap<String, LintConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum WorkspaceDependencySpec {
    Detailed(DetailedWorkspaceDependency),
    Simple(String),
}

#[derive(Debug, Deserialize)]
pub struct DetailedWorkspaceDependency {
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub git: Option<String>,
    #[serde(default)]
    pub rev: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct StandaloneToolManifest {
    #[serde(default)]
    pub package: Option<StandalonePackageSection>,
    #[serde(default)]
    pub lints: Option<ExplicitLintsSection>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, WorkspaceDependencySpec>,
    #[serde(default, rename = "build-dependencies")]
    pub build_dependencies: BTreeMap<String, WorkspaceDependencySpec>,
    #[serde(default, rename = "dev-dependencies")]
    pub dev_dependencies: BTreeMap<String, WorkspaceDependencySpec>,
    #[serde(default)]
    pub target: BTreeMap<String, StandaloneTargetSection>,
}

#[derive(Debug, Deserialize)]
pub struct StandalonePackageSection {
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct StandaloneTargetSection {
    #[serde(default)]
    pub dependencies: BTreeMap<String, WorkspaceDependencySpec>,
    #[serde(default, rename = "build-dependencies")]
    pub build_dependencies: BTreeMap<String, WorkspaceDependencySpec>,
    #[serde(default, rename = "dev-dependencies")]
    pub dev_dependencies: BTreeMap<String, WorkspaceDependencySpec>,
}

#[derive(Debug, Deserialize)]
pub struct MemberManifest {
    pub package: MemberPackageSection,
    #[serde(default)]
    pub lints: Option<LintsSection>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, MemberDependencySpec>,
    #[serde(default, rename = "build-dependencies")]
    pub build_dependencies: BTreeMap<String, MemberDependencySpec>,
    #[serde(default, rename = "dev-dependencies")]
    pub dev_dependencies: BTreeMap<String, MemberDependencySpec>,
    #[serde(default)]
    pub target: BTreeMap<String, MemberTargetSection>,
}

#[derive(Debug, Deserialize)]
pub struct MemberTargetSection {
    #[serde(default)]
    pub dependencies: BTreeMap<String, MemberDependencySpec>,
    #[serde(default, rename = "build-dependencies")]
    pub build_dependencies: BTreeMap<String, MemberDependencySpec>,
    #[serde(default, rename = "dev-dependencies")]
    pub dev_dependencies: BTreeMap<String, MemberDependencySpec>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum MemberDependencySpec {
    Detailed(DetailedMemberDependency),
    Simple(ExplicitFieldValue),
}

#[derive(Debug, Deserialize)]
pub struct DetailedMemberDependency {
    #[serde(default)]
    pub workspace: bool,
    #[serde(default)]
    pub version: Option<ExplicitFieldValue>,
    #[serde(default)]
    pub path: Option<ExplicitFieldValue>,
    #[serde(default)]
    pub git: Option<ExplicitFieldValue>,
}

impl MemberDependencySpec {
    pub fn is_workspace_inherited(&self) -> bool {
        matches!(
            self,
            Self::Detailed(detail)
                if detail.workspace
                    && detail.version.is_none()
                    && detail.path.is_none()
                    && detail.git.is_none()
        )
    }
}

#[derive(Debug, Deserialize)]
pub struct MemberPackageSection {
    #[serde(default)]
    pub version: Option<InheritableField>,
    #[serde(default)]
    pub edition: Option<InheritableField>,
    #[serde(default)]
    pub license: Option<InheritableField>,
    #[serde(default)]
    pub metadata: Option<PackageMetadata>,
}

#[derive(Debug)]
pub struct ExplicitFieldValue;

impl<'de> Deserialize<'de> for ExplicitFieldValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let serde::de::IgnoredAny = serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Self)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum InheritableField {
    Workspace(WorkspaceInheritance),
    Explicit(ExplicitFieldValue),
}

impl InheritableField {
    pub fn is_workspace_inherited(&self) -> bool {
        matches!(self, Self::Workspace(inheritance) if inheritance.workspace)
    }
}

#[derive(Debug, Deserialize)]
pub struct WorkspaceInheritance {
    pub workspace: bool,
}

#[derive(Debug, Deserialize)]
pub struct LintsSection {
    #[serde(default)]
    pub workspace: bool,
}

#[derive(Debug, Deserialize)]
pub struct PackageMetadata {
    #[serde(default)]
    pub uvr: Option<toml::Value>,
}

pub fn read_toml<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, ArchCheckError> {
    let content = fs::read_to_string(path).map_err(|source| ArchCheckError::ReadManifest {
        path: path.to_path_buf(),
        source,
    })?;
    toml::from_str(&content).map_err(|source| ArchCheckError::ParseManifest {
        path: path.to_path_buf(),
        source,
    })
}

pub fn is_exact_version_req(raw: &str) -> bool {
    raw.strip_prefix('=')
        .is_some_and(|version| Version::parse(version).is_ok())
}
