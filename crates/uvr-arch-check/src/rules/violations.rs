// SPDX-License-Identifier: MIT

use std::fmt;
use std::path::PathBuf;

use uvr_registry_gen::{CrateLayer, CrateRole};

use crate::manifest::{LintLevel, NormalizedLintConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum InheritedField {
    Version,
    Edition,
    License,
    Lints,
}

impl fmt::Display for InheritedField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Version => "version.workspace = true",
            Self::Edition => "edition.workspace = true",
            Self::License => "license.workspace = true",
            Self::Lints => "[lints] workspace = true",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum DependencySection {
    Dependencies,
    BuildDependencies,
    DevDependencies,
    TargetDependencies { target: String },
    TargetBuildDependencies { target: String },
    TargetDevDependencies { target: String },
}

impl fmt::Display for DependencySection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dependencies => f.write_str("[dependencies]"),
            Self::BuildDependencies => f.write_str("[build-dependencies]"),
            Self::DevDependencies => f.write_str("[dev-dependencies]"),
            Self::TargetDependencies { target } => write!(f, "[target.'{target}'.dependencies]"),
            Self::TargetBuildDependencies { target } => {
                write!(f, "[target.'{target}'.build-dependencies]")
            }
            Self::TargetDevDependencies { target } => {
                write!(f, "[target.'{target}'.dev-dependencies]")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonDevDepKind {
    Normal,
    Build,
}

impl fmt::Display for NonDevDepKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Normal => "dependencies",
            Self::Build => "build-dependencies",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LintGroup {
    Rust,
    Clippy,
}

impl fmt::Display for LintGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Rust => "rust",
            Self::Clippy => "clippy",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LintMismatchKind {
    Missing {
        expected: NormalizedLintConfig,
    },
    Unexpected {
        actual: NormalizedLintConfig,
    },
    Different {
        expected: NormalizedLintConfig,
        actual: NormalizedLintConfig,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionPinViolation {
    MissingVersion,
    NonExactVersion { requirement: String },
    GitDependency,
}

#[derive(Debug, PartialEq, Eq)]
pub enum UvrMetadataViolation {
    Missing,
    Invalid(toml::de::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SuppressionAttribute {
    Allow,
    Expect,
}

impl fmt::Display for SuppressionAttribute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Allow => "allow",
            Self::Expect => "expect",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ForbiddenClippyLint {
    DisallowedTypes,
    DisallowedMethods,
    DisallowedType,
    DisallowedMethod,
    ClippyAll,
    ClippyStyle,
    ClippyRestriction,
    ClippyPedantic,
    Warnings,
    Deprecated,
}

impl fmt::Display for ForbiddenClippyLint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::DisallowedTypes => "clippy::disallowed_types",
            Self::DisallowedMethods => "clippy::disallowed_methods",
            Self::DisallowedType => "clippy::disallowed_type",
            Self::DisallowedMethod => "clippy::disallowed_method",
            Self::ClippyAll => "clippy::all",
            Self::ClippyStyle => "clippy::style",
            Self::ClippyRestriction => "clippy::restriction",
            Self::ClippyPedantic => "clippy::pedantic",
            Self::Warnings => "warnings",
            Self::Deprecated => "deprecated",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClippyBanKind {
    DisallowedType,
    DisallowedMethod,
}

impl fmt::Display for ClippyBanKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::DisallowedType => "disallowed-types",
            Self::DisallowedMethod => "disallowed-methods",
        };
        f.write_str(label)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Violation {
    NonExactWorkspaceDependency {
        dependency: String,
        reason: VersionPinViolation,
    },
    StandaloneToolNonExactDependency {
        tool_name: String,
        dependency: String,
        section: DependencySection,
        reason: VersionPinViolation,
    },
    StandaloneToolLintMismatch {
        tool_name: String,
        group: LintGroup,
        lint: String,
        reason: LintMismatchKind,
    },
    NonWorkspaceMemberDependency {
        crate_name: String,
        dependency: String,
        section: DependencySection,
    },
    MissingWorkspaceInheritance {
        crate_name: String,
        field: InheritedField,
    },
    InvalidUvrMetadata {
        crate_name: String,
        reason: UvrMetadataViolation,
    },
    CoreDependsOnForbiddenRole {
        core_crate: String,
        forbidden_crate: String,
        forbidden_role: CrateRole,
        path: Vec<String>,
    },
    ImplementationDependsOnForbiddenRole {
        implementation_crate: String,
        dependency_crate: String,
        dependency_role: CrateRole,
        path: Vec<String>,
    },
    ImplementationRegistryLayerMismatch {
        implementation_crate: String,
        implementation_layer: CrateLayer,
        registry_crate: String,
        registry_layer: CrateLayer,
    },
    ImplementationRegistryCount {
        implementation_crate: String,
        layer: CrateLayer,
        matching_registries: Vec<String>,
    },
    RegistryDependsOnForbiddenRole {
        registry_crate: String,
        dependency_crate: String,
        dependency_role: CrateRole,
        kind: NonDevDepKind,
    },
    CompositionDependsOnImplementation {
        composition_crate: String,
        implementation_crate: String,
        path: Vec<String>,
    },
    TestSupportInNonDevDependency {
        crate_name: String,
        test_support_crate: String,
        kind: NonDevDepKind,
    },
    UnauthorizedClippyConfig {
        path: PathBuf,
    },
    MissingRequiredClippyConfig {
        path: PathBuf,
    },
    MissingMandatoryClippyBan {
        path: PathBuf,
        kind: ClippyBanKind,
        item: String,
    },
    MissingOrWeakWorkspaceLockBanLint {
        lint: String,
        actual: Option<LintLevel>,
    },
    StaleLockMigrationAllowlistEntry {
        path: PathBuf,
    },
    ForbiddenLockBanSuppression {
        path: PathBuf,
        line: usize,
        attribute: SuppressionAttribute,
        lint: ForbiddenClippyLint,
    },
}
