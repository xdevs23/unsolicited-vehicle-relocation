// SPDX-License-Identifier: MIT

use std::fmt;

use uvr_registry_gen::{CrateLayer, CrateRole};

use crate::manifest::NormalizedLintConfig;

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
}

impl fmt::Display for VersionPinViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingVersion => f.write_str("must specify an exact `=` version requirement"),
            Self::NonExactVersion { requirement } => write!(
                f,
                "uses non-exact version requirement \"{requirement}\"; use `=X.Y.Z`"
            ),
            Self::GitDependency => {
                f.write_str("uses a git source instead of an exact `=` version requirement")
            }
        }
    }
}

impl fmt::Display for UvrMetadataViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("is missing [package.metadata.uvr] (`role`, `layer`)"),
            Self::Invalid(err) => write!(f, "has invalid [package.metadata.uvr]: {err}"),
        }
    }
}

impl Violation {
    fn fmt_boundary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoreDependsOnForbiddenRole {
                core_crate,
                forbidden_crate,
                forbidden_role,
                path,
            } => write!(
                f,
                "core crate {core_crate} depends on {forbidden_role} crate {forbidden_crate} via {}",
                path.join(" -> ")
            ),
            Self::ImplementationDependsOnForbiddenRole {
                implementation_crate,
                dependency_crate,
                dependency_role,
                path,
            } => write!(
                f,
                "implementation crate {implementation_crate} must not depend on {dependency_role} crate {dependency_crate} via {}",
                path.join(" -> ")
            ),
            Self::ImplementationRegistryLayerMismatch {
                implementation_crate,
                implementation_layer,
                registry_crate,
                registry_layer,
            } => write!(
                f,
                "implementation crate {implementation_crate} (layer {implementation_layer}) is registered in registry crate {registry_crate} of mismatched layer {registry_layer}"
            ),
            Self::ImplementationRegistryCount {
                implementation_crate,
                layer,
                matching_registries,
            } => write!(
                f,
                "implementation crate {implementation_crate} (layer {layer}) must be a direct dependency of exactly one matching registry crate, found {} ({})",
                matching_registries.len(),
                if matching_registries.is_empty() {
                    String::from("none")
                } else {
                    matching_registries.join(", ")
                }
            ),
            Self::RegistryDependsOnForbiddenRole {
                registry_crate,
                dependency_crate,
                dependency_role,
                kind,
            } => write!(
                f,
                "registry crate {registry_crate} must not depend on {dependency_role} crate {dependency_crate} under [{kind}]"
            ),
            Self::CompositionDependsOnImplementation {
                composition_crate,
                implementation_crate,
                path,
            } => write!(
                f,
                "composition crate {composition_crate} must not depend on implementation crate {implementation_crate} outside a registry via {}",
                path.join(" -> ")
            ),
            Self::TestSupportInNonDevDependency {
                crate_name,
                test_support_crate,
                kind,
            } => write!(
                f,
                "crate {crate_name} lists test-support crate {test_support_crate} under [{kind}] (allowed only in [dev-dependencies])"
            ),
            Self::NonExactWorkspaceDependency { .. }
            | Self::StandaloneToolNonExactDependency { .. }
            | Self::StandaloneToolLintMismatch { .. }
            | Self::NonWorkspaceMemberDependency { .. }
            | Self::MissingWorkspaceInheritance { .. }
            | Self::InvalidUvrMetadata { .. } => Ok(()),
        }
    }
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonExactWorkspaceDependency { dependency, reason } => {
                write!(f, "[workspace.dependencies] entry {dependency} {reason}")
            }
            Self::StandaloneToolNonExactDependency {
                tool_name,
                dependency,
                section,
                reason,
            } => write!(
                f,
                "standalone tool {tool_name} entry {dependency} under {section} {reason}"
            ),
            Self::StandaloneToolLintMismatch {
                tool_name,
                group,
                lint,
                reason,
            } => match reason {
                LintMismatchKind::Missing { expected } => write!(
                    f,
                    "standalone tool {tool_name} is missing [lints.{group}].{lint} = {expected} from [workspace.lints.{group}]"
                ),
                LintMismatchKind::Unexpected { actual } => write!(
                    f,
                    "standalone tool {tool_name} defines unexpected [lints.{group}].{lint} = {actual} absent from [workspace.lints.{group}]"
                ),
                LintMismatchKind::Different { expected, actual } => write!(
                    f,
                    "standalone tool {tool_name} sets [lints.{group}].{lint} = {actual}, expected {expected} to match [workspace.lints.{group}]"
                ),
            },
            Self::NonWorkspaceMemberDependency {
                crate_name,
                dependency,
                section,
            } => write!(
                f,
                "crate {crate_name} declares {dependency} under {section} without `workspace = true`"
            ),
            Self::MissingWorkspaceInheritance { crate_name, field } => {
                write!(f, "crate {crate_name} must inherit {field}")
            }
            Self::InvalidUvrMetadata { crate_name, reason } => {
                write!(f, "crate {crate_name} {reason}")
            }
            Self::CoreDependsOnForbiddenRole { .. }
            | Self::ImplementationDependsOnForbiddenRole { .. }
            | Self::ImplementationRegistryLayerMismatch { .. }
            | Self::ImplementationRegistryCount { .. }
            | Self::RegistryDependsOnForbiddenRole { .. }
            | Self::CompositionDependsOnImplementation { .. }
            | Self::TestSupportInNonDevDependency { .. } => self.fmt_boundary(f),
        }
    }
}
