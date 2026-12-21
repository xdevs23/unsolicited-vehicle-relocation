// SPDX-License-Identifier: MIT

use std::fmt;

use super::violations::{LintMismatchKind, UvrMetadataViolation, VersionPinViolation, Violation};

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
            | Self::InvalidUvrMetadata { .. }
            | Self::UnauthorizedClippyConfig { .. }
            | Self::MissingRequiredClippyConfig { .. }
            | Self::MissingMandatoryClippyBan { .. }
            | Self::MissingOrWeakWorkspaceLockBanLint { .. }
            | Self::StaleLockMigrationAllowlistEntry { .. }
            | Self::ForbiddenLockBanSuppression { .. } => Ok(()),
        }
    }

    fn fmt_lock_ban(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnauthorizedClippyConfig { path } => write!(
                f,
                "unauthorized clippy configuration file {} is not in the workspace lock-ban allowlist",
                path.display()
            ),
            Self::MissingRequiredClippyConfig { path } => write!(
                f,
                "required workspace lock-ban configuration file {} is missing",
                path.display()
            ),
            Self::MissingMandatoryClippyBan { path, kind, item } => write!(
                f,
                "clippy configuration file {} is missing mandatory {kind} entry `{item}`",
                path.display()
            ),
            Self::MissingOrWeakWorkspaceLockBanLint { lint, actual } => match actual {
                Some(level) => write!(
                    f,
                    "[workspace.lints.clippy].{lint} is set to \"{level}\", must be \"deny\" or \"forbid\""
                ),
                None => write!(
                    f,
                    "[workspace.lints.clippy].{lint} is missing, must be \"deny\" or \"forbid\""
                ),
            },
            Self::StaleLockMigrationAllowlistEntry { path } => write!(
                f,
                "stale TEMPORARY_LOCK_MIGRATION_ALLOWLIST entry {} no longer exists on disk",
                path.display()
            ),
            Self::ForbiddenLockBanSuppression {
                path,
                line,
                attribute,
                lint,
            } => write!(
                f,
                "forbidden #[{attribute}({lint})] suppression in {}:{}",
                path.display(),
                line
            ),
            Self::NonExactWorkspaceDependency { .. }
            | Self::StandaloneToolNonExactDependency { .. }
            | Self::StandaloneToolLintMismatch { .. }
            | Self::NonWorkspaceMemberDependency { .. }
            | Self::MissingWorkspaceInheritance { .. }
            | Self::InvalidUvrMetadata { .. }
            | Self::CoreDependsOnForbiddenRole { .. }
            | Self::ImplementationDependsOnForbiddenRole { .. }
            | Self::ImplementationRegistryLayerMismatch { .. }
            | Self::ImplementationRegistryCount { .. }
            | Self::RegistryDependsOnForbiddenRole { .. }
            | Self::CompositionDependsOnImplementation { .. }
            | Self::TestSupportInNonDevDependency { .. } => Ok(()),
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
            Self::UnauthorizedClippyConfig { .. }
            | Self::MissingRequiredClippyConfig { .. }
            | Self::MissingMandatoryClippyBan { .. }
            | Self::MissingOrWeakWorkspaceLockBanLint { .. }
            | Self::StaleLockMigrationAllowlistEntry { .. }
            | Self::ForbiddenLockBanSuppression { .. } => self.fmt_lock_ban(f),
        }
    }
}
