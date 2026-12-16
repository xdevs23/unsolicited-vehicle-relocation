// SPDX-License-Identifier: MIT

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SymbolKey {
    pub crate_name: String,
    pub def_path: String,
}

impl fmt::Display for SymbolKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.crate_name, self.def_path)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpectedTarget {
    pub package_name: String,
    pub crate_name: String,
    pub is_test: bool,
}

impl fmt::Display for ExpectedTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = if self.is_test { "test" } else { "prod" };
        write!(f, "{}/{} ({mode})", self.package_name, self.crate_name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CrateKind {
    Lib,
    Bin,
    Cdylib,
    ProcMacro,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FunctionKind {
    PublicFn,
    PrivateFn,
    Closure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExportRoot {
    Exported,
    Test,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FunctionFact {
    pub key: SymbolKey,
    pub kind: FunctionKind,
    pub root: Option<ExportRoot>,
    pub span: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CallEdge {
    pub caller: SymbolKey,
    pub callee: SymbolKey,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct UnsizeCoercion {
    pub caller: SymbolKey,
    pub concrete_type: SymbolKey,
    pub trait_key: SymbolKey,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VirtualCall {
    pub caller: SymbolKey,
    pub trait_key: SymbolKey,
    pub method_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TraitImplBinding {
    pub caller: SymbolKey,
    pub concrete_type: SymbolKey,
    pub trait_key: SymbolKey,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TraitImplMethod {
    pub method_name: String,
    pub function: SymbolKey,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TraitImplFact {
    pub concrete_type: SymbolKey,
    pub trait_key: SymbolKey,
    pub methods: Vec<TraitImplMethod>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StaticCoercion {
    pub concrete_type: SymbolKey,
    pub trait_key: SymbolKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CfgTestItemKind {
    Crate,
    Mod,
    ExternCrate,
    Use,
    Static,
    Const,
    ConstBlock,
    Fn,
    ForeignMod,
    GlobalAsm,
    TyAlias,
    Enum,
    Struct,
    Union,
    Trait,
    TraitAlias,
    Impl,
    MacCall,
    MacroDef,
    Delegation,
    AssocConst,
    AssocFn,
    AssocType,
    AssocMacro,
    AssocDelegation,
    ForeignItem,
    Field,
    Variant,
    Param,
    GenericParam,
    WherePredicate,
    StructExprField,
    PatternField,
    Statement,
    Expression,
    MatchArm,
    CfgMacro,
}

impl fmt::Display for CfgTestItemKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Crate => "crate",
            Self::Mod => "mod",
            Self::ExternCrate => "extern crate",
            Self::Use => "use",
            Self::Static => "static",
            Self::Const => "const",
            Self::ConstBlock => "const block",
            Self::Fn => "fn",
            Self::ForeignMod => "extern block",
            Self::GlobalAsm => "global_asm!",
            Self::TyAlias => "type alias",
            Self::Enum => "enum",
            Self::Struct => "struct",
            Self::Union => "union",
            Self::Trait => "trait",
            Self::TraitAlias => "trait alias",
            Self::Impl => "impl",
            Self::MacCall => "macro invocation",
            Self::MacroDef => "macro definition",
            Self::Delegation => "delegation",
            Self::AssocConst => "associated const",
            Self::AssocFn => "associated fn",
            Self::AssocType => "associated type",
            Self::AssocMacro => "associated macro",
            Self::AssocDelegation => "associated delegation",
            Self::ForeignItem => "foreign item",
            Self::Field => "field",
            Self::Variant => "variant",
            Self::Param => "function parameter",
            Self::GenericParam => "generic parameter",
            Self::WherePredicate => "where predicate",
            Self::StructExprField => "struct expression field",
            Self::PatternField => "pattern field",
            Self::Statement => "statement",
            Self::Expression => "expression",
            Self::MatchArm => "match arm",
            Self::CfgMacro => "cfg! macro",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CfgTestViolation {
    pub file: String,
    pub line: u32,
    pub item_kind: CfgTestItemKind,
    pub item_name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrateFacts {
    pub package_name: String,
    pub crate_name: String,
    pub is_test: bool,
    pub is_build_script: bool,
    pub crate_types: Vec<CrateKind>,
    pub linked_crates: Vec<String>,
    pub functions: Vec<FunctionFact>,
    pub static_root_functions: Vec<SymbolKey>,
    pub static_root_coercions: Vec<StaticCoercion>,
    pub call_edges: Vec<CallEdge>,
    pub unsize_coercions: Vec<UnsizeCoercion>,
    pub virtual_calls: Vec<VirtualCall>,
    pub trait_bindings: Vec<TraitImplBinding>,
    pub trait_impls: Vec<TraitImplFact>,
    pub cfg_test_violations: Vec<CfgTestViolation>,
}
