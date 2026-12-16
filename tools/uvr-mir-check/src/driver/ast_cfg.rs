// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rustc_ast::ast;
use rustc_ast::token::{Token, TokenKind};
use rustc_ast::tokenstream::{TokenStream, TokenTree};
use rustc_ast::visit::{self as ast_visit, Visitor as AstVisitor};
use rustc_interface::interface::Compiler;
use rustc_parse::exp;
use rustc_span::{FileName, Span, sym};
use uvr_mir_check::facts::{CfgTestItemKind, CfgTestViolation};

fn meta_item_references_test(meta: &ast::MetaItem) -> bool {
    match &meta.kind {
        ast::MetaItemKind::Word => meta
            .path
            .segments
            .last()
            .is_some_and(|seg| seg.ident.name == sym::test),
        ast::MetaItemKind::List(items) => items.iter().any(|inner| match inner {
            ast::MetaItemInner::MetaItem(nested) => meta_item_references_test(nested),
            ast::MetaItemInner::Lit(_) => false,
        }),
        ast::MetaItemKind::NameValue(_) => false,
    }
}

fn attr_is_plain_cfg_test(attr: &ast::Attribute) -> bool {
    let Some(meta) = attr.meta() else {
        return false;
    };
    if !meta.has_name(sym::cfg) {
        return false;
    }
    let Some(list) = meta.meta_item_list() else {
        return false;
    };
    matches!(
        list,
        [ast::MetaItemInner::MetaItem(nested)]
            if matches!(nested.kind, ast::MetaItemKind::Word)
                && nested
                    .path
                    .segments
                    .last()
                    .is_some_and(|seg| seg.ident.name == sym::test)
    )
}

fn attr_is_cfg_test(attr: &ast::Attribute) -> bool {
    let Some(meta) = attr.meta() else {
        return false;
    };
    if !meta.has_name(sym::cfg) {
        return false;
    }
    meta.meta_item_list().is_some_and(|list| {
        list.iter().any(|inner| match inner {
            ast::MetaItemInner::MetaItem(nested) => meta_item_references_test(nested),
            ast::MetaItemInner::Lit(_) => false,
        })
    })
}

fn attr_is_cfg_attr_test(attr: &ast::Attribute) -> bool {
    let Some(meta) = attr.meta() else {
        return false;
    };
    if !meta.has_name(sym::cfg_attr) {
        return false;
    }
    meta.meta_item_list().is_some_and(|list| {
        list.first().is_some_and(|first| match first {
            ast::MetaItemInner::MetaItem(nested) => meta_item_references_test(nested),
            ast::MetaItemInner::Lit(_) => false,
        })
    })
}

fn extract_path_attrs(attrs: &[ast::Attribute]) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for attr in attrs {
        let Some(meta) = attr.meta() else {
            continue;
        };
        if meta.has_name(sym::path)
            && let Some(value) = meta.value_str()
        {
            paths.push(PathBuf::from(value.as_str()));
        } else if meta.has_name(sym::cfg_attr)
            && let Some(list) = meta.meta_item_list()
        {
            for inner in list.iter().skip(1) {
                if let ast::MetaItemInner::MetaItem(nested) = inner
                    && nested.has_name(sym::path)
                    && let Some(value) = nested.value_str()
                {
                    paths.push(PathBuf::from(value.as_str()));
                }
            }
        }
    }
    paths
}

fn token_stream_contains_test_ident(stream: &TokenStream) -> bool {
    stream.iter().any(|tree| match tree {
        TokenTree::Token(
            Token {
                kind: TokenKind::Ident(symbol, _),
                ..
            },
            _,
        ) => *symbol == sym::test,
        TokenTree::Token(..) => false,
        TokenTree::Delimited(_, _, _, inner) => token_stream_contains_test_ident(inner),
    })
}

fn item_kind_enum(kind: &ast::ItemKind) -> CfgTestItemKind {
    match kind {
        ast::ItemKind::ExternCrate(..) => CfgTestItemKind::ExternCrate,
        ast::ItemKind::Use(..) => CfgTestItemKind::Use,
        ast::ItemKind::Static(..) => CfgTestItemKind::Static,
        ast::ItemKind::Const(..) => CfgTestItemKind::Const,
        ast::ItemKind::ConstBlock(..) => CfgTestItemKind::ConstBlock,
        ast::ItemKind::Fn(..) => CfgTestItemKind::Fn,
        ast::ItemKind::Mod(..) => CfgTestItemKind::Mod,
        ast::ItemKind::ForeignMod(..) => CfgTestItemKind::ForeignMod,
        ast::ItemKind::GlobalAsm(..) => CfgTestItemKind::GlobalAsm,
        ast::ItemKind::TyAlias(..) => CfgTestItemKind::TyAlias,
        ast::ItemKind::Enum(..) => CfgTestItemKind::Enum,
        ast::ItemKind::Struct(..) => CfgTestItemKind::Struct,
        ast::ItemKind::Union(..) => CfgTestItemKind::Union,
        ast::ItemKind::Trait(..) => CfgTestItemKind::Trait,
        ast::ItemKind::TraitAlias(..) => CfgTestItemKind::TraitAlias,
        ast::ItemKind::Impl(..) => CfgTestItemKind::Impl,
        ast::ItemKind::MacCall(..) => CfgTestItemKind::MacCall,
        ast::ItemKind::MacroDef(..) => CfgTestItemKind::MacroDef,
        ast::ItemKind::Delegation(..) | ast::ItemKind::DelegationMac(..) => {
            CfgTestItemKind::Delegation
        }
    }
}

fn assoc_item_kind_enum(kind: &ast::AssocItemKind) -> CfgTestItemKind {
    match kind {
        ast::AssocItemKind::Const(..) => CfgTestItemKind::AssocConst,
        ast::AssocItemKind::Fn(..) => CfgTestItemKind::AssocFn,
        ast::AssocItemKind::Type(..) => CfgTestItemKind::AssocType,
        ast::AssocItemKind::MacCall(..) => CfgTestItemKind::AssocMacro,
        ast::AssocItemKind::Delegation(..) | ast::AssocItemKind::DelegationMac(..) => {
            CfgTestItemKind::AssocDelegation
        }
    }
}

fn pat_ident_name(pat: &ast::Pat) -> Option<String> {
    match &pat.kind {
        ast::PatKind::Ident(_, ident, _) => Some(ident.name.to_string()),
        _ => None,
    }
}

fn crate_root_dir(compiler: &Compiler, krate: &ast::Crate) -> Option<PathBuf> {
    let loc = compiler
        .sess
        .source_map()
        .lookup_char_pos(krate.spans.inner_span.lo());
    let FileName::Real(real_name) = &loc.file.name else {
        return None;
    };
    real_name
        .local_path()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
}

pub fn check_crate_cfg_test(compiler: &Compiler, krate: &ast::Crate) -> Vec<CfgTestViolation> {
    let mut checker = CfgTestAstChecker {
        compiler,
        current_dir: crate_root_dir(compiler, krate),
        visited_files: BTreeSet::new(),
        violations: Vec::new(),
    };
    checker.check_non_mod_attrs(&krate.attrs, CfgTestItemKind::Crate, None);
    ast_visit::walk_crate(&mut checker, krate);
    checker.violations
}

struct CfgTestAstChecker<'a> {
    compiler: &'a Compiler,
    current_dir: Option<PathBuf>,
    visited_files: BTreeSet<PathBuf>,
    violations: Vec<CfgTestViolation>,
}

impl CfgTestAstChecker<'_> {
    fn record_violation(
        &mut self,
        span: Span,
        item_kind: CfgTestItemKind,
        item_name: Option<String>,
    ) {
        let loc = self.compiler.sess.source_map().lookup_char_pos(span.lo());
        let file = loc.file.name.prefer_remapped_unconditionally().to_string();
        let line = u32::try_from(loc.line).unwrap_or(0);
        self.violations.push(CfgTestViolation {
            file,
            line,
            item_kind,
            item_name,
        });
    }

    fn check_non_mod_attrs(
        &mut self,
        attrs: &[ast::Attribute],
        item_kind: CfgTestItemKind,
        item_name: Option<&str>,
    ) {
        for attr in attrs {
            if attr_is_cfg_test(attr) || attr_is_cfg_attr_test(attr) {
                self.record_violation(attr.span, item_kind, item_name.map(str::to_owned));
            }
        }
    }

    fn scan_unloaded_mod(&mut self, mod_ident: &str, span: Span, explicit_paths: &[PathBuf]) {
        let Some(base_dir) = self.current_dir.clone() else {
            return;
        };

        let mut targets: Vec<(PathBuf, PathBuf)> = Vec::new();
        if explicit_paths.is_empty() {
            let file_candidate = base_dir.join(format!("{mod_ident}.rs"));
            let dir_candidate = base_dir.join(mod_ident).join("mod.rs");
            let child_dir = base_dir.join(mod_ident);
            if file_candidate.is_file() {
                targets.push((file_candidate, child_dir));
            } else if dir_candidate.is_file() {
                targets.push((dir_candidate, child_dir));
            }
        } else {
            for rel in explicit_paths {
                let file_candidate = base_dir.join(rel);
                if file_candidate.is_file() {
                    let child_dir = file_candidate
                        .parent()
                        .map_or_else(|| base_dir.clone(), Path::to_path_buf);
                    targets.push((file_candidate, child_dir));
                }
            }
        }

        for (file_path, child_dir) in targets {
            let dedup_key = match std::fs::canonicalize(&file_path) {
                Ok(canonical) => canonical,
                Err(err) => {
                    eprintln!(
                        "uvr-mir-driver: failed to canonicalize module path {}: {err}",
                        file_path.display()
                    );
                    continue;
                }
            };
            if !self.visited_files.insert(dedup_key) {
                continue;
            }
            let mut parser = match rustc_parse::new_parser_from_file(
                &self.compiler.sess.psess,
                &file_path,
                rustc_parse::lexer::StripTokens::ShebangAndFrontmatter,
                Some(span),
            ) {
                Ok(parser) => parser,
                Err(diags) => {
                    for diag in diags {
                        diag.cancel();
                    }
                    continue;
                }
            };
            let (inner_attrs, items) = match parser.parse_mod(exp!(Eof)) {
                Ok(parsed) => (parsed.0, parsed.1),
                Err(diag) => {
                    diag.cancel();
                    continue;
                }
            };
            self.check_non_mod_attrs(&inner_attrs, CfgTestItemKind::Mod, Some(mod_ident));
            let previous_dir = self.current_dir.replace(child_dir);
            for item in &items {
                self.visit_item(item);
            }
            self.current_dir = previous_dir;
        }
    }
}

impl<'ast> AstVisitor<'ast> for CfgTestAstChecker<'_> {
    fn visit_item(&mut self, item: &'ast ast::Item) {
        let name = item.kind.ident().map(|ident| ident.name.to_string());
        if let ast::ItemKind::Mod(_, ident, mod_kind) = &item.kind {
            let mut is_cfg_test_mod = false;
            for attr in &item.attrs {
                if attr_is_plain_cfg_test(attr) {
                    is_cfg_test_mod = true;
                } else if attr_is_cfg_test(attr) || attr_is_cfg_attr_test(attr) {
                    self.record_violation(attr.span, CfgTestItemKind::Mod, name.clone());
                }
            }
            if is_cfg_test_mod {
                return;
            }

            let explicit_paths = extract_path_attrs(&item.attrs);
            match mod_kind {
                ast::ModKind::Loaded(items, ..) => {
                    let previous_dir = self.current_dir.clone();
                    if let Some(base_dir) = &previous_dir {
                        let next_dir = match explicit_paths.first() {
                            Some(rel) => base_dir.join(rel),
                            None => base_dir.join(ident.name.as_str()),
                        };
                        self.current_dir = Some(next_dir);
                    }
                    for sub_item in items {
                        self.visit_item(sub_item);
                    }
                    self.current_dir = previous_dir;
                }
                ast::ModKind::Unloaded => {
                    self.scan_unloaded_mod(ident.name.as_str(), item.span, &explicit_paths);
                }
            }
            return;
        }

        self.check_non_mod_attrs(&item.attrs, item_kind_enum(&item.kind), name.as_deref());
        ast_visit::walk_item(self, item);
    }

    fn visit_assoc_item(&mut self, item: &'ast ast::AssocItem, ctxt: ast_visit::AssocCtxt) {
        let name = item.kind.ident().map(|ident| ident.name.to_string());
        self.check_non_mod_attrs(
            &item.attrs,
            assoc_item_kind_enum(&item.kind),
            name.as_deref(),
        );
        ast_visit::walk_assoc_item(self, item, ctxt);
    }

    fn visit_foreign_item(&mut self, item: &'ast ast::ForeignItem) {
        let name = item.kind.ident().map(|ident| ident.name.to_string());
        self.check_non_mod_attrs(&item.attrs, CfgTestItemKind::ForeignItem, name.as_deref());
    }

    fn visit_field_def(&mut self, field: &'ast ast::FieldDef) {
        let name = field.ident.map(|ident| ident.name.to_string());
        self.check_non_mod_attrs(&field.attrs, CfgTestItemKind::Field, name.as_deref());
        ast_visit::walk_field_def(self, field);
    }

    fn visit_variant(&mut self, variant: &'ast ast::Variant) {
        self.check_non_mod_attrs(
            &variant.attrs,
            CfgTestItemKind::Variant,
            Some(variant.ident.name.as_str()),
        );
        ast_visit::walk_variant(self, variant);
    }

    fn visit_param(&mut self, param: &'ast ast::Param) {
        let name = pat_ident_name(&param.pat);
        self.check_non_mod_attrs(&param.attrs, CfgTestItemKind::Param, name.as_deref());
        ast_visit::walk_param(self, param);
    }

    fn visit_generic_param(&mut self, param: &'ast ast::GenericParam) {
        self.check_non_mod_attrs(
            &param.attrs,
            CfgTestItemKind::GenericParam,
            Some(param.ident.name.as_str()),
        );
        ast_visit::walk_generic_param(self, param);
    }

    fn visit_where_predicate(&mut self, predicate: &'ast ast::WherePredicate) {
        self.check_non_mod_attrs(&predicate.attrs, CfgTestItemKind::WherePredicate, None);
        ast_visit::walk_where_predicate(self, predicate);
    }

    fn visit_expr_field(&mut self, field: &'ast ast::ExprField) {
        self.check_non_mod_attrs(
            &field.attrs,
            CfgTestItemKind::StructExprField,
            Some(field.ident.name.as_str()),
        );
        ast_visit::walk_expr_field(self, field);
    }

    fn visit_pat_field(&mut self, field: &'ast ast::PatField) {
        self.check_non_mod_attrs(
            &field.attrs,
            CfgTestItemKind::PatternField,
            Some(field.ident.name.as_str()),
        );
        ast_visit::walk_pat_field(self, field);
    }

    fn visit_stmt(&mut self, stmt: &'ast ast::Stmt) {
        let attrs = match &stmt.kind {
            ast::StmtKind::Let(local) => Some(local.attrs.as_slice()),
            ast::StmtKind::Expr(expr) | ast::StmtKind::Semi(expr) => Some(expr.attrs.as_slice()),
            ast::StmtKind::MacCall(mac) => Some(mac.attrs.as_slice()),
            ast::StmtKind::Item(_) | ast::StmtKind::Empty => None,
        };
        if let Some(attrs) = attrs {
            self.check_non_mod_attrs(attrs, CfgTestItemKind::Statement, None);
        }
        ast_visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'ast ast::Expr) {
        self.check_non_mod_attrs(&expr.attrs, CfgTestItemKind::Expression, None);
        ast_visit::walk_expr(self, expr);
    }

    fn visit_arm(&mut self, arm: &'ast ast::Arm) {
        self.check_non_mod_attrs(&arm.attrs, CfgTestItemKind::MatchArm, None);
        ast_visit::walk_arm(self, arm);
    }

    fn visit_mac_call(&mut self, mac: &'ast ast::MacCall) {
        if mac
            .path
            .segments
            .last()
            .is_some_and(|seg| seg.ident.name == sym::cfg)
            && token_stream_contains_test_ident(&mac.args.tokens)
        {
            self.record_violation(mac.span(), CfgTestItemKind::CfgMacro, None);
        }
        ast_visit::walk_mac(self, mac);
    }
}
