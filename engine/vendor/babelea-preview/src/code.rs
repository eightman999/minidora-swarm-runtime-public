//! Code AST facts (cycle 21, SPEC §12.21; mentions facts cycle
//! 25, §12.25): deterministic atomization of Rust source into
//! relation facts — defined-in, signature, purpose (doc
//! comment), calls / called-by, imports, implements / extends,
//! has-field / has-variant, test-covers, mentions (top-16
//! distinctive body identifiers per symbol, by idf over symbol
//! units; the §12.24 surface, same definition as the Python
//! atomizer's, with a Rust keyword stoplist).
//!
//! This is a structural overlay for SWE localization, not a
//! compiler front end. A brace-tracking scanner over
//! comment/string-stripped source finds items (`fn`, `struct`,
//! `enum`, `trait`, `type`, `const`, `static`, `mod`, `impl`
//! blocks) and the identifier calls inside function bodies. Call
//! resolution is deliberately conservative: a qualified path that
//! suffix-matches a known symbol, a bare name that is unique among
//! function symbols, a method name unique among methods, or
//! `Self::name` inside its own impl. Ambiguous bare names
//! (`new`, `len`, `get` on many types) mint no edge — a wrong
//! edge bridges a pack to the wrong file, a missing edge only
//! loses one hop. Macros, closures, trait-object dispatch, and
//! re-export chasing are out of scope and mint nothing.
//!
//! Every symbol is named by its qualified path (`pack::pack`,
//! `Store::insert`), which entity typing recognizes as an entity
//! (see `entities`), so all facts about one symbol bridge through
//! that surface and an issue naming the symbol anchors. The
//! unqualified name and its spaced form (`candidates for query`)
//! are registered as aliases: index surface only, never
//! serialized, so a symptom description in ordinary words can
//! still seed the symbol's facts. The file path is the fact
//! title, serialized as a budget-charged prefix by the default
//! pack config — the same position the raw BM25 baseline's
//! file-prefixed code chunks put it in.
//!
//! Statements are plain assertions, not typed relation edges:
//! `calls` is not rendered as `depends on`, so write-time
//! derivation does not materialize transitive call closure in
//! this version. Whether it should is a measured question
//! (§12.21 runs the depends-on rendering as a variant: closure
//! bloat against localization gain).

use crate::ingest::RawFact;
use crate::pack::PackConfig;
use std::collections::{HashMap, HashSet};

/// One code symbol found by the scanner.
#[derive(Clone, Debug)]
pub struct Symbol {
    /// Qualified name: `module::name` for free items,
    /// `Type::method` for methods, bare `Type` for types defined
    /// at module level qualified as `module::Type`.
    pub qualified: String,
    pub name: String,
    /// `function`, `method`, `struct`, `enum`, `trait`, `type`,
    /// `constant`, `static`, `module`.
    pub kind: &'static str,
    pub file: String,
    pub line: usize,
    /// Collapsed signature text (item header up to the body).
    pub signature: String,
    /// First doc-comment sentence, when present.
    pub doc: Option<String>,
    pub is_test: bool,
}

/// A raw-code unit for the BM25 baseline: one item's source text
/// (doc comment, signature, body) under its file path. The bench
/// prefixes the file path, matching the fact title's position.
#[derive(Clone, Debug)]
pub struct CodeUnit {
    pub file: String,
    pub symbol: String,
    pub text: String,
}

/// Output of atomizing a set of Rust files.
pub struct CodeFacts {
    pub raws: Vec<RawFact>,
    pub symbols: Vec<Symbol>,
    pub units: Vec<CodeUnit>,
    /// Fact counts by relation word, for the bench report.
    pub counts: Vec<(&'static str, usize)>,
    /// Call sites seen vs resolved to an edge (resolution rate).
    pub call_sites: usize,
    pub call_edges: usize,
}

/// Which fact families to mint. The bench ablates by family;
/// production use takes all.
#[derive(Clone, Copy)]
pub struct CodeFactOptions {
    pub doc: bool,
    pub signature: bool,
    pub calls: bool,
    /// Mint `mentions` facts (top-16 distinctive body identifier
    /// parts per symbol, §12.25).
    pub mentions: bool,
    /// Render call edges as `depends on` (typed, transitive
    /// derivation fires) instead of `calls` / `is called by`.
    pub calls_as_depends: bool,
}

impl Default for CodeFactOptions {
    fn default() -> Self {
        Self {
            doc: true,
            signature: true,
            calls: true,
            mentions: true,
            calls_as_depends: false,
        }
    }
}

struct Item {
    symbol: Symbol,
    /// Byte span of the item (header start to body end) in the
    /// original source, for the BM25 unit text.
    span: (usize, usize),
    /// Byte span of the body interior, for call scanning.
    body: Option<(usize, usize)>,
    /// Enclosing impl type / trait name, for methods.
    owner: Option<String>,
}

struct FileScan {
    items: Vec<Item>,
    imports: Vec<String>,
    implements: Vec<(String, String)>, // (type qualified, trait name)
    extends: Vec<(String, String)>,    // (trait qualified, super name)
    fields: Vec<(String, String, String)>, // (struct qualified, field, type text)
    variants: Vec<(String, String)>,   // (enum qualified, variant)
    module_doc: Option<String>,
}

/// Blank out comments and string/char literal contents, preserving
/// byte length and newlines, so brace counting and identifier
/// scanning see only code. Doc comments are returned separately
/// (line number -> text) before blanking.
fn strip_source(src: &str) -> (String, HashMap<usize, String>, Option<String>) {
    let bytes = src.as_bytes();
    let mut out = bytes.to_vec();
    let mut docs: HashMap<usize, String> = HashMap::new();
    let mut module_doc: Option<String> = None;
    let mut i = 0usize;
    let mut line = 1usize;
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for b in &mut out[from..to] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    };
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let text = &src[start..i];
            if let Some(rest) = text.strip_prefix("///") {
                if !rest.starts_with('/') {
                    docs.insert(line, rest.trim().to_string());
                }
            } else if let Some(rest) = text.strip_prefix("//!") {
                if module_doc.is_none() && !rest.trim().is_empty() {
                    module_doc = Some(rest.trim().to_string());
                }
            }
            blank(&mut out, start, i);
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 1;
                }
                i += 1;
            }
            blank(&mut out, start, i);
        } else if b == b'"'
            || (b == b'r' && i + 1 < bytes.len() && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#'))
        {
            // String or raw string. Raw: r#*"..."#* with matching hashes.
            let start = i;
            if b == b'r' {
                let mut hashes = 0usize;
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    i = j + 1;
                    while i < bytes.len() {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        if bytes[i] == b'"'
                            && (0..hashes).all(|h| bytes.get(i + 1 + h) == Some(&b'#'))
                        {
                            i += 1 + hashes;
                            break;
                        }
                        i += 1;
                    }
                    blank(&mut out, start, i);
                    continue;
                }
                i += 1;
                continue;
            }
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' {
                    i += 1;
                } else if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            i = (i + 1).min(bytes.len());
            blank(&mut out, start, i);
        } else if b == b'\'' {
            // Char literal vs lifetime: `'x'`, `'\n'`, `'\u{..}'`
            // close within a few bytes; a lifetime `'a` is followed
            // by a non-quote. Only blank the char-literal form.
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'\\' {
                j += 2;
                while j < bytes.len() && bytes[j] != b'\'' && j < i + 12 {
                    j += 1;
                }
            } else {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\'' && j > i + 1 {
                blank(&mut out, i, j + 1);
                i = j + 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    (String::from_utf8_lossy(&out).into_owned(), docs, module_doc)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}
fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Identifiers in `text` with byte offsets.
fn idents(text: &str) -> Vec<(usize, &str)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) && (i == 0 || !is_ident(bytes[i - 1])) {
            let start = i;
            while i < bytes.len() && is_ident(bytes[i]) {
                i += 1;
            }
            out.push((start, &text[start..i]));
        } else {
            i += 1;
        }
    }
    out
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max).collect();
    match cut.rfind(' ') {
        Some(p) if cut[..p].chars().count() > max / 2 => cut[..p].to_string(),
        _ => cut,
    }
}

/// First sentence of a doc block, cleaned for statement use:
/// backticks dropped (the identifier inside stays), markdown
/// links reduced to their text.
fn doc_sentence(lines: &[String]) -> Option<String> {
    let joined = collapse_ws(&lines.join(" "));
    if joined.is_empty() {
        return None;
    }
    let mut end = joined.len();
    let bytes = joined.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'.'
            && (i + 1 == bytes.len() || bytes[i + 1] == b' ')
            && !(i > 0 && bytes[i - 1].is_ascii_digit())
        {
            end = i;
            break;
        }
    }
    let mut s = joined[..end].replace('`', "");
    // [text](url) / [text] -> text
    while let Some(open) = s.find('[') {
        let Some(close) = s[open..].find(']') else {
            break;
        };
        let inner = s[open + 1..open + close].to_string();
        let mut tail = open + close + 1;
        if s[tail..].starts_with('(') {
            if let Some(cp) = s[tail..].find(')') {
                tail += cp + 1;
            }
        }
        s = format!("{}{}{}", &s[..open], inner, &s[tail..]);
    }
    let s = truncate(s.trim().trim_end_matches('.'), 240);
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn module_of(file: &str) -> String {
    let base = file.rsplit('/').next().unwrap_or(file);
    base.strip_suffix(".rs").unwrap_or(base).to_string()
}

/// Scan one Rust file. `file` is the repo-relative path used in
/// defined-in facts and titles.
fn scan_file(file: &str, src: &str) -> FileScan {
    let (code, docs, module_doc) = strip_source(src);
    let bytes = code.as_bytes();
    let module = module_of(file);
    let in_tests_dir = file.starts_with("tests/") || file.contains("/tests/");

    // Line start offsets for line numbers.
    let mut line_starts = vec![0usize];
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            line_starts.push(i + 1);
        }
    }
    let line_of = |pos: usize| line_starts.partition_point(|&s| s <= pos);

    // Brace depth before each byte position is computed on the fly
    // in the main scan; contexts form a stack keyed by the depth
    // at which their body opened.
    #[derive(Clone)]
    enum Ctx {
        Impl {
            ty: String,
            depth: usize,
        },
        Trait {
            name: String,
            depth: usize,
        },
        Mod {
            name: String,
            depth: usize,
            test: bool,
        },
        Other {
            depth: usize,
        },
    }

    let mut scan = FileScan {
        items: Vec::new(),
        imports: Vec::new(),
        implements: Vec::new(),
        extends: Vec::new(),
        fields: Vec::new(),
        variants: Vec::new(),
        module_doc,
    };

    let mut stack: Vec<Ctx> = Vec::new();
    let mut depth = 0usize;
    let mut i = 0usize;
    // Pending attributes/doc for the next item.
    let mut pending_test = false;
    let mut pending_cfg_test = false;

    let ctx_depth = |c: &Ctx| match c {
        Ctx::Impl { depth, .. }
        | Ctx::Trait { depth, .. }
        | Ctx::Mod { depth, .. }
        | Ctx::Other { depth } => *depth,
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            // Attribute: capture to matching ].
            let mut j = i + 2;
            let mut d = 1usize;
            while j < bytes.len() && d > 0 {
                if bytes[j] == b'[' {
                    d += 1;
                } else if bytes[j] == b']' {
                    d -= 1;
                }
                j += 1;
            }
            let attr = &code[i..j];
            if attr.contains("test") && !attr.contains("cfg") {
                pending_test = true;
            }
            if attr.contains("cfg(test)") || attr.contains("cfg (test)") {
                pending_cfg_test = true;
            }
            i = j;
            continue;
        }
        if b == b'{' {
            depth += 1;
            stack.push(Ctx::Other { depth });
            i += 1;
            continue;
        }
        if b == b'}' {
            while stack.last().is_some_and(|c| ctx_depth(c) == depth) {
                stack.pop();
            }
            depth = depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if !is_ident_start(b) || (i > 0 && is_ident(bytes[i - 1])) {
            i += 1;
            continue;
        }
        // An identifier at a word boundary. Item keywords only
        // count outside function bodies (nested fns are locals).
        let start = i;
        while i < bytes.len() && is_ident(bytes[i]) {
            i += 1;
        }
        let word = &code[start..i];
        // Function bodies are skipped whole below, so the scan
        // never descends into one: nested items are locals.
        // Look ahead over modifiers to find the item keyword.
        let modifiers = [
            "pub", "crate", "async", "unsafe", "const", "extern", "default", "final",
        ];
        let item_kinds = [
            "fn", "struct", "enum", "trait", "type", "const", "static", "mod", "impl", "use",
        ];
        let mut kw = word;
        let mut kw_end = i;
        if modifiers.contains(&word) {
            // pub(crate) / pub(super) / pub(in ...): skip the parenthesised part.
            let mut j = i;
            while j < bytes.len() && (bytes[j] as char).is_whitespace() {
                j += 1;
            }
            if word == "pub" && j < bytes.len() && bytes[j] == b'(' {
                while j < bytes.len() && bytes[j] != b')' {
                    j += 1;
                }
                if j < bytes.len() {
                    j += 1;
                }
            }
            let mut last_const: Option<usize> = if word == "const" { Some(i) } else { None };
            let mut resolved = false;
            // Walk modifier chain, keeping `const` as a fallback item keyword when not followed by `fn`.
            loop {
                while j < bytes.len() && (bytes[j] as char).is_whitespace() {
                    j += 1;
                }
                if j >= bytes.len() || !is_ident_start(bytes[j]) {
                    break;
                }
                let s = j;
                while j < bytes.len() && is_ident(bytes[j]) {
                    j += 1;
                }
                let w = &code[s..j];
                if w == "const" {
                    last_const = Some(j);
                    continue;
                }
                if modifiers.contains(&w) {
                    continue;
                }
                if item_kinds.contains(&w) {
                    kw = w;
                    kw_end = j;
                    resolved = true;
                } else if let Some(ce) = last_const {
                    kw = "const";
                    kw_end = ce;
                    resolved = true;
                }
                break;
            }
            if !resolved {
                continue;
            }
        }
        if !item_kinds.contains(&kw) {
            continue;
        }
        // Header: from item start to the first `{` (for non-`use` items) or `;` at
        // paren/bracket depth 0. `use` items contain brace import trees and terminate at `;`.
        let mut j = kw_end;
        let mut paren = 0i32;
        let mut header_end = None;
        let mut has_body = false;
        while j < bytes.len() {
            match bytes[j] {
                b'(' | b'[' => paren += 1,
                b')' | b']' => paren -= 1,
                b'{' if paren == 0 && kw != "use" => {
                    header_end = Some(j);
                    has_body = true;
                    break;
                }
                b';' if paren == 0 => {
                    header_end = Some(j);
                    break;
                }
                _ => {}
            }
            j += 1;
        }
        let Some(header_end) = header_end else { break };
        let header = collapse_ws(&code[start..header_end]);
        // Body span by brace matching.
        let (body, item_end) = if has_body {
            let mut d = 0usize;
            let mut k = header_end;
            while k < bytes.len() {
                if bytes[k] == b'{' {
                    d += 1;
                } else if bytes[k] == b'}' {
                    d -= 1;
                    if d == 0 {
                        break;
                    }
                }
                k += 1;
            }
            (Some((header_end + 1, k)), (k + 1).min(bytes.len()))
        } else {
            (None, header_end + 1)
        };
        let line = line_of(start);
        // Doc comment block immediately above (allowing attribute
        // lines between doc and item).
        let mut doc_lines: Vec<String> = Vec::new();
        let mut l = line;
        loop {
            if l <= 1 {
                break;
            }
            l -= 1;
            if let Some(d) = docs.get(&l) {
                doc_lines.push(d.clone());
            } else {
                // Stop at the first non-doc line above the block;
                // attribute lines were blanked in `code` but are
                // not in `docs`, so check the raw line: if it is
                // an attribute, keep walking.
                let ls = line_starts.get(l - 1).copied().unwrap_or(0);
                let le = line_starts.get(l).copied().unwrap_or(code.len());
                let raw = src[ls..le].trim();
                if raw.starts_with("#[") && doc_lines.is_empty() {
                    continue;
                }
                break;
            }
        }
        doc_lines.reverse();
        let doc = doc_sentence(&doc_lines);
        let in_test_mod = in_tests_dir
            || stack
                .iter()
                .any(|c| matches!(c, Ctx::Mod { test: true, .. }));
        let owner = stack.iter().rev().find_map(|c| match c {
            Ctx::Impl { ty, .. } => Some(ty.clone()),
            Ctx::Trait { name, .. } => Some(name.clone()),
            _ => None,
        });
        let mod_prefix = stack
            .iter()
            .filter_map(|c| match c {
                Ctx::Mod { name, .. } if name != "tests" => Some(name.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("::");
        let qualify = |name: &str| -> String {
            if let Some(o) = &owner {
                format!("{o}::{name}")
            } else if mod_prefix.is_empty() {
                format!("{module}::{name}")
            } else {
                format!("{module}::{mod_prefix}::{name}")
            }
        };

        match kw {
            "use" => {
                for imp in expand_use(&header) {
                    scan.imports.push(imp);
                }
            }
            "impl" => {
                // [unsafe] [default] impl<...> Trait for Type / impl<...> Type
                let mut rest = header.as_str().trim();
                loop {
                    if let Some(r) = rest.strip_prefix("pub") {
                        rest = r.trim_start();
                    } else if let Some(r) = rest.strip_prefix("unsafe") {
                        rest = r.trim_start();
                    } else if let Some(r) = rest.strip_prefix("default") {
                        rest = r.trim_start();
                    } else {
                        break;
                    }
                }
                let rest = rest.strip_prefix("impl").unwrap_or("").trim();
                let rest = strip_generics_prefix(rest);
                let (trait_name, ty) = match rest.split_once(" for ") {
                    Some((t, ty)) => (Some(last_segment(t.trim())), type_name(ty.trim())),
                    None => (None, type_name(rest)),
                };
                if let Some(t) = trait_name {
                    if !ty.is_empty() && !t.is_empty() {
                        scan.implements
                            .push((format!("{module}::{ty}"), t.to_string()));
                    }
                }
                if has_body {
                    depth += 1;
                    stack.push(Ctx::Impl { ty, depth });
                    i = header_end + 1;
                    pending_test = false;
                    pending_cfg_test = false;
                    continue;
                }
            }
            "mod" => {
                let name = idents(&code[kw_end..header_end])
                    .into_iter()
                    .next()
                    .map(|(_, w)| w)
                    .unwrap_or("")
                    .to_string();
                if has_body && !name.is_empty() {
                    depth += 1;
                    stack.push(Ctx::Mod {
                        test: pending_cfg_test || name == "tests",
                        name,
                        depth,
                    });
                    i = header_end + 1;
                    pending_test = false;
                    pending_cfg_test = false;
                    continue;
                }
            }
            "fn" | "struct" | "enum" | "trait" | "type" | "const" | "static" => {
                // Name: first identifier immediately after `kw_end` (skipping `mut` for `static mut`),
                // avoiding false matches on `fn(...)` parameter types or `'static` lifetimes.
                let mut after_idents = idents(&code[kw_end..header_end])
                    .into_iter()
                    .map(|(_, w)| w);
                let first = after_idents.next().unwrap_or("");
                let name = if kw == "static" && first == "mut" {
                    after_idents.next().unwrap_or("")
                } else {
                    first
                };
                if !name.is_empty() {
                    let kind = match kw {
                        "fn" if owner.is_some() => "method",
                        "fn" => "function",
                        "struct" => "struct",
                        "enum" => "enum",
                        "trait" => "trait",
                        "type" => "type",
                        "const" => "constant",
                        _ => "static",
                    };
                    let qualified = qualify(name);
                    if kw == "trait" {
                        // Supertraits: `trait X: A + B`
                        if let Some(colon) = header.find(':') {
                            for part in header[colon + 1..].split('+') {
                                let s = last_segment(part.trim());
                                if !s.is_empty() {
                                    scan.extends.push((qualified.clone(), s.to_string()));
                                }
                            }
                        }
                    }
                    if kw == "struct" {
                        if let Some((bs, be)) = body {
                            for (fname, ftype) in struct_fields(&code[bs..be]) {
                                scan.fields.push((qualified.clone(), fname, ftype));
                            }
                        }
                    }
                    if kw == "enum" {
                        if let Some((bs, be)) = body {
                            for v in enum_variants(&code[bs..be]) {
                                scan.variants.push((qualified.clone(), v));
                            }
                        }
                    }
                    scan.items.push(Item {
                        symbol: Symbol {
                            qualified,
                            name: name.to_string(),
                            kind,
                            file: file.to_string(),
                            line,
                            signature: truncate(&header, 220),
                            doc,
                            is_test: pending_test || in_test_mod,
                        },
                        span: (start, item_end),
                        body,
                        owner: owner.clone(),
                    });
                    if kw == "trait" && has_body {
                        depth += 1;
                        stack.push(Ctx::Trait {
                            name: name.to_string(),
                            depth,
                        });
                        i = header_end + 1;
                        pending_test = false;
                        pending_cfg_test = false;
                        continue;
                    }
                    if kw == "fn" && has_body {
                        // Skip the body in the main scan: nested
                        // items are locals; calls are scanned from
                        // the recorded body span afterwards.
                        i = item_end;
                        pending_test = false;
                        pending_cfg_test = false;
                        continue;
                    }
                }
            }
            _ => {}
        }
        // Non-fn item with a body we do not descend into (struct,
        // enum): skip past it. Header-only items: past the `;`.
        i = item_end.max(kw_end);
        pending_test = false;
        pending_cfg_test = false;
    }
    scan
}

fn last_segment(path: &str) -> &str {
    let p = path.split('<').next().unwrap_or(path).trim();
    p.rsplit("::").next().unwrap_or(p).trim()
}

fn type_name(s: &str) -> String {
    let s = s.trim().trim_start_matches('&').trim();
    last_segment(s)
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

/// Strip a leading `<...>` generic parameter list.
fn strip_generics_prefix(s: &str) -> &str {
    let s = s.trim();
    if !s.starts_with('<') {
        return s;
    }
    let mut d = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '<' => d += 1,
            '>' => {
                d -= 1;
                if d == 0 {
                    return s[i + 1..].trim();
                }
            }
            _ => {}
        }
    }
    s
}

/// Expand a `use` header into imported paths (one brace level,
/// nested braces flattened by prefix joining).
fn strip_visibility_prefix(s: &str) -> &str {
    let mut rest = s.trim_start();
    if let Some(after_pub) = rest.strip_prefix("pub") {
        if after_pub.bytes().next().is_none_or(|b| !is_ident(b)) {
            rest = after_pub.trim_start();
            if let Some(after_paren) = rest.strip_prefix('(') {
                if let Some(close) = after_paren.find(')') {
                    rest = after_paren[close + 1..].trim_start();
                }
            }
        }
    }
    rest
}

fn expand_use(header: &str) -> Vec<String> {
    let rest = strip_visibility_prefix(header)
        .strip_prefix("use")
        .unwrap_or("")
        .trim()
        .trim_end_matches(';')
        .trim();
    fn expand(prefix: &str, s: &str, out: &mut Vec<String>) {
        let s = s.trim();
        if let Some(open) = s.find('{') {
            if let Some(close) = s.rfind('}') {
                let head = s[..open].trim_end_matches("::").trim();
                let base = if prefix.is_empty() {
                    head.to_string()
                } else if head.is_empty() {
                    prefix.to_string()
                } else {
                    format!("{prefix}::{head}")
                };
                // Split top-level commas inside the braces.
                let inner = &s[open + 1..close];
                let mut d = 0i32;
                let mut cur = String::new();
                let mut parts = Vec::new();
                for c in inner.chars() {
                    match c {
                        '{' => {
                            d += 1;
                            cur.push(c);
                        }
                        '}' => {
                            d -= 1;
                            cur.push(c);
                        }
                        ',' if d == 0 => {
                            parts.push(std::mem::take(&mut cur));
                        }
                        _ => cur.push(c),
                    }
                }
                if !cur.trim().is_empty() {
                    parts.push(cur);
                }
                for p in parts {
                    expand(&base, &p, out);
                }
                return;
            }
        }
        let leaf = s.split(" as ").next().unwrap_or(s).trim();
        if leaf.is_empty() || leaf == "*" || leaf == "self" {
            if !prefix.is_empty() && leaf == "self" {
                out.push(prefix.to_string());
            }
            return;
        }
        if prefix.is_empty() {
            out.push(leaf.to_string());
        } else {
            out.push(format!("{prefix}::{leaf}"));
        }
    }
    let mut out = Vec::new();
    expand("", rest, &mut out);
    out
}

fn struct_fields(body: &str) -> Vec<(String, String)> {
    // Top-level comma segments (a one-line struct has several
    // fields on one line; generic types contain commas).
    let mut segments: Vec<String> = Vec::new();
    let mut d = 0i32;
    let mut cur = String::new();
    for c in body.chars() {
        match c {
            '<' | '(' | '[' => {
                d += 1;
                cur.push(c);
            }
            '>' | ')' | ']' => {
                d -= 1;
                cur.push(c);
            }
            ',' if d == 0 => segments.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    let mut out = Vec::new();
    for seg in segments {
        // Drop attribute/doc residue lines inside the segment.
        let t = seg
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.starts_with("#["))
            .collect::<Vec<_>>()
            .join(" ");
        let t = t.trim();
        let t = t.strip_prefix("pub").map(|s| s.trim()).unwrap_or(t);
        let t = if t.starts_with('(') {
            match t.find(')') {
                Some(p) => t[p + 1..].trim(),
                None => continue,
            }
        } else {
            t
        };
        if let Some((name, ty)) = t.split_once(':') {
            let name = name.trim();
            if !name.is_empty()
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !name.starts_with(|c: char| c.is_ascii_digit())
            {
                out.push((name.to_string(), truncate(&collapse_ws(ty), 60)));
            }
        }
    }
    out
}

fn enum_variants(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    for line in body.lines() {
        let t = line.trim();
        if depth == 0 {
            if let Some((off, first)) = idents(t).into_iter().next() {
                if off == 0 && first.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    let rest = &t[off + first.len()..];
                    if rest.is_empty() || rest.starts_with([',', '(', '{', ' ', '=']) {
                        out.push(first.to_string());
                    }
                }
            }
        }
        depth += t.matches('{').count() as i32 - t.matches('}').count() as i32;
    }
    out
}

const CALL_KEYWORDS: &[&str] = &[
    "if",
    "while",
    "for",
    "match",
    "return",
    "sizeof",
    "loop",
    "move",
    "in",
    "as",
    "where",
    "Some",
    "None",
    "Ok",
    "Err",
    "vec",
    "format",
    "println",
    "eprintln",
    "assert",
    "assert_eq",
    "assert_ne",
    "panic",
    "todo",
    "unimplemented",
    "write",
    "writeln",
    "print",
    "eprint",
    "matches",
    "dbg",
];

/// Call sites in a function body: (path segments, is_method).
/// `a::b::c(` -> (["a","b","c"], false); `.name(` -> (["name"], true);
/// bare `name(` -> (["name"], false).
fn call_sites(body: &str) -> Vec<(Vec<String>, bool)> {
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_ident_start(bytes[i]) || (i > 0 && is_ident(bytes[i - 1])) {
            i += 1;
            continue;
        }
        let start = i;
        let mut segments = Vec::new();
        loop {
            let s = i;
            while i < bytes.len() && is_ident(bytes[i]) {
                i += 1;
            }
            segments.push(body[s..i].to_string());
            if i + 2 < bytes.len()
                && bytes[i] == b':'
                && bytes[i + 1] == b':'
                && is_ident_start(bytes[i + 2])
            {
                i += 2;
                continue;
            }
            break;
        }
        // Turbofish `name::<T>(` still counts.
        let mut j = i;
        if j + 1 < bytes.len() && bytes[j] == b':' && bytes[j + 1] == b':' {
            // skip ::<...> if balanced
            let mut k = j + 2;
            if k < bytes.len() && bytes[k] == b'<' {
                let mut d = 0i32;
                while k < bytes.len() {
                    match bytes[k] {
                        b'<' => d += 1,
                        b'>' => {
                            d -= 1;
                            if d == 0 {
                                k += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
                j = k;
            }
        }
        while j < bytes.len() && (bytes[j] as char).is_whitespace() {
            j += 1;
        }
        let is_call = j < bytes.len() && bytes[j] == b'(';
        let is_macro = j < bytes.len()
            && bytes[j] == b'!'
            && j + 1 < bytes.len()
            && (bytes[j + 1] == b'(' || bytes[j + 1] == b'[');
        if (is_call || is_macro) && !CALL_KEYWORDS.contains(&segments[0].as_str()) {
            let is_method = start > 0 && bytes[start - 1] == b'.' && segments.len() == 1;
            out.push((segments, is_method));
        }
        i = i.max(start + 1);
    }
    out
}

fn spaced_name(name: &str) -> String {
    // snake_case -> words; CamelCase -> words.
    let mut out = String::new();
    for (idx, c) in name.chars().enumerate() {
        if c == '_' {
            out.push(' ');
        } else if c.is_ascii_uppercase() && idx > 0 && !out.ends_with(' ') {
            out.push(' ');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c.to_ascii_lowercase());
        }
    }
    collapse_ws(&out)
}

/// Body-identifier parts of a unit text (cycle 25, §12.25):
/// identifiers split on snake_case / CamelCase boundaries,
/// lowercased, length >= 3, minus keywords and ubiquitous
/// builtins. Same definition as `tools/py_atomize.py`'s
/// `body_identifier_parts`, with the stoplist swapped to Rust
/// keywords (the Python list's `class`/`def`/`import` become
/// `struct`/`fn`/`use` and kin; `self`/`return`/common container
/// names are shared).
fn body_identifier_parts(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "self", "return", "let", "mut", "pub", "impl", "struct", "enum",
        "trait", "match", "where", "async", "await", "move", "ref", "dyn",
        "const", "static", "type", "use", "mod", "crate", "super", "loop",
        "break", "continue", "unsafe", "extern", "true", "false", "for",
        "while", "else", "vec", "string", "option", "result", "some",
        "none", "len", "clone",
    ];
    let mut ids = HashSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            let word = &text[start..i];
            // Split on '_' and lower->upper transitions.
            let mut part_start = 0;
            let wb = word.as_bytes();
            for j in 0..=wb.len() {
                let boundary = j == wb.len()
                    || wb[j] == b'_'
                    || (j > 0
                        && wb[j].is_ascii_uppercase()
                        && wb[j - 1].is_ascii_lowercase());
                if boundary {
                    if j > part_start {
                        let part = word[part_start..j].to_ascii_lowercase();
                        if part.len() >= 3 && !STOP.contains(&part.as_str()) {
                            ids.insert(part);
                        }
                    }
                    part_start = if j < wb.len() && wb[j] == b'_' {
                        j + 1
                    } else {
                        j
                    };
                }
            }
        } else {
            i += 1;
        }
    }
    ids
}

/// Per-unit top-16 distinctive identifier parts, idf-ranked over
/// units with a deterministic (-idf, name) tie-break (§12.25;
/// identical formula to the Python atomizer).
fn mentions_top(unit_texts: &[&str]) -> Vec<Vec<String>> {
    let per_unit: Vec<HashSet<String>> =
        unit_texts.iter().map(|t| body_identifier_parts(t)).collect();
    let mut df: HashMap<&str, usize> = HashMap::new();
    for ids in &per_unit {
        for id in ids {
            *df.entry(id.as_str()).or_insert(0) += 1;
        }
    }
    let n = unit_texts.len() as f64;
    per_unit
        .iter()
        .map(|ids| {
            let mut ranked: Vec<&String> = ids.iter().collect();
            ranked.sort_by(|a, b| {
                let ia = (1.0 + n / (1.0 + df[a.as_str()] as f64)).ln();
                let ib = (1.0 + n / (1.0 + df[b.as_str()] as f64)).ln();
                ib.partial_cmp(&ia)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            });
            ranked.into_iter().take(16).cloned().collect()
        })
        .collect()
}

/// Pack configuration for the code surface (cycle 21, §12.21):
/// saturation and the score floors off, everything else default.
///
/// The typed-surface defaults exist to cut template bands
/// ("X is a citizen of France" x13) and same-entity volume.
/// On the code surface the template band *is* the evidence:
/// every `calls` / `defined-in` fact shares a predicate
/// signature, and the facts about one symbol share its entity,
/// so predicate and entity saturation discount exactly the
/// symbol band localization must surface (measured: symbol
/// recall 27/32/33 -> 31/37/40 at 250/500/1000 with saturation
/// off, caller-named 4/6/6 -> 7/11/11; on a second repository
/// 24/29 -> 29/29 at every budget). The floors under-fill the
/// budget the same way (772/1000 tokens on the main corpus,
/// 141 at any budget on the small one); floors off fills it
/// and adds file recall at the large budget. The cost is
/// reader-side noise — the pack fills the budget with the
/// best-scoring band instead of stopping at the gold band —
/// which a patch-generation A/B must measure against the
/// saturation-off, floors-on variant before either is claimed
/// better for generation. This is a surface configuration,
/// like the coding bench's saturation-off pack builder; the
/// library defaults are unchanged.
pub fn code_pack_config(budget_tokens: usize) -> PackConfig {
    PackConfig {
        budget_tokens,
        saturation: 1.0,
        entity_saturation: 1.0,
        min_relative_score: 0.0,
        min_marginal_gain_ratio: 0.0,
        ..PackConfig::default()
    }
}

/// Named-symbol pin selection (cycle 25, §12.25; rule measured
/// pack-level in §12.24): statements of the defined-in /
/// signature / purpose facts of symbols whose bare name
/// (>= 5 chars, unique among `symbols`) appears as an identifier
/// in the issue, purpose first, then signature, then defined-in
/// (stable in fact order within each kind), greedily capped at
/// `cap_tokens` of title-prefixed text. An issue that names a
/// symbol exactly (`polylog` in §12.24) otherwise may not surface
/// it at any budget: seed retrieval scores the name against every
/// fact mentioning it, and the symbol's own facts carry no extra
/// weight. The pin is the write-time structure's answer — the
/// corpus knows which symbol the name denotes, uniquely, so its
/// identity facts are pinned into the pack (see `pin_candidates`)
/// and the remaining budget fills by score. Measured in-pack on
/// the SWE-bench subset: any-file 28 -> 32/40 at 500 tokens and
/// 32 -> 33/40 at 1000, no losses (§12.25).
///
/// `count_tokens` prices a title-prefixed statement line; the
/// caller supplies its tokenizer. Kind is read off the statement
/// shape (`{qualified} purpose: ...` etc.), which both atomizers
/// mint identically, so this works over Python facts too when
/// `symbols`/`raws` are built from `tools/py_atomize.py` output.
pub fn named_symbol_pin(
    symbols: &[Symbol],
    raws: &[RawFact],
    issue: &str,
    cap_tokens: usize,
    count_tokens: impl Fn(&str) -> usize,
) -> Vec<String> {
    let mut by_bare: HashMap<&str, Vec<&Symbol>> = HashMap::new();
    for s in symbols {
        by_bare.entry(s.name.as_str()).or_default().push(s);
    }
    let mut named: HashSet<&str> = HashSet::new();
    let bytes = issue.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
            {
                i += 1;
            }
            let ident = &issue[start..i];
            if ident.len() >= 5 {
                if let Some(v) = by_bare.get(ident) {
                    if v.len() == 1 {
                        named.insert(v[0].qualified.as_str());
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    let mut pin: Vec<(usize, &RawFact)> = Vec::new();
    for raw in raws {
        let Some((subject, rest)) = raw.statement.split_once(' ') else {
            continue;
        };
        if !named.contains(subject) {
            continue;
        }
        let rank = if rest.starts_with("purpose:") {
            0
        } else if rest.starts_with("signature:") {
            1
        } else if rest.starts_with("is defined in ") {
            2
        } else {
            continue;
        };
        pin.push((rank, raw));
    }
    pin.sort_by_key(|(rank, _)| *rank); // stable: fact order within kind
    let mut out = Vec::new();
    let mut used = 0;
    for (_, raw) in pin {
        let line = match &raw.title {
            Some(t) => format!("{t}: {}", raw.statement),
            None => raw.statement.clone(),
        };
        let t = count_tokens(&line);
        if used + t <= cap_tokens {
            out.push(raw.statement.clone());
            used += t;
        }
    }
    out
}

/// Inject pinned facts into a scored candidate list with
/// dominating scores (in pin order), so the greedy pack takes
/// them first and fills the remaining budget by score (§12.25).
/// Pin ids already among the candidates are moved, not duplicated.
pub fn pin_candidates(
    scored: &[(crate::fact::FactId, f64)],
    pin_ids: &[crate::fact::FactId],
) -> Vec<(crate::fact::FactId, f64)> {
    let top = scored.iter().map(|(_, s)| *s).fold(0.0f64, f64::max);
    let mut out: Vec<(crate::fact::FactId, f64)> = pin_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, top + 1000.0 - i as f64))
        .collect();
    out.extend(
        scored
            .iter()
            .copied()
            .filter(|(id, _)| !pin_ids.contains(id)),
    );
    out
}

/// Atomize a set of Rust files `(repo-relative path, source)`
/// into relation facts. Deterministic: same input, same facts,
/// in file order then source order, deduplicated by statement.
pub fn atomize_rust(files: &[(String, String)], opts: CodeFactOptions) -> CodeFacts {
    let mut scans: Vec<(String, String, FileScan)> = Vec::new(); // file, stripped code, scan
    for (file, src) in files {
        let scan = scan_file(file, src);
        let (code, _, _) = strip_source(src);
        scans.push((file.clone(), code, scan));
    }

    // Symbol tables for call resolution.
    let mut by_qualified: HashMap<String, usize> = HashMap::new();
    let mut symbols: Vec<Symbol> = Vec::new();
    for (_, _, scan) in &scans {
        for item in &scan.items {
            by_qualified
                .entry(item.symbol.qualified.clone())
                .or_insert(symbols.len());
            symbols.push(item.symbol.clone());
        }
    }
    let mut fn_by_name: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut method_by_name: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut trait_by_name: HashMap<&str, Vec<&str>> = HashMap::new();
    for s in &symbols {
        if s.kind == "function" {
            fn_by_name.entry(&s.name).or_default().push(&s.qualified);
        } else if s.kind == "method" {
            method_by_name
                .entry(&s.name)
                .or_default()
                .push(&s.qualified);
        } else if s.kind == "trait" {
            trait_by_name
                .entry(&s.name)
                .or_default()
                .push(&s.qualified);
        }
    }
    let file_src: HashMap<&str, &str> = files
        .iter()
        .map(|(f, t)| (f.as_str(), t.as_str()))
        .collect();
    let resolve = |segments: &[String], is_method: bool, caller: &Item| -> Option<String> {
        if segments.len() >= 2 {
            if segments[0] == "Self" {
                if let Some(owner) = &caller.owner {
                    let q = format!("{owner}::{}", segments[1]);
                    if by_qualified.contains_key(&q) {
                        return Some(q);
                    }
                }
                return None;
            }
            // Suffix match against qualified names, longest first:
            // crate::pack::pack -> pack::pack.
            for take in (2..=segments.len()).rev() {
                let cand = segments[segments.len() - take..].join("::");
                if by_qualified.contains_key(&cand) {
                    return Some(cand);
                }
            }
            // Type::method where Type is a known type in some module.
            let cand = segments[segments.len() - 2..].join("::");
            if by_qualified.contains_key(&cand) {
                return Some(cand);
            }
            return None;
        }
        let name = &segments[0];
        if is_method {
            // Same-owner method first, then unique method.
            if let Some(owner) = &caller.owner {
                let q = format!("{owner}::{name}");
                if by_qualified.contains_key(&q) {
                    return Some(q);
                }
            }
            match method_by_name.get(name.as_str()) {
                Some(v) if v.len() == 1 => Some(v[0].to_string()),
                _ => None,
            }
        } else {
            match fn_by_name.get(name.as_str()) {
                Some(v) if v.len() == 1 => Some(v[0].to_string()),
                _ => {
                    // Unique method reached as a bare path is not
                    // valid Rust; a unique type constructor
                    // (tuple struct / variant) is not a call edge.
                    None
                }
            }
        }
    };

    let mut raws: Vec<RawFact> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    let push = |raws: &mut Vec<RawFact>,
                counts: &mut HashMap<&'static str, usize>,
                seen: &mut HashSet<String>,
                kind: &'static str,
                statement: String,
                file: &str,
                subject: Option<&Symbol>| {
        if !seen.insert(statement.clone()) {
            return;
        }
        *counts.entry(kind).or_insert(0) += 1;
        let mut aliases: Vec<(String, String)> = vec![(file.to_string(), file.to_string())];
        if let Some(s) = subject {
            aliases.push((s.qualified.clone(), s.name.clone()));
            let spaced = spaced_name(&s.name);
            if spaced != s.name.to_lowercase() {
                aliases.push((s.qualified.clone(), spaced));
            }
        }
        raws.push(RawFact {
            statement,
            source_span: (0, 0),
            aliases,
            title: Some(file.to_string()),
        });
    };

    let mut units: Vec<CodeUnit> = Vec::new();
    let mut call_sites_total = 0usize;
    let mut call_edges = 0usize;
    // Edges collected first so called-by / test-covers mint from
    // the same resolution.
    let mut edges: Vec<(String, String, bool, String)> = Vec::new(); // caller, callee, caller_is_test, caller file
    let mut edge_seen: HashSet<(String, String)> = HashSet::new();

    for (file, code, scan) in &scans {
        if let Some(doc) = &scan.module_doc {
            if opts.doc {
                let stmt = format!(
                    "{file} purpose: {}.",
                    truncate(&doc.replace('`', ""), 240).trim_end_matches('.')
                );
                push(
                    &mut raws,
                    &mut counts,
                    &mut seen,
                    "module-doc",
                    stmt,
                    file,
                    None,
                );
            }
        }
        for imp in &scan.imports {
            // Normalize crate::a::b -> a::b when that symbol exists;
            // keep the written path otherwise (external crates are
            // still import facts about this file).
            let shown = imp.strip_prefix("crate::").unwrap_or(imp);
            let stmt = format!("{file} imports {shown}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "imports",
                stmt,
                file,
                None,
            );
        }
        for (ty, tr) in &scan.implements {
            // Qualify the trait when a unique trait symbol matches.
            let shown = match trait_by_name.get(tr.as_str()) {
                Some(v) if v.len() == 1 => v[0].to_string(),
                _ => tr.clone(),
            };
            let subj = by_qualified.get(ty).map(|&idx| &symbols[idx]);
            let stmt = format!("{ty} implements {shown}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "implements",
                stmt,
                file,
                subj,
            );
        }
        for (tr, sup) in &scan.extends {
            let subj = by_qualified.get(tr).map(|&idx| &symbols[idx]);
            let stmt = format!("{tr} extends {sup}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "extends",
                stmt,
                file,
                subj,
            );
        }
        for (st, field, ty) in &scan.fields {
            let subj = by_qualified.get(st).map(|&idx| &symbols[idx]);
            let stmt = format!("{st} has field {field} of type {ty}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "has-field",
                stmt,
                file,
                subj,
            );
        }
        for (en, var) in &scan.variants {
            let subj = by_qualified.get(en).map(|&idx| &symbols[idx]);
            let stmt = format!("{en} has variant {var}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "has-variant",
                stmt,
                file,
                subj,
            );
        }
        for item in &scan.items {
            let s = &item.symbol;
            units.push(CodeUnit {
                file: file.clone(),
                symbol: s.qualified.clone(),
                text: {
                    // Original source span including doc lines
                    // directly above: walk back over /// and #[..].
                    let src = file_src.get(file.as_str()).copied().unwrap_or("");
                    let mut start = item.span.0;
                    loop {
                        let before = &src[..start];
                        let prev_end = before.trim_end_matches('\n').len();
                        let prev_start = before[..prev_end].rfind('\n').map(|p| p + 1).unwrap_or(0);
                        let prev = before[prev_start..prev_end].trim();
                        if prev.starts_with("///") || prev.starts_with("#[") {
                            start = prev_start;
                        } else {
                            break;
                        }
                    }
                    src[start..item.span.1.min(src.len())].to_string()
                },
            });
            let stmt = format!(
                "{} is defined in {} at line {} as a {}.",
                s.qualified, file, s.line, s.kind
            );
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "defined-in",
                stmt,
                file,
                Some(s),
            );
            if opts.signature {
                let stmt = format!("{} signature: {}.", s.qualified, s.signature);
                push(
                    &mut raws,
                    &mut counts,
                    &mut seen,
                    "signature",
                    stmt,
                    file,
                    Some(s),
                );
            }
            if opts.doc {
                if let Some(doc) = &s.doc {
                    let stmt = format!("{} purpose: {doc}.", s.qualified);
                    push(
                        &mut raws,
                        &mut counts,
                        &mut seen,
                        "purpose",
                        stmt,
                        file,
                        Some(s),
                    );
                }
            }
            if opts.calls {
                if let Some((bs, be)) = item.body {
                    if s.kind == "function" || s.kind == "method" {
                        for (segments, is_method) in call_sites(&code[bs..be]) {
                            call_sites_total += 1;
                            if let Some(callee) = resolve(&segments, is_method, item) {
                                if callee != s.qualified
                                    && edge_seen.insert((s.qualified.clone(), callee.clone()))
                                {
                                    edges.push((
                                        s.qualified.clone(),
                                        callee,
                                        s.is_test,
                                        file.clone(),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (caller, callee, is_test, file) in &edges {
        call_edges += 1;
        let caller_sym = by_qualified.get(caller).map(|&idx| &symbols[idx]);
        let callee_sym = by_qualified.get(callee).map(|&idx| &symbols[idx]);
        if *is_test {
            let stmt = format!("{caller} covers {callee}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "test-covers",
                stmt,
                file,
                caller_sym,
            );
        }
        if opts.calls_as_depends {
            let stmt = format!("{caller} depends on {callee}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "depends-on",
                stmt,
                file,
                caller_sym,
            );
        } else {
            let stmt = format!("{caller} calls {callee}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "calls",
                stmt,
                file,
                caller_sym,
            );
            // Called-by filed under the callee's file: its title
            // prefix then names the callee's file, which is the
            // localization answer when the issue names a caller.
            let callee_file = callee_sym
                .map(|s| s.file.clone())
                .unwrap_or_else(|| file.clone());
            let stmt = format!("{callee} is called by {caller}.");
            push(
                &mut raws,
                &mut counts,
                &mut seen,
                "called-by",
                stmt,
                &callee_file,
                callee_sym,
            );
        }
    }

    if opts.mentions {
        // Appended last: a pure addition, existing fact order is
        // unchanged (same convention as the Python atomizer).
        // Units and symbols are both in scan order, 1:1.
        let texts: Vec<&str> = units.iter().map(|u| u.text.as_str()).collect();
        for (sym, top) in symbols.iter().zip(mentions_top(&texts)) {
            if !top.is_empty() {
                let stmt = format!("{} mentions {}.", sym.qualified, top.join(" "));
                push(
                    &mut raws,
                    &mut counts,
                    &mut seen,
                    "mentions",
                    stmt,
                    &sym.file.clone(),
                    Some(sym),
                );
            }
        }
    }

    let mut counts_vec: Vec<(&'static str, usize)> = counts.into_iter().collect();
    counts_vec.sort_by_key(|(k, _)| *k);
    CodeFacts {
        raws,
        symbols,
        units,
        counts: counts_vec,
        call_sites: call_sites_total,
        call_edges,
    }
}


// ---------------------------------------------------------------------------
// Built-in zero-dependency multi-language AST atomizers (Python, TS/JS, Go)
// ---------------------------------------------------------------------------

fn make_raw_code_fact(file: &str, statement: String) -> RawFact {
    let len = statement.len();
    RawFact {
        statement,
        source_span: (0, len),
        aliases: Vec::new(),
        title: Some(file.to_string()),
    }
}

/// Strip Python `#` comments and single/double/triple-quoted string literals,
/// preserving line count and leading indentation.
fn strip_python_comments_and_strings(src: &str) -> Vec<String> {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut triple_quote: Option<u8> = None;
    let mut single_quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = triple_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(b' ');
                if bytes[i + 1] == b'\n' {
                    out.push(b'\n');
                } else {
                    out.push(b' ');
                }
                i += 2;
                continue;
            }
            if b == q && bytes.get(i + 1) == Some(&q) && bytes.get(i + 2) == Some(&q) {
                out.extend_from_slice(b"   ");
                i += 3;
                triple_quote = None;
                continue;
            }
            out.push(if b == b'\n' { b'\n' } else { b' ' });
            i += 1;
            continue;
        }
        if let Some(q) = single_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(b' ');
                out.push(if bytes[i + 1] == b'\n' { b'\n' } else { b' ' });
                i += 2;
                continue;
            }
            if b == q || b == b'\n' {
                out.push(if b == b'\n' { b'\n' } else { b' ' });
                single_quote = None;
                i += 1;
                continue;
            }
            out.push(b' ');
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
            continue;
        }
        if (b == b'"' || b == b'\'')
            && bytes.get(i + 1) == Some(&b)
            && bytes.get(i + 2) == Some(&b)
        {
            triple_quote = Some(b);
            out.extend_from_slice(b"   ");
            i += 3;
            continue;
        }
        if b == b'"' || b == b'\'' {
            single_quote = Some(b);
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    let cleaned = String::from_utf8_lossy(&out).into_owned();
    cleaned.lines().map(str::to_string).collect()
}

/// Strip C-style `//` and `/* ... */` comments plus quoted / backtick string literals
/// (for TS/JS/Go), preserving line count and structure.
fn strip_c_like_comments_and_strings(
    src: &str,
    strip_single_quotes: bool,
    backtick_escapes: bool,
) -> Vec<String> {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut in_block_comment = false;
    let mut in_backtick = false;
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if in_block_comment {
            if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                out.extend_from_slice(b"  ");
                i += 2;
                in_block_comment = false;
            } else {
                out.push(if b == b'\n' { b'\n' } else { b' ' });
                i += 1;
            }
            continue;
        }
        if in_backtick {
            if backtick_escapes && b == b'\\' && i + 1 < bytes.len() {
                out.push(b' ');
                out.push(if bytes[i + 1] == b'\n' { b'\n' } else { b' ' });
                i += 2;
                continue;
            }
            if b == b'`' {
                out.push(b' ');
                in_backtick = false;
            } else {
                out.push(if b == b'\n' { b'\n' } else { b' ' });
            }
            i += 1;
            continue;
        }
        if let Some(q) = quote {
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(b' ');
                out.push(if bytes[i + 1] == b'\n' { b'\n' } else { b' ' });
                i += 2;
                continue;
            }
            if b == q || b == b'\n' {
                out.push(if b == b'\n' { b'\n' } else { b' ' });
                quote = None;
            } else {
                out.push(b' ');
            }
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            in_block_comment = true;
            out.extend_from_slice(b"  ");
            i += 2;
            continue;
        }
        if b == b'`' {
            in_backtick = true;
            out.push(b' ');
            i += 1;
            continue;
        }
        if b == b'"' || (strip_single_quotes && b == b'\'') {
            quote = Some(b);
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    let cleaned = String::from_utf8_lossy(&out).into_owned();
    cleaned.lines().map(str::to_string).collect()
}

/// Lightweight zero-dependency Python AST atomizer (classes, defs, async defs, imports).
pub fn atomize_python(files: &[(String, String)]) -> Vec<RawFact> {
    let mut facts = Vec::new();
    for (file, src) in files {
        let mut current_class: Option<(usize, String)> = None;
        let orig_lines: Vec<&str> = src.lines().collect();
        let clean_lines = strip_python_comments_and_strings(src);
        for (idx, clean_line) in clean_lines.iter().enumerate() {
            let trimmed = clean_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let orig_trimmed = orig_lines.get(idx).copied().unwrap_or(clean_line).trim();
            let indent = clean_line.len() - clean_line.trim_start().len();
            if let Some((c_indent, _)) = &current_class {
                if indent <= *c_indent && !trimmed.starts_with('@') {
                    current_class = None;
                }
            }
            if let Some(rest) = trimmed.strip_prefix("class ") {
                let name = rest
                    .split(|c: char| c == '(' || c == ':' || c.is_whitespace())
                    .next()
                    .unwrap_or("")
                    .trim();
                if !name.is_empty() {
                    let sig = orig_trimmed.trim_end_matches(':');
                    facts.push(make_raw_code_fact(
                        file,
                        format!("{file} defines Python {sig}."),
                    ));
                    current_class = Some((indent, name.to_string()));
                }
            } else if let Some(rest) = trimmed
                .strip_prefix("async def ")
                .or_else(|| trimmed.strip_prefix("def "))
            {
                let name = rest
                    .split(|c: char| c == '(' || c.is_whitespace())
                    .next()
                    .unwrap_or("")
                    .trim();
                if !name.is_empty() {
                    let sig = orig_trimmed.trim_end_matches(':');
                    let stmt = match &current_class {
                        Some((_, cls)) => {
                            format!("{file} defines method {cls}.{name} ({sig}).")
                        }
                        None => format!("{file} defines Python function {name} ({sig})."),
                    };
                    facts.push(make_raw_code_fact(file, stmt));
                }
            } else if trimmed.starts_with("from ") || trimmed.starts_with("import ") {
                facts.push(make_raw_code_fact(
                    file,
                    format!("{file} imports `{orig_trimmed}`."),
                ));
            }
        }
    }
    facts
}

/// Lightweight zero-dependency TypeScript / JavaScript AST atomizer.
pub fn atomize_typescript(files: &[(String, String)]) -> Vec<RawFact> {
    let mut facts = Vec::new();
    for (file, src) in files {
        let orig_lines: Vec<&str> = src.lines().collect();
        let clean_lines = strip_c_like_comments_and_strings(src, true, true);
        for (idx, clean_line) in clean_lines.iter().enumerate() {
            let trimmed = clean_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let orig_trimmed = orig_lines.get(idx).copied().unwrap_or(clean_line).trim();
            let core = trimmed
                .strip_prefix("export default ")
                .or_else(|| trimmed.strip_prefix("export "))
                .unwrap_or(trimmed);
            let core = core.strip_prefix("async ").unwrap_or(core);
            if let Some(rest) = core.strip_prefix("function ") {
                let name = rest
                    .split(|c: char| c == '(' || c == '<' || c.is_whitespace())
                    .next()
                    .unwrap_or("");
                if !name.is_empty() {
                    let sig = orig_trimmed.trim_end_matches('{').trim();
                    facts.push(make_raw_code_fact(
                        file,
                        format!("{file} defines TS/JS function {name} ({sig})."),
                    ));
                }
            } else if let Some(rest) = core
                .strip_prefix("class ")
                .or_else(|| core.strip_prefix("interface "))
                .or_else(|| core.strip_prefix("type "))
            {
                let name = rest
                    .split(|c: char| c == '<' || c == '{' || c == '=' || c.is_whitespace())
                    .next()
                    .unwrap_or("");
                if !name.is_empty() {
                    let sig = orig_trimmed.trim_end_matches('{').trim();
                    facts.push(make_raw_code_fact(
                        file,
                        format!("{file} defines TS/JS symbol {name} ({sig})."),
                    ));
                }
            } else if trimmed.starts_with("import ") {
                facts.push(make_raw_code_fact(
                    file,
                    format!("{file} imports `{orig_trimmed}`."),
                ));
            }
        }
    }
    facts
}

/// Lightweight zero-dependency Go AST atomizer (structs, interfaces, funcs, methods).
pub fn atomize_go(files: &[(String, String)]) -> Vec<RawFact> {
    let mut facts = Vec::new();
    for (file, src) in files {
        let orig_lines: Vec<&str> = src.lines().collect();
        let clean_lines = strip_c_like_comments_and_strings(src, true, false);
        for (idx, clean_line) in clean_lines.iter().enumerate() {
            let trimmed = clean_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let orig_trimmed = orig_lines.get(idx).copied().unwrap_or(clean_line).trim();
            if let Some(rest) = trimmed.strip_prefix("func ") {
                let sig = orig_trimmed.trim_end_matches('{').trim();
                let name = if rest.starts_with('(') {
                    rest.split(')')
                        .nth(1)
                        .unwrap_or("")
                        .trim()
                        .split(|c: char| c == '(' || c == '[' || c.is_whitespace())
                        .next()
                        .unwrap_or("")
                } else {
                    rest.split(|c: char| c == '(' || c == '[' || c.is_whitespace())
                        .next()
                        .unwrap_or("")
                };
                if !name.is_empty() {
                    facts.push(make_raw_code_fact(
                        file,
                        format!("{file} defines Go func {name} ({sig})."),
                    ));
                }
            } else if let Some(rest) = trimmed.strip_prefix("type ") {
                let name = rest.split_whitespace().next().unwrap_or("");
                if !name.is_empty() {
                    let sig = orig_trimmed.trim_end_matches('{').trim();
                    facts.push(make_raw_code_fact(
                        file,
                        format!("{file} defines Go type {name} ({sig})."),
                    ));
                }
            }
        }
    }
    facts
}

/// Dispatch source atomization automatically by file extension (`.rs`, `.py`, `.ts`, `.tsx`, `.js`, `.go`).
pub fn atomize_source_auto(file: &str, src: &str) -> Vec<RawFact> {
    if file.ends_with(".rs") {
        atomize_rust(&[(file.to_string(), src.to_string())], CodeFactOptions::default()).raws
    } else if file.ends_with(".py") {
        atomize_python(&[(file.to_string(), src.to_string())])
    } else if file.ends_with(".ts") || file.ends_with(".tsx") || file.ends_with(".js") || file.ends_with(".jsx") {
        atomize_typescript(&[(file.to_string(), src.to_string())])
    } else if file.ends_with(".go") {
        atomize_go(&[(file.to_string(), src.to_string())])
    } else {
        Vec::new()
    }
}


// ============================================================================
// U8: Cross-Language Call-Graph Extraction & Incremental Directory SyncManifest
// ============================================================================

/// A static caller -> callee edge extracted deterministically from source code.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallEdge {
    pub caller: String,
    pub callee: String,
    pub file: String,
}

/// Extract deterministic caller -> callee edges for Rust, Python, TypeScript/JS, and Go
/// without external parser dependencies. Recognizes calls to known symbols defined in
/// `known_symbols` (or functions defined within the same file when `known_symbols` is empty).
pub fn extract_call_edges(
    file: &str,
    src: &str,
    known_symbols: &std::collections::HashSet<String>,
) -> Vec<CallEdge> {
    let is_py = file.ends_with(".py");
    let is_rs = file.ends_with(".rs");
    let is_ts = file.ends_with(".ts")
        || file.ends_with(".tsx")
        || file.ends_with(".js")
        || file.ends_with(".jsx");
    let is_go = file.ends_with(".go");
    if !(is_py || is_rs || is_ts || is_go) {
        return Vec::new();
    }

    let lines: Vec<String> = if is_py {
        strip_python_comments_and_strings(src)
    } else if is_rs {
        strip_source(src).0.lines().map(str::to_string).collect()
    } else {
        strip_c_like_comments_and_strings(src, true, !is_go)
    };

    let mut local_defs: Vec<(String, usize)> = Vec::new();
    for (line_idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        let def_name = if is_rs {
            extract_ident_after(trimmed, "fn ")
        } else if is_py {
            extract_ident_after(trimmed, "def ")
        } else if is_ts {
            extract_ident_after(trimmed, "function ")
        } else if is_go {
            extract_go_func_name(trimmed)
        } else {
            None
        };
        if let Some(name) = def_name {
            if name.len() >= 2 {
                local_defs.push((name, line_idx));
            }
        }
    }

    let mut targets: std::collections::HashSet<String> = known_symbols.clone();
    for (name, _) in &local_defs {
        targets.insert(name.clone());
    }

    let mut edges = std::collections::BTreeSet::new();
    for (caller, start_line) in &local_defs {
        let body = if is_py {
            let def_line = &lines[*start_line];
            let def_indent = def_line.len() - def_line.trim_start().len();
            let mut parts = Vec::new();
            // Locate the signature-terminating `:` at paren/bracket/brace depth 0
            // (handling multiline and type-annotated Python signatures).
            let mut sig_depth = 0i32;
            let mut saw_open_paren = false;
            let mut sig_end: Option<(usize, usize)> = None;
            'sig: for (rel_idx, l) in lines.iter().skip(*start_line).enumerate() {
                for (bi, ch) in l.char_indices() {
                    match ch {
                        '(' => {
                            saw_open_paren = true;
                            sig_depth += 1;
                        }
                        '[' | '{' => sig_depth += 1,
                        ')' | ']' | '}' => sig_depth = (sig_depth - 1).max(0),
                        ':' if saw_open_paren && sig_depth == 0 => {
                            sig_end = Some((*start_line + rel_idx, bi));
                            break 'sig;
                        }
                        _ => {}
                    }
                }
            }
            let body_start = if let Some((sig_line_idx, colon_pos)) = sig_end {
                let inline = lines[sig_line_idx][colon_pos + 1..].trim();
                if !inline.is_empty() {
                    parts.push(inline.to_string());
                }
                sig_line_idx + 1
            } else {
                *start_line + 1
            };
            if parts.is_empty() {
                for l in lines.iter().skip(body_start) {
                    if l.trim().is_empty() {
                        continue;
                    }
                    let ind = l.len() - l.trim_start().len();
                    if ind <= def_indent {
                        break;
                    }
                    parts.push(l.clone());
                }
            }
            parts.join("\n")
        } else {
            // Brace-delimited scope extraction tracking paren/bracket/inline-type-brace depth
            // so Rust `[T; N]` array params and TS/Go inline `{ ... }` types do not end the scan.
            let mut parts = Vec::new();
            let mut depth = 0i32;
            let mut started = false;
            let mut paren_depth = 0i32;
            let mut bracket_depth = 0i32;
            let mut skip_type_brace_depth = 0i32;
            let mut prev_non_ws: Option<u8> = None;
            let mut cur_word = String::new();
            let mut prev_word = String::new();
            'scan: for l in lines.iter().skip(*start_line) {
                if !started {
                    let mut body_start_col: Option<usize> = None;
                    for (bi, ch) in l.char_indices() {
                        if skip_type_brace_depth > 0 {
                            if ch == '{' {
                                skip_type_brace_depth += 1;
                            } else if ch == '}' {
                                skip_type_brace_depth -= 1;
                                if skip_type_brace_depth == 0 {
                                    prev_non_ws = Some(b'}');
                                    cur_word.clear();
                                    prev_word.clear();
                                }
                            }
                            continue;
                        }
                        if ch.is_ascii_alphanumeric() || ch == '_' {
                            cur_word.push(ch);
                            prev_non_ws = Some(ch as u8);
                            continue;
                        } else if !cur_word.is_empty() {
                            prev_word = std::mem::take(&mut cur_word);
                        }
                        match ch {
                            '(' => {
                                paren_depth += 1;
                                prev_non_ws = Some(b'(');
                                prev_word.clear();
                            }
                            ')' => {
                                paren_depth = (paren_depth - 1).max(0);
                                prev_non_ws = Some(b')');
                                prev_word.clear();
                            }
                            '[' => {
                                bracket_depth += 1;
                                prev_non_ws = Some(b'[');
                                prev_word.clear();
                            }
                            ']' => {
                                bracket_depth = (bracket_depth - 1).max(0);
                                prev_non_ws = Some(b']');
                                prev_word.clear();
                            }
                            ';' if paren_depth == 0 && bracket_depth == 0 => {
                                // Declaration without body (e.g. trait method signature).
                                break 'scan;
                            }
                            '{' if paren_depth == 0 && bracket_depth == 0 => {
                                let is_inline_ts_type = is_ts
                                    && matches!(
                                        prev_non_ws,
                                        Some(b':') | Some(b'<') | Some(b'|') | Some(b'&')
                                    );
                                let is_inline_go_type = is_go
                                    && (prev_word == "struct" || prev_word == "interface");
                                if is_inline_ts_type || is_inline_go_type {
                                    skip_type_brace_depth = 1;
                                } else {
                                    body_start_col = Some(bi);
                                    break;
                                }
                            }
                            c if !c.is_whitespace() => {
                                prev_non_ws = Some(if c.is_ascii() { c as u8 } else { b'?' });
                                prev_word.clear();
                            }
                            _ => {}
                        }
                    }
                    if !cur_word.is_empty() {
                        prev_word = std::mem::take(&mut cur_word);
                    }
                    if let Some(brace_pos) = body_start_col {
                        started = true;
                        let tail = &l[brace_pos..];
                        let mut seg_end = tail.len();
                        for (bi, ch) in tail.char_indices() {
                            if ch == '{' {
                                depth += 1;
                            } else if ch == '}' {
                                depth -= 1;
                                if depth == 0 {
                                    seg_end = bi + 1;
                                    break;
                                }
                            }
                        }
                        parts.push(tail[..seg_end].to_string());
                        if depth == 0 {
                            break 'scan;
                        }
                    }
                } else {
                    let mut seg_end = l.len();
                    for (bi, ch) in l.char_indices() {
                        if ch == '{' {
                            depth += 1;
                        } else if ch == '}' {
                            depth -= 1;
                            if depth == 0 {
                                seg_end = bi + 1;
                                break;
                            }
                        }
                    }
                    parts.push(l[..seg_end].to_string());
                    if depth <= 0 {
                        break 'scan;
                    }
                }
            }
            parts.join("\n")
        };

        let bytes = body.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &body[start..i];
                // Skip whitespace to see if followed by `(`
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' && ident != caller && targets.contains(ident)
                {
                    edges.insert(CallEdge {
                        caller: caller.clone(),
                        callee: ident.to_string(),
                        file: file.to_string(),
                    });
                }
            } else {
                i += 1;
            }
        }
    }
    edges.into_iter().collect()
}

fn extract_ident_after(line: &str, kw: &str) -> Option<String> {
    let pos = line.find(kw)?;
    let rest = line[pos + kw.len()..].trim_start();
    let ident: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if ident.is_empty() { None } else { Some(ident) }
}

fn extract_go_func_name(line: &str) -> Option<String> {
    let rest = line.strip_prefix("func ")?.trim_start();
    let after_recv = if rest.starts_with('(') {
        let close = rest.find(')')?;
        rest[close + 1..].trim_start()
    } else {
        rest
    };
    let ident: String = after_recv
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if ident.is_empty() { None } else { Some(ident) }
}

/// Convert [`CallEdge`]s into atomic [`RawFact`]s using Babelea's `DependsOn` frame
/// (`"<caller> depends on <callee>"`) so `RelationCsr` and 1-hop bridge expansion
/// traverse call graphs automatically.
pub fn call_edges_to_raw_facts(edges: &[CallEdge]) -> Vec<RawFact> {
    edges
        .iter()
        .map(|e| RawFact {
            statement: format!("{} depends on {}", e.caller, e.callee),
            source_span: (0, 0),
            aliases: Vec::new(),
            title: Some(e.file.clone()),
        })
        .collect()
}

/// Difference between a stored [`SyncManifest`] and the current filesystem tree.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SyncDiff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

/// File-path -> FNV-1a 64-bit content hash manifest for incremental `babelea sync`.
#[derive(Clone, Debug, Default)]
pub struct SyncManifest {
    pub files: std::collections::BTreeMap<String, u64>,
}

impl SyncManifest {
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path)?;
        let mut files = std::collections::BTreeMap::new();
        for line in text.lines() {
            if let Some((hex, rel)) = line.split_once('\t') {
                if let Ok(h) = u64::from_str_radix(hex.trim(), 16) {
                    files.insert(rel.to_string(), h);
                }
            }
        }
        Ok(Self { files })
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut out = String::new();
        for (rel, h) in &self.files {
            out.push_str(&format!("{h:016x}\t{rel}\n"));
        }
        std::fs::write(path, out)
    }

    /// Scan `root` recursively for supported source/text files (`.rs`, `.py`, `.ts`, `.tsx`,
    /// `.js`, `.jsx`, `.go`, `.md`, `.txt`) and compute `(SyncDiff, new_manifest)`.
    pub fn diff_directory(&self, root: &std::path::Path) -> std::io::Result<(SyncDiff, Self)> {
        let mut current = std::collections::BTreeMap::new();
        collect_sync_files(root, root, 0, &mut current)?;

        let mut diff = SyncDiff::default();
        for (rel, &hash) in &current {
            match self.files.get(rel) {
                None => diff.added.push(rel.clone()),
                Some(&old) if old != hash => diff.modified.push(rel.clone()),
                Some(_) => {}
            }
        }
        for rel in self.files.keys() {
            if !current.contains_key(rel) {
                diff.deleted.push(rel.clone());
            }
        }
        Ok((diff, Self { files: current }))
    }
}

const MAX_SYNC_DEPTH: usize = 128;

fn collect_sync_files(
    root: &std::path::Path,
    dir: &std::path::Path,
    depth: usize,
    out: &mut std::collections::BTreeMap<String, u64>,
) -> std::io::Result<()> {
    if depth >= MAX_SYNC_DEPTH {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str == "target" || name_str == "node_modules" {
            continue;
        }
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            collect_sync_files(root, &path, depth + 1, out)?;
        } else if ft.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "rs" | "py" | "ts" | "tsx" | "js" | "jsx" | "go" | "md" | "txt") {
                if let Ok(bytes) = std::fs::read(&path) {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .to_string();
                    out.insert(rel, crate::fact::fnv1a(&bytes));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<(String, String)> {
        vec![
            (
                "src/pack.rs".to_string(),
                "//! Packing facts into a budget.\n\
                 use crate::store::Store;\n\
                 /// Greedy pack selection under a token budget.\n\
                 pub fn pack(store: &Store) -> usize { helper(store); store.len() }\n\
                 fn helper(store: &Store) -> usize { store.len() }\n\
                 pub struct Pack { pub facts: Vec<u64>, pub total: usize }\n\
                 impl Pack { pub fn new() -> Self { Pack { facts: vec![], total: 0 } } }\n"
                    .to_string(),
            ),
            (
                "src/store.rs".to_string(),
                "pub struct Store { n: usize }\n\
                 impl Store { pub fn len(&self) -> usize { self.n } }\n\
                 pub trait Reader { fn answer(&self); }\n\
                 pub struct Echo;\n\
                 impl Reader for Echo { fn answer(&self) {} }\n"
                    .to_string(),
            ),
            (
                "tests/pack_test.rs".to_string(),
                "#[test]\nfn pack_fills_budget() { babelea::pack::pack(todo!()); }\n".to_string(),
            ),
        ]
    }

    #[test]
    fn atomizes_defined_in_calls_imports_implements() {
        let out = atomize_rust(&sample(), CodeFactOptions::default());
        let stmts: Vec<&str> = out.raws.iter().map(|r| r.statement.as_str()).collect();
        assert!(
            stmts
                .iter()
                .any(|s| s.starts_with("pack::pack is defined in src/pack.rs")),
            "{stmts:?}"
        );
        assert!(
            stmts.contains(&"pack::pack calls pack::helper."),
            "{stmts:?}"
        );
        assert!(
            stmts.contains(&"pack::helper is called by pack::pack."),
            "{stmts:?}"
        );
        // Method call resolved uniquely.
        assert!(stmts.contains(&"pack::pack calls Store::len."), "{stmts:?}");
        assert!(
            stmts.contains(&"src/pack.rs imports store::Store."),
            "{stmts:?}"
        );
        assert!(
            stmts.contains(&"store::Echo implements store::Reader."),
            "{stmts:?}"
        );
        assert!(
            stmts
                .iter()
                .any(|s| s.starts_with("pack::pack purpose: Greedy pack selection")),
            "{stmts:?}"
        );
        assert!(
            stmts.contains(&"pack::Pack has field facts of type Vec<u64>."),
            "{stmts:?}"
        );
        assert!(
            stmts.contains(&"pack_test::pack_fills_budget covers pack::pack."),
            "{stmts:?}"
        );
        // Title is the file; alias carries the spaced name.
        let def = out
            .raws
            .iter()
            .find(|r| r.statement.starts_with("pack::pack is defined"))
            .unwrap();
        assert_eq!(def.title.as_deref(), Some("src/pack.rs"));
    }

    #[test]
    fn mentions_facts_are_pure_addition() {
        let with = atomize_rust(&sample(), CodeFactOptions::default());
        let mentions: Vec<&str> = with
            .raws
            .iter()
            .map(|r| r.statement.as_str())
            .filter(|s| s.contains(" mentions "))
            .collect();
        assert!(!mentions.is_empty(), "{:?}", with.raws.len());
        // Body vocabulary, split and lowercased; keywords absent.
        assert!(
            mentions
                .iter()
                .any(|s| s.starts_with("pack::pack mentions ")
                    && s.contains("helper")),
            "{mentions:?}"
        );
        assert!(
            !mentions
                .iter()
                .any(|s| s.split_whitespace().any(|w| w == "pub" || w == "fn")),
            "{mentions:?}"
        );
        // Appended last: mentions off is an exact prefix.
        let without = atomize_rust(
            &sample(),
            CodeFactOptions {
                mentions: false,
                ..CodeFactOptions::default()
            },
        );
        let with_stmts: Vec<&str> =
            with.raws.iter().map(|r| r.statement.as_str()).collect();
        let without_stmts: Vec<&str> =
            without.raws.iter().map(|r| r.statement.as_str()).collect();
        assert_eq!(without_stmts, with_stmts[..without_stmts.len()]);
    }

    #[test]
    fn named_symbol_pin_selects_unique_named_symbol() {
        let out = atomize_rust(&sample(), CodeFactOptions::default());
        // "helper" is a unique bare name (>= 5) in the issue;
        // "pack" is too short and "len" likewise, "new" ambiguous
        // in general. Cap generous: all three identity facts pin,
        // purpose (absent here) > signature > defined-in order.
        let pin = named_symbol_pin(
            &out.symbols,
            &out.raws,
            "helper returns the wrong count when pack is empty",
            250,
            |s| s.split_whitespace().count(),
        );
        assert_eq!(pin.len(), 2, "{pin:?}");
        assert!(pin[0].starts_with("pack::helper signature:"), "{pin:?}");
        assert!(
            pin[1].starts_with("pack::helper is defined in"),
            "{pin:?}"
        );
        // No named symbol -> empty pin; pin_candidates is identity
        // in content and dominating in score.
        assert!(named_symbol_pin(
            &out.symbols,
            &out.raws,
            "something entirely unrelated happens",
            250,
            |s| s.split_whitespace().count(),
        )
        .is_empty());
        let scored = vec![(10u64, 5.0), (11, 9.0), (12, 1.0)];
        let pinned = pin_candidates(&scored, &[12, 10]);
        assert_eq!(pinned.len(), 3);
        assert_eq!(pinned[0].0, 12);
        assert_eq!(pinned[1].0, 10);
        assert!(pinned[0].1 > pinned[1].1 && pinned[1].1 > 9.0);
        assert_eq!(pinned[2], (11, 9.0));
    }

    #[test]
    fn ambiguous_bare_names_mint_no_edge() {
        let files = vec![(
            "src/a.rs".to_string(),
            "pub struct A; pub struct B;\n\
             impl A { pub fn new() -> Self { A } }\n\
             impl B { pub fn new() -> Self { B } }\n\
             pub fn make() { let _ = A::new(); }\n"
                .to_string(),
        )];
        let out = atomize_rust(&files, CodeFactOptions::default());
        let stmts: Vec<&str> = out.raws.iter().map(|r| r.statement.as_str()).collect();
        assert!(stmts.contains(&"a::make calls A::new."), "{stmts:?}");
        assert!(
            !stmts.iter().any(|s| s.contains("calls B::new")),
            "{stmts:?}"
        );
    }

    #[test]
    fn multilang_ast_atomizers_extract_python_ts_and_go_symbols() {
        let py = "import os\nclass Cache:\n    def get_item(self, key):\n        return key\nasync def fetch():\n    pass\n";
        let py_facts = atomize_source_auto("cache.py", py);
        assert!(py_facts.iter().any(|f| f.statement.contains("Cache.get_item")));
        assert!(py_facts.iter().any(|f| f.statement.contains("fetch")));

        let ts = "export interface User { id: string }\nexport async function loadUser(id: string) {}\n";
        let ts_facts = atomize_source_auto("user.ts", ts);
        assert!(ts_facts.iter().any(|f| f.statement.contains("User")));
        assert!(ts_facts.iter().any(|f| f.statement.contains("loadUser")));

        let go = "type Router struct {}\nfunc (r *Router) ServeHTTP(w int) {}\n";
        let go_facts = atomize_source_auto("router.go", go);
        assert!(go_facts.iter().any(|f| f.statement.contains("Router")));
        assert!(go_facts.iter().any(|f| f.statement.contains("ServeHTTP")));
    }

    #[test]
    fn u8_cross_lang_call_graph_and_sync_manifest() {
        let py = "def helper(x):\n    return x + 1\ndef pipeline(y):\n    return helper(y)\n";
        let edges = extract_call_edges("pipe.py", py, &std::collections::HashSet::new());
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].caller, "pipeline");
        assert_eq!(edges[0].callee, "helper");

        let facts = call_edges_to_raw_facts(&edges);
        assert_eq!(facts[0].statement, "pipeline depends on helper");

        let dir = std::env::temp_dir().join(format!("babelea_u8_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.py"), py).unwrap();

        let m0 = SyncManifest::default();
        let (d1, m1) = m0.diff_directory(&dir).unwrap();
        assert_eq!(d1.added, vec!["a.py"]);
        assert!(d1.modified.is_empty() && d1.deleted.is_empty());

        std::fs::write(dir.join("a.py"), "def helper(x):\n    return x + 2\n").unwrap();
        let (d2, m2) = m1.diff_directory(&dir).unwrap();
        assert_eq!(d2.modified, vec!["a.py"]);

        std::fs::remove_file(dir.join("a.py")).unwrap();
        let (d3, _) = m2.diff_directory(&dir).unwrap();
        assert_eq!(d3.deleted, vec!["a.py"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn enum_variants_handles_non_ascii_prefix_and_no_trailing_comma() {
        let body = "    日本語 Foo,\n    Alpha,\n    Beta(u32),\n    Gamma";
        let variants = enum_variants(body);
        assert_eq!(variants, vec!["Alpha", "Beta", "Gamma"]);
    }

    #[test]
    fn rust_atomizer_handles_const_pub_const_fn_braced_use_pub_crate_and_fn_ptr_names() {
        let src = r#"
pub(crate) use std::collections::{HashMap, HashSet};
const PRIVATE_LIMIT: usize = 42;
pub const PUBLIC_LIMIT: usize = 99;
pub const fn compute_sum(a: u32, b: u32) -> u32 { a + b }
const fn private_const_fn(x: u32) -> u32 { x + 1 }
pub fn apply_cb(f: fn(u32) -> u32, v: u32) -> u32 { f(v) }
pub static LABEL: &'static str = "ok";
pub static mut COUNTER: usize = 0;

pub(crate) mod inner {
    pub enum Mode {
        Fast,
        Accurate
    }
}
"#;
        let out = atomize_rust(
            &[("src/demo.rs".into(), src.into())],
            CodeFactOptions::default(),
        );
        let stmts: Vec<&str> = out.raws.iter().map(|r| r.statement.as_str()).collect();

        assert!(stmts.iter().any(|s| s.contains("imports std::collections::HashMap.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("imports std::collections::HashSet.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::PRIVATE_LIMIT is defined") && s.contains("as a constant.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::PUBLIC_LIMIT is defined") && s.contains("as a constant.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::compute_sum is defined") && s.contains("as a function.")), "{stmts:?}");
        assert!(!stmts.iter().any(|s| s.contains("demo::fn is defined")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::private_const_fn is defined") && s.contains("as a function.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::apply_cb is defined") && s.contains("as a function.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::LABEL is defined") && s.contains("as a static.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::COUNTER is defined") && s.contains("as a static.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::inner::Mode is defined") && s.contains("as a enum.")), "{stmts:?}");
        assert!(stmts.iter().any(|s| s.contains("demo::inner::Mode has variant Accurate.")), "{stmts:?}");
    }

    #[test]
    fn extract_call_edges_handles_multiline_py_rust_array_ts_go_inline_types_and_go_raw_strings() {
        let empty = std::collections::HashSet::new();

        // 1) Multiline type-annotated Python signature
        let py = r#"
def helper(x: int) -> int:
    return x + 1

def pipeline(
    a: int,
    b: str,
) -> dict[str, int]:
    return helper(a)
"#;
        let py_edges = extract_call_edges("pipe.py", py, &empty);
        assert!(
            py_edges.iter().any(|e| e.caller == "pipeline" && e.callee == "helper"),
            "{py_edges:?}"
        );

        // 2) Rust function with `[T; N]` array type parameter across lines
        let rs = r#"
fn helper(buf: &[u8; 32]) -> u8 {
    buf[0]
}

fn digest(
    buf: &[u8; 32],
) -> u8 {
    helper(buf)
}
"#;
        let rs_edges = extract_call_edges("hash.rs", rs, &empty);
        assert!(
            rs_edges.iter().any(|e| e.caller == "digest" && e.callee == "helper"),
            "{rs_edges:?}"
        );

        // 3) TypeScript function with inline `{ ... }` param and return types
        let ts = r#"
function helper(id: number): boolean {
    return id > 0;
}

function handle(opts: { id: number; name: string }): { ok: boolean } {
    return { ok: helper(opts.id) };
}
"#;
        let ts_edges = extract_call_edges("handler.ts", ts, &empty);
        assert!(
            ts_edges.iter().any(|e| e.caller == "handle" && e.callee == "helper"),
            "{ts_edges:?}"
        );

        // 4) Go function with inline `struct{...}` / `interface{}` types and raw string ending in `\`
        let go = "package main

func helper(p int) int {
	return p
}

func rawPath() string {
	return `C:\\windows\\`
}

func serve(cfg struct{ Port int }, v interface{}) interface{} {
	return helper(cfg.Port)
}
";
        let go_facts = atomize_go(&[("srv.go".into(), go.into())]);
        assert!(
            go_facts.iter().any(|f| f.statement.contains("Go func serve")),
            "{:?}", go_facts.iter().map(|f| f.statement.as_str()).collect::<Vec<_>>()
        );
        let go_edges = extract_call_edges("srv.go", go, &empty);
        assert!(
            go_edges.iter().any(|e| e.caller == "serve" && e.callee == "helper"),
            "{go_edges:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn collect_sync_files_skips_cyclic_and_out_of_root_symlinks() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir().join(format!("babelea_issue77_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("root");
        let sub = root.join("sub");
        let outside = base.join("outside");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        std::fs::write(root.join("keep.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(sub.join("inner.py"), "def inner():\n    return 1\n").unwrap();
        std::fs::write(outside.join("secret.txt"), "top secret\n").unwrap();

        // Cyclic directory symlinks (relative parent loop and self loop)
        symlink("..", sub.join("parent_loop")).unwrap();
        symlink(&root, root.join("self_loop")).unwrap();
        // Out-of-root file and directory symlinks, plus a dangling symlink
        symlink(outside.join("secret.txt"), root.join("escape_file.txt")).unwrap();
        symlink(&outside, root.join("escape_dir")).unwrap();
        symlink(base.join("nonexistent.rs"), root.join("dangling.rs")).unwrap();

        let (diff, manifest) = SyncManifest::default().diff_directory(&root).unwrap();
        assert_eq!(diff.added, vec!["keep.rs", "sub/inner.py"]);
        assert_eq!(manifest.files.len(), 2);
        assert!(manifest.files.contains_key("keep.rs"));
        assert!(manifest.files.contains_key("sub/inner.py"));
        assert!(!manifest
            .files
            .keys()
            .any(|k| k.contains("escape") || k.contains("secret") || k.contains("loop")));

        let _ = std::fs::remove_dir_all(&base);
    }
}

pub mod constraint_atoms;
pub mod unsat_engine;
pub mod muc_trace;
pub mod what_if;
