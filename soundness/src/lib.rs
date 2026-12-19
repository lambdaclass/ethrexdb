#![forbid(unsafe_code)]

//! Shared verification core for the standalone `ethrexdb-soundness` S0 aerospace suite.
//!
//! Houses the single authoritative implementations of:
//! - [`drift_guard_core`]: Comment-stripped Rust & TLA+ parsers (including all 9 `.cfg` constants
//!   and `#[cfg]`/`#[ignore]` rejection), protocol-ordering verifiers, and AST-token `unsafe`
//!   scanner shared identically between `s0_drift_guard.rs` and `planted_bug_kills.rs`.
//! - [`m58_trace`]: Strict executable `M58BaseDeltaReorg.tla` transition & invariant validator
//!   enforcing every precondition, postcondition, checkpoint-lag rule, and exhaustive `UNCHANGED`
//!   field set across all 12 actions.
//! - [`blocking_store`]: Deterministic `PageStore` checkpoint interceptor with bounded deadlines
//!   and RAII auto-release guard (cannot hang on panic).
//! - [`codeslab_oracle`]: Exhaustive single-snapshot Reverse Reachable-Account `CodeSlab`
//!   completeness oracle in `O(overlay_accounts)` RAM (zero per-contract hash set).
//! - [`yellow_paper`]: 100% independent pure-Rust Ethereum Yellow Paper Appendix D MPT & RLP
//!   reference oracle (zero shared production Merkle/RLP helpers).

pub mod drift_guard_core {
    use std::collections::{BTreeMap, BTreeSet};

    /// String-aware TLA+ comment stripper with nested `(* ... *)` tracking and fail-closed
    /// rejection of unterminated string literals, unterminated block comments, and stray `*)`!
    pub fn strip_tla_comments_checked(src: &str) -> Result<String, String> {
        let bytes = src.as_bytes();
        let n = bytes.len();
        let mut out = String::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            // Quoted TLA+ string literal `"..."` (comments NEVER start inside strings; TLA+
            // strings cannot contain raw newlines!).
            if bytes[i] == b'"' {
                let start = i;
                i += 1;
                let mut closed = false;
                while i < n {
                    if bytes[i] == b'\n' {
                        return Err("unterminated TLA+ string literal before newline".into());
                    }
                    if bytes[i] == b'\\' {
                        if i + 1 >= n || bytes[i + 1] == b'\n' {
                            return Err("unterminated escape in TLA+ string literal".into());
                        }
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    let ch = src[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                }
                if !closed {
                    return Err("unterminated TLA+ string literal at EOF".into());
                }
                out.push_str(&src[start..i]);
                continue;
            }
            if i + 1 < n && bytes[i] == b'\\' && bytes[i + 1] == b'*' {
                i += 2;
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                if i < n {
                    out.push('\n');
                    i += 1;
                }
                continue;
            }
            if i + 1 < n && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                out.push_str("  ");
                i += 2;
                let mut depth = 1usize;
                while i < n && depth > 0 {
                    if i + 1 < n && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                        depth += 1;
                        out.push_str("  ");
                        i += 2;
                    } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b')' {
                        depth -= 1;
                        out.push_str("  ");
                        i += 2;
                    } else if bytes[i] == b'\n' {
                        out.push('\n');
                        i += 1;
                    } else {
                        let ch = src[i..].chars().next().unwrap();
                        out.push(' ');
                        i += ch.len_utf8();
                    }
                }
                if depth > 0 {
                    return Err("unterminated TLA+ `(* ... *)` block comment at EOF".into());
                }
                continue;
            }
            if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b')' {
                return Err("unmatched TLA+ block comment close `*)`".into());
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        Ok(out)
    }

    /// Strip TLA+ nested `(* ... *)` block comments and `\* ...` line comments (string-aware).
    pub fn strip_tla_comments(src: &str) -> String {
        strip_tla_comments_checked(src).unwrap_or_else(|_| src.to_string())
    }

    pub fn parse_cfg_clauses(cfg_text: &str) -> (BTreeSet<String>, BTreeSet<String>) {
        let stripped = strip_tla_comments(cfg_text);
        let mut invariants = BTreeSet::new();
        let mut properties = BTreeSet::new();
        let mut mode: Option<&str> = None;

        const CFG_KEYWORDS: &[&str] = &[
            "SPECIFICATION",
            "CONSTANTS",
            "CONSTANT",
            "INIT",
            "NEXT",
            "SYMMETRY",
            "CONSTRAINT",
            "CONSTRAINTS",
            "ACTION_CONSTRAINT",
            "ACTION_CONSTRAINTS",
            "VIEW",
            "CHECK_DEADLOCK",
            "ALIAS",
            "POSTCONDITION",
        ];

        for raw_line in stripped.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let first = tokens[0];
            if first == "INVARIANT" || first == "INVARIANTS" {
                mode = Some("INV");
                for &tok in &tokens[1..] {
                    invariants.insert(tok.to_string());
                }
                if first == "INVARIANT" && tokens.len() > 1 {
                    mode = None;
                }
            } else if first == "PROPERTY" || first == "PROPERTIES" {
                mode = Some("PROP");
                for &tok in &tokens[1..] {
                    properties.insert(tok.to_string());
                }
                if first == "PROPERTY" && tokens.len() > 1 {
                    mode = None;
                }
            } else if CFG_KEYWORDS.contains(&first) {
                mode = None;
            } else if mode == Some("INV") {
                for &tok in &tokens {
                    invariants.insert(tok.to_string());
                }
            } else if mode == Some("PROP") {
                for &tok in &tokens {
                    properties.insert(tok.to_string());
                }
            }
        }
        (invariants, properties)
    }

    /// Typed element of a finite `.cfg` constant set (preserves TLC's distinction between
    /// quoted strings `"r1"`, integer literals `1`, and unquoted model values `r1`!).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum CfgSetElem {
        Int(u64),
        Str(String),
        ModelValue(String),
    }

    /// Parsed `.cfg` constant value (either scalar integer or finite set of typed elements).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum CfgConstValue {
        Int(u64),
        Set(Vec<CfgSetElem>),
    }

    /// Canonical M58 model configuration shared directly between the Rust BFS + Tarjan
    /// fair-SCC verifier (`soundness/tests/m58_bfs_liveness.rs`) and the Drift Guard
    /// (`soundness/tests/s0_drift_guard.rs`) — eliminates comment / `#[cfg(any())]` /
    /// shadowed-field drift between parsed `.cfg` constants and compiled BFS parameters!
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct M58Config {
        pub buckets: [u8; 2],
        pub pids: [u8; 4],
        pub max_gen: u8,
        pub ring_cap: u8,
        pub checkpoint_lag: u8,
        pub max_retired: u32,
        pub max_delta_spans: u32,
        pub forks: [u8; 2],
        pub readers: [&'static str; 1],
    }

    /// Locked to `soundness/tla/M58BaseDeltaReorg.cfg`.
    pub const M58_MAIN_CFG: M58Config = M58Config {
        buckets: [1, 2],
        pids: [1, 2, 3, 4],
        max_gen: 2,
        ring_cap: 2,
        checkpoint_lag: 2,
        max_retired: 2,
        max_delta_spans: 1,
        forks: [1, 2],
        readers: ["r1"],
    };

    /// Locked to `soundness/tla/M58BaseDeltaReorgAutoSeal.cfg`.
    pub const M58_AUTO_SEAL_CFG: M58Config = M58Config {
        buckets: [1, 2],
        pids: [1, 2, 3, 4],
        max_gen: 2,
        ring_cap: 2,
        checkpoint_lag: 1,
        max_retired: 2,
        max_delta_spans: 1,
        forks: [1, 2],
        readers: ["r1"],
    };

    /// Locked to `soundness/tla/M58BaseDeltaReorgRetireCap.cfg`.
    pub const M58_RETIRE_CAP_CFG: M58Config = M58Config {
        buckets: [1, 2],
        pids: [1, 2, 3, 4],
        max_gen: 2,
        ring_cap: 2,
        checkpoint_lag: 2,
        max_retired: 1,
        max_delta_spans: 1,
        forks: [1, 2],
        readers: ["r1"],
    };

    const CFG_FORBIDDEN_DIRECTIVES: &[&str] = &[
        "INIT",
        "NEXT",
        "SYMMETRY",
        "CONSTRAINT",
        "CONSTRAINTS",
        "ACTION_CONSTRAINT",
        "ACTION_CONSTRAINTS",
        "VIEW",
        "CHECK_DEADLOCK",
        "ALIAS",
        "POSTCONDITION",
    ];

    const CFG_ALL_KEYWORDS: &[&str] = &[
        "SPECIFICATION",
        "CONSTANT",
        "CONSTANTS",
        "INVARIANT",
        "INVARIANTS",
        "PROPERTY",
        "PROPERTIES",
        "INIT",
        "NEXT",
        "SYMMETRY",
        "CONSTRAINT",
        "CONSTRAINTS",
        "ACTION_CONSTRAINT",
        "ACTION_CONSTRAINTS",
        "VIEW",
        "CHECK_DEADLOCK",
        "ALIAS",
        "POSTCONDITION",
    ];

    fn is_valid_tla_ident(s: &str) -> bool {
        !s.is_empty()
            && s.chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    }

    fn parse_cfg_constant_assignment(
        expr: &str,
        out: &mut BTreeMap<String, CfgConstValue>,
    ) -> Result<(), String> {
        if expr.contains("<-") {
            return Err(format!(
                "forbidden TLC operator override `<-` in .cfg: `{expr}`"
            ));
        }
        let Some((lhs, rhs)) = expr.split_once('=') else {
            return Err(format!(
                "unrecognized non-assignment line in .cfg CONSTANTS: `{expr}`"
            ));
        };
        if rhs.contains('=') {
            return Err(format!(
                "multiple `=` assignments on single .cfg constant line are forbidden: `{expr}`"
            ));
        }
        let key = lhs.trim().to_string();
        if !is_valid_tla_ident(&key) || CFG_ALL_KEYWORDS.contains(&key.as_str()) {
            return Err(format!("invalid .cfg constant identifier `{key}` in `{expr}`"));
        }
        if out.contains_key(&key) {
            return Err(format!("duplicate .cfg constant assignment for `{key}`"));
        }
        let val_str = rhs.trim();
        if let Some(inner) = val_str.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let mut elems = Vec::new();
            for raw_elem in inner.split(',') {
                let e = raw_elem.trim();
                if e.is_empty() {
                    continue;
                }
                if e.len() >= 2 && e.starts_with('"') && e.ends_with('"') && !e[1..e.len() - 1].contains('"') {
                    elems.push(CfgSetElem::Str(e[1..e.len() - 1].to_string()));
                } else if let Ok(v) = e.parse::<u64>() {
                    elems.push(CfgSetElem::Int(v));
                } else if is_valid_tla_ident(e)
                    && !matches!(e, "TRUE" | "FALSE" | "BOOLEAN")
                    && !CFG_ALL_KEYWORDS.contains(&e)
                {
                    elems.push(CfgSetElem::ModelValue(e.to_string()));
                } else {
                    return Err(format!("invalid .cfg set element `{e}` in `{expr}`"));
                }
            }
            if elems.is_empty() {
                return Err(format!("empty set constant `{key} = {{}}` in .cfg"));
            }
            out.insert(key, CfgConstValue::Set(elems));
        } else if let Ok(v) = val_str.parse::<u64>() {
            out.insert(key, CfgConstValue::Int(v));
        } else {
            return Err(format!("unparsed .cfg constant `{key} = {val_str}`"));
        }
        Ok(())
    }

    /// Reject non-canonical ASCII control characters (`\r`, `\t`, `\x0b`, `\x0c`, NUL, DEL, etc.)
    /// across `.tla` and `.cfg` inputs so bare-CR (`\r`) line-comment termination and SANY 8-col
    /// tab-stop differences can NEVER desynchronize Rust checks from Java TLC / SANY!
    fn reject_noncanonical_tla_chars(src: &str, label: &str) -> Result<(), String> {
        for (idx, b) in src.bytes().enumerate() {
            if (b < 0x20 && b != b'\n') || b == 0x7f {
                return Err(format!(
                    "forbidden non-canonical control byte 0x{b:02x} at offset {idx} in {label}"
                ));
            }
        }
        Ok(())
    }

    /// Parse ALL `CONSTANT` / `CONSTANTS` assignments and validate the COMPLETE strict `.cfg`
    /// token grammar on every line!
    /// Rejects:
    /// - ANY non-canonical control bytes (`\r`, `\t`, etc.),
    /// - ANY `<-` TLC operator override anywhere in `.cfg`,
    /// - ANY forbidden directive (`CHECK_DEADLOCK`, `CONSTRAINT`, `SYMMETRY`, `INIT`, `NEXT`,
    ///   `VIEW`, `ALIAS`, `POSTCONDITION`, etc.) ANYWHERE on ANY line (including trailing tokens
    ///   like `SPECIFICATION FairSpec CHECK_DEADLOCK FALSE`!),
    /// - ANY inline clause chaining (e.g. `INVARIANT Foo CONSTANT Bar = TRUE`),
    /// - Duplicate constant assignments, `=` outside `CONSTANT(S)`, and non-integer/non-set values.
    pub fn parse_cfg_all_constants(cfg_text: &str) -> Result<BTreeMap<String, CfgConstValue>, String> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CfgMode {
            None,
            Constants,
            Invariants,
            Properties,
        }

        reject_noncanonical_tla_chars(cfg_text, ".cfg")?;
        let stripped = strip_tla_comments_checked(cfg_text)?;
        let mut out = BTreeMap::new();
        let mut mode = CfgMode::None;
        for raw in stripped.lines() {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.contains("<-") {
                return Err(format!(
                    "forbidden TLC operator override `<-` in .cfg: `{trimmed}`"
                ));
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let first = tokens[0];
            let rest = trimmed[first.len()..].trim();

            if CFG_FORBIDDEN_DIRECTIVES.contains(&first) {
                return Err(format!(
                    "forbidden TLC .cfg directive `{first}` in `{trimmed}`"
                ));
            }
            match first {
                "SPECIFICATION" => {
                    mode = CfgMode::None;
                    if tokens.len() != 2
                        || !is_valid_tla_ident(tokens[1])
                        || CFG_ALL_KEYWORDS.contains(&tokens[1])
                    {
                        return Err(format!(
                            "SPECIFICATION line must have exact form `SPECIFICATION <ident>`, found `{trimmed}`"
                        ));
                    }
                }
                "CONSTANTS" | "CONSTANT" => {
                    mode = CfgMode::Constants;
                    if !rest.is_empty() {
                        parse_cfg_constant_assignment(rest, &mut out)?;
                    }
                }
                "INVARIANT" | "INVARIANTS" | "PROPERTY" | "PROPERTIES" => {
                    let is_inv = first == "INVARIANT" || first == "INVARIANTS";
                    let is_singular = first == "INVARIANT" || first == "PROPERTY";
                    for &tok in &tokens[1..] {
                        if CFG_ALL_KEYWORDS.contains(&tok) || !is_valid_tla_ident(tok) {
                            return Err(format!(
                                "invalid or trailing directive token `{tok}` in `{first}` clause: `{trimmed}`"
                            ));
                        }
                    }
                    if is_singular && tokens.len() > 2 {
                        return Err(format!(
                            "singular `{first}` clause must name at most one identifier: `{trimmed}`"
                        ));
                    }
                    mode = if is_singular && tokens.len() == 2 {
                        CfgMode::None
                    } else if is_inv {
                        CfgMode::Invariants
                    } else {
                        CfgMode::Properties
                    };
                }
                _ => match mode {
                    CfgMode::Constants => {
                        parse_cfg_constant_assignment(trimmed, &mut out)?;
                    }
                    CfgMode::Invariants | CfgMode::Properties => {
                        for &tok in &tokens {
                            if CFG_ALL_KEYWORDS.contains(&tok) || !is_valid_tla_ident(tok) {
                                return Err(format!(
                                    "invalid or trailing directive token `{tok}` in .cfg list: `{trimmed}`"
                                ));
                            }
                        }
                    }
                    CfgMode::None => {
                        return Err(format!(
                            "unexpected content outside valid .cfg clause: `{trimmed}`"
                        ));
                    }
                },
            }
        }
        Ok(out)
    }

    /// Compare a `.cfg` file's parsed `CONSTANTS` directly against a COMPILED [`M58Config`]
    /// value, enforcing the exact 9 permitted constant names (no unknown constants, no duplicates,
    /// no inline operator overrides, no inactive `#[cfg(any())]` Rust field spoofing!).
    pub fn check_m58_config_matches_cfg(
        cfg_src: &str,
        cfg_label: &str,
        rust_cfg: &M58Config,
    ) -> Result<(), String> {
        let consts = parse_cfg_all_constants(cfg_src)?;
        let expected_keys: BTreeSet<String> = [
            "Buckets",
            "Pids",
            "MaxGen",
            "RingCap",
            "CheckpointLag",
            "MaxRetired",
            "MaxDeltaSpans",
            "Forks",
            "Readers",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let got_keys: BTreeSet<String> = consts.keys().cloned().collect();
        if got_keys != expected_keys {
            return Err(format!(
                "{cfg_label}: permitted M58BaseDeltaReorg CONSTANTS mismatch: got {got_keys:?}, expected {expected_keys:?}"
            ));
        }
        let check_int = |key: &str, expected: u64| -> Result<(), String> {
            match consts.get(key) {
                Some(CfgConstValue::Int(v)) if *v == expected => Ok(()),
                other => Err(format!(
                    "{cfg_label}: `{key}` mismatch: cfg={other:?}, compiled rust={expected}"
                )),
            }
        };
        check_int("MaxGen", rust_cfg.max_gen as u64)?;
        check_int("RingCap", rust_cfg.ring_cap as u64)?;
        check_int("CheckpointLag", rust_cfg.checkpoint_lag as u64)?;
        check_int("MaxRetired", rust_cfg.max_retired as u64)?;
        check_int("MaxDeltaSpans", rust_cfg.max_delta_spans as u64)?;

        let check_u8_set = |key: &str, expected: &[u8]| -> Result<(), String> {
            let Some(CfgConstValue::Set(elems)) = consts.get(key) else {
                return Err(format!("{cfg_label}: `{key}` must be integer set"));
            };
            let parsed: Vec<u8> = elems
                .iter()
                .map(|e| match e {
                    CfgSetElem::Int(n) => u8::try_from(*n).map_err(|_| {
                        format!("{cfg_label}: `{key}` integer `{n}` out of u8 range")
                    }),
                    other => Err(format!(
                        "{cfg_label}: `{key}` must contain ONLY integer elements, found {other:?}"
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            if parsed.as_slice() != expected {
                return Err(format!(
                    "{cfg_label}: `{key}` mismatch: cfg={parsed:?}, compiled rust={expected:?}"
                ));
            }
            Ok(())
        };
        check_u8_set("Buckets", &rust_cfg.buckets)?;
        check_u8_set("Pids", &rust_cfg.pids)?;
        check_u8_set("Forks", &rust_cfg.forks)?;

        let Some(CfgConstValue::Set(readers)) = consts.get("Readers") else {
            return Err(format!("{cfg_label}: `Readers` must be string set"));
        };
        let parsed_readers: Vec<&str> = readers
            .iter()
            .map(|e| match e {
                CfgSetElem::Str(s) => Ok(s.as_str()),
                other => Err(format!(
                    "{cfg_label}: `Readers` must contain ONLY quoted string elements, found {other:?}"
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if parsed_readers.as_slice() != rust_cfg.readers.as_slice() {
            return Err(format!(
                "{cfg_label}: `Readers` mismatch: cfg={parsed_readers:?}, compiled rust={:?}",
                rust_cfg.readers
            ));
        }
        Ok(())
    }

    const TLA_MODULE_DECL_KEYWORDS: &[&str] = &[
        "EXTENDS",
        "CONSTANT",
        "CONSTANTS",
        "VARIABLE",
        "VARIABLES",
        "ASSUME",
        "ASSUMPTION",
        "AXIOM",
        "THEOREM",
        "LEMMA",
        "PROPOSITION",
        "COROLLARY",
        "PROOF",
        "LOCAL",
        "INSTANCE",
        "RECURSIVE",
        "USE",
        "HIDE",
    ];

    /// Extract ONLY the canonical comment-stripped TLA+ module body with strict SANY lexical
    /// parity:
    /// - Rejects ANY non-canonical ASCII control characters (`\r`, `\t`, etc.),
    /// - Uses string-aware comment stripping with fail-closed rejection of unterminated strings,
    ///   unterminated block comments, and unmatched `*)`,
    /// - Requires the VERY FIRST non-empty raw line to be a pure canonical `---- MODULE <Name> ----`
    ///   header (ZERO preamble before it, ZERO trailing comments/text like `---- (* ... *)`!),
    /// - Requires the ONLY `====` line after comment stripping to be a pure canonical `====+`
    ///   terminator with ZERO non-empty epilogue lines after it,
    /// - Rejects ANY occurrence of `----` or `====` ANYWHERE inside the stripped module body
    ///   (eliminating standalone/inline horizontal dividers like `TRUE ----` and nested modules),
    /// - Rejects ANY module-level declaration keyword (`ASSUME`, `THEOREM`, `LOCAL`, `INSTANCE`,
    ///   etc.) appearing mid-line or indented, and ANY indented/mid-line `==` outside `LET ... IN`!
    pub fn extract_tla_module_body(
        tla_text: &str,
        expected_module: Option<&str>,
    ) -> Result<String, String> {
        fn parse_module_header_line(line: &str) -> Option<&str> {
            let trimmed = line.trim();
            if !trimmed.starts_with("----") || !trimmed.ends_with("----") {
                return None;
            }
            let inner = trimmed.trim_matches('-').trim();
            let parts: Vec<&str> = inner.split_whitespace().collect();
            if parts.len() == 2 && parts[0] == "MODULE" && is_valid_tla_ident(parts[1]) {
                Some(parts[1])
            } else {
                None
            }
        }
        fn is_canonical_module_end_line(line: &str) -> bool {
            let trimmed = line.trim();
            trimmed.len() >= 4 && trimmed.chars().all(|c| c == '=')
        }

        reject_noncanonical_tla_chars(tla_text, ".tla")?;

        let mut found_name: Option<String> = None;
        let mut buf = String::new();
        for line in tla_text.lines() {
            if found_name.is_none() {
                if line.trim().is_empty() {
                    continue;
                }
                let Some(name) = parse_module_header_line(line) else {
                    return Err(format!(
                        "first non-empty line must be canonical `---- MODULE <Name> ----`, found `{}`",
                        line.trim()
                    ));
                };
                found_name = Some(name.to_string());
            } else {
                buf.push_str(line);
                buf.push('\n');
            }
        }
        let Some(mod_name) = found_name else {
            return Err("missing TLA+ `---- MODULE <Name> ----` header".into());
        };
        if let Some(exp) = expected_module
            && mod_name != exp
        {
            return Err(format!(
                "TLA+ module name mismatch: found `MODULE {mod_name}`, expected `MODULE {exp}`"
            ));
        }
        let stripped = strip_tla_comments_checked(&buf)?;
        let mut body = String::new();
        let mut terminated = false;
        for line in stripped.lines() {
            if terminated {
                if !line.trim().is_empty() {
                    return Err(format!(
                        "forbidden epilogue text after `====` in `MODULE {mod_name}`: `{}`",
                        line.trim()
                    ));
                }
                continue;
            }
            if line.contains("====") {
                if !is_canonical_module_end_line(line) {
                    return Err(format!(
                        "non-canonical `====` module terminator with trailing/leading text in `MODULE {mod_name}`: `{}`",
                        line.trim()
                    ));
                }
                terminated = true;
                continue;
            }
            if line.contains("----") {
                return Err(format!(
                    "forbidden horizontal divider / nested header `----` inside `MODULE {mod_name}` body: `{}`",
                    line.trim()
                ));
            }
            body.push_str(line);
            body.push('\n');
        }
        if !terminated {
            return Err(format!("missing `====` terminator in `MODULE {mod_name}`"));
        }

        // Enforce unambiguous top-level operator & module-declaration boundaries:
        // - Outside `LET ... IN`, `==` may appear ONLY at column 0 in a canonical definition header!
        // - Module-level declaration keywords (`ASSUME`, `THEOREM`, `LOCAL`, `INSTANCE`, etc.)
        //   may appear ONLY at column 0 (token 0) outside `LET ... IN`!
        let mut let_depth = 0usize;
        for line in body.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut in_string = false;
            let bytes = line.as_bytes();
            let mut i = 0usize;
            let mut seen_eq_on_line = 0usize;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    in_string = !in_string;
                    i += 1;
                    continue;
                }
                if in_string {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if i + 1 < bytes.len() && bytes[i] == b'=' && bytes[i + 1] == b'=' {
                    seen_eq_on_line += 1;
                    if let_depth == 0 {
                        let is_col0_single_def = seen_eq_on_line == 1
                            && !line.starts_with(' ')
                            && !line.starts_with('\t')
                            && is_tla_top_level_def(line);
                        if !is_col0_single_def {
                            return Err(format!(
                                "ambiguous/indented `==` outside `LET ... IN` in `MODULE {mod_name}`: `{trimmed}`"
                            ));
                        }
                    }
                    i += 2;
                    continue;
                }
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    let word = &line[start..i];
                    if TLA_MODULE_DECL_KEYWORDS.contains(&word) && (start != 0 || let_depth > 0) {
                        return Err(format!(
                            "misplaced/inline module-level keyword `{word}` in `MODULE {mod_name}`: `{trimmed}`"
                        ));
                    }
                    if word == "LET" {
                        let_depth += 1;
                    } else if word == "IN" {
                        let_depth = let_depth.saturating_sub(1);
                    }
                    continue;
                }
                i += 1;
            }
        }
        Ok(body)
    }

    /// Parse all `VARIABLE` / `VARIABLES` identifiers declared in a comment-stripped TLA+ module body.
    fn parse_tla_declared_variables(module_body: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut in_var = false;
        for line in module_body.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !line.starts_with(' ') && !line.starts_with('\t') {
                let first = trimmed.split_whitespace().next().unwrap_or("");
                if first == "VARIABLES" || first == "VARIABLE" {
                    in_var = true;
                    let rest = trimmed[first.len()..].trim();
                    for tok in rest.split(',') {
                        let name = tok.trim();
                        if is_valid_tla_ident(name) {
                            out.insert(name.to_string());
                        }
                    }
                    continue;
                }
                if TLA_MODULE_DECL_KEYWORDS.contains(&first) || is_tla_top_level_def(line) {
                    in_var = false;
                    continue;
                }
            }
            if in_var {
                for tok in trimmed.split(',') {
                    let name = tok.trim();
                    if is_valid_tla_ident(name) {
                        out.insert(name.to_string());
                    }
                }
            }
        }
        out
    }

    /// Parse all `CONSTANT` / `CONSTANTS` identifiers declared in a comment-stripped TLA+ module body.
    fn parse_tla_declared_constants(module_body: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut in_const = false;
        for line in module_body.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !line.starts_with(' ') && !line.starts_with('\t') {
                let first = trimmed.split_whitespace().next().unwrap_or("");
                if first == "CONSTANTS" || first == "CONSTANT" {
                    in_const = true;
                    let rest = trimmed[first.len()..].trim();
                    for tok in rest.split(',') {
                        let name = tok.trim().split('(').next().unwrap_or("").trim();
                        if is_valid_tla_ident(name) {
                            out.insert(name.to_string());
                        }
                    }
                    continue;
                }
                if matches!(
                    first,
                    "VARIABLES"
                        | "VARIABLE"
                        | "EXTENDS"
                        | "ASSUME"
                        | "THEOREM"
                        | "INSTANCE"
                        | "LOCAL"
                ) || is_tla_top_level_def(line)
                {
                    in_const = false;
                    continue;
                }
            }
            if in_const {
                for tok in trimmed.split(',') {
                    let name = tok.trim().split('(').next().unwrap_or("").trim();
                    if is_valid_tla_ident(name) {
                        out.insert(name.to_string());
                    }
                }
            }
        }
        out
    }

    /// Verify that `soundness/tla/` contains ONLY the canonical `M58BaseDeltaReorg.tla` module
    /// and its 3 registered `.cfg` files (prevents shadow same-stem `.tla` hijacking!).
    pub fn check_soundness_tla_inventory(file_names: &[String]) -> Result<(), String> {
        let got: BTreeSet<String> = file_names.iter().cloned().collect();
        let expected: BTreeSet<String> = [
            "M58BaseDeltaReorg.tla",
            "M58BaseDeltaReorg.cfg",
            "M58BaseDeltaReorgAutoSeal.cfg",
            "M58BaseDeltaReorgRetireCap.cfg",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        if got != expected {
            return Err(format!(
                "soundness/tla/ inventory mismatch (shadow .tla or unexpected file): got {got:?}, expected {expected:?}"
            ));
        }
        Ok(())
    }

    fn is_tla_top_level_def(line: &str) -> bool {
        let trimmed = line.trim();
        // SANY module-level horizontal dividers (`----` section separator or `====` terminator)
        // and ALL module-level declaration keywords (`ASSUME`, `THEOREM`, `LOCAL`, `INSTANCE`, etc.)
        // ALWAYS end the preceding operator definition!
        if trimmed.len() >= 4
            && (trimmed.chars().all(|c| c == '=') || trimmed.chars().all(|c| c == '-'))
        {
            return true;
        }
        let leading_ident: &str = trimmed
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .next()
            .unwrap_or("");
        if !leading_ident.is_empty() && TLA_MODULE_DECL_KEYWORDS.contains(&leading_ident) {
            return true;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            return false;
        }
        let Some((lhs, _)) = trimmed.split_once("==") else {
            return false;
        };
        let lhs = lhs.trim();
        if lhs.is_empty() {
            return false;
        }
        let ident = lhs.split('(').next().unwrap_or("").trim();
        is_valid_tla_ident(ident)
    }

    /// Extract the defined operator name if `line` starts a non-indented top-level TLA+
    /// operator definition (`Op == ...` or `Op(...) == ...` or multi-line `Op(\n...`).
    fn tla_top_level_def_name(line: &str) -> Option<&str> {
        if line.starts_with(' ') || line.starts_with('\t') {
            return None;
        }
        let trimmed = line.trim();
        if let Some((lhs, _)) = trimmed.split_once("==") {
            let ident = lhs.trim().split('(').next().unwrap_or("").trim();
            if is_valid_tla_ident(ident) {
                return Some(ident);
            }
        } else if let Some((lhs, _)) = trimmed.split_once('(') {
            let ident = lhs.trim();
            if is_valid_tla_ident(ident)
                && !matches!(
                    ident,
                    "EXTENDS"
                        | "CONSTANTS"
                        | "CONSTANT"
                        | "VARIABLES"
                        | "VARIABLE"
                        | "ASSUME"
                        | "THEOREM"
                        | "INSTANCE"
                )
            {
                return Some(ident);
            }
        }
        None
    }

    pub fn parse_tla_next_actions(tla_text: &str) -> BTreeSet<String> {
        let Ok(body) = extract_tla_module_body(tla_text, None) else {
            return BTreeSet::new();
        };
        let mut next_body = String::new();
        let mut in_next = false;
        let mut next_defs = 0usize;
        for line in body.lines() {
            let trimmed = line.trim();
            if !in_next {
                if !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && let Some((lhs, rest)) = line.split_once("==")
                    && lhs.trim() == "Next"
                {
                    next_defs += 1;
                    if next_defs > 1 {
                        let mut err_set = BTreeSet::new();
                        err_set.insert("<duplicate:Next>".to_string());
                        return err_set;
                    }
                    in_next = true;
                    next_body.push_str(rest);
                    next_body.push('\n');
                }
                continue;
            }
            if !trimmed.is_empty() && is_tla_top_level_def(line) {
                in_next = false;
                if let Some((lhs, _)) = line.split_once("==")
                    && lhs.trim() == "Next"
                {
                    let mut err_set = BTreeSet::new();
                    err_set.insert("<duplicate:Next>".to_string());
                    return err_set;
                }
                continue;
            }
            next_body.push_str(line);
            next_body.push('\n');
        }

        let mut actions = BTreeSet::new();
        for segment in next_body.split("\\/") {
            let mut s = segment.trim();
            if s.is_empty() {
                continue;
            }
            loop {
                let trimmed = s.trim();
                if let Some(inner) = trimmed.strip_prefix('(') {
                    s = inner;
                    continue;
                }
                if let Some(after_colon) = trimmed.split_once(':').map(|(_, rhs)| rhs)
                    && trimmed.starts_with("\\E ")
                {
                    s = after_colon;
                    continue;
                }
                s = trimmed;
                break;
            }
            let ident: String = s
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if is_valid_tla_ident(&ident)
                && ident != "TRUE"
                && ident != "FALSE"
                && ident != "BOOLEAN"
            {
                actions.insert(ident);
            } else {
                actions.insert(format!("<unrecognized:{s}>"));
            }
        }
        actions
    }

    /// Extract every expression-level identifier referenced in a TLA+ body (excluding strings,
    /// `\...` built-in operators like `\in` / `\leq`, record field selectors `.field` while
    /// preserving `..field`, and record field labels `[field |-> ...]` / `[field : Set]` while
    /// preserving function constructors `[i \in S |-> ...]` and compact conjunctions `TRUE/\x`!).
    fn extract_tla_expr_idents(body: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let bytes = body.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        while i < n {
            let b = bytes[i];
            if b == b'"' {
                i += 1;
                while i < n {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            // Recognize `/\` and `\/` BEFORE `\`-prefixed built-in operators so compact forms
            // like `TRUE/\nextId >= 3` never swallow `\nextId`!
            if i + 1 < n
                && ((b == b'/' && bytes[i + 1] == b'\\') || (b == b'\\' && bytes[i + 1] == b'/'))
            {
                i += 2;
                continue;
            }
            // Skip `\in`, `\leq`, `\geq`, `\E`, `\A`, `\cup`, `\cap`, etc.
            if b == b'\\'
                && i + 1 < n
                && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_')
            {
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                continue;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &body[start..i];
                let prev_non_ws_pos = body[..start]
                    .bytes()
                    .rposition(|c| !c.is_ascii_whitespace());
                let prev_non_ws = prev_non_ws_pos.map(|pos| bytes[pos]);
                let after_ws = body[i..].trim_start();
                let is_record_selector = prev_non_ws_pos.is_some_and(|pos| {
                    bytes[pos] == b'.' && !(pos > 0 && bytes[pos - 1] == b'.')
                });
                let is_record_label = matches!(prev_non_ws, Some(b'[' | b','))
                    && (after_ws.starts_with("|->") || after_ws.starts_with(':'));
                if !is_record_selector && !is_record_label {
                    out.insert(word.to_string());
                }
                continue;
            }
            let ch = body[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        out
    }

    /// Collect ALL genuinely declared top-level operators `(name, formal_params, body)` in
    /// `module_body`, requiring a complete declaration ending with `==` (either single-line
    /// `Op ==` / `Op(...) ==` or a valid multi-line `Op(\n param1, param2) ==`). Used to
    /// compute the exact transitive state-dependency fixpoint from declared `VARIABLES`!
    fn collect_tla_defined_operators_with_bodies(
        module_body: &str,
    ) -> Vec<(String, BTreeSet<String>, String)> {
        fn parse_valid_params(raw: &str) -> Option<BTreeSet<String>> {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            let mut params = BTreeSet::new();
            for p in trimmed.split(',') {
                let ident = p.trim();
                if !is_valid_tla_ident(ident) {
                    return None;
                }
                params.insert(ident.to_string());
            }
            Some(params)
        }

        let mut defs: Vec<(String, BTreeSet<String>, String)> = Vec::new();
        let mut current: Option<(String, BTreeSet<String>, String)> = None;
        let mut pending: Option<(String, String)> = None;

        for line in module_body.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((op, mut params_buf)) = pending.take()
                && !is_tla_top_level_def(line)
            {
                if let Some((lhs, rest)) = line.split_once("==") {
                    params_buf.push(' ');
                    params_buf.push_str(lhs);
                    if let Some(inner) = params_buf.trim().strip_suffix(')')
                        && let Some(params) = parse_valid_params(inner)
                    {
                        if let Some(prev_def) = current.take() {
                            defs.push(prev_def);
                        }
                        let mut b = String::new();
                        b.push_str(rest);
                        b.push('\n');
                        current = Some((op, params, b));
                    }
                    continue;
                }
                if !trimmed.contains(')') {
                    params_buf.push(' ');
                    params_buf.push_str(trimmed);
                    let still_param_like = params_buf.chars().all(|c| {
                        c.is_ascii_alphanumeric() || c == '_' || c == ',' || c.is_whitespace()
                    });
                    if still_param_like {
                        pending = Some((op, params_buf));
                    }
                    continue;
                }
            }
            if is_tla_top_level_def(line) {
                if let Some(prev_def) = current.take() {
                    defs.push(prev_def);
                }
                if !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && let Some((lhs, rest)) = trimmed.split_once("==")
                {
                    let lhs_trim = lhs.trim();
                    if let Some((ident_part, param_part)) = lhs_trim.split_once('(') {
                        let ident = ident_part.trim();
                        if is_valid_tla_ident(ident)
                            && !TLA_MODULE_DECL_KEYWORDS.contains(&ident)
                            && let Some(inner) = param_part.trim().strip_suffix(')')
                            && let Some(params) = parse_valid_params(inner)
                        {
                            let mut b = String::new();
                            b.push_str(rest);
                            b.push('\n');
                            current = Some((ident.to_string(), params, b));
                        }
                    } else if is_valid_tla_ident(lhs_trim)
                        && !TLA_MODULE_DECL_KEYWORDS.contains(&lhs_trim)
                    {
                        let mut b = String::new();
                        b.push_str(rest);
                        b.push('\n');
                        current = Some((lhs_trim.to_string(), BTreeSet::new(), b));
                    }
                }
                continue;
            }
            if !line.starts_with(' ')
                && !line.starts_with('\t')
                && let Some((lhs, rhs)) = trimmed.split_once('(')
            {
                let ident = lhs.trim();
                let rhs_param_like = rhs.chars().all(|c| {
                    c.is_ascii_alphanumeric() || c == '_' || c == ',' || c.is_whitespace()
                });
                if is_valid_tla_ident(ident)
                    && !TLA_MODULE_DECL_KEYWORDS.contains(&ident)
                    && !rhs.contains(')')
                    && rhs_param_like
                {
                    pending = Some((ident.to_string(), rhs.to_string()));
                    continue;
                }
            }
            if let Some((_, _, ref mut body_buf)) = current {
                body_buf.push_str(line);
                body_buf.push('\n');
            }
        }
        if let Some(last_def) = current.take() {
            defs.push(last_def);
        }
        defs
    }

    /// Extract the full definition body of a top-level TLA+ operator `<name> == ...` strictly
    /// inside the canonical module body (rejecting preamble/epilogue definitions, duplicate
    /// definitions, and trivial/constant bodies with ZERO transitive dependency on declared
    /// `VARIABLES`!).
    pub fn check_tla_nontrivial_def(tla_text: &str, name: &str) -> Result<(), String> {
        let module_body = extract_tla_module_body(tla_text, None)?;
        let mut body = String::new();
        let mut in_def = false;
        let mut count = 0usize;
        for line in module_body.lines() {
            let trimmed = line.trim();
            if !in_def {
                if !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && let Some((lhs, rest)) = line.split_once("==")
                    && lhs.trim() == name
                {
                    count += 1;
                    if count > 1 {
                        return Err(format!(
                            "duplicate TLA+ definition of `{name}` inside module body"
                        ));
                    }
                    in_def = true;
                    body.push_str(rest);
                    body.push('\n');
                }
                continue;
            }
            if !trimmed.is_empty() && is_tla_top_level_def(line) {
                in_def = false;
                if tla_top_level_def_name(line) == Some(name) {
                    return Err(format!(
                        "duplicate TLA+ definition of `{name}` inside module body"
                    ));
                }
                continue;
            }
            body.push_str(line);
            body.push('\n');
        }
        if count == 0 {
            return Err(format!("TLA+ operator `{name} ==` is not defined in module body"));
        }
        // Compute exact transitive state-dependency least fixpoint starting from declared
        // `VARIABLES`: a helper operator is state-dependent iff its body transitively references
        // at least one declared `VARIABLE` (excluding its own formal parameters!). This kills
        // constant-only helper references like `AtLeastOneValidRoot == PageIds = PageIds`!
        let compact: String = body.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut state_dependent = parse_tla_declared_variables(&module_body);
        let op_defs: Vec<(String, BTreeSet<String>, BTreeSet<String>)> =
            collect_tla_defined_operators_with_bodies(&module_body)
                .into_iter()
                .filter(|(op, _, _)| op != name)
                .map(|(op, params, op_body)| (op, params, extract_tla_expr_idents(&op_body)))
                .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (op, params, idents) in &op_defs {
                if state_dependent.contains(op) {
                    continue;
                }
                if idents
                    .iter()
                    .any(|id| !params.contains(id) && state_dependent.contains(id))
                {
                    state_dependent.insert(op.clone());
                    changed = true;
                }
            }
        }
        let body_idents = extract_tla_expr_idents(&body);
        if !body_idents.iter().any(|id| state_dependent.contains(id)) {
            return Err(format!(
                "TLA+ operator `{name}` has trivial/constant body with no transitive dependency on declared module VARIABLES: `{compact}`!"
            ));
        }
        Ok(())
    }

    pub fn sanitize_rust_code(src: &str) -> String {
        let bytes = src.as_bytes();
        let n = bytes.len();
        let mut out = String::with_capacity(n);
        let mut i = 0usize;

        while i < n {
            if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                i += 2;
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                if i < n {
                    out.push('\n');
                    i += 1;
                }
                continue;
            }
            if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                i += 2;
                let mut depth = 1usize;
                while i < n && depth > 0 {
                    if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                }
                out.push(' ');
                continue;
            }
            if (bytes[i] == b'r' && i + 1 < n && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#'))
                || ((bytes[i] == b'b' || bytes[i] == b'c')
                    && i + 2 < n
                    && bytes[i + 1] == b'r'
                    && (bytes[i + 2] == b'"' || bytes[i + 2] == b'#'))
            {
                let prev_is_ident = i > 0
                    && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                if !prev_is_ident {
                    let mut j = i + if bytes[i] == b'b' || bytes[i] == b'c' { 2 } else { 1 };
                    let mut hashes = 0usize;
                    while j < n && bytes[j] == b'#' {
                        hashes += 1;
                        j += 1;
                    }
                    if j < n && bytes[j] == b'"' {
                        j += 1;
                        out.push('"');
                        while j < n {
                            if bytes[j] == b'"' {
                                let mut h = 0usize;
                                while h < hashes
                                    && j + 1 + h < n
                                    && bytes[j + 1 + h] == b'#'
                                {
                                    h += 1;
                                }
                                if h == hashes {
                                    j += 1 + hashes;
                                    break;
                                }
                            }
                            if bytes[j] == b'\n' {
                                out.push('\n');
                            }
                            j += 1;
                        }
                        out.push('"');
                        i = j;
                        continue;
                    }
                }
            }
            if bytes[i] == b'"' {
                out.push('"');
                i += 1;
                while i < n {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
                out.push('"');
                continue;
            }
            if bytes[i] == b'\'' {
                if i + 2 < n && bytes[i + 1] == b'\\' {
                    if let Some(rel_end) = bytes[i + 2..n.min(i + 12)]
                        .iter()
                        .position(|&b| b == b'\'')
                    {
                        out.push_str("' '");
                        i += 2 + rel_end + 1;
                        continue;
                    }
                } else if i + 2 < n && bytes[i + 2] == b'\'' {
                    out.push_str("' '");
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i] as char);
            i += 1;
        }
        out
    }

    /// Strip Rust `// ...` and nested `/* ... */` comments while **preserving string & raw-string
    /// literals verbatim** (used to match actual Rust string-array constants like `readers: ["r1"]`
    /// without ever matching commented-out lines!).
    pub fn strip_rust_comments_keep_strings(src: &str) -> String {
        let bytes = src.as_bytes();
        let n = bytes.len();
        let mut out = String::with_capacity(n);
        let mut i = 0usize;

        while i < n {
            if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                i += 2;
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                if i < n {
                    out.push('\n');
                    i += 1;
                }
                continue;
            }
            if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                i += 2;
                let mut depth = 1usize;
                while i < n && depth > 0 {
                    if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                }
                out.push(' ');
                continue;
            }
            // Raw string literal: `r#"..."#`, `br#"..."#`, `cr#"..."#` (at identifier boundary):
            let prev_is_ident =
                i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !prev_is_ident
                && ((bytes[i] == b'r'
                    && i + 1 < n
                    && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#'))
                    || ((bytes[i] == b'b' || bytes[i] == b'c')
                        && i + 2 < n
                        && bytes[i + 1] == b'r'
                        && (bytes[i + 2] == b'"' || bytes[i + 2] == b'#')))
            {
                let start = i;
                let r_pos = if bytes[i] == b'r' { i } else { i + 1 };
                let mut j = r_pos + 1;
                let mut hashes = 0usize;
                while j < n && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < n && bytes[j] == b'"' {
                    j += 1;
                    while j < n {
                        if bytes[j] == b'"'
                            && j + 1 + hashes <= n
                            && bytes[j + 1..j + 1 + hashes].iter().all(|&b| b == b'#')
                        {
                            j += 1 + hashes;
                            break;
                        }
                        j += 1;
                    }
                    out.push_str(&src[start..j]);
                    i = j;
                    continue;
                }
            }
            // Regular / byte / c string literal: `"..."`, `b"..."`, `c"..."`:
            if bytes[i] == b'"'
                || (!prev_is_ident
                    && (bytes[i] == b'b' || bytes[i] == b'c')
                    && i + 1 < n
                    && bytes[i + 1] == b'"')
            {
                let start = i;
                if bytes[i] != b'"' {
                    i += 1;
                }
                i += 1;
                while i < n {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                out.push_str(&src[start..i]);
                continue;
            }
            // Character / byte literal: `'...'`, `b'...'` (prevents `'"'` from opening a string):
            if bytes[i] == b'\''
                || (!prev_is_ident && bytes[i] == b'b' && i + 1 < n && bytes[i + 1] == b'\'')
            {
                let start = i;
                let q = if bytes[i] == b'\'' { i } else { i + 1 };
                if q + 2 < n && bytes[q + 1] == b'\\' {
                    if let Some(rel_end) = bytes[q + 2..n.min(q + 12)]
                        .iter()
                        .position(|&b| b == b'\'')
                    {
                        let end = q + 2 + rel_end + 1;
                        out.push_str(&src[start..end]);
                        i = end;
                        continue;
                    }
                } else if q + 1 < n
                    && let Some(ch) = src[q + 1..].chars().next()
                {
                    let end_quote = q + 1 + ch.len_utf8();
                    if end_quote < n && bytes[end_quote] == b'\'' {
                        out.push_str(&src[start..=end_quote]);
                        i = end_quote + 1;
                        continue;
                    }
                }
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    pub fn compact_rust_tokens(src: &str) -> String {
        let mut collapsed = String::with_capacity(src.len());
        let mut prev_ws = false;
        for ch in src.chars() {
            if ch.is_whitespace() {
                if !prev_ws && !collapsed.is_empty() {
                    collapsed.push(' ');
                    prev_ws = true;
                }
            } else {
                collapsed.push(ch);
                prev_ws = false;
            }
        }
        let mut out = String::with_capacity(collapsed.len());
        let chars: Vec<char> = collapsed.chars().collect();
        let n = chars.len();
        for i in 0..n {
            if chars[i] == ' ' {
                let prev = if i > 0 { Some(chars[i - 1]) } else { None };
                let next = if i + 1 < n { Some(chars[i + 1]) } else { None };
                let tight_left = matches!(prev, Some('.' | '(' | '[' | ':' | '#'));
                let tight_right =
                    matches!(next, Some('.' | '(' | ')' | '[' | ']' | ':' | ';' | ','));
                if tight_left || tight_right {
                    continue;
                }
            }
            out.push(chars[i]);
        }
        out
    }

    pub fn find_unsafe_keyword_tokens(src: &str) -> Vec<usize> {
        let sanitized = sanitize_rust_code(src);
        let mut hits = Vec::new();
        for (line_idx, line) in sanitized.lines().enumerate() {
            let bytes = line.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                    let start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    if &line[start..i] == "unsafe" {
                        hits.push(line_idx + 1);
                    }
                } else {
                    i += 1;
                }
            }
        }
        hits
    }

    pub fn extract_fn_body(
        sanitized_src: &str,
        fn_sig_marker: &str,
        file_label: &str,
    ) -> Result<String, String> {
        let compacted_src = compact_rust_tokens(sanitized_src);
        let compacted_marker = compact_rust_tokens(fn_sig_marker);
        let matches: Vec<usize> = compacted_src
            .match_indices(&compacted_marker)
            .map(|(idx, _)| idx)
            .collect();
        if matches.len() != 1 {
            return Err(format!(
                "PROTOCOL ANCHOR DRIFT in {file_label}: expected 1 occurrence of `{fn_sig_marker}`, found {}",
                matches.len()
            ));
        }
        let sig_start = matches[0];
        let rest = &compacted_src[sig_start..];
        let search_from = if compacted_marker.contains("fn ") {
            if let Some(paren_open) = rest.find('(') {
                let mut p_depth = 0usize;
                let mut after_params = paren_open;
                for (rel_i, ch) in rest[paren_open..].char_indices() {
                    match ch {
                        '(' => p_depth += 1,
                        ')' => {
                            p_depth -= 1;
                            if p_depth == 0 {
                                after_params = paren_open + rel_i + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                after_params
            } else {
                0
            }
        } else {
            0
        };
        let open_rel = rest[search_from..]
            .find('{')
            .map(|o| search_from + o)
            .ok_or_else(|| format!("no opening brace for `{fn_sig_marker}` in {file_label}"))?;
        let body_start = sig_start + open_rel;
        let mut depth = 0usize;
        for (rel_idx, ch) in compacted_src[body_start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(compacted_src[body_start..=body_start + rel_idx].to_string());
                    }
                }
                _ => {}
            }
        }
        Err(format!(
            "unbalanced braces while extracting `{fn_sig_marker}` in {file_label}"
        ))
    }

    pub fn find_anchor(body: &str, needle: &str, protocol: &str) -> Result<usize, String> {
        let norm_needle = compact_rust_tokens(needle);
        body.find(&norm_needle)
            .ok_or_else(|| format!("PROTOCOL ANCHOR MISSING in {protocol}: `{needle}`"))
    }

    pub fn find_nth_anchor(
        body: &str,
        needle: &str,
        nth: usize,
        protocol: &str,
    ) -> Result<usize, String> {
        let norm_needle = compact_rust_tokens(needle);
        body.match_indices(&norm_needle)
            .nth(nth)
            .map(|(i, _)| i)
            .ok_or_else(|| {
                format!("PROTOCOL ANCHOR MISSING in {protocol}: occurrence #{nth} of `{needle}`")
            })
    }

    pub fn check_ordered(
        body: &str,
        first: &str,
        second: &str,
        protocol: &str,
    ) -> Result<(), String> {
        let p1 = find_anchor(body, first, protocol)?;
        let p2 = find_anchor(body, second, protocol)?;
        if p1 < p2 {
            Ok(())
        } else {
            Err(format!(
                "PROTOCOL ORDERING VIOLATION in {protocol}: `{first}` ({p1}) must precede `{second}` ({p2})"
            ))
        }
    }

    /// Every anchor of `steps` occurs in `body`, each one after the previous.
    pub fn check_sequence(body: &str, steps: &[&str], protocol: &str) -> Result<(), String> {
        let mut from = 0usize;
        for step in steps {
            let needle = compact_rust_tokens(step);
            let at = body[from..].find(&needle).ok_or_else(|| {
                format!("PROTOCOL ANCHOR MISSING in {protocol}: `{step}`, in the order {steps:?}")
            })?;
            from += at + needle.len();
        }
        Ok(())
    }

    /// `CodeSlab` publishes `.cidx` and in-memory records only over synced data, publishes a bulk
    /// load in every shard at once, keeps only the `.cidx` it saved or loaded itself, and once the
    /// data file is in doubt refuses to write it and to open it again. Recovery cuts any corrupt
    /// tail past a valid `.cidx`, all names of a data file share one `.cidx`, and a scrub reads the
    /// file that is locked (`CodeSlabCrashRecovery.tla`).
    pub fn check_code_slab_durability(
        code_src_raw: &str,
        taint_src_raw: &str,
    ) -> Result<(), String> {
        let src = sanitize_rust_code(code_src_raw);
        let body = |marker: &str| extract_fn_body(&src, marker, "src/code_slab.rs");
        let check = |marker: &str, steps: &[&str]| check_sequence(&body(marker)?, steps, marker);

        // The clean and the dirty path both sync, so each half is checked on its own.
        let sync = body("pub fn sync_and_save_index(")?;
        let proto = "CodeSlab::sync_and_save_index";
        let marker = compact_rust_tokens("ws.dirty_since_index_save = true;");
        let Some((clean, dirty)) = sync.split_once(&marker) else {
            return Err(format!("{proto} never marks the writer dirty"));
        };
        check_sequence(
            clean,
            &[
                "ws.ensure_untainted()?",
                "!ws.dirty_since_index_save && self.index_is_current(&ws)?",
                "!ws.data_synced_since_open",
                "self.run_step(&mut ws, WriteState::sync_data).map_err(os_error)?",
                "sync_parent_dir(&self.index_path)",
                "ws.data_synced_since_open = true",
                "return Ok(())",
            ],
            &format!("{proto} (clean path)"),
        )?;
        check_sequence(
            dirty,
            &[
                "self.run_step(&mut ws, WriteState::trim_to_write_offset)?",
                "self.run_step(&mut ws, WriteState::sync_data).map_err(os_error)?",
                "ws.data_synced_since_open = true",
                "save_index_file_sharded(",
                "ws.expected_cidx = Some(saved)",
                "ws.dirty_since_index_save = false;",
            ],
            &format!("{proto} (dirty path)"),
        )?;
        let cleared = compact_rust_tokens("ws.dirty_since_index_save = false");
        if sync.matches(&cleared).count() != 1 {
            return Err(format!("{proto} must clear the dirty flag exactly once"));
        }

        // Which `.cidx` the clean path accepts.
        check(
            "fn index_is_current(",
            &[
                "let Some(expected) = &ws.expected_cidx else",
                "ws.file.len()",
                "ws.write_offset",
                "validate_cidx_binding(",
                "expected",
            ],
        )?;
        check(
            "fn validate_cidx_binding(",
            &[
                "symlink_metadata(index_path)",
                "m.is_file()",
                "file.read_exact(&mut hdr)",
                "SeekFrom::End(",
                "file.read_exact(&mut trailer)",
                "CidxIdentity::new(u32::from_le_bytes(trailer), &meta) == *expected",
                "&& validate_index_header_bytes(",
            ],
        )?;
        check(
            "fn new(crc32c: u32",
            &["crc32c", "file_len: meta.len()", "(meta.dev(), meta.ino())"],
        )?;
        check(
            "fn try_load_index_file_sharded(",
            &["stored_crc != crc", "CidxIdentity::new(crc, &meta)"],
        )?;
        check(
            "fn save_index_file_sharded(",
            &[
                "m.is_dir()",
                "return Err(index_path_is_directory())",
                ".sync_all()",
                "CidxIdentity::new(crc, &tmp_file.metadata()",
                "std::fs::rename(",
                "sync_parent_dir(index_path)",
                "Ok(saved)",
            ],
        )?;

        // Every way the data file can come into doubt, and what follows from it.
        check(
            "fn ensure_untainted(",
            &["if self.data_tainted", "DbError::WriterTainted"],
        )?;
        check(
            "fn sync_data(",
            &[
                "self.file.sync_all()",
                "if synced.is_err()",
                "self.data_tainted = true",
            ],
        )?;
        check(
            "fn trim_to_write_offset(",
            &[
                "len < self.write_offset",
                "self.data_tainted = true",
                "self.file.set_len(self.write_offset)",
                "self.file.sync_all()",
                "self.data_tainted = true",
            ],
        )?;
        check(
            "fn roll_back_append(",
            &["self.trim_to_write_offset()", "self.data_tainted = true"],
        )?;
        check(
            "fn append(&mut self",
            &[
                "self.write_offset.checked_add(",
                "self.dirty_since_index_save = true",
                "self.trim_to_write_offset()?",
                "self.file.write_all(records)",
                "self.roll_back_append()",
                "self.write_offset = end",
            ],
        )?;
        check(
            "fn run_step<",
            &["step(ws)", "if ws.data_tainted", "self.mark_tainted(ws)"],
        )?;
        check(
            "fn mark_tainted(",
            &[
                "ws.data_tainted = true",
                "self.data_tainted.swap(true, Ordering::Release)",
                "taint::mark(&self.data_path)",
            ],
        )?;
        check(
            "fn refuse_if_tainted(",
            &[
                "self.data_tainted.load(Ordering::Acquire)",
                "DbError::WriterTainted",
            ],
        )?;
        check(
            "fn drop(&mut self) { if self.armed",
            &["self.slab.run_step(self.ws, WriteState::roll_back_append)"],
        )?;
        check(
            "pub fn scrub_all(",
            &[
                "self.read_file.metadata()",
                "actual_len < expected_len && !self.read_only",
                "self.mark_tainted(&mut ws)",
                "return Err(",
                "FileAtReader { file: &self.read_file, pos: 0, }",
                "validate_data_header(&mut br)?",
            ],
        )?;
        check(
            "fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize>",
            &["self.file.read_at(buf, self.pos)?", "self.pos += n as u64"],
        )?;
        for marker in ["pub fn put(", "pub fn put_batch("] {
            check(
                marker,
                &[
                    "self.refuse_if_tainted()?",
                    ".contains_key(",
                    "ws.ensure_untainted()?",
                    "self.run_step(&mut ws, |ws| ws.append(",
                    ".insert(",
                ],
            )
            .or_else(|e| {
                // `put_batch` takes the writer lock before it looks anything up.
                check(
                    marker,
                    &[
                        "self.refuse_if_tainted()?",
                        "ws.ensure_untainted()?",
                        ".contains_key(",
                        "self.run_step(&mut ws, |ws| ws.append(",
                        "self.index_write_guards(touched_mask)",
                        ".insert(",
                    ],
                )
                .map_err(|_| e)
            })?;
        }

        // A bulk load is synced first and then indexed in all its shards at once.
        let load = body("pub fn bulk_load<")?;
        check_sequence(
            &load,
            &[
                "ws.ensure_untainted()?",
                "ws.dirty_since_index_save = true",
                "self.run_step(&mut ws, WriteState::trim_to_write_offset)?",
                "BulkLoadRollback {",
                "for item in iter",
                "bw.flush()",
                "self.run_step(rollback.ws, WriteState::sync_data).map_err(os_error)?",
                "rollback.ws.write_offset = cur_off",
                "rollback.armed = false",
                "self.index_write_guards(touched_mask)",
                "shard.extend(new)",
                "self.puts.fetch_add(",
                "self.dedup_skips.fetch_add(",
                "drop(guards)",
                "save_index_file_sharded(",
                "ws.expected_cidx = Some(saved)",
                "ws.dirty_since_index_save = false",
            ],
            "CodeSlab::bulk_load",
        )?;
        if load.contains(".write()") {
            return Err("CodeSlab::bulk_load locks a shard outside index_write_guards".into());
        }
        check(
            "fn index_write_guards(",
            &[
                "std::array::from_fn(|s|",
                "touched & (1u16 << s) != 0",
                "self.index[s].write()",
            ],
        )?;

        // The record of a failure, from the sync that failed to the open it refuses.
        let open = body("pub fn open_or_create(")?;
        check_sequence(
            &open,
            &[
                "lock_exclusive(&file)",
                "let data_path = taint::resolve(path)?",
                "taint::ensure_unmarked(&data_path)?",
                "let index_path = Self::index_path_for(&data_path)",
                ".metadata()",
                "sync_opened_data(&file, &data_path)?",
                "sync_parent_dir(&data_path)",
                "scan_and_recover_data_file_sharded(",
                "sync_opened_data(&file, &data_path)?",
                "save_index_file_sharded(",
            ],
            "CodeSlab::open_or_create",
        )?;
        if open.contains("sync_all()") {
            return Err("CodeSlab::open_or_create must record a failed data sync".into());
        }
        check(
            "pub fn open_read_only(",
            &[
                "lock_shared(&file)",
                "let data_path = taint::resolve(path)?",
                "taint::ensure_unmarked(&data_path)?",
                "let index_path = Self::index_path_for(&data_path)",
                ".metadata()",
            ],
        )?;
        check(
            "fn sync_opened_data(",
            &["file.sync_all()", "taint::mark(data_path)", "os_error(e)"],
        )?;
        check(
            "pub fn acknowledge_writeback_recovery(",
            &["lock_exclusive(file)", "taint::clear(&data_path)"],
        )?;
        // Dropping cached pages is a hint, so opening must not depend on it. What follows a corrupt
        // record matters only without a watermark, and then it can only refuse the file.
        check(
            "fn scan_and_recover_data_file_sharded(",
            &[
                "let _ = rustix::fs::fadvise(",
                "scan_records(",
                "min_committed_end.is_some_and(|committed| offset >= committed)",
                "if let Some(corrupt_rec_len) = corrupt_stop && !past_watermark",
                "check_subsequent_records(",
                "ResyncOutcome::FoundIntactRecord => { return Err(",
                "ResyncOutcome::Inconclusive => { return Err(",
            ],
        )?;

        let taint = sanitize_rust_code(taint_src_raw);
        for (marker, steps) in [
            (
                "fn mark(",
                &[
                    "MARKED",
                    ".insert(data_path.to_path_buf())",
                    "OpenOptions::new()",
                    "file.sync_all()",
                    "e.kind() != ErrorKind::AlreadyExists",
                    "report_marker_error(&marker, &e)",
                    "sync_parent_dir(&marker)",
                    "report_marker_error(&marker, &e)",
                ][..],
            ),
            (
                "fn report_marker_error(",
                &[
                    "TAINT_MARKER_WRITE_ERRORS.fetch_add(1",
                    "writeln!(std::io::stderr()",
                ],
            ),
            (
                "fn ensure_unmarked(",
                &[
                    ".contains(data_path)",
                    "return Err(DbError::WriterTainted)",
                    "symlink_metadata(marker_path(data_path))",
                    "Ok(_) => Err(DbError::WriterTainted)",
                    "Err(e) => Err(os_error(e))",
                ],
            ),
            (
                "fn clear(",
                &[
                    "std::fs::remove_file(&marker)",
                    "sync_parent_dir(&marker)",
                    ".remove(data_path)",
                ],
            ),
        ] {
            check_sequence(
                &extract_fn_body(&taint, marker, "src/code_slab/taint.rs")?,
                steps,
                &format!("taint::{marker}"),
            )?;
        }
        Ok(())
    }

    /// `EthrexStateStore` makes bytecode durable before the state that refers to it, and reports a
    /// slab it cannot flush after shutting the database down.
    pub fn check_code_slab_store_flush(adapter_src_raw: &str) -> Result<(), String> {
        let src = sanitize_rust_code(adapter_src_raw);
        for (marker, steps) in [
            (
                "pub fn checkpoint_through(",
                &[
                    "self.flush_code_slab()?;",
                    "self.db.checkpoint_through(block_hash)",
                ][..],
            ),
            (
                "pub fn shutdown(",
                &[
                    "let code_res = self.flush_code_slab();",
                    "let db_res = self.db.shutdown();",
                    "db_res.and(code_res)",
                ],
            ),
            (
                "pub fn flush_code_slab(",
                &["self.code_slab.load()", "slab.sync_and_save_index()?"],
            ),
        ] {
            check_sequence(
                &extract_fn_body(&src, marker, "src/ethrex_adapter.rs")?,
                steps,
                &format!("EthrexStateStore::{marker}"),
            )?;
        }
        Ok(())
    }

    /// Proofs are built only on a format with anchors, only when those anchors commit to the
    /// snapshot's state root, only from decoded anchors whose paths were validated, and returned
    /// only once they lead from their root to the value reported with them.
    pub fn check_proof_anchor_guards(
        db_src_raw: &str,
        proofs_src_raw: &str,
        merkle_src_raw: &str,
    ) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let proofs_src = sanitize_rust_code(proofs_src_raw);
        let merkle_src = sanitize_rust_code(merkle_src_raw);
        let check_db = |marker: &str, steps: &[&str]| {
            check_sequence(
                &extract_fn_body(&db_src, marker, "src/db.rs")?,
                steps,
                marker,
            )
        };
        check_db(
            "fn upper_state_trie_v2(",
            &[
                "if self.format_major < FORMAT_MAJOR_V2",
                "return Err(PageError::UnsupportedVersion",
                "let key = self.upper_trie_key()",
                "self.upper_proofs.get(key, at_tip)",
                "let level3 = self.state_level3_anchors_v2()?",
                "UpperStateTrie::new(level3)?",
                "if upper.root_hash() != self.state_root()",
                "return Err(DiffError::StateRootMismatch",
                "Some(key) => self.upper_proofs.insert(key, at_tip, upper)",
                "None => upper",
            ],
        )?;
        check_db(
            "pub fn get_proof_v2(",
            &[
                "let upper = self.upper_state_trie_v2()?;",
                "self.prove_v2(&upper, account, slots)",
            ],
        )?;
        check_sequence(
            &extract_fn_body(&proofs_src, "fn new(", "src/db/proofs.rs")?,
            &["snapshot.upper_state_trie_v2()?"],
            "PreparedProofsV2::new",
        )?;
        check_sequence(
            &extract_fn_body(&proofs_src, "pub fn prove_account(", "src/db/proofs.rs")?,
            &["self.snapshot.prove_v2(&self.upper, account, slots)"],
            "PreparedProofsV2::prove_account",
        )?;
        for (marker, decode) in [
            ("fn decode_state_anchor(", "SubtreeSummary::decode("),
            (
                "fn decode_storage_anchor(",
                "SubtreeSummary::decode_storage(",
            ),
        ] {
            check_db(marker, &[decode, "anchor.validate_for_anchor(", "Ok("])?;
            let uses = compact_rust_tokens(&db_src)
                .matches(&compact_rust_tokens(decode))
                .count();
            if uses != 1 {
                return Err(format!(
                    "src/db.rs calls `{decode}` {uses} times; anchors must go through `{marker}`"
                ));
            }
        }

        // The account proof is checked before anything is read under the row's storage root.
        check_db(
            "fn prove_v2(",
            &[
                "self.account_proof_v2(upper, account)?",
                "self.account_row_with_loc(account)?",
                "let path = NibblePath::from_account(account)",
                "let stored = acct_row.map(|r| r.account.encode_rlp_stack(&mut rlp))",
                "account_proof.check(self.state_root(), &path, stored)",
                "ProofFault::Root(actual) => DbError::from(DiffError::StateRootMismatch",
                "})?;",
                "self.storage_proofs_v2(",
            ],
        )?;
        check_db(
            "fn checked_storage_proof(",
            &[
                "row.account.storage_root",
                "proof.check(",
                "&NibblePath::from_h256(&slot.0)",
                "(!value.is_zero()).then(|| rlp_encode_u256_stack(&value, &mut rlp))",
                "ProofFault::Root(actual) => DbError::from(DiffError::StorageRootMismatch",
                "})?;",
                "Ok(StorageProofV2 { slot, value, proof })",
            ],
        )?;
        for marker in ["fn storage_proofs_v2(", "fn split_storage_proofs_v2("] {
            check_db(marker, &["checked_storage_proof("])?;
        }
        // One is the checked constructor, the other answers for an empty storage trie.
        let literals = compact_rust_tokens(&db_src)
            .matches("StorageProofV2 {")
            .count();
        if literals != 2 {
            return Err(format!(
                "src/db.rs builds StorageProofV2 in {literals} places; storage proofs must come \
                 from checked_storage_proof"
            ));
        }
        check_sequence(
            &extract_fn_body(&merkle_src, "pub(crate) fn check(", "src/merkle_v2.rs")?,
            &[
                "walk_mpt_proof(root, target,",
                "if walk.nodes_used != nodes.len()",
                "return Err(ProofFault::Inconsistent(",
                "if walk.value != expected",
                "return Err(ProofFault::Inconsistent(",
                "Ok(self.into_rlps())",
            ],
            "UncheckedProof::check",
        )?;
        check_sequence(
            &extract_fn_body(&merkle_src, "fn walk_mpt_proof<", "src/merkle_v2.rs")?,
            &[
                "hash.unwrap_or_else(|| keccak256(raw))",
                "if actual != expected_hash",
                "return Err(ProofError::HashMismatch",
            ],
            "walk_mpt_proof",
        )?;
        // A node's hash is always computed from its own bytes, and unchecked nodes stay in the
        // module.
        let merkle = compact_rust_tokens(&merkle_src);
        // The batch hashes the nodes themselves and hands the hashes out in the same order.
        let batch = "fn batch(rlps: Vec<Vec<u8>>) -> impl Iterator<Item = Self> { \
            let hashed: Vec<&[u8]> = rlps .iter() .map(Vec::as_slice) \
            .filter(|rlp| rlp.len() >= 32) .collect(); \
            let mut hashes = vec![H256::ZERO; hashed.len()]; \
            keccak256_batch(&hashed, &mut hashes); \
            let mut hashes = hashes.into_iter(); \
            rlps.into_iter().map(move |rlp| { \
            let hash = (rlp.len() >= 32).then(|| hashes.next()).flatten(); \
            match hash { \
            Some(hash) => Self { node_ref: MptChildRef::Hash(hash), rlp, }, \
            None => Self::new(rlp), } }) }";
        for anchor in [
            "impl EncodedNode { fn new(rlp: Vec<u8>) -> Self { Self { node_ref: MptChildRef::from_node_rlp(&rlp), rlp, } }",
            batch,
            "pub(crate) struct UncheckedProof(Vec<EncodedNode>);",
        ] {
            if !merkle.contains(&compact_rust_tokens(anchor)) {
                return Err(format!("src/merkle_v2.rs: `{anchor}` changed"));
            }
        }
        // The struct itself is the one place that spells out its fields.
        if merkle.contains(&compact_rust_tokens("pub(crate) fn into_rlps("))
            || merkle.matches("EncodedNode { rlp").count() != 1
            || merkle.contains("EncodedNode { node_ref")
        {
            return Err("src/merkle_v2.rs lets unchecked proof nodes out".into());
        }
        Ok(())
    }

    /// Rows only reach the proof builder in strictly ascending key order. It walks runs of equal
    /// nibbles, which overrun a branch or never end for any other rows. The scans that read them
    /// check the order across pages, which decoding a page cannot.
    pub fn check_proof_row_order(db_src_raw: &str, merkle_src_raw: &str) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let merkle_src = sanitize_rust_code(merkle_src_raw);
        let leaves = "impl<'a, V: AsRef<[u8]>> ProofLeaves<'a, V> {";
        check_sequence(
            &extract_fn_body(&merkle_src, leaves, "src/merkle_v2.rs")?,
            &[
                "pub(crate) fn new(entries: &'a [(NibblePath, V)]) -> Result<Self, CodecError> { \
                 if !strictly_ascending(entries) { return Err(CodecError::MalformedRlp(",
                "precompute_flat_leaf_refs_simd(entries)",
                "Ok(Self { entries, refs })",
            ],
            "ProofLeaves::new",
        )?;
        check_sequence(
            &extract_fn_body(&merkle_src, "fn strictly_ascending<", "src/merkle_v2.rs")?,
            &["rows.windows(2).all(|pair| pair[0].0 < pair[1].0)"],
            "strictly_ascending",
        )?;
        // Nothing else puts one together, and its rows stay private to the module.
        let merkle = compact_rust_tokens(&merkle_src);
        let fields = "pub(crate) struct ProofLeaves<'a, V> { entries: &'a [(NibblePath, V)], \
                      refs: Vec<MptChildRef>, }";
        if merkle.matches("{ entries, refs }").count() != 1
            || merkle.contains("ProofLeaves {")
            || !merkle.contains(&compact_rust_tokens(fields))
        {
            return Err("src/merkle_v2.rs builds ProofLeaves without checking its rows".into());
        }

        let check_db = |marker: &str, steps: &[&str]| {
            check_sequence(
                &extract_fn_body(&db_src, marker, "src/db.rs")?,
                steps,
                marker,
            )
        };
        let in_order = "if !comes_after(&mut last_key, key) { \
                        decode_err = Some(ROWS_OUT_OF_ORDER.into()); return; }";
        check_db(
            "fn scan_durable_storage_prefix(",
            &[
                in_order,
                "if key.tag != KeyTag::FlatStorage",
                "base.push(",
                "Some(e) => Err(e)",
            ],
        )?;
        check_db(
            "fn scan_state_bucket_sorted_v2(",
            &[
                in_order,
                "base.push(",
                "if let Some(e) = decode_err { return Err(e); }",
            ],
        )?;
        check_db(
            "fn comes_after<",
            &["is_none_or(|last| *last < key)", "*last = Some(key)"],
        )
    }

    /// A cached upper state trie is only served for the exact snapshot it was built from, private
    /// branches never share one, and the cache is bounded and emptied when its keys die.
    pub fn check_upper_proof_cache(db_src_raw: &str, cache_src_raw: &str) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let cache_src = sanitize_rust_code(cache_src_raw);
        let label = "src/db/upper_cache.rs";
        let check_cache = |marker: &str, steps: &[&str]| {
            check_sequence(&extract_fn_body(&cache_src, marker, label)?, steps, marker)
        };
        check_cache(
            "fn upper_trie_key(",
            &[
                "let incarnation = self.incarnation()",
                "if self.overlay_end > 0 && incarnation == 0 { return None; }",
                "state_root: self.state_root()",
                "physical_root: self.published.disk.physical_root",
                "disk_generation: self.published.disk.generation",
                "overlay_end: self.overlay_end",
                "incarnation,",
            ],
        )?;
        check_cache("fn get(", &["&& tip.key == *key", "self.get_recent("])?;
        check_cache("fn get_recent(", &["|entry| entry.key == *key"])?;
        check_cache(
            "fn insert(",
            &[
                "let mut recent = self.lock_recent()",
                "&& tip.key == key",
                "self.get_recent(&mut recent, &key, at_tip)",
                "(recent.len() > Self::RECENT).then(|| recent.pop_back())",
            ],
        )?;
        let cache = compact_rust_tokens(&cache_src);
        for anchor in [
            "#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub(super) struct UpperTrieKey { \
             state_root: H256, physical_root: PageRef, disk_generation: u64, overlay_end: usize, \
             incarnation: u64, }",
            "const RECENT: usize = 8;",
        ] {
            if !cache.contains(&compact_rust_tokens(anchor)) {
                return Err(format!("{label}: `{anchor}` changed"));
            }
        }

        let check_db = |marker: &str, steps: &[&str]| {
            check_sequence(
                &extract_fn_body(&db_src, marker, "src/db.rs")?,
                steps,
                marker,
            )
        };
        // Levels a commit left behind stand in for hashing only at the tip they belong to.
        check_db(
            "fn upper_state_trie_v2(",
            &[
                "key.is_some()",
                "&& at_tip",
                "&& tip.block == self.block()",
                "&& tip.physical_root == self.published.disk.physical_root",
                "&& tip.upper.root == self.state_root()",
            ],
        )?;
        for marker in [
            "pub fn rollback(",
            "pub fn rollback_to_block(",
            "pub fn rollback_if_head(",
        ] {
            check_db(
                marker,
                &["self.inner.ring.rollback(", "self.inner.upper_proofs.clear_tip()"],
            )?;
        }
        // `commit_block` publishes no anchors, so there is no trie above its tip.
        check_db(
            "fn commit_block_inner(",
            &[".append_overlay(", "self.inner.upper_proofs.clear_tip()"],
        )?;
        check_db(
            "fn run_durable_checkpoint_locked(",
            &["self.ring.rebase_after_checkpoint(", "self.upper_proofs.clear()"],
        )?;
        check_db(
            "fn run_delta_run_checkpoint_locked(",
            &[
                "self.ring.compact_durable_run(",
                "self.upper_proofs.clear()",
            ],
        )?;
        check_db("pub fn clear_cache(", &["self.inner.upper_proofs.clear()"])?;
        check_sequence(
            &compact_rust_tokens(&db_src),
            &["self.ring.replace_disk_version(", "self.upper_proofs.clear()"],
            "compaction",
        )
    }

    /// Verify `#[test] fn <name>()` exists, has NO `#[ignore]`, NO `#[cfg(...)]`, and NO
    /// `#[cfg_attr(...)]` conditional disabling attributes, and has a non-empty body containing
    /// `required_body_tokens`.
    pub fn check_active_unignored_test(
        raw_rust: &str,
        fn_name: &str,
        required_body_tokens: &[&str],
        file_label: &str,
    ) -> Result<(), String> {
        let sanitized = sanitize_rust_code(raw_rust);
        let compacted = compact_rust_tokens(&sanitized);
        let fn_marker = format!("fn {fn_name}()");
        let idx = compacted
            .find(&fn_marker)
            .ok_or_else(|| format!("missing `{fn_marker}` in {file_label}"))?;

        let prefix = compacted[..idx].trim_end();
        let attr_start = prefix.rfind(['}', ';']).map_or(0, |p| p + 1);
        let attr_region = &prefix[attr_start..];
        if !attr_region.contains("#[test]") {
            return Err(format!("`{fn_marker}` in {file_label} is missing `#[test]`"));
        }
        if attr_region.contains("#[ignore")
            || attr_region.contains("#[cfg(")
            || attr_region.contains("#[cfg_attr(")
        {
            return Err(format!(
                "`{fn_marker}` in {file_label} MUST NOT carry `#[ignore]`, `#[cfg(...)]`, or `#[cfg_attr(...)]`!"
            ));
        }

        let body = extract_fn_body(&sanitized, &fn_marker, file_label)?;
        if body.len() <= 2 {
            return Err(format!("`{fn_marker}` in {file_label} has empty test body!"));
        }
        for tok in required_body_tokens {
            find_anchor(&body, tok, &format!("{file_label}::{fn_name}"))?;
        }
        Ok(())
    }

    // ---- Shared production protocol checks (used by BOTH Drift Guard & Planted-Bug Kills!) ----

    pub fn check_checkpoint_two_barrier_and_taint(db_src_raw: &str) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let body = extract_fn_body(&db_src, "fn run_durable_checkpoint_locked(", "src/db.rs")?;
        let proto = "Database::run_durable_checkpoint_locked";

        let write_ord = find_anchor(&body, "self.store.write_pages(&writes)", proto)?;
        let sync_b1 = find_nth_anchor(&body, "self.store.sync_data()", 0, proto)?;
        let encode_root = find_anchor(&body, "root_page.encode_with_major(", proto)?;
        let write_alt = find_anchor(&body, "id: root_slot", proto)?;
        let sync_b2 = find_nth_anchor(&body, "self.store.sync_data()", 1, proto)?;
        if !(write_ord < sync_b1
            && sync_b1 < encode_root
            && encode_root < write_alt
            && write_alt < sync_b2)
        {
            return Err(format!(
                "2-barrier double-root order broken in {proto}: ({write_ord}, {sync_b1}, {encode_root}, {write_alt}, {sync_b2})"
            ));
        }

        let taint_w = find_nth_anchor(&body, "ckpt.tainted = true", 0, proto)?;
        let taint_s = find_nth_anchor(&body, "ckpt.tainted = true", 1, proto)?;
        if !(write_alt < taint_w && taint_w < sync_b2 && sync_b2 < taint_s) {
            return Err(format!(
                "ckpt.tainted fail-closed guard missing or misordered in {proto}"
            ));
        }
        Ok(())
    }

    pub fn check_reorg_parent_linkage_and_rollback_floor(
        db_src_raw: &str,
        ring_src_raw: &str,
    ) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let ring_src = sanitize_rust_code(ring_src_raw);

        let commit_body = extract_fn_body(&db_src, "fn commit_flat_v2_inner(", "src/db.rs")?;
        check_ordered(
            &commit_body,
            "if head != update.parent",
            "DbError::ParentMismatch",
            "Database::commit_flat_v2_inner",
        )?;
        check_ordered(
            &commit_body,
            "DbError::ParentMismatch",
            "self.inner.ring.append_overlay(",
            "Database::commit_flat_v2_inner",
        )?;

        let db_rb_body = extract_fn_body(&db_src, "pub fn rollback(", "src/db.rs")?;
        check_ordered(
            &db_rb_body,
            "self.inner.lock_pub(",
            "self.inner.lock_coord(",
            "Database::rollback",
        )?;
        check_ordered(
            &db_rb_body,
            "self.inner.lock_coord(",
            "self.inner.ring.rollback(",
            "Database::rollback",
        )?;
        check_ordered(
            &db_rb_body,
            "self.inner.ring.rollback(",
            "self.inner.tip_l2_cache.store(None)",
            "Database::rollback",
        )?;

        let ring_rb_body = extract_fn_body(&ring_src, "pub(crate) fn rollback(", "src/ring.rs")?;
        check_ordered(
            &ring_rb_body,
            "cur.tip.saturating_sub(cur.rollback_floor)",
            "RingError::BeyondRollbackFloor",
            "ReorgRing::rollback",
        )?;
        check_ordered(
            &ring_rb_body,
            "RingError::BeyondRollbackFloor",
            "self.published.store(",
            "ReorgRing::rollback",
        )?;
        Ok(())
    }

    pub fn check_m58_delta_prune_and_lookup(leaf_src_raw: &str) -> Result<(), String> {
        let leaf_src = sanitize_rust_code(leaf_src_raw);

        let delta_impl = extract_fn_body(&leaf_src, "impl DeltaLeafOverlay {", "src/leaf_dir.rs")?;
        let delta_adv = extract_fn_body(&delta_impl, "pub fn advance(", "DeltaLeafOverlay")?;
        check_ordered(
            &delta_adv,
            "!retired_set.contains(&s.page_ref.id)",
            "let remaining_add_budget = max_spans.saturating_sub(pruned_total)",
            "DeltaLeafOverlay::advance",
        )?;
        check_ordered(
            &delta_adv,
            "let remaining_add_budget = max_spans.saturating_sub(pruned_total)",
            "push_non_overlapping(&mut clean, add_vec[j])",
            "DeltaLeafOverlay::advance",
        )?;

        let pld_adv = extract_fn_body(
            &leaf_src,
            "pub(crate) fn advance_for_checkpoint(",
            "src/leaf_dir.rs",
        )?;
        check_ordered(
            &pld_adv,
            "self.retired.advance(",
            "DeltaLeafOverlay::advance(",
            "PublishedLeafDir::advance_for_checkpoint",
        )?;
        check_ordered(
            &pld_adv,
            "DeltaLeafOverlay::advance(",
            "bound_disk_gen: new_disk_gen",
            "PublishedLeafDir::advance_for_checkpoint",
        )?;

        let lookup_body = extract_fn_body(&leaf_src, "pub fn lookup_live_key(", "src/leaf_dir.rs")?;
        check_ordered(
            &lookup_body,
            "pref.birth_generation <= self.dir.snapshot_gen()",
            "!self.retired.contains(pref.id as u32)",
            "PublishedLeafDir::lookup_live_key",
        )?;
        check_ordered(
            &lookup_body,
            "self.delta",
            "pref.birth_generation <= self.bound_disk_gen",
            "PublishedLeafDir::lookup_live_key",
        )?;
        Ok(())
    }

    /// Lock the COMPLETE `Arc::ptr_eq` stale-`.lidx` publication match expression in
    /// `ReorgRing::rebase_after_checkpoint` (rejects weakened guards like `bound_disk_gen() == ... || Arc::ptr_eq(...)`!).
    pub fn check_rebase_lidx_identity_guard(ring_src_raw: &str) -> Result<(), String> {
        let ring_src = sanitize_rust_code(ring_src_raw);
        let body = extract_fn_body(
            &ring_src,
            "pub(crate) fn rebase_after_checkpoint(",
            "src/ring.rs",
        )?;
        check_ordered(
            &body,
            "let next_lidx = match (cur.lidx.as_ref(), expected_prev_lidx) { (Some(cur_pld), Some(exp_pld)) if Arc::ptr_eq(cur_pld, exp_pld) => precomputed_lidx, _ => None, };",
            "self.published.store(",
            "ReorgRing::rebase_after_checkpoint",
        )?;
        Ok(())
    }

    /// Lock internal snapshot call sites (`begin_v2_block_session` and `EthrexStateStore::apply_account_updates`)
    /// so they MUST acquire uncounted internal snapshots via `begin_read_inner(..., false)` and
    /// NEVER via externally counted `begin_read(...)`.
    pub fn check_internal_uncounted_reads(
        db_src_raw: &str,
        adapter_src_raw: &str,
    ) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let sess_body = extract_fn_body(&db_src, "pub fn begin_v2_block_session(", "src/db.rs")?;
        find_anchor(
            &sess_body,
            "Self::begin_v2_block_session_with_handle(",
            "Database::begin_v2_block_session",
        )?;
        if sess_body.contains(".begin_read(") {
            return Err(
                "Database::begin_v2_block_session must NOT call externally counted begin_read("
                    .into(),
            );
        }
        let owned_body = extract_fn_body(
            &db_src,
            "pub fn begin_v2_block_session_owned(",
            "src/db.rs",
        )?;
        find_anchor(
            &owned_body,
            "Self::begin_v2_block_session_with_handle(",
            "Database::begin_v2_block_session_owned",
        )?;
        if owned_body.contains(".begin_read(") {
            return Err(
                "Database::begin_v2_block_session_owned must NOT call externally counted begin_read("
                    .into(),
            );
        }
        let helper_body = extract_fn_body(
            &db_src,
            "fn begin_v2_block_session_with_handle<",
            "src/db.rs",
        )?;
        find_anchor(
            &helper_body,
            "db.begin_read_inner(At::BlockHash(parent.hash), false)",
            "Database::begin_v2_block_session_with_handle",
        )?;
        if helper_body.contains("db.begin_read(") {
            return Err(
                "Database::begin_v2_block_session_with_handle must NOT call externally counted db.begin_read("
                    .into(),
            );
        }

        let adapter_src = sanitize_rust_code(adapter_src_raw);
        let apply_body = extract_fn_body(
            &adapter_src,
            "pub fn apply_account_updates(",
            "src/ethrex_adapter.rs",
        )?;
        find_anchor(
            &apply_body,
            "self.db.begin_read_inner(At::BlockHash(parent.hash), false)",
            "EthrexStateStore::apply_account_updates",
        )?;
        if apply_body.contains("self.db.begin_read(") {
            return Err(
                "EthrexStateStore::apply_account_updates must NOT call externally counted self.db.begin_read("
                    .into(),
            );
        }
        Ok(())
    }

    /// Lock `project_real_db_state` in `soundness/tests/m58_refinement_trace.rs` so comments or
    /// unrelated helper functions can NEVER satisfy the runtime-counter / ring-snapshot / `.lidx`
    /// projection anchors!
    pub fn check_m58_trace_projector_anchors(trace_src_raw: &str) -> Result<(), String> {
        let trace_src = sanitize_rust_code(trace_src_raw);
        let proj_body = extract_fn_body(
            &trace_src,
            "fn project_real_db_state(",
            "soundness/tests/m58_refinement_trace.rs",
        )?;
        check_ordered(
            &proj_body,
            "db.soundness_runtime_counters()",
            "db.begin_read(At::Head)",
            "project_real_db_state",
        )?;
        find_anchor(
            &proj_body,
            "snap.ring_snapshot_info()",
            "project_real_db_state",
        )?;
        find_anchor(
            &proj_body,
            "snap.published_lidx()",
            "project_real_db_state",
        )?;
        Ok(())
    }

    /// Lock every critical-section protocol anchor for the opt-in L2 `BlockJournal`
    /// (`src/block_journal.rs` + `src/ethrex_adapter.rs`), shared 1-to-1 between
    /// `s0_drift_guard.rs` and `planted_bug_kills.rs` (`8A–8F`).
    pub fn check_block_journal_protocol_anchors(
        bj_src_raw: &str,
        adapter_src_raw: &str,
    ) -> Result<(), String> {
        let bj_src = sanitize_rust_code(bj_src_raw);
        let adapter_src = sanitize_rust_code(adapter_src_raw);

        // 1. open_writable_inner: flock -> inode verify -> tmp cleanup -> lineage -> re-dirty -> superblock sync.
        let open_body =
            extract_fn_body(&bj_src, "fn open_writable_inner(", "src/block_journal.rs")?;
        check_ordered(
            &open_body,
            "lock_exclusive(&old_file)",
            "verify_locked_inode_matches_path(&old_file, path)",
            "BlockJournal::open_writable_inner",
        )?;
        check_ordered(
            &open_body,
            "verify_locked_inode_matches_path(&old_file, path)",
            "remove_file(&tmp_path)",
            "BlockJournal::open_writable_inner",
        )?;
        check_ordered(
            &open_body,
            "remove_file(&tmp_path)",
            "check_lineage(base_number, base_hash, &entries, block)",
            "BlockJournal::open_writable_inner",
        )?;
        check_ordered(
            &open_body,
            "check_lineage(base_number, base_hash, &entries, block)",
            "redirty_circular_arc(",
            "BlockJournal::open_writable_inner",
        )?;
        check_ordered(
            &open_body,
            "redirty_circular_arc(",
            "write_superblock_slot(&old_file",
            "BlockJournal::open_writable_inner",
        )?;

        // 2. write_fresh_ring_file: O_EXCL -> flock(.tmp) -> sync_all -> rename -> sync_parent_dir.
        let fresh_body =
            extract_fn_body(&bj_src, "fn write_fresh_ring_file(", "src/block_journal.rs")?;
        check_ordered(
            &fresh_body,
            ".create_new(true)",
            "lock_exclusive(&tmp_file)",
            "block_journal::write_fresh_ring_file",
        )?;
        check_ordered(
            &fresh_body,
            "lock_exclusive(&tmp_file)",
            "tmp_file.sync_all()",
            "block_journal::write_fresh_ring_file",
        )?;
        check_ordered(
            &fresh_body,
            "tmp_file.sync_all()",
            "std::fs::rename(",
            "block_journal::write_fresh_ring_file",
        )?;
        check_ordered(
            &fresh_body,
            "std::fs::rename(",
            "sync_parent_dir(",
            "block_journal::write_fresh_ring_file",
        )?;

        // 2b. prune_through: lineage -> alternating superblock write -> sync_data -> taint on error.
        let prune_body =
            extract_fn_body(&bj_src, "pub fn prune_through(", "src/block_journal.rs")?;
        check_ordered(
            &prune_body,
            "verify_lineage_inner(&st, durable)",
            "write_superblock_slot(&st.file",
            "BlockJournal::prune_through",
        )?;
        check_ordered(
            &prune_body,
            "write_superblock_slot(&st.file",
            "st.file.sync_data()",
            "BlockJournal::prune_through",
        )?;

        // 3. append_block_inner & record_rollback: guard ring space before write + fail-closed taint after sync_data().
        let append_body =
            extract_fn_body(&bj_src, "fn append_block_inner(", "src/block_journal.rs")?;
        check_ordered(
            &append_body,
            "self.ensure_ring_space(&mut st, rec_len)?",
            "write_aligned_record_at(&st.file",
            "BlockJournal::append_block_inner",
        )?;
        check_ordered(
            &append_body,
            "write_aligned_record_at(&st.file",
            "st.file.sync_data()",
            "BlockJournal::append_block_inner",
        )?;
        let append_sync_pos =
            find_anchor(&append_body, "st.file.sync_data()", "BlockJournal::append_block_inner")?;
        find_anchor(
            &append_body[append_sync_pos..],
            "self.tainted.store(true, Ordering::Release)",
            "BlockJournal::append_block_inner (post-sync taint)",
        )?;

        let rec_rb_body =
            extract_fn_body(&bj_src, "pub fn record_rollback(", "src/block_journal.rs")?;
        let rb_sync_pos =
            find_anchor(&rec_rb_body, "st.file.sync_data()", "BlockJournal::record_rollback")?;
        find_anchor(
            &rec_rb_body[rb_sync_pos..],
            "self.tainted.store(true, Ordering::Release)",
            "BlockJournal::record_rollback (post-sync taint)",
        )?;

        // 4. Adapter commit_l2_block_inner & finish_l2_block_session_inner: pre-validate + lineage BEFORE DB mutate.
        let commit_body = extract_fn_body(
            &adapter_src,
            "fn commit_l2_block_inner(",
            "src/ethrex_adapter.rs",
        )?;
        check_ordered(
            &commit_body,
            "journal.validate_next_block(",
            "journal.verify_lineage(parent)",
            "EthrexStateStore::commit_l2_block_inner",
        )?;
        check_ordered(
            &commit_body,
            "journal.verify_lineage(parent)",
            "self.db.commit_flat_v2(",
            "EthrexStateStore::commit_l2_block_inner",
        )?;
        check_ordered(
            &commit_body,
            "self.db.commit_flat_v2(",
            "journal.append_block(",
            "EthrexStateStore::commit_l2_block_inner",
        )?;

        let session_body = extract_fn_body(
            &adapter_src,
            "fn finish_l2_block_session_inner(",
            "src/ethrex_adapter.rs",
        )?;
        check_ordered(
            &session_body,
            "journal.validate_next_block(",
            "journal.verify_lineage(parent)",
            "EthrexStateStore::finish_l2_block_session_inner",
        )?;
        check_ordered(
            &session_body,
            "journal.verify_lineage(parent)",
            "session.finish(",
            "EthrexStateStore::finish_l2_block_session_inner",
        )?;
        check_ordered(
            &session_body,
            "session.finish(",
            "journal.append_block(",
            "EthrexStateStore::finish_l2_block_session_inner",
        )?;

        // 5. attach_block_journal, checkpoint_through, prune_block_journal, shutdown fences.
        let attach_body = extract_fn_body(
            &adapter_src,
            "pub fn attach_block_journal(",
            "src/ethrex_adapter.rs",
        )?;
        check_ordered(
            &attach_body,
            "UnsafeCheckpointLag",
            "BlockJournal::open_or_create_at_base_verified(",
            "EthrexStateStore::attach_block_journal",
        )?;
        check_ordered(
            &attach_body,
            "BlockJournal::open_or_create_at_base_verified(",
            "self.block_journal.store(Some(journal))",
            "EthrexStateStore::attach_block_journal",
        )?;

        let ckpt_body = extract_fn_body(
            &adapter_src,
            "pub fn checkpoint_through(",
            "src/ethrex_adapter.rs",
        )?;
        check_ordered(
            &ckpt_body,
            "self.l2_op_lock.lock()",
            "self.db.seal_if_present(",
            "EthrexStateStore::checkpoint_through",
        )?;

        let shutdown_body =
            extract_fn_body(&adapter_src, "pub fn shutdown(", "src/ethrex_adapter.rs")?;
        check_ordered(
            &shutdown_body,
            "self.l2_op_lock.lock()",
            "self.db.shutdown()",
            "EthrexStateStore::shutdown",
        )?;

        let prune_body = extract_fn_body(
            &adapter_src,
            "pub fn prune_block_journal(",
            "src/ethrex_adapter.rs",
        )?;
        check_ordered(
            &prune_body,
            "self.l2_op_lock.lock()",
            "journal.verify_lineage(durable)",
            "EthrexStateStore::prune_block_journal",
        )?;
        check_ordered(
            &prune_body,
            "journal.verify_lineage(durable)",
            "journal.prune_through(fallback)",
            "EthrexStateStore::prune_block_journal",
        )?;

        Ok(())
    }

    /// Lock production protocol invariants for the Format v6 archive snapshot primitives
    /// (`visit_accounts_prefix`, `visit_storage_prefix`, `*_v6` anchor extractors, and
    /// `CodeSlab::visit_all`) so regressions in prefix bounds, wipe/generation isolation,
    /// format guards, anchor materialization, or bounded verified CodeSlab streaming fail
    /// structural drift checks immediately.
    pub fn check_archive_primitives_protocol_anchors(
        db_src_raw: &str,
        code_slab_src_raw: &str,
    ) -> Result<(), String> {
        let db_src = sanitize_rust_code(db_src_raw);
        let cs_src = sanitize_rust_code(code_slab_src_raw);

        let acct_body =
            extract_fn_body(&db_src, "pub fn visit_accounts_prefix<", "src/db.rs")?;
        check_ordered(
            &acct_body,
            "prefix.len() > 64",
            "tree::visit_range_entries_streaming::<true,",
            "ReadSnapshot::visit_accounts_prefix",
        )?;
        find_anchor(
            &acct_body,
            "for layer in self.overlays()",
            "ReadSnapshot::visit_accounts_prefix",
        )?;

        let stor_body =
            extract_fn_body(&db_src, "pub fn visit_storage_prefix<", "src/db.rs")?;
        check_ordered(
            &stor_body,
            "prefix.len() > 64",
            "self.account_row(account)?",
            "ReadSnapshot::visit_storage_prefix",
        )?;
        check_ordered(
            &stor_body,
            "row.account.storage_root == EMPTY_TRIE_HASH",
            "tree::visit_range_entries_streaming::<false,",
            "ReadSnapshot::visit_storage_prefix",
        )?;
        let v1_wipe_pos = find_anchor(
            &stor_body,
            "for layer in self.overlays()",
            "ReadSnapshot::visit_storage_prefix (v1)",
        )?;
        let v2_wipe_pos = find_anchor(
            &stor_body,
            "for layer in self.read_layers()",
            "ReadSnapshot::visit_storage_prefix (v2+)",
        )?;
        check_ordered(
            &stor_body[v1_wipe_pos..v2_wipe_pos],
            "layer.wiped_owners.contains_key(&account)",
            "ov_muts.clear()",
            "ReadSnapshot::visit_storage_prefix (v1)",
        )?;
        check_ordered(
            &stor_body[v2_wipe_pos..],
            "layer.wiped_owners.contains_key(&account)",
            "ov_muts.clear()",
            "ReadSnapshot::visit_storage_prefix (v2+)",
        )?;

        for (sig, label) in [
            ("pub fn state_level3_anchors_v6(", "state_level3_anchors_v6"),
            (
                "pub fn state_anchor_at_prefix_routed_v6(",
                "state_anchor_at_prefix_routed_v6",
            ),
            ("pub fn storage_root_anchor_v6(", "storage_root_anchor_v6"),
            (
                "pub fn storage_anchor_at_prefix_routed_v6(",
                "storage_anchor_at_prefix_routed_v6",
            ),
        ] {
            let body = extract_fn_body(&db_src, sig, "src/db.rs")?;
            find_anchor(&body, "self.require_format_v6(", label)?;
        }
        let state_routed = extract_fn_body(
            &db_src,
            "pub fn state_anchor_at_prefix_routed_v6(",
            "src/db.rs",
        )?;
        find_anchor(
            &state_routed,
            "self.materialize_state_summary(",
            "state_anchor_at_prefix_routed_v6",
        )?;
        let stor_root = extract_fn_body(&db_src, "pub fn storage_root_anchor_v6(", "src/db.rs")?;
        find_anchor(
            &stor_root,
            "self.materialize_storage_summary(",
            "storage_root_anchor_v6",
        )?;

        let visit_body = extract_fn_body(&cs_src, "pub fn visit_all<", "src/code_slab.rs")?;
        check_ordered(
            &visit_body,
            "ws.write_offset",
            ".take(snapshot_len - DATA_HEADER_LEN as u64)",
            "CodeSlab::visit_all",
        )?;
        check_ordered(
            &visit_body,
            "compute_record_crc(",
            "computed_crc != stored_crc",
            "CodeSlab::visit_all",
        )?;
        check_ordered(
            &visit_body,
            "computed_crc != stored_crc",
            "keccak256(&payload)",
            "CodeSlab::visit_all",
        )?;
        check_ordered(
            &visit_body,
            "keccak256(&payload)",
            "visit(code_hash, &payload)",
            "CodeSlab::visit_all",
        )?;
        Ok(())
    }

    /// Normalize a comment-stripped TLA+ operator body while **strictly preserving line breaks
    /// and relative column indentation** and **forbidding tab characters**!
    ///
    /// TLA+ vertical `/\` and `\/` bullet lists are indentation-sensitive and SANY uses 8-column
    /// tab stops; forbidding `\t` and subtracting only the uniform minimum left margin preserves
    /// every line boundary and every pairwise column offset (`col(line_i) - col(line_j)`).
    pub fn normalize_tla_layout(raw: &str) -> Result<String, String> {
        if raw.contains('\t') {
            return Err("tab character `\\t` is forbidden in locked TLA+ definition (SANY 8-col tab-stop ambiguity)".into());
        }
        let lines: Vec<(usize, String)> = raw
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let indent = line.len() - line.trim_start_matches(' ').len();
                let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
                Some((indent, collapsed))
            })
            .collect();
        let min_indent = lines.iter().map(|(ind, _)| *ind).min().unwrap_or(0);
        Ok(lines
            .into_iter()
            .map(|(ind, text)| format!("{}{text}", " ".repeat(ind - min_indent)))
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn extract_tla_def_normalized(tla_src: &str, op_name: &str) -> Result<String, String> {
        let module_body = extract_tla_module_body(tla_src, None)?;
        if module_body.contains('\t') {
            return Err(format!(
                "tab character `\\t` forbidden in locked TLA+ module containing `{op_name}`"
            ));
        }
        let mut body = String::new();
        let mut in_def = false;
        let mut count = 0usize;
        for line in module_body.lines() {
            let trimmed = line.trim();
            if !in_def {
                if !line.starts_with(' ')
                    && !line.starts_with('\t')
                    && let Some((lhs, rest)) = line.split_once("==")
                    && lhs.trim() == op_name
                {
                    count += 1;
                    if count > 1 {
                        return Err(format!(
                            "duplicate TLA+ definition of `{op_name}` inside module body"
                        ));
                    }
                    in_def = true;
                    if !rest.trim().is_empty() {
                        let eq_end_col = lhs.len() + 2;
                        body.push_str(&" ".repeat(eq_end_col));
                        body.push_str(rest);
                        body.push('\n');
                    }
                } else if tla_top_level_def_name(line) == Some(op_name) {
                    return Err(format!(
                        "conflicting/duplicate TLA+ definition of `{op_name}` inside module body"
                    ));
                }
                continue;
            }
            if !trimmed.is_empty() && is_tla_top_level_def(line) {
                in_def = false;
                if tla_top_level_def_name(line) == Some(op_name) {
                    return Err(format!(
                        "duplicate TLA+ definition of `{op_name}` inside module body"
                    ));
                }
                continue;
            }
            body.push_str(line);
            body.push('\n');
        }
        if count == 0 {
            return Err(format!(
                "missing zero-arg `{op_name}` definition inside canonical module body"
            ));
        }
        normalize_tla_layout(&body)
    }

    fn extract_tla_param_def_normalized(
        tla_src: &str,
        op_name: &str,
    ) -> Result<(Vec<String>, String), String> {
        let module_body = extract_tla_module_body(tla_src, None)?;
        if module_body.contains('\t') {
            return Err(format!(
                "tab character `\\t` forbidden in locked TLA+ module containing `{op_name}`"
            ));
        }
        let prefix_param = format!("{op_name}(");
        let mut header_buf = String::new();
        let mut body = String::new();
        let mut state = 0u8; // 0 = searching, 1 = collecting header until `==`, 2 = collecting body, 3 = done (scan for duplicates!)
        for line in module_body.lines() {
            let trimmed = line.trim();
            match state {
                0 => {
                    if !line.starts_with(' ')
                        && !line.starts_with('\t')
                        && let Some(after_lparen) = line.strip_prefix(&prefix_param)
                    {
                        if let Some((lhs, rest)) = after_lparen.split_once("==") {
                            header_buf.push_str(lhs);
                            if !rest.trim().is_empty() {
                                let eq_end_col = prefix_param.len() + lhs.len() + 2;
                                body.push_str(&" ".repeat(eq_end_col));
                                body.push_str(rest);
                                body.push('\n');
                            }
                            state = 2;
                        } else {
                            header_buf.push_str(after_lparen);
                            header_buf.push(' ');
                            state = 1;
                        }
                    } else if tla_top_level_def_name(line) == Some(op_name) {
                        return Err(format!(
                            "conflicting/duplicate TLA+ definition of `{op_name}` inside module body"
                        ));
                    }
                }
                1 => {
                    if !trimmed.is_empty() && is_tla_top_level_def(line) {
                        return Err(format!("malformed parameterized `{op_name}(...)` header"));
                    }
                    if let Some((lhs, rest)) = line.split_once("==") {
                        header_buf.push_str(lhs);
                        if !rest.trim().is_empty() {
                            let eq_end_col = lhs.len() + 2;
                            body.push_str(&" ".repeat(eq_end_col));
                            body.push_str(rest);
                            body.push('\n');
                        }
                        state = 2;
                    } else {
                        header_buf.push_str(trimmed);
                        header_buf.push(' ');
                    }
                }
                2 => {
                    if !trimmed.is_empty() && is_tla_top_level_def(line) {
                        state = 3;
                        if tla_top_level_def_name(line) == Some(op_name) {
                            return Err(format!(
                                "duplicate TLA+ definition of `{op_name}` inside module body"
                            ));
                        }
                        continue;
                    }
                    body.push_str(line);
                    body.push('\n');
                }
                _ => {
                    if tla_top_level_def_name(line) == Some(op_name) {
                        return Err(format!(
                            "duplicate TLA+ definition of `{op_name}` inside module body"
                        ));
                    }
                }
            }
        }
        if state < 2 {
            return Err(format!(
                "missing parameterized `{op_name}(...)` definition inside canonical module body"
            ));
        }
        let header_trimmed = header_buf.trim();
        let params_raw = header_trimmed
            .strip_suffix(')')
            .ok_or_else(|| format!("malformed `{op_name}` parameter list `{header_trimmed}`"))?;
        let params: Vec<String> = params_raw.split(',').map(|p| p.trim().to_string()).collect();
        if params.is_empty() || params.iter().any(|p| p.is_empty()) {
            return Err(format!("invalid `{op_name}` parameter list `{header_trimmed}`"));
        }
        Ok((params, normalize_tla_layout(&body)?))
    }

    /// Lock the COMPLETE layout-preserving definition of any zero-arg top-level TLA+ operator
    /// (preserves line breaks and relative column indentation so vertical `/\` / `\/` nesting
    /// cannot be silently altered!).
    pub fn check_tla_exact_def(
        tla_src: &str,
        op_name: &str,
        expected_layout: &str,
    ) -> Result<(), String> {
        let got = extract_tla_def_normalized(tla_src, op_name)?;
        let expected = normalize_tla_layout(expected_layout)?;
        if got != expected {
            return Err(format!(
                "TLA+ `{op_name}` definition drift:\ngot:\n{got}\nexpected:\n{expected}"
            ));
        }
        Ok(())
    }

    /// Lock BOTH the exact ordered formal parameter list AND the complete layout-preserving body
    /// of a parameterized top-level TLA+ operator (prevents parameter swaps AND indentation shifts!).
    pub fn check_tla_exact_param_def(
        tla_src: &str,
        op_name: &str,
        expected_params: &[&str],
        expected_body_layout: &str,
    ) -> Result<(), String> {
        let (got_params, got_body) = extract_tla_param_def_normalized(tla_src, op_name)?;
        let exp_params: Vec<String> = expected_params.iter().map(|s| (*s).to_string()).collect();
        if got_params != exp_params {
            return Err(format!(
                "TLA+ `{op_name}` formal parameter list drift: got `{got_params:?}`, expected `{exp_params:?}`"
            ));
        }
        let expected_body = normalize_tla_layout(expected_body_layout)?;
        if got_body != expected_body {
            return Err(format!(
                "TLA+ `{op_name}` body drift:\ngot:\n{got_body}\nexpected:\n{expected_body}"
            ));
        }
        Ok(())
    }

    /// Verify that `vars == <<v1, v2, ...>>` in `tla_src` is a duplicate-free tuple containing
    /// EVERY declared `VARIABLE` of the canonical module (prevents subscript stuttering bypasses
    /// where dropping a variable like `durableNum` from `vars` lets changes to it pass `[][...]_vars`!).
    pub fn check_tla_vars_tuple_complete(tla_src: &str) -> Result<(), String> {
        let module_body = extract_tla_module_body(tla_src, None)?;
        let declared_vars = parse_tla_declared_variables(&module_body);
        if declared_vars.is_empty() {
            return Err("TLA+ module declares zero VARIABLES".into());
        }
        let vars_body = extract_tla_def_normalized(tla_src, "vars")?;
        let compact: String = vars_body.split_whitespace().collect::<Vec<_>>().join(" ");
        let inner = compact
            .strip_prefix("<<")
            .and_then(|s| s.strip_suffix(">>"))
            .ok_or_else(|| format!("TLA+ `vars` must be a `<<...>>` tuple, found `{compact}`"))?;
        let mut tuple_vars = BTreeSet::new();
        for raw_elem in inner.split(',') {
            let v = raw_elem.trim();
            if !is_valid_tla_ident(v) {
                return Err(format!("invalid element `{v}` in TLA+ `vars` tuple `{compact}`"));
            }
            if !tuple_vars.insert(v.to_string()) {
                return Err(format!("duplicate variable `{v}` in TLA+ `vars` tuple"));
            }
        }
        if tuple_vars != declared_vars {
            return Err(format!(
                "TLA+ `vars` tuple mismatch against declared VARIABLES: tuple={tuple_vars:?}, declared={declared_vars:?}"
            ));
        }
        Ok(())
    }

    fn check_tla_spec_header(
        tla_src: &str,
        cfg_src: &str,
        expected_cfg_spec: &str,
        expected_spec_normalized: &str,
    ) -> Result<(), String> {
        check_tla_vars_tuple_complete(tla_src)?;
        let module_body = extract_tla_module_body(tla_src, None)?;
        let declared_consts = parse_tla_declared_constants(&module_body);
        let cfg_consts = parse_cfg_all_constants(cfg_src)?;
        let cfg_const_keys: BTreeSet<String> = cfg_consts.keys().cloned().collect();
        if cfg_const_keys != declared_consts {
            return Err(format!(
                ".cfg CONSTANTS keys mismatch against module CONSTANTS: cfg={cfg_const_keys:?}, declared={declared_consts:?}"
            ));
        }

        let stripped_cfg = strip_tla_comments_checked(cfg_src)?;
        let mut specs: Vec<String> = Vec::new();
        for line in stripped_cfg.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("SPECIFICATION") {
                let target = rest.trim();
                if !target.is_empty() {
                    specs.push(target.to_string());
                }
            }
        }
        if specs != vec![expected_cfg_spec.to_string()] {
            return Err(format!(
                ".cfg must declare exact `SPECIFICATION {expected_cfg_spec}`, found {specs:?}"
            ));
        }

        let got_spec = extract_tla_def_normalized(tla_src, "Spec")?;
        let exp_spec = normalize_tla_layout(expected_spec_normalized)?;
        if got_spec != exp_spec {
            return Err(format!(
                "`Spec` definition drift:\ngot:\n{got_spec}\nexpected:\n{exp_spec}"
            ));
        }
        Ok(())
    }

    /// Lock the COMPLETE normalized definition of `Spec` (including its `_vars` subscript),
    /// exact `SPECIFICATION Spec` selection in `cfg_src`, and complete `vars` tuple coverage!
    ///
    /// Prevents subscript stuttering bypasses (e.g., `Spec == Init /\ [][Next]_<<tip>>`) and
    /// `.cfg` `SPECIFICATION` target substitution across non-fairness specs.
    pub fn check_tla_basic_spec(
        tla_src: &str,
        cfg_src: &str,
        expected_spec_normalized: &str,
    ) -> Result<(), String> {
        check_tla_spec_header(tla_src, cfg_src, "Spec", expected_spec_normalized)
    }

    /// Lock the COMPLETE normalized definitions of BOTH `Spec` AND `FairSpec`, plus exact
    /// `SPECIFICATION FairSpec` selection in `cfg_src` AND complete `vars` tuple coverage!
    ///
    /// Rejects missing WF clauses, extra WF clauses, ANY SF clauses, ANY smuggled temporal
    /// assumption (e.g. circular `[]<>(...)`), ANY fairness smuggled into `Spec`, AND ANY
    /// variable omitted from `vars`!
    pub fn check_tla_fair_spec(
        tla_src: &str,
        cfg_src: &str,
        expected_spec_normalized: &str,
        expected_fair_spec_normalized: &str,
    ) -> Result<(), String> {
        check_tla_spec_header(tla_src, cfg_src, "FairSpec", expected_spec_normalized)?;
        let got_fair = extract_tla_def_normalized(tla_src, "FairSpec")?;
        let exp_fair = normalize_tla_layout(expected_fair_spec_normalized)?;
        if got_fair != exp_fair {
            return Err(format!(
                "`FairSpec` definition drift:\ngot:\n{got_fair}\nexpected:\n{exp_fair}"
            ));
        }
        Ok(())
    }

    pub fn check_tla_spec_parity(
        module: &str,
        tla_src: &str,
        cfg_src: &str,
        expected_invariants: &[&str],
        expected_properties: &[&str],
        expected_actions: &[&str],
    ) -> Result<(), String> {
        let module_body = extract_tla_module_body(tla_src, Some(module))?;
        check_tla_vars_tuple_complete(tla_src)?;
        let declared_consts = parse_tla_declared_constants(&module_body);
        let cfg_consts = parse_cfg_all_constants(cfg_src)?;
        let cfg_const_keys: BTreeSet<String> = cfg_consts.keys().cloned().collect();
        if cfg_const_keys != declared_consts {
            return Err(format!(
                "{module}.cfg CONSTANTS keys mismatch against `MODULE {module}` CONSTANTS: cfg={cfg_const_keys:?}, declared={declared_consts:?}"
            ));
        }
        let (cfg_invs, cfg_props) = parse_cfg_clauses(cfg_src);
        let reg_invs: BTreeSet<String> = expected_invariants.iter().map(|s| (*s).into()).collect();
        let reg_props: BTreeSet<String> = expected_properties.iter().map(|s| (*s).into()).collect();
        if cfg_invs != reg_invs {
            return Err(format!(
                "{module}.cfg INVARIANTS mismatch: got {cfg_invs:?}, expected {reg_invs:?}"
            ));
        }
        if cfg_props != reg_props {
            return Err(format!(
                "{module}.cfg PROPERTIES mismatch: got {cfg_props:?}, expected {reg_props:?}"
            ));
        }
        for inv in &cfg_invs {
            if cfg_consts.contains_key(inv) {
                return Err(format!(
                    "{module}.cfg overrides INVARIANT `{inv}` via CONSTANT assignment"
                ));
            }
            check_tla_nontrivial_def(tla_src, inv)?;
        }
        for prop in &cfg_props {
            if cfg_consts.contains_key(prop) {
                return Err(format!(
                    "{module}.cfg overrides PROPERTY `{prop}` via CONSTANT assignment"
                ));
            }
            check_tla_nontrivial_def(tla_src, prop)?;
        }

        let parsed_actions = parse_tla_next_actions(tla_src);
        let reg_actions: BTreeSet<String> = expected_actions.iter().map(|s| (*s).into()).collect();
        if parsed_actions != reg_actions {
            return Err(format!(
                "{module}.tla `Next` actions mismatch: got {parsed_actions:?}, expected {reg_actions:?}"
            ));
        }
        for action in &parsed_actions {
            let has_def = module_body
                .lines()
                .any(|l| tla_top_level_def_name(l) == Some(action.as_str()));
            if !has_def {
                return Err(format!(
                    "{module}.tla Next action `{action}` has no operator definition inside canonical module body"
                ));
            }
        }
        Ok(())
    }
}

pub mod blocking_store {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    use ethrexdb::io::{IoError, IoStatsSnapshot, ReadBatch, WritePage};
    use ethrexdb::{FaultInjectingMemoryStore, PageId, PageStore};

    const WAIT_DEADLINE: Duration = Duration::from_secs(10);

    struct GateState {
        paused_epoch: u64,
        released_epoch: u64,
    }

    /// Reusable bounded-deadline deterministic rendezvous gate with fail-closed timeout tracking
    /// and RAII release guard (cannot hang on panic AND cannot silently resume past timeout!).
    pub struct RendezvousGate {
        label: &'static str,
        armed: AtomicBool,
        timed_out: AtomicBool,
        gate: Mutex<GateState>,
        cvar: Condvar,
    }

    pub struct RendezvousGuard {
        gate: Arc<RendezvousGate>,
        target_epoch: u64,
        released: bool,
    }

    impl RendezvousGuard {
        pub fn release(mut self) {
            self.gate.assert_no_timeout();
            self.gate.release_epoch(self.target_epoch);
            self.released = true;
        }
    }

    impl Drop for RendezvousGuard {
        fn drop(&mut self) {
            if !self.released {
                self.gate.release_epoch(self.target_epoch);
                if !std::thread::panicking() {
                    self.gate.assert_no_timeout();
                }
            }
        }
    }

    impl RendezvousGate {
        pub fn new(label: &'static str) -> Self {
            Self {
                label,
                armed: AtomicBool::new(false),
                timed_out: AtomicBool::new(false),
                gate: Mutex::new(GateState {
                    paused_epoch: 0,
                    released_epoch: 0,
                }),
                cvar: Condvar::new(),
            }
        }

        pub fn arm(&self) -> u64 {
            let g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            let next_epoch = g.paused_epoch + 1;
            self.armed.store(true, Ordering::Release);
            next_epoch
        }

        pub fn on_actor_arrive(&self) {
            if self
                .armed
                .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let deadline = Instant::now() + WAIT_DEADLINE;
                let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
                g.paused_epoch += 1;
                let my_epoch = g.paused_epoch;
                self.cvar.notify_all();
                while g.released_epoch < my_epoch {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        self.timed_out.store(true, Ordering::Release);
                        break;
                    }
                    let (ng, _) = self
                        .cvar
                        .wait_timeout(g, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    g = ng;
                }
            }
        }

        pub fn wait_until_paused(self: &Arc<Self>, expected_epoch: u64) -> RendezvousGuard {
            let deadline = Instant::now() + WAIT_DEADLINE;
            let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            while g.paused_epoch < expected_epoch {
                let rem = deadline.saturating_duration_since(Instant::now());
                assert!(
                    !rem.is_zero(),
                    "timed out waiting for rendezvous `{}` (epoch {expected_epoch})",
                    self.label
                );
                let (ng, _) = self
                    .cvar
                    .wait_timeout(g, rem)
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
            }
            self.assert_no_timeout();
            RendezvousGuard {
                gate: Arc::clone(self),
                target_epoch: expected_epoch,
                released: false,
            }
        }

        pub fn assert_no_timeout(&self) {
            assert!(
                !self.timed_out.load(Ordering::Acquire),
                "rendezvous gate `{}` expired before guard release (fail-closed timeout)!",
                self.label
            );
        }

        fn release_epoch(&self, epoch: u64) {
            let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            if g.released_epoch < epoch {
                g.released_epoch = epoch;
            }
            self.cvar.notify_all();
        }
    }

    /// Deterministic `PageStore` interceptor with bounded wait deadlines, fail-closed timeout
    /// detection, and an RAII release guard (`CkptPauseGuard`).
    ///
    /// Pauses only on non-root page writes (`pages.iter().any(|p| p.id >= 2)`), allowing callers
    /// to arm the NEXT checkpoint's data-write pause before releasing the current checkpoint
    /// without intercepting the current checkpoint's root-slot (`id <= 1`) write.
    pub struct BlockingInterceptStore {
        inner: Arc<FaultInjectingMemoryStore>,
        write_gate: Arc<RendezvousGate>,
    }

    pub struct CkptPauseGuard {
        guard: Option<RendezvousGuard>,
    }

    impl CkptPauseGuard {
        pub fn release(mut self) {
            if let Some(g) = self.guard.take() {
                g.release();
            }
        }
    }

    impl BlockingInterceptStore {
        pub fn new(inner: Arc<FaultInjectingMemoryStore>) -> Self {
            Self {
                inner,
                write_gate: Arc::new(RendezvousGate::new("BlockingInterceptStore::write_pages")),
            }
        }

        pub fn arm_next_write_pause(&self) -> u64 {
            self.write_gate.arm()
        }

        pub fn wait_until_ckpt_paused(self: &Arc<Self>, expected_epoch: u64) -> CkptPauseGuard {
            CkptPauseGuard {
                guard: Some(self.write_gate.wait_until_paused(expected_epoch)),
            }
        }

        pub fn assert_no_timeout(&self) {
            self.write_gate.assert_no_timeout();
        }
    }

    impl PageStore for BlockingInterceptStore {
        fn read_pages(&self, ids: &[PageId]) -> Result<ReadBatch, IoError> {
            self.inner.read_pages(ids)
        }

        fn write_pages(&self, pages: &[WritePage<'_>]) -> Result<(), IoError> {
            if pages.iter().any(|p| p.id >= 2) {
                self.write_gate.on_actor_arrive();
            }
            self.inner.write_pages(pages)
        }

        fn sync_data(&self) -> Result<(), IoError> {
            self.inner.sync_data()
        }

        fn len_bytes(&self) -> Result<u64, IoError> {
            self.inner.len_bytes()
        }

        fn ensure_len(&self, bytes: u64) -> Result<(), IoError> {
            self.inner.ensure_len(bytes)
        }

        fn truncate_len(&self, bytes: u64) -> Result<(), IoError> {
            self.inner.truncate_len(bytes)
        }

        fn instance_id(&self) -> u64 {
            self.inner.instance_id()
        }

        fn stats(&self) -> IoStatsSnapshot {
            self.inner.stats()
        }

        fn reset_stats(&self) {
            self.inner.reset_stats()
        }
    }
}

pub mod m58_trace {
    use ethrexdb::{BlockId, MAX_DELTA_LEAF_SPANS, MAX_RETIRED_LEAVES, PageRef};

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ProjectedM58State {
        pub disk_gen: u64,
        pub durable: BlockId,
        pub physical_root: PageRef,
        pub merkle_root: PageRef,
        pub next_id: u64,
        pub ring_chain: Vec<(BlockId, BlockId)>,
        pub rollback_floor: usize,
        pub ckpt_in_flight: usize,
        pub lidx_attached: bool,
        pub lidx_snap_gen: u64,
        pub lidx_bound_gen: u64,
        pub lidx_bound_root: PageRef,
        pub lidx_max_pid: u64,
        pub retired_leaves: usize,
        pub delta_spans: usize,
        pub active_readers: usize,
        pub crashed: bool,
    }

    impl ProjectedM58State {
        fn lidx_tuple(&self) -> (bool, u64, u64, PageRef, u64, usize, usize) {
            (
                self.lidx_attached,
                self.lidx_snap_gen,
                self.lidx_bound_gen,
                self.lidx_bound_root,
                self.lidx_max_pid,
                self.retired_leaves,
                self.delta_spans,
            )
        }
    }

    pub fn check_invariants(st: &ProjectedM58State, ring_cap: usize) -> Result<(), String> {
        if !(st.ckpt_in_flight <= st.rollback_floor
            && st.rollback_floor <= st.ring_chain.len()
            && st.ring_chain.len() <= ring_cap)
        {
            return Err(format!(
                "ParentChainLinkageAndFloorSafety violated: in_flight={} floor={} len={} cap={ring_cap}",
                st.ckpt_in_flight,
                st.rollback_floor,
                st.ring_chain.len()
            ));
        }
        if let Some((first_parent, first_blk)) = st.ring_chain.first() {
            if *first_parent != st.durable {
                return Err(format!(
                    "ParentChainLinkageAndFloorSafety: ring[0].parent {:?} != durable {:?}",
                    first_parent, st.durable
                ));
            }
            if st.durable.number.checked_add(1) != Some(first_blk.number) {
                return Err(format!(
                    "ParentChainLinkageAndFloorSafety: ring[0].number {} != durable.number+1 (durable={})",
                    first_blk.number, st.durable.number
                ));
            }
        }
        let mut seen_hashes = std::collections::BTreeSet::new();
        seen_hashes.insert(st.durable.hash);
        for i in 0..st.ring_chain.len() {
            let (p, b) = st.ring_chain[i];
            if p.number.checked_add(1) != Some(b.number) {
                return Err(format!(
                    "ParentChainLinkageAndFloorSafety: non-consecutive or overflowing height at ring[{i}]"
                ));
            }
            if i > 0 && p != st.ring_chain[i - 1].1 {
                return Err(format!(
                    "ParentChainLinkageAndFloorSafety: broken parent linkage at ring[{i}]"
                ));
            }
            if !seen_hashes.insert(b.hash) {
                return Err(format!(
                    "ParentChainLinkageAndFloorSafety: duplicate block hash {:?} at ring[{i}] across durable/ring chain",
                    b.hash
                ));
            }
        }

        // Physical & Merkle root + allocator bound validity (1-to-1 with `validate_ordinary_ref` in `src/page.rs`!):
        if st.next_id < 3 {
            return Err(format!("Invalid next_id {} (must be >= 3)", st.next_id));
        }
        if st.physical_root.is_null()
            || st.physical_root.id < 2
            || st.physical_root.id >= st.next_id
            || st.physical_root.birth_generation > st.disk_gen
        {
            return Err(format!(
                "Invalid physical_root {:?} at disk_gen {} / next_id {} (must satisfy 2 <= id < next_id and birth_gen <= disk_gen)",
                st.physical_root, st.disk_gen, st.next_id
            ));
        }
        if !st.merkle_root.is_null() {
            if st.merkle_root.id < 2
                || st.merkle_root.id >= st.next_id
                || st.merkle_root.birth_generation > st.disk_gen
            {
                return Err(format!(
                    "Invalid merkle_root {:?} at disk_gen {} / next_id {} (must satisfy 2 <= id < next_id and birth_gen <= disk_gen)",
                    st.merkle_root, st.disk_gen, st.next_id
                ));
            }
            if st.merkle_root.id == st.physical_root.id {
                return Err(format!(
                    "Duplicate page ownership: merkle_root {:?} shares page ID with physical_root {:?}",
                    st.merkle_root, st.physical_root
                ));
            }
        }

        if st.lidx_attached {
            if st.lidx_bound_gen != st.disk_gen {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: lidx_bound_gen {} != disk_gen {}",
                    st.lidx_bound_gen, st.disk_gen
                ));
            }
            if st.lidx_snap_gen > st.lidx_bound_gen {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: lidx_snap_gen {} > bound_gen {}",
                    st.lidx_snap_gen, st.lidx_bound_gen
                ));
            }
            if st.lidx_bound_root != st.physical_root {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: lidx_bound_root {:?} != physical_root {:?}",
                    st.lidx_bound_root, st.physical_root
                ));
            }
            // Base snapshot root feasibility: at `lidx_snap_gen`, dual-tree Format v4-v6 already
            // held 2 distinct roots (`physical_root`, `merkle_root`) inside `2..=lidx_max_pid`
            // (`lidx_max_pid >= 3`), whereas single-tree v1-v3 required `lidx_max_pid >= 2`.
            let min_lidx_max_pid = if st.merkle_root.is_null() { 2 } else { 3 };
            if st.lidx_max_pid < min_lidx_max_pid || st.lidx_max_pid == u64::MAX {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: invalid lidx_max_pid {} (must satisfy {min_lidx_max_pid} <= lidx_max_pid < u64::MAX)",
                    st.lidx_max_pid
                ));
            }
            if st.lidx_snap_gen == st.disk_gen {
                if st.next_id.checked_sub(1) != Some(st.lidx_max_pid) {
                    return Err(format!(
                        "M58DeltaDisjointAndBounded: fresh base lidx_max_pid {} != next_id-1 (next_id={})",
                        st.lidx_max_pid, st.next_id
                    ));
                }
                if st.retired_leaves != 0 || st.delta_spans != 0 {
                    return Err(format!(
                        "M58DeltaDisjointAndBounded: fresh base .lidx at snap_gen==disk_gen must have 0 retired/delta, got ({}, {})",
                        st.retired_leaves, st.delta_spans
                    ));
                }
            }
            // Continuously-live roots (`birth_generation <= lidx_snap_gen`) already existed when
            // `.lidx` was built, so their PIDs MUST be `<= lidx_max_pid` (`src/leaf_dir.rs:927`)!
            // Note (Audit #42 P2-5): Only dual-tree FanOut roots (`!merkle_root.is_null()`) never
            // collapse back to an older committed child; single-tree v1-v2 `collapse_root` can
            // promote a pre-snapshot child after deletions, so `retired == 0 && delta == 0` applies
            // strictly to dual-tree FanOut roots.
            if st.physical_root.birth_generation <= st.lidx_snap_gen {
                if st.physical_root.id > st.lidx_max_pid {
                    return Err(format!(
                        "M58DeltaDisjointAndBounded: continuously-live physical_root {:?} exceeds immutable lidx_max_pid={}",
                        st.physical_root, st.lidx_max_pid
                    ));
                }
                if !st.merkle_root.is_null() && (st.retired_leaves != 0 || st.delta_spans != 0) {
                    return Err(format!(
                        "M58DeltaDisjointAndBounded: continuously-live dual-tree physical_root {:?} (<= lidx_snap_gen {}) must have 0 retired/delta, got ({}, {})",
                        st.physical_root, st.lidx_snap_gen, st.retired_leaves, st.delta_spans
                    ));
                }
            }
            if !st.merkle_root.is_null()
                && st.merkle_root.birth_generation <= st.lidx_snap_gen
                && st.merkle_root.id > st.lidx_max_pid
            {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: continuously-live merkle_root {:?} exceeds immutable lidx_max_pid={}",
                    st.merkle_root, st.lidx_max_pid
                ));
            }
            // Conversely, if `physical_root` was rewritten after `lidx_snap_gen`
            // (`birth_generation > lidx_snap_gen`) and no above-bitmap (`> u32::MAX`) base PID
            // remains available for the original base physical root after accounting for:
            //   1. Pre-recycling allocator bound (`min(lidx_max_pid, next_id - 1)` when
            //      `disk_gen <= lidx_snap_gen + 2`, since the original base physical root is
            //      still quarantined and cannot have been tail-truncated!), AND
            //   2. EVERY early-born live root (`birth_generation <= lidx_snap_gen + 2`) occupying
            //      an above-bitmap PID in `(u32::MAX + 1)..=effective_base_hi_pid`,
            // then the original base physical root was necessarily bitmap-visible and retired (`>= 1`)!
            let pre_recycle_limit = st.lidx_snap_gen.saturating_add(2);
            let effective_base_hi_pid = if st.disk_gen <= pre_recycle_limit {
                st.lidx_max_pid.min(st.next_id.saturating_sub(1))
            } else {
                st.lidx_max_pid
            };
            let above_bitmap_base_slots = effective_base_hi_pid.saturating_sub(u32::MAX as u64);
            let mut occupied_above_bitmap_base_slots = 0u64;
            if st.physical_root.birth_generation <= pre_recycle_limit
                && st.physical_root.id > u32::MAX as u64
                && st.physical_root.id <= effective_base_hi_pid
            {
                occupied_above_bitmap_base_slots += 1;
            }
            if !st.merkle_root.is_null()
                && st.merkle_root.birth_generation <= pre_recycle_limit
                && st.merkle_root.id > u32::MAX as u64
                && st.merkle_root.id <= effective_base_hi_pid
            {
                occupied_above_bitmap_base_slots += 1;
            }
            let recent_phys_pred_in_bitmap = !st.merkle_root.is_null()
                && st.physical_root.birth_generation > st.lidx_snap_gen
                && st.disk_gen <= st.physical_root.birth_generation.saturating_add(1)
                && st.next_id.saturating_sub(1) <= u32::MAX as u64;
            let base_phys_must_be_bitmap_visible =
                occupied_above_bitmap_base_slots >= above_bitmap_base_slots
                    || recent_phys_pred_in_bitmap;
            if st.physical_root.birth_generation > st.lidx_snap_gen
                && base_phys_must_be_bitmap_visible
                && st.retired_leaves == 0
            {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: physical_root {:?} born after lidx_snap_gen {} with no free above-bitmap base slot (lidx_max_pid={}, occupied_above={occupied_above_bitmap_base_slots}) must have retired_leaves >= 1",
                    st.physical_root, st.lidx_snap_gen, st.lidx_max_pid
                ));
            }
            // Structural `.lidx` capacity & page-range bounds (`src/db.rs:2561-2563, 2886-2892`):
            // - Any live root allocated at or before `lidx_snap_gen + 2` (before post-snapshot
            //   recycling is possible under double-root quarantine `src/alloc.rs:429-467`) can NEVER
            //   belong to the cumulative flat-tree retirement bitmap — even at later `disk_gen`!
            // - Audit #39 P2-1 & Audit #40 P2-4: Furthermore, the LAST flat-tree retirement
            //   occurred at most at `st.physical_root.birth_generation`:
            //     (a) Original base Merkle root `M_snap` (when `merkle_root.birth_generation >
            //         lidx_snap_gen` and `lidx_max_pid <= u32::MAX`) can earliest be retired at
            //         `lidx_snap_gen + 1`, earliest be reclaimed & reallocated into the flat tree
            //         at `lidx_snap_gen + 3`, and earliest be subsequently RETIRED into
            //         `retired_leaves` at `lidx_snap_gen + 4`! Thus whenever
            //         `st.physical_root.birth_generation <= lidx_snap_gen + 3`, `M_snap` remains
            //         1 additional distinct excluded PID in `2..=eligible_base_max_pid` (with
            //         zero double-counting because `early_base_phys` / `early_base_merkle` only
            //         count roots born `<= lidx_snap_gen + 2`, when `M_snap` was still live or
            //         quarantined!).
            //     (b) Whenever `st.physical_root.birth_generation <= lidx_snap_gen + 2`, every
            //         live flat delta leaf in `st.delta_spans` was allocated before recycling, so
            //         any delta leaves forced inside `2..=eligible_base_max_pid` are mutually
            //         disjoint from `retired_leaves`, early roots, and `M_snap`!
            // - Audit #40 P2-5: Any dual-tree root rewritten at `st.disk_gen > 0` retired its
            //   predecessor at `st.disk_gen`, which remains quarantined at `st.disk_gen` inside
            //   `2..st.next_id` disjoint from live roots AND live `delta_spans`!
            // - ALL occupancy comparisons are strictly non-saturating (`occupied + excluded <= avail`)
            //   so impossible root-only over-occupancy is never masked by saturating subtraction!
            let eligible_base_max_pid = st.lidx_max_pid.min(u32::MAX as u64);
            let early_base_phys = u64::from(
                st.physical_root.birth_generation <= pre_recycle_limit
                    && st.physical_root.id <= eligible_base_max_pid,
            );
            let early_base_merkle = u64::from(
                !st.merkle_root.is_null()
                    && st.merkle_root.birth_generation <= pre_recycle_limit
                    && st.merkle_root.id <= eligible_base_max_pid,
            );
            let flat_last_rewrite_pre_recycling =
                st.physical_root.birth_generation <= pre_recycle_limit;
            let flat_last_rewrite_before_merkle_subsequent_retire =
                st.physical_root.birth_generation <= st.lidx_snap_gen.saturating_add(3);
            let extra_base_merkle_bitmap_excl = u64::from(
                flat_last_rewrite_before_merkle_subsequent_retire
                    && !st.merkle_root.is_null()
                    && st.merkle_root.birth_generation > st.lidx_snap_gen
                    && st.lidx_max_pid <= u32::MAX as u64,
            );
            let forced_in_bitmap_deltas = if flat_last_rewrite_pre_recycling {
                let mut live_roots_above_bitmap = 0u64;
                if !st.merkle_root.is_null() {
                    if st.physical_root.id > eligible_base_max_pid {
                        live_roots_above_bitmap += 1;
                    }
                    if st.merkle_root.id > eligible_base_max_pid {
                        live_roots_above_bitmap += 1;
                    }
                }
                let slots_above_bitmap = st
                    .next_id
                    .saturating_sub(1)
                    .saturating_sub(eligible_base_max_pid)
                    .saturating_sub(live_roots_above_bitmap);
                (st.delta_spans as u64).saturating_sub(slots_above_bitmap)
            } else {
                0
            };
            let avail_base_bitmap = eligible_base_max_pid.saturating_sub(1);
            let early_base_roots =
                early_base_phys + early_base_merkle + extra_base_merkle_bitmap_excl;
            let non_leaf_roots = if st.merkle_root.is_null() { 0u64 } else { 2u64 };
            let cur_gen_quarantined_phys = u64::from(
                !st.merkle_root.is_null()
                    && st.physical_root.birth_generation > 0
                    && st.disk_gen <= st.physical_root.birth_generation.saturating_add(1),
            );
            let cur_gen_quarantined_merkle = u64::from(
                !st.merkle_root.is_null()
                    && st.merkle_root.birth_generation > 0
                    && st.disk_gen <= st.merkle_root.birth_generation.saturating_add(1),
            );
            let live_plus_cur_quarantined_roots =
                non_leaf_roots + cur_gen_quarantined_phys + cur_gen_quarantined_merkle;
            let avail_ordinary_pages = st.next_id.saturating_sub(2);
            if st.retired_leaves > MAX_RETIRED_LEAVES
                || (st.retired_leaves as u64)
                    .saturating_add(forced_in_bitmap_deltas)
                    .saturating_add(early_base_roots)
                    > avail_base_bitmap
            {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: retired_leaves {} + forced_deltas {forced_in_bitmap_deltas} + {early_base_roots} excluded roots exceeds cap/bitmap-space ({MAX_RETIRED_LEAVES}, {avail_base_bitmap})",
                    st.retired_leaves
                ));
            }
            if st.delta_spans > MAX_DELTA_LEAF_SPANS
                || (st.delta_spans as u64).saturating_add(live_plus_cur_quarantined_roots)
                    > avail_ordinary_pages
            {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: delta_spans {} + {live_plus_cur_quarantined_roots} live/quarantined roots exceeds cap/page-space ({MAX_DELTA_LEAF_SPANS}, {avail_ordinary_pages})",
                    st.delta_spans
                ));
            }
            if st.disk_gen <= pre_recycle_limit {
                let quarantined_base_merkle = u64::from(
                    !st.merkle_root.is_null() && st.merkle_root.birth_generation > st.lidx_snap_gen,
                );
                let effective_base_max_pid =
                    eligible_base_max_pid.min(st.next_id.saturating_sub(1));
                let mut retired_excluded_roots = 0u64;
                if st.physical_root.id >= 2 && st.physical_root.id <= effective_base_max_pid {
                    retired_excluded_roots += 1;
                }
                if !st.merkle_root.is_null()
                    && st.merkle_root.id >= 2
                    && st.merkle_root.id <= effective_base_max_pid
                {
                    retired_excluded_roots += 1;
                }
                if quarantined_base_merkle == 1 && st.lidx_max_pid <= u32::MAX as u64 {
                    retired_excluded_roots += 1;
                }
                let avail_pre_bitmap = effective_base_max_pid.saturating_sub(1);
                if (st.retired_leaves as u64).saturating_add(retired_excluded_roots)
                    > avail_pre_bitmap
                {
                    return Err(format!(
                        "M58DeltaDisjointAndBounded: pre-recycling retired_leaves {} + {retired_excluded_roots} excluded roots exceeds eligible bitmap range 2..={effective_base_max_pid} (avail={avail_pre_bitmap})",
                        st.retired_leaves
                    ));
                }
                let joint_occupied =
                    (st.retired_leaves as u64).saturating_add(st.delta_spans as u64);
                let extra_pre_cur_phys = u64::from(
                    cur_gen_quarantined_phys == 1
                        && st.physical_root.birth_generation <= st.lidx_snap_gen,
                );
                let extra_pre_merkle =
                    u64::from(quarantined_base_merkle == 1 || cur_gen_quarantined_merkle == 1);
                let excluded_joint_roots = non_leaf_roots + extra_pre_cur_phys + extra_pre_merkle;
                if joint_occupied.saturating_add(excluded_joint_roots) > avail_ordinary_pages {
                    return Err(format!(
                        "M58DeltaDisjointAndBounded: pre-recycling joint pages (retired={} + delta={} + {excluded_joint_roots} roots) exceed available allocator space 2..{} (avail={avail_ordinary_pages})",
                        st.retired_leaves, st.delta_spans, st.next_id
                    ));
                }
            }
        } else if st.lidx_snap_gen != 0
            || st.lidx_bound_gen != 0
            || st.lidx_bound_root != PageRef::NULL
            || st.lidx_max_pid != 0
            || st.retired_leaves != 0
            || st.delta_spans != 0
        {
            return Err(format!(
                "M58DeltaDisjointAndBounded: detached .lidx carries non-canonical metadata: {st:?}"
            ));
        } else if !st.merkle_root.is_null() {
            // Audit #40 P2-5 & #41 P2-4: Detached dual-tree states must also fit live roots +
            // still-quarantined predecessors (born at `disk_gen` or `disk_gen - 1`) inside `2..next_id`!
            let cur_gen_quarantined_phys = u64::from(
                st.physical_root.birth_generation > 0
                    && st.disk_gen <= st.physical_root.birth_generation.saturating_add(1),
            );
            let cur_gen_quarantined_merkle = u64::from(
                st.merkle_root.birth_generation > 0
                    && st.disk_gen <= st.merkle_root.birth_generation.saturating_add(1),
            );
            let needed = 2 + cur_gen_quarantined_phys + cur_gen_quarantined_merkle;
            let avail = st.next_id.saturating_sub(2);
            if needed > avail {
                return Err(format!(
                    "M58DeltaDisjointAndBounded: detached dual-tree roots + current-gen quarantined predecessors ({needed}) exceed 2..{} (avail={avail})",
                    st.next_id
                ));
            }
        }

        if st.crashed
            && (st.lidx_attached
                || !st.ring_chain.is_empty()
                || st.rollback_floor != 0
                || st.ckpt_in_flight != 0
                || st.active_readers != 0)
        {
            return Err(format!(
                "ReaderPinAndCrashDurability violated while crashed: {st:?}"
            ));
        }
        Ok(())
    }

    /// Shared dual-tree persistence/quarantine capacity check for `prev.delta_spans` AND
    /// pre-recycling still-quarantined `prev.retired_leaves`:
    /// - On any commit transition (`AsyncCkptComplete`, `check_post_barrier2_powercut`, or
    ///   `CompactDetachLidx`), EVERY previously live flat delta leaf in `prev.delta_spans` MUST
    ///   either remain live in `next` or enter epoch quarantine (`src/alloc.rs:429-467`). Neither
    ///   outcome allows immediate reuse as a new root or truncation out of the allocator range, so
    ///   all `prev.delta_spans` pages MUST fit inside `2..min(prev.next_id, next.next_id)` after
    ///   excluding all distinct dual-tree previous/next root PIDs in that range!
    /// - Furthermore, during the double-root pre-recycling window (`next.disk_gen <= prev.lidx_snap_gen + 2`),
    ///   ALL `prev.retired_leaves` remain quarantined (cannot have been recycled into roots or
    ///   `prev.delta_spans` AND cannot have been tail-truncated out of `2..next.next_id`), so
    ///   `prev.retired_leaves + prev.delta_spans` MUST jointly fit inside the same shared range!
    fn check_prev_delta_spans_fit(
        prev: &ProjectedM58State,
        next: &ProjectedM58State,
        action: &str,
    ) -> Result<(), String> {
        let pre_recycling =
            prev.lidx_attached && next.disk_gen <= prev.lidx_snap_gen.saturating_add(2);
        let shared_next_id = prev.next_id.min(next.next_id);
        let avail_shared = shared_next_id.saturating_sub(2);
        if prev.merkle_root.is_null() {
            // Audit #41 P2-6 & Audit #42 P2-4: Single-tree formats (v1–v3) enforce BOTH:
            //   1. Pre-recycling retirement persistence & joint occupancy with `prev.delta_spans`
            //      and any freshly allocated `next.physical_root != prev.physical_root`, AND
            //   2. Post-recycling `prev.delta_spans` persistence below `shared_next_id`!
            if !prev.lidx_attached {
                return Ok(());
            }
            let fresh_next_root = u64::from(
                next.physical_root != prev.physical_root
                    && next.physical_root.id >= 2
                    && next.physical_root.id < shared_next_id
                    && next.physical_root.birth_generation == next.disk_gen,
            );
            if !pre_recycling {
                if (prev.delta_spans as u64).saturating_add(fresh_next_root) > avail_shared {
                    return Err(format!(
                        "{action}: single-tree prev.delta_spans {} + fresh_next_root({fresh_next_root}) exceed shared allocator range 2..{shared_next_id} (avail={avail_shared})",
                        prev.delta_spans
                    ));
                }
                return Ok(());
            }
            let mut single_roots = std::collections::BTreeSet::new();
            for pid in [prev.physical_root.id, next.physical_root.id] {
                if pid >= 2 && pid < shared_next_id {
                    single_roots.insert(pid);
                }
            }
            let ret_plus_roots = (prev.retired_leaves as u64).saturating_add(single_roots.len() as u64);
            if ret_plus_roots > avail_shared {
                return Err(format!(
                    "{action}: single-tree pre-recycling prev.retired_leaves {} + roots {single_roots:?} exceed shared allocator range 2..{shared_next_id} (avail={avail_shared})",
                    prev.retired_leaves
                ));
            }
            let ret_plus_delta_plus_fresh = (prev.retired_leaves as u64)
                .saturating_add(prev.delta_spans as u64)
                .saturating_add(fresh_next_root);
            if ret_plus_delta_plus_fresh > avail_shared {
                return Err(format!(
                    "{action}: single-tree pre-recycling prev occupied pages (retired={}, delta={}, fresh_next_root={fresh_next_root}, total={ret_plus_delta_plus_fresh}) exceed shared allocator range 2..{shared_next_id} (avail={avail_shared})",
                    prev.retired_leaves, prev.delta_spans
                ));
            }
            let shared_bitmap_max_pid = prev
                .lidx_max_pid
                .min(u32::MAX as u64)
                .min(shared_next_id.saturating_sub(1));
            let bitmap_roots: std::collections::BTreeSet<u64> = single_roots
                .iter()
                .copied()
                .filter(|&pid| pid <= shared_bitmap_max_pid)
                .collect();
            let avail_bitmap = shared_bitmap_max_pid.saturating_sub(1);
            if (prev.retired_leaves as u64).saturating_add(bitmap_roots.len() as u64) > avail_bitmap
            {
                return Err(format!(
                    "{action}: single-tree pre-recycling prev.retired_leaves {} + roots {bitmap_roots:?} cannot fit in shared bitmap range 2..={shared_bitmap_max_pid} (avail={avail_bitmap})",
                    prev.retired_leaves
                ));
            }
            return Ok(());
        }
        let required = if !prev.lidx_attached {
            0
        } else if pre_recycling {
            (prev.retired_leaves as u64).saturating_add(prev.delta_spans as u64)
        } else {
            prev.delta_spans as u64
        };
        // Audit #38 P2-1 & Audit #39 P2-2:
        // 1. When `prev.lidx_attached && next.disk_gen <= prev.lidx_snap_gen + 2` AND
        //    `prev.merkle_root.birth_generation > prev.lidx_snap_gen`, the base Merkle root
        //    `M_snap` remains quarantined at `next` outside all 4 observed roots.
        // 2. Independently of snapshot age (and even when `.lidx` is detached!), whenever
        //    `prev.disk_gen > 0` and `next.disk_gen == prev.disk_gen + 1`, ANY root freshly
        //    rewritten at `prev.disk_gen` retired its predecessor at `prev.disk_gen`, which MUST
        //    remain quarantined during `next.disk_gen` (`retire_gen + 2 > next.disk_gen`) inside
        //    `2..shared_next_id`!
        //    - For `prev.physical_root` (`P_prev_prev`): excluded whenever `prev.retired_leaves`
        //      is NOT already included in `required` (i.e. `!pre_recycling`, OR
        //      `prev.disk_gen == prev.lidx_snap_gen` where `P_prev_prev` was retired before `.lidx`).
        //    - For `prev.merkle_root` (`M_prev_prev`): unioned (not double-counted) with `M_snap`!
        let next_is_prev_plus_one = prev.disk_gen.checked_add(1) == Some(next.disk_gen);
        let extra_quarantined_base_merkle =
            u64::from(pre_recycling && prev.merkle_root.birth_generation > prev.lidx_snap_gen);
        let extra_prev_gen_phys = u64::from(
            prev.disk_gen > 0
                && prev.physical_root.birth_generation == prev.disk_gen
                && next_is_prev_plus_one
                && (!pre_recycling || prev.disk_gen == prev.lidx_snap_gen),
        );
        let extra_quarantined_merkle = u64::from(
            extra_quarantined_base_merkle == 1
                || (prev.disk_gen > 0
                    && prev.merkle_root.birth_generation == prev.disk_gen
                    && next_is_prev_plus_one),
        );
        let extra_quarantined_roots = extra_prev_gen_phys + extra_quarantined_merkle;
        let mut root_pids = std::collections::BTreeSet::new();
        for pid in [
            prev.physical_root.id,
            prev.merkle_root.id,
            next.physical_root.id,
            next.merkle_root.id,
        ] {
            if pid >= 2 && pid < shared_next_id {
                root_pids.insert(pid);
            }
        }
        let total_needed = required
            .saturating_add(root_pids.len() as u64)
            .saturating_add(extra_quarantined_roots);
        if total_needed > avail_shared {
            return Err(format!(
                "{action}: prev occupied pages (retired={}, delta={}, pre_recycling={pre_recycling}, roots={root_pids:?}, extra_quarantined_roots={extra_quarantined_roots}, total={total_needed}) exceed shared allocator range 2..{shared_next_id} (avail={avail_shared})",
                prev.retired_leaves, prev.delta_spans
            ));
        }
        // During pre-recycling (`next.disk_gen <= prev.lidx_snap_gen + 2`), every entry in
        // `prev.retired_leaves` plus all distinct roots in range plus `M_snap` (when
        // `prev.lidx_max_pid <= u32::MAX`) must ALSO fit inside the narrower bitmap-eligible
        // shared range `2..=min(prev.lidx_max_pid, u32::MAX, shared_next_id - 1)`!
        if pre_recycling {
            let shared_bitmap_max_pid = prev
                .lidx_max_pid
                .min(u32::MAX as u64)
                .min(shared_next_id.saturating_sub(1));
            let bitmap_roots: std::collections::BTreeSet<u64> = root_pids
                .iter()
                .copied()
                .filter(|&pid| pid <= shared_bitmap_max_pid)
                .collect();
            let extra_bitmap_merkle = u64::from(
                extra_quarantined_base_merkle == 1 && prev.lidx_max_pid <= u32::MAX as u64,
            );
            let avail_bitmap = shared_bitmap_max_pid.saturating_sub(1);
            let total_bitmap_needed = (prev.retired_leaves as u64)
                .saturating_add(bitmap_roots.len() as u64)
                .saturating_add(extra_bitmap_merkle);
            if total_bitmap_needed > avail_bitmap {
                return Err(format!(
                    "{action}: pre-recycling prev.retired_leaves {} + roots {bitmap_roots:?} + quarantined_base_merkle={extra_bitmap_merkle} cannot fit in shared bitmap range 2..={shared_bitmap_max_pid} (avail={avail_bitmap})",
                    prev.retired_leaves
                ));
            }
        }
        Ok(())
    }

    /// Strict executable TLA+ `Next` transition validator checking ALL preconditions, exact
    /// postconditions, `checkpoint_lag` floor calculation, `DurableHeightMonotonic`, and EVERY
    /// `UNCHANGED` field for all 12 actions of `M58BaseDeltaReorg.tla`!
    ///
    /// **Explicit Scope & Abstraction Boundary:**
    /// - **Automatic-checkpoint mode:** Models `auto_checkpoint = true` (the production default
    ///   and `M58BaseDeltaReorg.tla` semantics), where `AsyncCkptStart` captures the complete
    ///   sealed prefix `1..rollback_floor`. Manual partial `checkpoint_through(target)` under
    ///   `auto_checkpoint = false` is outside this spec's scope and verified in `tests/async_ckpt.rs`.
    /// - **In scope:** All 12 `M58BaseDeltaReorg.tla` transitions, exact `UNCHANGED` fields,
    ///   checked arithmetic, structural `PageRef`/CoW/epoch-quarantine validity, and M58 `.lidx`
    ///   lifecycle & capacity invariants (`MAX_RETIRED_LEAVES`, `MAX_DELTA_LEAF_SPANS`,
    ///   `min(lidx_max_pid, u32::MAX)` bitmap visibility, no-op preservation, and cap-overflow
    ///   detachment gating).
    /// - **Explicitly out of scope (opaque allocator & B+ tree internals):** `EpochAllocator`
    ///   free-list metadata page counts (`FreeListPage`, `MAX_EXTENTS_PER_PAGE`), hot/cold zone
    ///   allocation policy (`hot_zone_end`), tail-vs-reuse / cross-tree / leaf-before-root PID
    ///   ordering, B+ tree subtree page occupancy, and exact multi-generation page conservation.
    ///   Those allocator/tree invariants are verified directly on the real engine by
    ///   `DoubleRootAndEpochAlloc.tla`, `tests/tla_refinement_trace.rs`,
    ///   `Database::check_consistency`, and VOPR.
    pub fn check_next_step(
        prev: &ProjectedM58State,
        next: &ProjectedM58State,
        action: &str,
        ring_cap: usize,
        checkpoint_lag: usize,
    ) -> Result<(), String> {
        check_invariants(prev, ring_cap)?;
        check_invariants(next, ring_cap)?;

        if next.durable.number < prev.durable.number {
            return Err(format!(
                "DurableHeightMonotonic violated on `{action}`: {} -> {}",
                prev.durable.number, next.durable.number
            ));
        }

        match action {
            "ReaderBegin" => {
                let mut expected = prev.clone();
                if prev.crashed {
                    return Err("ReaderBegin requires ~crashed".into());
                }
                expected.active_readers = prev
                    .active_readers
                    .checked_add(1)
                    .ok_or_else(|| "ReaderBegin active_readers overflow".to_string())?;
                if *next != expected {
                    return Err(format!(
                        "ReaderBegin violated UNCHANGED/postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "ReaderEnd" => {
                if prev.crashed || prev.active_readers == 0 {
                    return Err("ReaderEnd requires ~crashed && active_readers > 0".into());
                }
                let mut expected = prev.clone();
                expected.active_readers = prev
                    .active_readers
                    .checked_sub(1)
                    .ok_or_else(|| "ReaderEnd active_readers underflow".to_string())?;
                if *next != expected {
                    return Err(format!(
                        "ReaderEnd violated UNCHANGED/postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "CommitBlock" => {
                if prev.crashed || next.crashed {
                    return Err("CommitBlock requires ~crashed".into());
                }
                if prev.disk_gen == u64::MAX {
                    return Err("CommitBlock generation budget exhausted (disk_gen == u64::MAX)".into());
                }
                if prev.ring_chain.len().checked_add(1) != Some(next.ring_chain.len()) {
                    return Err("CommitBlock must append exactly 1 overlay".into());
                }
                if next.ring_chain[..prev.ring_chain.len()] != prev.ring_chain[..] {
                    return Err("CommitBlock modified existing ring prefix".into());
                }
                let expected_parent = prev.ring_chain.last().map_or(prev.durable, |(_, b)| *b);
                if next.ring_chain.last().unwrap().0 != expected_parent {
                    return Err("CommitBlock parent != previous head".into());
                }
                let expected_floor = prev
                    .rollback_floor
                    .max(next.ring_chain.len().saturating_sub(checkpoint_lag));
                if expected_floor > prev.rollback_floor
                    && prev.ckpt_in_flight > 0
                    && prev.disk_gen >= u64::MAX - 1
                {
                    return Err(
                        "CommitBlock generation budget exhausted for auto-seal while ckpt_in_flight > 0"
                            .into(),
                    );
                }
                let mut expected = prev.clone();
                expected.ring_chain = next.ring_chain.clone();
                expected.rollback_floor = expected_floor;
                if *next != expected {
                    return Err(format!(
                        "CommitBlock violated floor/UNCHANGED: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "ReorgRollback" => {
                if prev.crashed || prev.ring_chain.len() <= prev.rollback_floor {
                    return Err("ReorgRollback precondition failed".into());
                }
                if next.ring_chain.len() >= prev.ring_chain.len()
                    || next.ring_chain.len() < prev.rollback_floor
                {
                    return Err("ReorgRollback depth out of [1..=(len-floor)] bounds".into());
                }
                let mut expected = prev.clone();
                expected.ring_chain = prev.ring_chain[..next.ring_chain.len()].to_vec();
                if *next != expected {
                    return Err(format!(
                        "ReorgRollback violated UNCHANGED/prefix: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "ExplicitSeal" => {
                if prev.crashed || prev.ring_chain.len() <= prev.rollback_floor {
                    return Err("ExplicitSeal precondition failed".into());
                }
                if prev.disk_gen == u64::MAX
                    || (prev.ckpt_in_flight > 0 && prev.disk_gen >= u64::MAX - 1)
                {
                    return Err(
                        "ExplicitSeal generation budget exhausted to drain sealed work".into(),
                    );
                }
                if next.rollback_floor <= prev.rollback_floor
                    || next.rollback_floor > prev.ring_chain.len()
                {
                    return Err("ExplicitSeal must advance rollback_floor in (floor..=len]".into());
                }
                let mut expected = prev.clone();
                expected.rollback_floor = next.rollback_floor;
                if *next != expected {
                    return Err(format!(
                        "ExplicitSeal violated UNCHANGED: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "AsyncCkptStart" => {
                if prev.crashed || prev.ckpt_in_flight != 0 || prev.rollback_floor == 0 {
                    return Err(
                        "AsyncCkptStart (auto-checkpoint mode) requires ~crashed && ckpt_in_flight == 0 && rollback_floor > 0"
                            .into(),
                    );
                }
                if prev.disk_gen == u64::MAX {
                    return Err(
                        "AsyncCkptStart generation budget exhausted (disk_gen == u64::MAX)".into(),
                    );
                }
                let mut expected = prev.clone();
                expected.ckpt_in_flight = prev.rollback_floor;
                if *next != expected {
                    return Err(format!(
                        "AsyncCkptStart (auto-checkpoint mode) must capture exact full rollback_floor and leave all else UNCHANGED: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "AsyncCkptComplete" => {
                if prev.crashed || next.crashed || prev.ckpt_in_flight == 0 {
                    return Err("AsyncCkptComplete requires ~crashed && ckpt_in_flight > 0".into());
                }
                let k = prev.ckpt_in_flight;
                let expected_next_gen = prev
                    .disk_gen
                    .checked_add(1)
                    .ok_or_else(|| "AsyncCkptComplete disk_gen overflow".to_string())?;
                let expected_floor = prev
                    .rollback_floor
                    .checked_sub(k)
                    .ok_or_else(|| "AsyncCkptComplete rollback_floor underflow".to_string())?;
                if next.disk_gen != expected_next_gen
                    || next.durable != prev.ring_chain[k - 1].1
                    || next.ring_chain != prev.ring_chain[k..]
                    || next.rollback_floor != expected_floor
                    || next.ckpt_in_flight != 0
                    || next.active_readers != prev.active_readers
                {
                    return Err(format!(
                        "AsyncCkptComplete postcondition/UNCHANGED violated: prev={prev:?}, next={next:?}"
                    ));
                }
                // Epoch quarantine: newly retired previous roots MUST remain below `next.next_id`!
                if prev.physical_root.id >= next.next_id
                    || (!prev.merkle_root.is_null() && prev.merkle_root.id >= next.next_id)
                {
                    return Err(format!(
                        "AsyncCkptComplete allocator next_id={} clipped quarantined previous roots (phys={:?}, merkle={:?})",
                        next.next_id, prev.physical_root, prev.merkle_root
                    ));
                }
                // Preserve mandatory Merkle-root presence (v4+ MUST NOT drop merkle_root to NULL!).
                if next.merkle_root.is_null() != prev.merkle_root.is_null() {
                    return Err(format!(
                        "AsyncCkptComplete altered merkle_root presence: prev={:?}, next={:?}",
                        prev.merkle_root, next.merkle_root
                    ));
                }
                // Cross-tree CoW isolation + freshness + lost-update protection (BOTH physical & merkle!):
                // - If `physical_root` is unchanged, `state_root` MUST be unchanged (true no-op)!
                // - If `physical_root` changed, it MUST allocate a distinct page ID disjoint from
                //   BOTH `prev.physical_root.id` AND `prev.merkle_root.id` at `next.disk_gen`!
                if next.physical_root == prev.physical_root {
                    if next.durable.state_root != prev.durable.state_root {
                        return Err(format!(
                            "AsyncCkptComplete lost physical update: physical_root unchanged {:?} while state_root changed {:?} -> {:?}",
                            prev.physical_root, prev.durable.state_root, next.durable.state_root
                        ));
                    }
                } else if next.physical_root.id == prev.physical_root.id
                    || (!prev.merkle_root.is_null() && next.physical_root.id == prev.merkle_root.id)
                    || (!prev.merkle_root.is_null()
                        && next.physical_root.birth_generation != next.disk_gen)
                    || next.physical_root.birth_generation > next.disk_gen
                {
                    return Err(format!(
                        "AsyncCkptComplete invalid physical_root CoW/freshness at disk_gen={}: prev_phys={:?}, prev_merkle={:?}, next_phys={:?}",
                        next.disk_gen, prev.physical_root, prev.merkle_root, next.physical_root
                    ));
                }
                if !next.merkle_root.is_null() {
                    if next.merkle_root == prev.merkle_root {
                        if next.durable.state_root != prev.durable.state_root {
                            return Err(format!(
                                "AsyncCkptComplete lost merkle_root update: merkle_root unchanged {:?} while state_root changed {:?} -> {:?}",
                                prev.merkle_root, prev.durable.state_root, next.durable.state_root
                            ));
                        }
                    } else if next.merkle_root.id == prev.merkle_root.id
                        || next.merkle_root.id == prev.physical_root.id
                        || next.merkle_root.birth_generation != next.disk_gen
                    {
                        return Err(format!(
                            "AsyncCkptComplete invalid merkle_root CoW/freshness at disk_gen={}: prev_phys={:?}, prev_merkle={:?}, next_merkle={:?}",
                            next.disk_gen, prev.physical_root, prev.merkle_root, next.merkle_root
                        ));
                    }
                }
                // M58 `.lidx` lifecycle & retirement-cap gating (`M58BaseDeltaReorg.tla`):
                check_prev_delta_spans_fit(prev, next, "AsyncCkptComplete")?;
                let phys_changed = next.physical_root != prev.physical_root;
                let pre_recycle_limit = prev.lidx_snap_gen.saturating_add(2);
                let eligible_base_max_pid = prev.lidx_max_pid.min(u32::MAX as u64);
                // Audit #38 P2-1: Distinct quarantined base Merkle root `M_snap` whenever
                // `next.disk_gen <= lidx_snap_gen + 2` and `prev.merkle_root` was already born
                // strictly after `lidx_snap_gen`.
                let extra_quarantined_base_merkle = u64::from(
                    prev.lidx_attached
                        && next.disk_gen <= pre_recycle_limit
                        && !prev.merkle_root.is_null()
                        && prev.merkle_root.birth_generation > prev.lidx_snap_gen,
                );
                let extra_bitmap_base_merkle = u64::from(
                    extra_quarantined_base_merkle == 1 && prev.lidx_max_pid <= u32::MAX as u64,
                );
                // Shared effective range for pages newly retired in THIS checkpoint (`prev -> next`):
                // every newly retired committed page MUST exist in `prev`'s allocator (`< prev.next_id`),
                // fit in the `.lidx` bitmap (`<= min(lidx_max_pid, u32::MAX)`), AND remain quarantined
                // below `next.next_id`! (`src/tree.rs:4281,4303-4306,5923-5924`)
                let effective_new_retire_max_pid = eligible_base_max_pid
                    .min(prev.next_id.saturating_sub(1))
                    .min(next.next_id.saturating_sub(1));
                let mut excl_new_ret = std::collections::BTreeSet::new();
                if next.physical_root.id <= effective_new_retire_max_pid {
                    excl_new_ret.insert(next.physical_root.id);
                }
                if !next.merkle_root.is_null()
                    && next.merkle_root.id <= effective_new_retire_max_pid
                {
                    excl_new_ret.insert(next.merkle_root.id);
                }
                if !prev.merkle_root.is_null()
                    && prev.merkle_root.id <= effective_new_retire_max_pid
                {
                    excl_new_ret.insert(prev.merkle_root.id);
                }
                let avail_new_ret = effective_new_retire_max_pid.saturating_sub(1);
                // Audit #40 P2-1 & Audit #41 P2-2: Compute how many quarantined predecessors from
                // `prev.disk_gen` are FORCED into `2..=effective_new_retire_max_pid` after
                // accounting for free shared above-bitmap slots (excluding observed roots above
                // `eligible_base_max_pid`!). Growing `next.next_id` or filling above-bitmap slots
                // with observed roots cannot create extra retired-page capacity!
                let shared_next_id_step = prev.next_id.min(next.next_id);
                let mut step_roots_above_bitmap = std::collections::BTreeSet::new();
                if !prev.merkle_root.is_null() {
                    for pid in [
                        prev.physical_root.id,
                        prev.merkle_root.id,
                        next.physical_root.id,
                        next.merkle_root.id,
                    ] {
                        if pid > eligible_base_max_pid && pid < shared_next_id_step {
                            step_roots_above_bitmap.insert(pid);
                        }
                    }
                }
                let free_shared_above_bitmap = shared_next_id_step
                    .saturating_sub(1)
                    .saturating_sub(eligible_base_max_pid)
                    .saturating_sub(step_roots_above_bitmap.len() as u64);
                let pre_recycling_step = prev.lidx_attached && next.disk_gen <= pre_recycle_limit;
                let step_next_is_prev_plus_one =
                    prev.disk_gen.checked_add(1) == Some(next.disk_gen);
                let prev_gen_phys_pred_excl = u64::from(
                    !prev.merkle_root.is_null()
                        && prev.disk_gen > 0
                        && prev.physical_root.birth_generation == prev.disk_gen
                        && step_next_is_prev_plus_one
                        && (!pre_recycling_step || prev.disk_gen == prev.lidx_snap_gen),
                );
                let prev_gen_merkle_pred_excl = u64::from(
                    extra_bitmap_base_merkle == 0
                        && !prev.merkle_root.is_null()
                        && prev.disk_gen > 0
                        && prev.merkle_root.birth_generation == prev.disk_gen
                        && step_next_is_prev_plus_one,
                );
                let forced_bitmap_prev_preds = (prev_gen_phys_pred_excl + prev_gen_merkle_pred_excl)
                    .saturating_sub(free_shared_above_bitmap);
                let excl_new_ret_count = (excl_new_ret.len() as u64)
                    .saturating_add(extra_bitmap_base_merkle)
                    .saturating_add(forced_bitmap_prev_preds);
                let max_new_retirements = avail_new_ret.saturating_sub(excl_new_ret_count);
                // Audit #41 P2-3 & Audit #42 P2-2: Separate cumulative bitmap non-membership of
                // `M_snap` (valid through `next.physical_root.birth_generation <= lidx_snap_gen + 3`)
                // from allocator quarantine (`<= S + 2`)! Avoid double-counting ONLY if a root born
                // strictly after `S + 2` was actually inserted into `excluded_base_pids`/`excl_detach`
                // inside `2..=eligible_base_max_pid`.
                let any_late_root_in_bitmap_excl = prev.retired_leaves == 0
                    && ((next.physical_root.birth_generation > pre_recycle_limit
                        && next.physical_root.id <= eligible_base_max_pid)
                        || (!next.merkle_root.is_null()
                            && next.merkle_root.birth_generation > pre_recycle_limit
                            && next.merkle_root.id <= eligible_base_max_pid)
                        || (!prev.merkle_root.is_null()
                            && prev.merkle_root.birth_generation > pre_recycle_limit
                            && prev.merkle_root.id <= eligible_base_max_pid));
                let extra_bitmap_merkle_not_retired = u64::from(
                    prev.lidx_attached
                        && next.physical_root.birth_generation <= prev.lidx_snap_gen.saturating_add(3)
                        && !prev.merkle_root.is_null()
                        && prev.merkle_root.birth_generation > prev.lidx_snap_gen
                        && prev.lidx_max_pid <= u32::MAX as u64
                        && !any_late_root_in_bitmap_excl,
                );
                if next.lidx_attached {
                    if !prev.lidx_attached
                        || next.lidx_snap_gen != prev.lidx_snap_gen
                        || next.lidx_bound_gen != next.disk_gen
                        || next.lidx_bound_root != next.physical_root
                        || next.lidx_max_pid != prev.lidx_max_pid
                        || next.retired_leaves < prev.retired_leaves
                    {
                        return Err("AsyncCkptComplete violated M58 .lidx invariants".into());
                    }
                    // When the physical root is rewritten, CoW ALWAYS retires `prev.physical_root.id`
                    // (`src/tree.rs:5924`), and any disappearing delta leaf span (`prev.delta_spans -
                    // next.delta_spans`) is pruned ONLY because its PID was present in the exact
                    // same `retired_physical_pages` list (`src/leaf_dir.rs:610-626`)!
                    // Every retired flat page with `id <= min(lidx_max_pid, u32::MAX)` enters the
                    // cumulative retirement bitmap, establishing a strict lower bound on
                    // `next.retired_leaves` even under earlier-generation PID recycling!
                    let disappeared_deltas =
                        prev.delta_spans.saturating_sub(next.delta_spans) as u64;
                    let max_deltas_above_bitmap = free_shared_above_bitmap;
                    // Audit #41 P2-1 & Audit #42 P2-1: If `prev.physical_root` was rewritten
                    // after `lidx_snap_gen` AND its predecessor `P_prev_prev` remained quarantined
                    // at `prev.disk_gen` (`prev.disk_gen <= prev.physical_root.birth_generation + 1`,
                    // even across an intervening no-op checkpoint!), `P_prev_prev` is strictly
                    // distinct from `prev.physical_root` and all `disappeared_deltas`!
                    let prev_phys_pred_after_snap = u64::from(
                        !prev.merkle_root.is_null()
                            && prev.physical_root.birth_generation > prev.lidx_snap_gen
                            && prev.disk_gen
                                <= prev.physical_root.birth_generation.saturating_add(1),
                    );
                    let min_bitmap_retired_deltas =
                        disappeared_deltas.saturating_sub(max_deltas_above_bitmap);
                    let min_bitmap_deltas_plus_pred = (disappeared_deltas + prev_phys_pred_after_snap)
                        .saturating_sub(max_deltas_above_bitmap);
                    let root_retired_in_bitmap =
                        u64::from(phys_changed && prev.physical_root.id <= eligible_base_max_pid);
                    let min_newly_retired = if prev.merkle_root.is_null() {
                        min_bitmap_retired_deltas.max(root_retired_in_bitmap)
                    } else {
                        min_bitmap_retired_deltas + root_retired_in_bitmap
                    };
                    let min_cumulative_retired = if prev.merkle_root.is_null() {
                        min_newly_retired
                    } else {
                        min_bitmap_deltas_plus_pred + root_retired_in_bitmap
                    };
                    if (next.retired_leaves as u64) < min_cumulative_retired {
                        return Err(format!(
                            "AsyncCkptComplete cumulative retired_leaves {} below mandatory lower bound {} (disappeared_deltas={disappeared_deltas}, prev_phys_pred_after_snap={prev_phys_pred_after_snap}, max_above_bitmap={max_deltas_above_bitmap}, prev_root_in_bitmap={root_retired_in_bitmap})",
                            next.retired_leaves, min_cumulative_retired
                        ));
                    }
                    // Under double-root epoch quarantine (`src/db.rs:652-665`, `src/alloc.rs:429-467`),
                    // for any attached `.lidx` built at `S = prev.lidx_snap_gen`, pages first retired
                    // at `S + 1` remain quarantined through allocation of `S + 2` (`safe_floor <= S`,
                    // because the alternate root slot still holds `S`), and can FIRST be recycled at
                    // `S + 3`. Furthermore, because CoW always rewrites `physical_root` on every
                    // non-no-op flat update (`src/db.rs:2526-2533`), EVERY live flat page in `prev`
                    // (both `prev.physical_root` and every leaf in `prev.delta_spans`) has
                    // `birth_generation <= prev.physical_root.birth_generation`. Therefore whenever
                    // `prev.physical_root.birth_generation <= S + 2` (covering BOTH `prev.disk_gen <= S + 2`
                    // AND intervening no-op checkpoints!), NO entry in `prev.retired_leaves` can
                    // simultaneously be live in `prev` — every mandatory bitmap retirement in
                    // `prev -> next` MUST be a NEW entry!
                    let newly_retired_check = (next.retired_leaves - prev.retired_leaves) as u64;
                    if prev.physical_root.birth_generation <= prev.lidx_snap_gen.saturating_add(2)
                        && newly_retired_check < min_newly_retired
                    {
                        return Err(format!(
                            "AsyncCkptComplete pre-recycling-window newly_retired {} below mandatory lower bound {} (prev_root_birth_gen={}, prev.disk_gen={}, snap_gen={}, disappeared_deltas={disappeared_deltas}, prev_root_in_bitmap={root_retired_in_bitmap})",
                            newly_retired_check,
                            min_newly_retired,
                            prev.physical_root.birth_generation,
                            prev.disk_gen,
                            prev.lidx_snap_gen
                        ));
                    }
                    // Transition-specific `.lidx` capacity bounds (`src/db.rs:2561-2563, 2886-2892`):
                    // 1. Live `delta_spans` in `2..next.next_id` MUST exclude BOTH current dual-tree
                    //    roots AND any distinct previous roots newly quarantined in this checkpoint!
                    let mut excluded_delta_pids = std::collections::BTreeSet::new();
                    if !next.merkle_root.is_null() {
                        excluded_delta_pids.insert(next.physical_root.id);
                        excluded_delta_pids.insert(next.merkle_root.id);
                    }
                    if prev.physical_root != next.physical_root {
                        excluded_delta_pids.insert(prev.physical_root.id);
                    }
                    if !prev.merkle_root.is_null() && prev.merkle_root != next.merkle_root {
                        excluded_delta_pids.insert(prev.merkle_root.id);
                    }
                    let max_step_delta_pages = next
                        .next_id
                        .saturating_sub(2)
                        .saturating_sub(excluded_delta_pids.len() as u64);
                    if (next.delta_spans as u64) > max_step_delta_pages {
                        return Err(format!(
                            "AsyncCkptComplete delta_spans {} exceeds transition page-space {} (next_id={}, excluded_roots={excluded_delta_pids:?})",
                            next.delta_spans, max_step_delta_pages, next.next_id
                        ));
                    }
                    // 2. Flat `retired_leaves` in `2..=min(lidx_max_pid, u32::MAX)` MUST exclude
                    //    continuously-live base `next.physical_root` AND any base Merkle root
                    //    (`prev.merkle_root` or `next.merkle_root` with `birth_gen <= lidx_snap_gen`),
                    //    since Merkle retirements are tracked separately from flat `.lidx` retirements!
                    let mut excluded_base_pids = std::collections::BTreeSet::new();
                    if next.physical_root.birth_generation <= next.lidx_snap_gen
                        && next.physical_root.id <= eligible_base_max_pid
                    {
                        excluded_base_pids.insert(next.physical_root.id);
                    }
                    if !prev.merkle_root.is_null()
                        && prev.merkle_root.birth_generation <= prev.lidx_snap_gen
                        && prev.merkle_root.id <= eligible_base_max_pid
                    {
                        excluded_base_pids.insert(prev.merkle_root.id);
                    }
                    if !next.merkle_root.is_null()
                        && next.merkle_root.birth_generation <= next.lidx_snap_gen
                        && next.merkle_root.id <= eligible_base_max_pid
                    {
                        excluded_base_pids.insert(next.merkle_root.id);
                    }
                    // Any root allocated before post-snapshot recycling becomes possible
                    // (`prev.retired_leaves == 0` OR `birth_generation <= lidx_snap_gen + 2` under
                    // double-root quarantine `src/db.rs:652-665`, `src/alloc.rs:429-467`) CANNOT
                    // belong to the cumulative flat retirement bitmap!
                    if next.physical_root.id <= eligible_base_max_pid
                        && (prev.retired_leaves == 0
                            || next.physical_root.birth_generation <= pre_recycle_limit)
                    {
                        excluded_base_pids.insert(next.physical_root.id);
                    }
                    if !next.merkle_root.is_null()
                        && next.merkle_root.id <= eligible_base_max_pid
                        && (prev.retired_leaves == 0
                            || next.merkle_root.birth_generation <= pre_recycle_limit)
                    {
                        excluded_base_pids.insert(next.merkle_root.id);
                    }
                    if !prev.merkle_root.is_null()
                        && prev.merkle_root.id <= eligible_base_max_pid
                        && (prev.retired_leaves == 0
                            || prev.merkle_root.birth_generation <= pre_recycle_limit)
                    {
                        excluded_base_pids.insert(prev.merkle_root.id);
                    }
                    let avail_step_base = eligible_base_max_pid.saturating_sub(1);
                    let step_excl_count = (excluded_base_pids.len() as u64)
                        .saturating_add(extra_bitmap_merkle_not_retired);
                    if (next.retired_leaves as u64).saturating_add(step_excl_count)
                        > avail_step_base
                    {
                        return Err(format!(
                            "AsyncCkptComplete retired_leaves {} + {step_excl_count} excluded roots exceeds transition base page-space {avail_step_base} (eligible_max_pid={eligible_base_max_pid}, excluded={excluded_base_pids:?}, bitmap_merkle_not_retired={extra_bitmap_merkle_not_retired})",
                            next.retired_leaves
                        ));
                    }
                    // 3. Universal newly-retired & joint capacity bounds (APPLIES TO EVERY
                    //    ATTACHED CHECKPOINT — both fresh AND later checkpoints, while preserving
                    //    legitimate recycling of previously retired base PIDs!):
                    //    - Every newly retired flat page (`newly_retired = next.retired_leaves - prev.retired_leaves`)
                    //      lives in `2..=min(eligible_base_max_pid, prev.next_id - 1, next.next_id - 1)`
                    //      and is strictly disjoint from `{next.physical_root, next.merkle_root, prev.merkle_root}`
                    //      plus any quarantined `M_snap`.
                    //    - In `2..next.next_id`, `newly_retired` (or cumulative `next.retired_leaves`
                    //      when `next.disk_gen <= lidx_snap_gen + 2`, before any recycling is possible!),
                    //      `next.delta_spans` (live flat delta leaves at `next`), and the non-flat
                    //      roots `{next.physical_root, next.merkle_root, prev.merkle_root}` (plus
                    //      `prev.physical_root` when above `eligible_base_max_pid` and any
                    //      quarantined `M_snap`) are ALL pairwise disjoint subsets of `2..next.next_id`!
                    let newly_retired = (next.retired_leaves - prev.retired_leaves) as u64;
                    let retired_in_effective_range = if next.disk_gen <= pre_recycle_limit {
                        next.retired_leaves as u64
                    } else {
                        newly_retired
                    };
                    if retired_in_effective_range.saturating_add(excl_new_ret_count) > avail_new_ret
                    {
                        return Err(format!(
                            "AsyncCkptComplete retired({retired_in_effective_range}) + {excl_new_ret_count} excluded roots exceeds effective retirement range {avail_new_ret} (max_pid={effective_new_retire_max_pid}, excluded={excl_new_ret:?}, quarantined_base_merkle={extra_bitmap_base_merkle})"
                        ));
                    }
                    let pre_recycling_next = next.disk_gen <= pre_recycle_limit;
                    let mut joint_excl_pids = std::collections::BTreeSet::new();
                    if !next.merkle_root.is_null() {
                        joint_excl_pids.insert(next.physical_root.id);
                        joint_excl_pids.insert(next.merkle_root.id);
                    }
                    if !prev.merkle_root.is_null() {
                        joint_excl_pids.insert(prev.merkle_root.id);
                    }
                    // Audit #40 P2-2: Whenever `prev.physical_root` was replaced, it is ALWAYS
                    // retired & quarantined at `next.disk_gen`! Reserve it explicitly whenever
                    // `retired_for_joint` cannot already account for it (either it lives above
                    // `eligible_base_max_pid`, OR `!pre_recycling_next && newly_retired == 0`
                    // because a recycled PID was already set in `prev.retired_leaves`!).
                    if phys_changed
                        && (prev.physical_root.id > eligible_base_max_pid
                            || (!pre_recycling_next && newly_retired == 0))
                    {
                        joint_excl_pids.insert(prev.physical_root.id);
                    }
                    let avail_joint = next.next_id.saturating_sub(2);
                    // Audit #39 P2-2: Independently of snapshot age, any root rewritten at
                    // `prev.disk_gen > 0` retired its predecessor at `prev.disk_gen`, which
                    // remains quarantined at `next.disk_gen = prev.disk_gen + 1` in `2..next.next_id`!
                    let extra_joint_prev_gen_phys = u64::from(
                        !prev.merkle_root.is_null()
                            && prev.disk_gen > 0
                            && prev.physical_root.birth_generation == prev.disk_gen
                            && step_next_is_prev_plus_one
                            && (!pre_recycling_next || prev.disk_gen == prev.lidx_snap_gen),
                    );
                    let extra_joint_merkle = u64::from(
                        extra_quarantined_base_merkle == 1
                            || (!prev.merkle_root.is_null()
                                && prev.disk_gen > 0
                                && prev.merkle_root.birth_generation == prev.disk_gen
                                && step_next_is_prev_plus_one),
                    );
                    let joint_excl_count = (joint_excl_pids.len() as u64)
                        .saturating_add(extra_joint_prev_gen_phys)
                        .saturating_add(extra_joint_merkle);
                    let retired_for_joint = if pre_recycling_next {
                        next.retired_leaves as u64
                    } else {
                        newly_retired
                    };
                    let joint_used = retired_for_joint
                        .saturating_add(next.delta_spans as u64)
                        .saturating_add(joint_excl_count);
                    if joint_used > avail_joint {
                        return Err(format!(
                            "AsyncCkptComplete joint retired({retired_for_joint}) + delta({}) + {joint_excl_count} roots = {joint_used} exceeds page-space {avail_joint} (next_id={}, excluded={joint_excl_pids:?}, extra_prev_phys={extra_joint_prev_gen_phys}, extra_merkle={extra_joint_merkle})",
                            next.delta_spans, next.next_id
                        ));
                    }
                    // On an unchanged-physical-root no-op checkpoint, neither retired leaves nor
                    // delta spans may change!
                    if !phys_changed
                        && (next.retired_leaves != prev.retired_leaves
                            || next.delta_spans != prev.delta_spans)
                    {
                        return Err(format!(
                            "AsyncCkptComplete no-op checkpoint altered .lidx retired/delta counts: prev=({}, {}), next=({}, {})",
                            prev.retired_leaves,
                            prev.delta_spans,
                            next.retired_leaves,
                            next.delta_spans
                        ));
                    }
                } else if prev.lidx_attached {
                    // Unchanged physical root retires 0 leaves -> detachment is ALWAYS illegal!
                    if !phys_changed {
                        return Err(
                            "AsyncCkptComplete illegal .lidx detachment on unchanged-physical-root no-op checkpoint"
                                .into(),
                        );
                    }
                    // Without an intervening `DetachLidx`, `.lidx` may detach during checkpoint
                    // ONLY when the reachable post-checkpoint flat retirement count can actually
                    // exceed `MAX_RETIRED_LEAVES`, bounded by BOTH:
                    //   (a) Total eligible base range `2..=min(lidx_max_pid, u32::MAX)` minus non-retirable roots, AND
                    //   (b) `prev.retired_leaves + max_new_retirements` where new retirements MUST
                    //       live inside `2..=min(eligible_base_max_pid, prev.next_id - 1, next.next_id - 1)`!
                    let mut excl_detach = std::collections::BTreeSet::new();
                    if !prev.merkle_root.is_null()
                        && prev.merkle_root.birth_generation <= prev.lidx_snap_gen
                        && prev.merkle_root.id <= eligible_base_max_pid
                    {
                        excl_detach.insert(prev.merkle_root.id);
                    }
                    if next.physical_root.id <= eligible_base_max_pid
                        && (prev.retired_leaves == 0
                            || next.physical_root.birth_generation <= pre_recycle_limit)
                    {
                        excl_detach.insert(next.physical_root.id);
                    }
                    if !next.merkle_root.is_null()
                        && next.merkle_root.id <= eligible_base_max_pid
                        && (prev.retired_leaves == 0
                            || next.merkle_root.birth_generation <= pre_recycle_limit)
                    {
                        excl_detach.insert(next.merkle_root.id);
                    }
                    if !prev.merkle_root.is_null()
                        && prev.merkle_root.id <= eligible_base_max_pid
                        && (prev.retired_leaves == 0
                            || prev.merkle_root.birth_generation <= pre_recycle_limit)
                    {
                        excl_detach.insert(prev.merkle_root.id);
                    }
                    let max_base_pages = eligible_base_max_pid
                        .saturating_sub(1)
                        .saturating_sub((excl_detach.len() as u64) + extra_bitmap_merkle_not_retired);
                    // Through `next.disk_gen <= lidx_snap_gen + 2` (pre-recycling window), ALL
                    // cumulative retired pages remain quarantined and MUST fit inside the shared
                    // effective allocator range (`max_new_retirements`) — they cannot have been
                    // tail-truncated out of `2..next.next_id`!
                    let max_from_range = if next.disk_gen <= pre_recycle_limit {
                        max_new_retirements
                    } else {
                        (prev.retired_leaves as u64).saturating_add(max_new_retirements)
                    };
                    let max_reachable_retired = max_base_pages.min(max_from_range);
                    if max_reachable_retired <= MAX_RETIRED_LEAVES as u64 {
                        return Err(format!(
                            "AsyncCkptComplete unexplained .lidx detachment (max_reachable={max_reachable_retired} <= MAX_RETIRED_LEAVES={MAX_RETIRED_LEAVES}, max_base={max_base_pages}, prev_ret={}, max_new={max_new_retirements})",
                            prev.retired_leaves
                        ));
                    }
                }
            }
            "RebuildLidx" => {
                // Production `Database::build_leaf_directory` allows BOTH initial build (`!lidx_attached`)
                // AND atomic attached-to-attached refresh (`lidx_attached && lidx_snap_gen < disk_gen`),
                // serialized with checkpoints (`ckpt_in_flight == 0`).
                if prev.crashed
                    || prev.ckpt_in_flight != 0
                    || (prev.lidx_attached && prev.lidx_snap_gen == prev.disk_gen)
                {
                    return Err(
                        "RebuildLidx requires ~crashed && ckpt_in_flight == 0 && (~lidx_attached || lidx_snap_gen < disk_gen)"
                            .into(),
                    );
                }
                let mut expected = prev.clone();
                expected.lidx_attached = true;
                expected.lidx_snap_gen = prev.disk_gen;
                expected.lidx_bound_gen = prev.disk_gen;
                expected.lidx_bound_root = prev.physical_root;
                expected.lidx_max_pid = prev
                    .next_id
                    .checked_sub(1)
                    .ok_or_else(|| "RebuildLidx next_id underflow".to_string())?;
                expected.retired_leaves = 0;
                expected.delta_spans = 0;
                if *next != expected {
                    return Err(format!(
                        "RebuildLidx violated UNCHANGED/postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "DetachLidx" => {
                if prev.crashed || !prev.lidx_attached {
                    return Err("DetachLidx requires ~crashed && lidx_attached".into());
                }
                let mut expected = prev.clone();
                expected.lidx_attached = false;
                expected.lidx_snap_gen = 0;
                expected.lidx_bound_gen = 0;
                expected.lidx_bound_root = PageRef::NULL;
                expected.lidx_max_pid = 0;
                expected.retired_leaves = 0;
                expected.delta_spans = 0;
                if *next != expected {
                    return Err(format!(
                        "DetachLidx violated UNCHANGED/postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "CompactDetachLidx" => {
                // Production `compact_underfilled_pages` + `replace_disk_version` permits
                // compaction even while a sealed backlog (`rollback_floor > 0`) awaits checkpoint
                // capture, preserving `rollback_floor` unchanged while `ckpt_in_flight == 0`.
                if prev.crashed || next.crashed || prev.ckpt_in_flight != 0 {
                    return Err("CompactDetachLidx requires ~crashed && ckpt_in_flight == 0".into());
                }
                if prev.rollback_floor > 0 && prev.disk_gen >= u64::MAX - 1 {
                    return Err(
                        "CompactDetachLidx generation budget exhausted with sealed rollback_floor > 0"
                            .into(),
                    );
                }
                // Epoch quarantine: newly retired previous roots MUST remain below `next.next_id`!
                if prev.physical_root.id >= next.next_id
                    || (!prev.merkle_root.is_null() && prev.merkle_root.id >= next.next_id)
                {
                    return Err(format!(
                        "CompactDetachLidx allocator next_id={} clipped quarantined previous roots (phys={:?}, merkle={:?})",
                        next.next_id, prev.physical_root, prev.merkle_root
                    ));
                }
                if next.merkle_root.is_null() != prev.merkle_root.is_null() {
                    return Err(format!(
                        "CompactDetachLidx altered merkle_root presence: prev={:?}, next={:?}",
                        prev.merkle_root, next.merkle_root
                    ));
                }
                let expected_next_gen = prev
                    .disk_gen
                    .checked_add(1)
                    .ok_or_else(|| "CompactDetachLidx disk_gen overflow".to_string())?;
                check_prev_delta_spans_fit(prev, next, "CompactDetachLidx")?;
                // Cross-tree CoW isolation + freshness: at least one tree (flat or merkle) MUST
                // be rewritten, and every changed root MUST allocate a distinct page ID disjoint
                // from BOTH previous roots at `disk_gen + 1`!
                let phys_changed = next.physical_root != prev.physical_root;
                let merkle_changed = next.merkle_root != prev.merkle_root;
                if !phys_changed && !merkle_changed {
                    return Err(format!(
                        "CompactDetachLidx must rewrite at least one tree root (flat or merkle): prev_phys={:?}, prev_merkle={:?}",
                        prev.physical_root, prev.merkle_root
                    ));
                }
                if phys_changed
                    && (next.physical_root.id == prev.physical_root.id
                        || (!prev.merkle_root.is_null()
                            && next.physical_root.id == prev.merkle_root.id)
                        || next.physical_root.birth_generation != expected_next_gen)
                {
                    return Err(format!(
                        "CompactDetachLidx invalid physical_root CoW/freshness: prev_phys={:?}, prev_merkle={:?}, next_phys={:?}",
                        prev.physical_root, prev.merkle_root, next.physical_root
                    ));
                }
                if merkle_changed
                    && (prev.merkle_root.is_null()
                        || next.merkle_root.is_null()
                        || next.merkle_root.id == prev.merkle_root.id
                        || next.merkle_root.id == prev.physical_root.id
                        || next.merkle_root.birth_generation != expected_next_gen)
                {
                    return Err(format!(
                        "CompactDetachLidx invalid merkle_root CoW/freshness: prev_phys={:?}, prev_merkle={:?}, next_merkle={:?}",
                        prev.physical_root, prev.merkle_root, next.merkle_root
                    ));
                }
                let mut expected = prev.clone();
                expected.disk_gen = expected_next_gen;
                expected.physical_root = next.physical_root;
                expected.merkle_root = next.merkle_root;
                expected.next_id = next.next_id;
                expected.lidx_attached = false;
                expected.lidx_snap_gen = 0;
                expected.lidx_bound_gen = 0;
                expected.lidx_bound_root = PageRef::NULL;
                expected.lidx_max_pid = 0;
                expected.retired_leaves = 0;
                expected.delta_spans = 0;
                if *next != expected {
                    return Err(format!(
                        "CompactDetachLidx violated UNCHANGED/postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "PowerCut" => {
                if prev.crashed {
                    return Err("PowerCut requires ~prev.crashed".into());
                }
                let expected = ProjectedM58State {
                    disk_gen: prev.disk_gen,
                    durable: prev.durable,
                    physical_root: prev.physical_root,
                    merkle_root: prev.merkle_root,
                    next_id: prev.next_id,
                    ring_chain: Vec::new(),
                    rollback_floor: 0,
                    ckpt_in_flight: 0,
                    lidx_attached: false,
                    lidx_snap_gen: 0,
                    lidx_bound_gen: 0,
                    lidx_bound_root: PageRef::NULL,
                    lidx_max_pid: 0,
                    retired_leaves: 0,
                    delta_spans: 0,
                    active_readers: 0,
                    crashed: true,
                };
                if *next != expected {
                    return Err(format!(
                        "PowerCut violated postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            "Recover" => {
                if !prev.crashed {
                    return Err("Recover requires prev.crashed".into());
                }
                let mut expected = prev.clone();
                expected.crashed = false;
                if *next != expected || next.lidx_tuple().0 {
                    return Err(format!(
                        "Recover violated UNCHANGED/postcondition: got {next:?}, expected {expected:?}"
                    ));
                }
            }
            other => return Err(format!("unregistered M58BaseDeltaReorg action `{other}`")),
        }
        Ok(())
    }

    /// Projected metadata of an actual `precomputed_lidx` built after Barrier-2 and before `pub_lock`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PrecomputedLidxMeta {
        pub snap_gen: u64,
        pub bound_gen: u64,
        pub bound_root: PageRef,
        pub max_pid: u64,
        pub retired_leaves: usize,
        pub delta_spans: usize,
    }

    /// Validate crash recovery (`Database::open`) with optional automatic `.lidx` sidecar loading
    /// (`src/db.rs:5034-5054`):
    /// - If no matching sidecar is attached (`!recovered.lidx_attached`), validates a direct
    ///   `crashed --[Recover]--> recovered` step.
    /// - If `Database::open` automatically loads a matching persisted `.lidx` sidecar
    ///   (`recovered.lidx_attached`), validates the exact 2-step TLA+ refinement sequence
    ///   `crashed --[Recover]--> detached_recovered --[RebuildLidx]--> recovered`,
    ///   which strictly rejects ANY stale or mismatched sidecar (`snap_gen != disk_gen`,
    ///   `bound_root != physical_root`, non-zero `retired_leaves`/`delta_spans`, or wrong `max_pid`)!
    pub fn check_recover_with_optional_lidx_sidecar(
        crashed: &ProjectedM58State,
        recovered: &ProjectedM58State,
        ring_cap: usize,
        checkpoint_lag: usize,
    ) -> Result<(), String> {
        if !recovered.lidx_attached {
            return check_next_step(crashed, recovered, "Recover", ring_cap, checkpoint_lag);
        }
        let mut mid_detached = recovered.clone();
        mid_detached.lidx_attached = false;
        mid_detached.lidx_snap_gen = 0;
        mid_detached.lidx_bound_gen = 0;
        mid_detached.lidx_bound_root = PageRef::NULL;
        mid_detached.lidx_max_pid = 0;
        mid_detached.retired_leaves = 0;
        mid_detached.delta_spans = 0;
        check_next_step(crashed, &mid_detached, "Recover", ring_cap, checkpoint_lag)?;
        check_next_step(&mid_detached, recovered, "RebuildLidx", ring_cap, checkpoint_lag)?;
        Ok(())
    }

    /// Validate a `PowerCut` occurring strictly AFTER Barrier-2 durable root sync and BEFORE
    /// in-memory `ReorgRing::rebase_after_checkpoint`:
    ///
    /// Because Barrier-2 is the durability linearization point of `AsyncCkptComplete`, a crash in
    /// this window refines the exact 2-step TLA+ sequence:
    ///   `prev --[AsyncCkptComplete]--> committed --[PowerCut]--> crashed_media`!
    ///
    /// Uses the REAL projected `precomputed_lidx` metadata for `committed` and REJECTS unexplained
    /// `.lidx` detachment when `prev.lidx_attached` is true!
    pub fn check_post_barrier2_powercut(
        prev: &ProjectedM58State,
        crashed_media: &ProjectedM58State,
        precomputed_lidx: Option<PrecomputedLidxMeta>,
        ring_cap: usize,
        checkpoint_lag: usize,
    ) -> Result<(), String> {
        check_invariants(prev, ring_cap)?;
        check_invariants(crashed_media, ring_cap)?;
        if prev.crashed || prev.ckpt_in_flight == 0 {
            return Err("Post-Barrier-2 PowerCut requires ~prev.crashed && ckpt_in_flight > 0".into());
        }
        let (
            lidx_attached,
            lidx_snap_gen,
            lidx_bound_gen,
            lidx_bound_root,
            lidx_max_pid,
            retired_leaves,
            delta_spans,
        ) = match (prev.lidx_attached, precomputed_lidx) {
            (true, Some(m)) => (
                true,
                m.snap_gen,
                m.bound_gen,
                m.bound_root,
                m.max_pid,
                m.retired_leaves,
                m.delta_spans,
            ),
            (false, _) => (false, 0, 0, PageRef::NULL, 0, 0, 0),
            (true, None) => {
                // Defer full retirement-cap reachability & no-op detachment checks to
                // `check_next_step(prev, &committed, "AsyncCkptComplete", ...)` right below,
                // guaranteeing a single source of truth with zero formula drift!
                (false, 0, 0, PageRef::NULL, 0, 0, 0)
            }
        };
        let k = prev.ckpt_in_flight;
        let expected_floor = prev
            .rollback_floor
            .checked_sub(k)
            .ok_or_else(|| "Post-Barrier-2 PowerCut rollback_floor underflow".to_string())?;
        let committed = ProjectedM58State {
            disk_gen: crashed_media.disk_gen,
            durable: crashed_media.durable,
            physical_root: crashed_media.physical_root,
            merkle_root: crashed_media.merkle_root,
            next_id: crashed_media.next_id,
            ring_chain: prev.ring_chain[k..].to_vec(),
            rollback_floor: expected_floor,
            ckpt_in_flight: 0,
            lidx_attached,
            lidx_snap_gen,
            lidx_bound_gen,
            lidx_bound_root,
            lidx_max_pid,
            retired_leaves,
            delta_spans,
            active_readers: prev.active_readers,
            crashed: false,
        };
        check_next_step(prev, &committed, "AsyncCkptComplete", ring_cap, checkpoint_lag)?;
        check_next_step(&committed, crashed_media, "PowerCut", ring_cap, checkpoint_lag)?;
        Ok(())
    }
}

pub mod codeslab_oracle {
    use ethrexdb::{AccountHash, CodeSlab, EMPTY_KECCAK_HASH, EthrexStateView, H256, keccak256};

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct CodeCompletenessReport {
        pub live_accounts_checked: usize,
        pub contract_accounts_checked: usize,
        pub non_empty_codes_verified: usize,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum CodeCompletenessViolation {
        MissingCode {
            account: AccountHash,
            code_hash: H256,
        },
        HashMismatch {
            account: AccountHash,
            expected: H256,
            actual: H256,
        },
        ScrubError(String),
        StorageError(String),
    }

    /// Exhaustive single-snapshot Reverse Reachable-Account `CodeSlab` Completeness Oracle.
    ///
    /// Uses `EthrexStateView::visit_live_accounts` (ONE pinned `ReadSnapshot` boundary, strictly
    /// `O(overlay_accounts)` RAM — zero per-contract hash set, ZERO caller-supplied candidate list!)
    /// to verify that EVERY reachable account with `code_hash != EMPTY_KECCAK_HASH` has its
    /// verified bytecode present in `CodeSlab` with `keccak256(bytecode) == code_hash`.
    pub fn verify_reachable_codeslab_completeness(
        view: &EthrexStateView,
        slab: &CodeSlab,
        deep_scrub_slab: bool,
    ) -> Result<CodeCompletenessReport, CodeCompletenessViolation> {
        if deep_scrub_slab {
            slab.scrub_all()
                .map_err(|e| CodeCompletenessViolation::ScrubError(e.to_string()))?;
        }

        let mut live_accounts_checked = 0usize;
        let mut contract_accounts_checked = 0usize;
        let mut non_empty_codes_verified = 0usize;
        let mut violation: Option<CodeCompletenessViolation> = None;

        view.visit_live_accounts(|acct, acct_state| {
            if violation.is_some() {
                return Ok(());
            }
            live_accounts_checked += 1;
            let ch = acct_state.code_hash;
            if ch != EMPTY_KECCAK_HASH {
                contract_accounts_checked += 1;
                if !slab.contains(ch) {
                    violation = Some(CodeCompletenessViolation::MissingCode {
                        account: acct,
                        code_hash: ch,
                    });
                    return Ok(());
                }
                match slab.get(ch) {
                    Ok(Some(bytes)) => {
                        let actual = keccak256(&bytes);
                        if actual != ch {
                            violation = Some(CodeCompletenessViolation::HashMismatch {
                                account: acct,
                                expected: ch,
                                actual,
                            });
                            return Ok(());
                        }
                        non_empty_codes_verified += 1;
                    }
                    Ok(None) => {
                        violation = Some(CodeCompletenessViolation::MissingCode {
                            account: acct,
                            code_hash: ch,
                        });
                        return Ok(());
                    }
                    Err(e) => {
                        violation = Some(CodeCompletenessViolation::StorageError(e.to_string()));
                        return Ok(());
                    }
                }
            }
            Ok(())
        })
        .map_err(|e| CodeCompletenessViolation::StorageError(e.to_string()))?;

        if let Some(v) = violation {
            return Err(v);
        }

        Ok(CodeCompletenessReport {
            live_accounts_checked,
            contract_accounts_checked,
            non_empty_codes_verified,
        })
    }
}

/// 100% Independent Pure-Rust Ethereum Yellow Paper Appendix D MPT & RLP Reference Oracle.
///
/// Uses ZERO `ethrexdb::merkle_v2` and ZERO `ethrexdb::codec` helpers — computes Keccak-256,
/// RLP encoding, hex-prefix (HP) encoding, and radix-16 MPT roots directly from first principles.
pub mod yellow_paper {
    use std::collections::BTreeMap;

    use ethrexdb::{AccountHash, AccountState, H256, SlotHash, U256};
    use tiny_keccak::{Hasher, Keccak};

    pub fn indep_keccak256(data: &[u8]) -> H256 {
        let mut h = Keccak::v256();
        h.update(data);
        let mut out = [0u8; 32];
        h.finalize(&mut out);
        H256(out)
    }

    /// Independently computed Ethereum Yellow Paper empty trie root `keccak256(RLP("")) = keccak256([0x80])`.
    pub fn empty_trie_root() -> H256 {
        indep_keccak256(&rlp_encode_bytes(&[]))
    }

    pub fn rlp_encode_bytes(data: &[u8]) -> Vec<u8> {
        if data.len() == 1 && data[0] < 0x80 {
            vec![data[0]]
        } else if data.len() <= 55 {
            let mut out = Vec::with_capacity(1 + data.len());
            out.push(0x80 + data.len() as u8);
            out.extend_from_slice(data);
            out
        } else {
            let len_bytes = data.len().to_be_bytes();
            let len_be = strip_leading_zeros(&len_bytes);
            let mut out = Vec::with_capacity(1 + len_be.len() + data.len());
            out.push(0xb7 + len_be.len() as u8);
            out.extend_from_slice(len_be);
            out.extend_from_slice(data);
            out
        }
    }

    pub fn rlp_encode_list(items: &[Vec<u8>]) -> Vec<u8> {
        let payload_len: usize = items.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(payload_len + 9);
        if payload_len <= 55 {
            out.push(0xc0 + payload_len as u8);
        } else {
            let len_bytes = payload_len.to_be_bytes();
            let len_be = strip_leading_zeros(&len_bytes);
            out.push(0xf7 + len_be.len() as u8);
            out.extend_from_slice(len_be);
        }
        for item in items {
            out.extend_from_slice(item);
        }
        out
    }

    fn strip_leading_zeros(bytes: &[u8]) -> &[u8] {
        let first_nz = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
        &bytes[first_nz..]
    }

    pub fn encode_storage_slot_rlp(val: U256) -> Vec<u8> {
        rlp_encode_bytes(strip_leading_zeros(val.as_be_bytes()))
    }

    pub fn encode_account_rlp(acct: &AccountState) -> Vec<u8> {
        let items = vec![
            rlp_encode_bytes(strip_leading_zeros(&acct.nonce.to_be_bytes())),
            rlp_encode_bytes(strip_leading_zeros(acct.balance.as_be_bytes())),
            rlp_encode_bytes(acct.storage_root.as_bytes()),
            rlp_encode_bytes(acct.code_hash.as_bytes()),
        ];
        rlp_encode_list(&items)
    }

    fn hp_encode(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
        let flag = if is_leaf { 2u8 } else { 0u8 };
        let odd = nibbles.len() & 1 == 1;
        let mut out = Vec::with_capacity(nibbles.len() / 2 + 1);
        if odd {
            out.push(((flag + 1) << 4) | nibbles[0]);
            for &[hi, lo] in nibbles[1..].as_chunks::<2>().0 {
                out.push((hi << 4) | lo);
            }
        } else {
            out.push(flag << 4);
            for &[hi, lo] in nibbles.as_chunks::<2>().0 {
                out.push((hi << 4) | lo);
            }
        }
        out
    }

    fn bytes_to_nibbles(bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(b >> 4);
            out.push(b & 0x0f);
        }
        out
    }

    /// Encode a Yellow Paper MPT node (returns raw RLP bytes; caller hashes if `len >= 32` when
    /// embedding inside a parent node).
    fn encode_mpt_node(entries: &[(Vec<u8>, Vec<u8>)], depth: usize) -> Vec<u8> {
        assert!(!entries.is_empty());
        if entries.len() == 1 {
            let (ref k, ref v) = entries[0];
            let hp = hp_encode(&k[depth..], true);
            return rlp_encode_list(&[rlp_encode_bytes(&hp), rlp_encode_bytes(v)]);
        }

        // Compute longest common nibble prefix starting at `depth`:
        let first = &entries[0].0;
        let last = &entries[entries.len() - 1].0;
        let max_common = first.len().min(last.len());
        let mut common = depth;
        while common < max_common && first[common] == last[common] {
            common += 1;
        }
        if common > depth {
            let ext_hp = hp_encode(&first[depth..common], false);
            let child_rlp = encode_mpt_node(entries, common);
            let child_ref = if child_rlp.len() < 32 {
                child_rlp
            } else {
                rlp_encode_bytes(indep_keccak256(&child_rlp).as_bytes())
            };
            return rlp_encode_list(&[rlp_encode_bytes(&ext_hp), child_ref]);
        }

        // Branch node (16 children + optional value slot):
        let mut branch_items: Vec<Vec<u8>> = vec![rlp_encode_bytes(&[]); 17];
        let mut idx = 0usize;
        if entries[0].0.len() == depth {
            branch_items[16] = rlp_encode_bytes(&entries[0].1);
            idx = 1;
        }
        while idx < entries.len() {
            let nib = entries[idx].0[depth] as usize;
            let start = idx;
            while idx < entries.len() && entries[idx].0[depth] as usize == nib {
                idx += 1;
            }
            let child_rlp = encode_mpt_node(&entries[start..idx], depth + 1);
            branch_items[nib] = if child_rlp.len() < 32 {
                child_rlp
            } else {
                rlp_encode_bytes(indep_keccak256(&child_rlp).as_bytes())
            };
        }
        rlp_encode_list(&branch_items)
    }

    /// Compute canonical Yellow Paper MPT root hash for arbitrary `(raw_key_bytes, raw_val_bytes)` pairs.
    pub fn compute_mpt_root(raw_entries: &[(&[u8], Vec<u8>)]) -> H256 {
        if raw_entries.is_empty() {
            return empty_trie_root();
        }
        let mut sorted: Vec<(Vec<u8>, Vec<u8>)> = raw_entries
            .iter()
            .map(|(k, v)| (bytes_to_nibbles(k), v.clone()))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let root_rlp = encode_mpt_node(&sorted, 0);
        indep_keccak256(&root_rlp)
    }

    pub fn compute_yellow_paper_state_root(
        accounts: &BTreeMap<AccountHash, AccountState>,
        storage: &BTreeMap<(AccountHash, SlotHash), U256>,
    ) -> (H256, BTreeMap<AccountHash, H256>) {
        type SlotEntryList = Vec<([u8; 32], Vec<u8>)>;
        let mut by_owner: BTreeMap<AccountHash, SlotEntryList> = BTreeMap::new();
        for (&(acct, slot), &val) in storage {
            if val != U256::ZERO {
                by_owner
                    .entry(acct)
                    .or_default()
                    .push((slot.0.0, encode_storage_slot_rlp(val)));
            }
        }

        let mut storage_roots: BTreeMap<AccountHash, H256> = BTreeMap::new();
        let mut acct_entries: Vec<([u8; 32], Vec<u8>)> = Vec::with_capacity(accounts.len());
        for (&acct, &base_state) in accounts {
            let sroot = if let Some(slots) = by_owner.get(&acct) {
                let refs: Vec<(&[u8], Vec<u8>)> =
                    slots.iter().map(|(k, v)| (k.as_slice(), v.clone())).collect();
                compute_mpt_root(&refs)
            } else {
                empty_trie_root()
            };
            storage_roots.insert(acct, sroot);
            let mut resolved = base_state;
            resolved.storage_root = sroot;
            acct_entries.push((acct.0.0, encode_account_rlp(&resolved)));
        }
        let acct_refs: Vec<(&[u8], Vec<u8>)> = acct_entries
            .iter()
            .map(|(k, v)| (k.as_slice(), v.clone()))
            .collect();
        let state_root = compute_mpt_root(&acct_refs);
        (state_root, storage_roots)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn yellow_paper_official_known_answer_vectors() {
            // 1. Official Yellow Paper empty trie root literal:
            //    keccak256(0x80) == 0x56e81f171bcc55a6ff8345e692c0f86e5b48e01b996cadc001622fb5e363b421
            let expected_empty: [u8; 32] = [
                0x56, 0xe8, 0x1f, 0x17, 0x1b, 0xcc, 0x55, 0xa6, 0xff, 0x83, 0x45, 0xe6, 0x92,
                0xc0, 0xf8, 0x6e, 0x5b, 0x48, 0xe0, 0x1b, 0x99, 0x6c, 0xad, 0xc0, 0x01, 0x62,
                0x2f, 0xb5, 0xe3, 0x63, 0xb4, 0x21,
            ];
            assert_eq!(compute_mpt_root(&[]).0, expected_empty);

            // 2. Classic Ethereum Yellow Paper / go-ethereum puppy vector:
            //    {"do": "verb", "dog": "puppy", "doge": "coin", "horse": "stallion"}
            //    -> 0x5991bb8c6514148a29db676a14ac506cd2cd5775ace63c30a4fe457715e9ac84
            let root = compute_mpt_root(&[
                (b"do", b"verb".to_vec()),
                (b"dog", b"puppy".to_vec()),
                (b"doge", b"coin".to_vec()),
                (b"horse", b"stallion".to_vec()),
            ]);
            let expected_puppy: [u8; 32] = [
                0x59, 0x91, 0xbb, 0x8c, 0x65, 0x14, 0x14, 0x8a, 0x29, 0xdb, 0x67, 0x6a, 0x14,
                0xac, 0x50, 0x6c, 0xd2, 0xcd, 0x57, 0x75, 0xac, 0xe6, 0x3c, 0x30, 0xa4, 0xfe,
                0x45, 0x77, 0x15, 0xe9, 0xac, 0x84,
            ];
            assert_eq!(root.0, expected_puppy);
        }
    }
}
