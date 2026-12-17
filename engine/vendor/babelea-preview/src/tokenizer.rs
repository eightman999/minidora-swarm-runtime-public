//! Tokenizer interface.
//!
//! The store is token space: facts are stored as token blocks produced by
//! the paired tokenizer. The tokenizer's identity (`id`, name + version)
//! is part of the store's identity; a different tokenizer means a
//! different derived store.

use crate::fact::{fnv1a, TokenBlock, TokenId};

pub trait Tokenizer {
    /// Tokenizer identity, e.g. `"qwen3-bpe:2026-01"`.
    fn id(&self) -> &str;

    /// Tokenize one fact independently. The result must not depend on any
    /// surrounding text, so a fact's token sequence is position-invariant.
    fn encode_fact(&self, text: &str) -> TokenBlock;

    /// Tokenize free text (queries, index surfaces).
    fn encode_text(&self, text: &str) -> Vec<TokenId>;

    /// Decode a token sequence back to text, for inspection only
    /// (e.g. the CLI's `--show-pack`). Decoding is not part of the
    /// pipeline: the store stays in token space. A binding whose
    /// encoding is not invertible (the naive test tokenizer, whose
    /// tokens are word hashes) returns a placeholder representation
    /// of the token ids instead of the original text.
    fn decode(&self, tokens: &[TokenId]) -> String;

    /// The pack delimiter token for this tokenizer binding.
    ///
    /// The delimiter is declared by the binding, not by the serializer,
    /// because only the binding can guarantee the two properties the
    /// format needs: the delimiter never occurs inside a fact block,
    /// and tokenization never merges across it.
    fn delimiter(&self) -> TokenId;
}

/// Real BPE tokenizer: OpenAI's `o200k_base` via tiktoken-rs.
///
/// Facts are encoded with `encode_ordinary`, so text is never parsed
/// for special tokens and a fact's encoding depends only on its own
/// bytes.
pub struct O200kTokenizer {
    bpe: tiktoken_rs::CoreBPE,
}

impl O200kTokenizer {
    /// Load the o200k_base BPE ranks. Returns `None` if loading fails.
    pub fn try_new() -> Option<Self> {
        tiktoken_rs::o200k_base().ok().map(|bpe| Self { bpe })
    }

    /// Load the o200k_base BPE ranks, panicking on failure.
    pub fn new() -> Self {
        Self::try_new().expect("o200k_base BPE ranks load")
    }
}

impl Default for O200kTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

/// o200k_base's `<|endoftext|>` special token, used as the pack
/// delimiter for the o200k binding.
pub const O200K_DELIMITER: TokenId = 199_999;

impl Tokenizer for O200kTokenizer {
    fn id(&self) -> &str {
        "o200k_base:1"
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.bpe.encode_ordinary(text)
    }

    /// Decode via the BPE ranks. The delimiter is a special token,
    /// and `CoreBPE::decode` resolves special tokens through its
    /// special-token decoder, so a serialized pack decodes with the
    /// literal text `<|endoftext|>` between fact blocks. If the whole
    /// sequence fails UTF-8 validation, fall back to decoding token
    /// by token and skipping the ones that fail on their own.
    fn decode(&self, tokens: &[TokenId]) -> String {
        decode_bpe_lossy(&self.bpe, tokens.to_vec())
    }

    /// `<|endoftext|>` (199999). Collision is structurally impossible:
    /// fact text goes through `encode_ordinary`, which never emits
    /// special tokens — not even when the literal text `<|endoftext|>`
    /// appears in a fact. And because the delimiter is a special token,
    /// BPE never merges across it, so concatenating independently
    /// tokenized blocks around it cannot create boundary merges either.
    fn delimiter(&self) -> TokenId {
        O200K_DELIMITER
    }
}

fn decode_bpe_lossy(bpe: &tiktoken_rs::CoreBPE, ranks: Vec<tiktoken_rs::Rank>) -> String {
    match bpe.decode(ranks.clone()) {
        Ok(text) => text,
        Err(err) => {
            if err
                .to_string()
                .starts_with("Unable to decode into a valid UTF-8")
            {
                let mut raw = Vec::with_capacity(ranks.len() * 2);
                for bytes in bpe._decode_native_and_split(ranks) {
                    raw.extend_from_slice(&bytes);
                }
                return String::from_utf8_lossy(&raw).into_owned();
            }
            let mut raw = Vec::with_capacity(ranks.len() * 2);
            for t in ranks {
                match bpe.decode(vec![t]) {
                    Ok(s) => raw.extend_from_slice(s.as_bytes()),
                    Err(e)
                        if e.to_string()
                            .starts_with("Unable to decode into a valid UTF-8") =>
                    {
                        for bytes in bpe._decode_native_and_split(vec![t]) {
                            raw.extend_from_slice(&bytes);
                        }
                    }
                    Err(_) => {}
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
    }
}

/// Deterministic whitespace/hash tokenizer for tests and bring-up.
///
/// NOT a real BPE tokenizer: each whitespace-separated word maps to one
/// token id via FNV-1a. It exists so the pipeline structure can be
/// exercised end to end before a real tokenizer is bound.
pub struct NaiveTokenizer;

impl Tokenizer for NaiveTokenizer {
    fn id(&self) -> &str {
        "naive-fnv:0"
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        text.split_whitespace()
            .map(|w| {
                // +1 keeps every real token off the reserved delimiter id 0.
                (fnv1a(w.as_bytes()) % (u32::MAX as u64 - 1)) as TokenId + 1
            })
            .collect()
    }

    /// Not invertible: tokens are word hashes, so the original text
    /// cannot be recovered. Returns one placeholder per token
    /// (`<tok:N>`, `<delimiter>` for the delimiter id), space-joined,
    /// so a pack's token structure stays inspectable.
    fn decode(&self, tokens: &[TokenId]) -> String {
        tokens
            .iter()
            .map(|&t| {
                if t == self.delimiter() {
                    "<delimiter>".to_string()
                } else {
                    format!("<tok:{t}>")
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn delimiter(&self) -> TokenId {
        0
    }
}


/// Pluggable BPE tokenizer supporting any `.tiktoken`-format vocabulary file
/// (e.g., Qwen, Llama-3, cl100k_base, or custom domain BPE tables) with zero
/// extra crate dependencies (B5).
pub struct PluggableBpeTokenizer {
    id_str: String,
    bpe: tiktoken_rs::CoreBPE,
    delim: TokenId,
}

impl PluggableBpeTokenizer {
    /// Convenience constructor for OpenAI's `cl100k_base` BPE vocabulary.
    pub fn cl100k_base() -> Result<Self, String> {
        let bpe = tiktoken_rs::cl100k_base().map_err(|e| e.to_string())?;
        Ok(Self {
            id_str: "cl100k_base:tiktoken-rs".to_string(),
            bpe,
            delim: 100257, // <|endoftext|>
        })
    }

    /// Load a `.tiktoken`-formatted vocabulary string (`<base64_token> <rank>` per line).
    /// `delimiter_token` is registered as a dedicated special token at `max_rank + 1`.
    pub fn from_tiktoken_str(
        id: impl Into<String>,
        contents: &str,
        delimiter_token: &str,
        pattern: &str,
    ) -> Result<Self, String> {
        let mut encoder = std::collections::HashMap::new();
        let mut max_rank: tiktoken_rs::Rank = 0;
        for (lineno, line) in contents.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = parts
                .next()
                .ok_or_else(|| format!("line {}: missing base64 token", lineno + 1))?;
            let rank_str = parts
                .next()
                .ok_or_else(|| format!("line {}: missing rank", lineno + 1))?;
            let bytes = decode_base64(b64)
                .ok_or_else(|| format!("line {}: invalid base64", lineno + 1))?;
            let rank: tiktoken_rs::Rank = rank_str
                .parse()
                .map_err(|_| format!("line {}: invalid rank '{rank_str}'", lineno + 1))?;
            if rank >= max_rank {
                max_rank = rank
                    .checked_add(1)
                    .ok_or_else(|| format!("line {}: rank overflow ({rank})", lineno + 1))?;
            }
            encoder.insert(bytes, rank);
        }
        if encoder.is_empty() {
            return Err("empty .tiktoken vocabulary".to_string());
        }
        let mut special = std::collections::HashMap::new();
        special.insert(delimiter_token.to_string(), max_rank);
        let bpe = tiktoken_rs::CoreBPE::new(encoder.into_iter().collect(), special.into_iter().collect(), pattern)
            .map_err(|e| format!("CoreBPE::new failed: {e}"))?;
        Ok(Self {
            id_str: id.into(),
            bpe,
            delim: max_rank as TokenId,
        })
    }

    /// Load a `.tiktoken` vocabulary file from disk.
    pub fn from_tiktoken_file(
        id: impl Into<String>,
        path: &std::path::Path,
        delimiter_token: &str,
        pattern: &str,
    ) -> Result<Self, String> {
        let contents = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_tiktoken_str(id, &contents, delimiter_token, pattern)
    }
}

impl Tokenizer for PluggableBpeTokenizer {
    fn id(&self) -> &str {
        &self.id_str
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        TokenBlock {
            tokens: self.encode_text(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.bpe
            .encode_ordinary(text)
            .into_iter()
            .map(|t| t as TokenId)
            .collect()
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        let ranks: Vec<tiktoken_rs::Rank> = tokens.iter().map(|&t| t as tiktoken_rs::Rank).collect();
        decode_bpe_lossy(&self.bpe, ranks)
    }

    fn delimiter(&self) -> TokenId {
        self.delim
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut vals = Vec::with_capacity(input.len());
    let mut pad_count = 0usize;
    for b in input.bytes() {
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            b'=' => {
                pad_count += 1;
                if pad_count > 2 {
                    return None;
                }
            }
            _ => {
                if pad_count > 0 {
                    // Non-padding character after '=' is invalid Base64.
                    return None;
                }
                match b {
                    b'A'..=b'Z' => vals.push(b - b'A'),
                    b'a'..=b'z' => vals.push(b - b'a' + 26),
                    b'0'..=b'9' => vals.push(b - b'0' + 52),
                    b'+' => vals.push(62),
                    b'/' => vals.push(63),
                    _ => return None,
                }
            }
        }
    }
    if vals.len() % 4 == 1 {
        return None;
    }
    if pad_count > 0 && (vals.len() + pad_count) % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    let mut i = 0;
    while i + 1 < vals.len() {
        let a = vals[i];
        let b = vals[i + 1];
        out.push((a << 2) | (b >> 4));
        if i + 2 < vals.len() {
            let c = vals[i + 2];
            out.push((b << 4) | (c >> 2));
            if i + 3 < vals.len() {
                let d = vals[i + 3];
                out.push((c << 6) | d);
            }
        }
        i += 4;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn o200k_delimiter_is_endoftext() {
        let tok = O200kTokenizer::new();
        assert_eq!(tok.delimiter(), 199_999);
    }

    #[test]
    fn o200k_delimiter_never_appears_inside_fact_blocks() {
        let tok = O200kTokenizer::new();
        // "!" is o200k token id 0 — the old delimiter — and the literal
        // text "<|endoftext|>" must also stay ordinary text: neither
        // may produce the delimiter inside a block.
        for text in [
            "Hello! World!",
            "the literal text <|endoftext|> appears in this fact",
            "Wow!!! <|endoftext|> !!!",
            "an ordinary fact with no specials at all",
        ] {
            let block = tok.encode_fact(text);
            assert!(
                !block.tokens.contains(&tok.delimiter()),
                "delimiter leaked into block for {text:?}: {:?}",
                block.tokens
            );
        }
    }

    #[test]
    fn o200k_decode_roundtrips_fact_text() {
        let tok = O200kTokenizer::new();
        let text = "Ent0 likes Bev0 daily special";
        let block = tok.encode_fact(text);
        assert_eq!(tok.decode(&block.tokens), text);
    }

    #[test]
    fn o200k_decode_renders_delimiter_as_endoftext() {
        let tok = O200kTokenizer::new();
        let mut tokens = tok.encode_text("first fact");
        tokens.push(tok.delimiter());
        tokens.extend(tok.encode_text("second fact"));
        assert_eq!(tok.decode(&tokens), "first fact<|endoftext|>second fact");
    }

    #[test]
    fn naive_decode_is_placeholder_per_token() {
        let tok = NaiveTokenizer;
        let block = tok.encode_fact("some fact");
        let decoded = tok.decode(&block.tokens);
        assert_eq!(decoded.split(' ').count(), block.tokens.len());
        assert!(decoded.starts_with("<tok:"));
        let with_delim = tok.decode(&[block.tokens[0], tok.delimiter(), block.tokens[1]]);
        assert!(with_delim.contains("<delimiter>"));
    }

    #[test]
    fn naive_delimiter_is_zero_and_unreachable() {
        let tok = NaiveTokenizer;
        assert_eq!(tok.delimiter(), 0);
        let block = tok.encode_fact("some fact text here");
        assert!(!block.tokens.contains(&tok.delimiter()));
    }

    #[test]
    fn pluggable_bpe_loads_cl100k_and_custom_tiktoken_vocab() {
        let cl = PluggableBpeTokenizer::cl100k_base().unwrap();
        let toks = cl.encode_text("Babelea token-space pack");
        assert!(!toks.is_empty());
        assert_eq!(cl.decode(&toks), "Babelea token-space pack");
        assert!(!toks.contains(&cl.delimiter()));

        // Minimal custom .tiktoken vocab (single ASCII bytes 'a'..'z' + space + 'ab' merge).
        let mut vocab = String::new();
        let b64_chars = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let b64_enc = |bytes: &[u8]| -> String {
            let mut s = String::new();
            let mut i = 0;
            while i < bytes.len() {
                let b0 = bytes[i];
                let b1 = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
                let b2 = if i + 2 < bytes.len() { bytes[i + 2] } else { 0 };
                s.push(b64_chars[(b0 >> 2) as usize] as char);
                s.push(b64_chars[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
                if i + 1 < bytes.len() {
                    s.push(b64_chars[(((b1 & 0xf) << 2) | (b2 >> 6)) as usize] as char);
                } else {
                    s.push('=');
                }
                if i + 2 < bytes.len() {
                    s.push(b64_chars[(b2 & 0x3f) as usize] as char);
                } else {
                    s.push('=');
                }
                i += 3;
            }
            s
        };
        for byte in 0u8..=127u8 {
            vocab.push_str(&format!("{} {}\n", b64_enc(&[byte]), byte));
        }
        vocab.push_str(&format!("{} 128\n", b64_enc(b"ab")));
        let custom = PluggableBpeTokenizer::from_tiktoken_str(
            "custom-mini:1",
            &vocab,
            "<|sep|>",
            r"\S+|\s+",
        )
        .unwrap();
        let enc = custom.encode_text("ab c");
        assert_eq!(custom.decode(&enc), "ab c");
        assert!(enc.contains(&128));
    }
}

pub mod bvocab;
pub mod simd_kernels;
pub mod paged_backing;
