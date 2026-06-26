//! GPT-2 / Qwen byte-level BPE tokenizer, built from the vocab + merges that ride
//! along inside the GGUF file.
//!
//! Pipeline (encode): text -> pre-tokenizer regex -> chunks -> byte->unicode map
//! -> greedy BPE merge by rank -> token ids. Special tokens like `<|im_start|>`
//! are split out *before* BPE and emitted by id. Decode reverses the byte map and
//! buffers partial UTF-8 across tokens so multi-byte glyphs stream cleanly.
//!
//! Everything below the pre-tokenizer split is hand-written; the split itself uses
//! a backtracking regex because its pattern needs look-ahead.

use crate::gguf::{Gguf, Value};
use fancy_regex::Regex;
use std::collections::HashMap;

/// The Qwen2 pre-tokenizer pattern (GPT-2 family). The trailing `\s+(?!\S)` needs
/// look-ahead, which is why we pull in a backtracking engine for this one step.
const PRETOKENIZER: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// Rank of each mergeable pair; lower merges first.
    merge_rank: HashMap<(String, String), u32>,
    /// byte value -> printable unicode char (GPT-2 byte_to_unicode).
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Special tokens (literal string -> id), longest first for greedy matching.
    specials: Vec<(String, u32)>,
    special_ids: std::collections::HashSet<u32>,
    re: Regex,
    pub eos_ids: Vec<u32>,
    pub bos_id: Option<u32>,
    pub add_bos: bool,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .ok_or("missing tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();

        let types: Vec<u64> = g
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        // Merges arrive as "left right"; mapped tokens never contain a raw space,
        // so splitting on the first space is unambiguous.
        let mut merge_rank = HashMap::new();
        if let Some(merges) = g.get("tokenizer.ggml.merges").and_then(Value::as_array) {
            for (rank, m) in merges.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_rank.insert((a.to_string(), b.to_string()), rank as u32);
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_byte_maps();

        // Token types: 3 = CONTROL, 4 = USER_DEFINED -> treat as atomic specials.
        let mut specials: Vec<(String, u32)> = Vec::new();
        let mut special_ids = std::collections::HashSet::new();
        for (i, t) in tokens.iter().enumerate() {
            let ty = types.get(i).copied().unwrap_or(1);
            if (ty == 3 || ty == 4) && !t.is_empty() {
                specials.push((t.clone(), i as u32));
                special_ids.insert(i as u32);
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut eos_ids = Vec::new();
        if let Some(e) = g.get_u32("tokenizer.ggml.eos_token_id") {
            eos_ids.push(e);
        }
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = token_to_id.get(name) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }

        let re = Regex::new(PRETOKENIZER).map_err(|e| format!("bad pretokenizer regex: {e}"))?;

        Ok(Tokenizer {
            tokens,
            token_to_id,
            merge_rank,
            byte_to_char,
            char_to_byte,
            specials,
            special_ids,
            re,
            eos_ids,
            bos_id: g.get_u32("tokenizer.ggml.bos_token_id"),
            add_bos: g.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    /// Build the ChatML prompt and tokenize it, ending right before the assistant
    /// turn so generation continues the assistant's reply.
    pub fn encode_chat(&self, system: &str, user: &str) -> Vec<u32> {
        let text = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        );
        self.encode_with_specials(&text)
    }

    /// Tokenize free text for raw completion (optionally prepending BOS).
    pub fn encode_completion(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos_id {
                out.push(b);
            }
        }
        out.extend(self.encode_with_specials(text));
        out
    }

    /// Split on special-token literals, BPE the text in between.
    fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 0;
        let mut seg_start = 0;
        while i < text.len() {
            if let Some((lit, id)) = self.match_special(&text[i..]) {
                if seg_start < i {
                    out.extend(self.encode_ordinary(&text[seg_start..i]));
                }
                out.push(id);
                i += lit.len();
                seg_start = i;
            } else {
                i += text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            }
        }
        if seg_start < text.len() {
            out.extend(self.encode_ordinary(&text[seg_start..]));
        }
        out
    }

    fn match_special(&self, rest: &str) -> Option<(&str, u32)> {
        for (lit, id) in &self.specials {
            if rest.starts_with(lit.as_str()) {
                return Some((lit.as_str(), *id));
            }
        }
        None
    }

    /// Pure byte-level BPE with no special-token handling.
    fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for chunk in self.pretokenize(text) {
            let mapped: String = chunk.bytes().map(|b| self.byte_to_char[b as usize]).collect();
            for sym in self.bpe(&mapped) {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    // Fallback: emit each mapped byte as its own token (always in vocab).
                    for c in sym.chars() {
                        if let Some(&id) = self.token_to_id.get(&c.to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        out
    }

    fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut chunks = Vec::new();
        for m in self.re.find_iter(text) {
            match m {
                Ok(mat) => chunks.push(mat.as_str()),
                Err(_) => break,
            }
        }
        chunks
    }

    /// Greedy rank-ordered byte-pair merge over a sequence of single-char symbols.
    fn bpe(&self, mapped: &str) -> Vec<String> {
        let mut symbols: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        if symbols.len() < 2 {
            return symbols;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_i = None;
            for i in 0..symbols.len() - 1 {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&r) = self.merge_rank.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_i = Some(i);
                    }
                }
            }
            let Some(i) = best_i else { break };
            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols[i] = merged;
            symbols.remove(i + 1);
            if symbols.len() < 2 {
                break;
            }
        }
        symbols
    }

    /// Raw bytes a token decodes to (empty for special/control tokens).
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        if self.special_ids.contains(&id) {
            return Vec::new();
        }
        match self.tokens.get(id as usize) {
            Some(t) => t
                .chars()
                .filter_map(|c| self.char_to_byte.get(&c).copied())
                .collect(),
            None => Vec::new(),
        }
    }

    /// Decode a whole id sequence to a string (lossy on any stray bytes).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tok: self,
            buf: Vec::new(),
        }
    }
}

/// Emits text incrementally, holding back bytes that don't yet form valid UTF-8
/// so a multi-byte character is never printed half-finished.
pub struct StreamDecoder<'t> {
    tok: &'t Tokenizer,
    buf: Vec<u8>,
}

impl StreamDecoder<'_> {
    pub fn push(&mut self, id: u32) -> String {
        self.buf.extend(self.tok.token_bytes(id));
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let out = s.to_string();
                self.buf.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.buf[..valid]).into_owned();
                self.buf.drain(..valid);
                out
            }
        }
    }

    /// Emit any bytes still buffered after the final token. If generation stops
    /// mid-character these form an incomplete UTF-8 sequence; decode them lossily
    /// rather than dropping them silently. Call once after the last `push`.
    pub fn flush(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        out
    }
}

/// GPT-2's reversible byte_to_unicode table: maps all 256 byte values to printable
/// unicode codepoints so the BPE always operates on valid, mergeable characters.
fn build_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(0x21..=0x7e);
    bs.extend(0xa1..=0xac);
    bs.extend(0xae..=0xff);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::new();
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_maps_roundtrip() {
        let (b2c, c2b) = build_byte_maps();
        for b in 0u16..256 {
            assert_eq!(c2b[&b2c[b as usize]], b as u8);
        }
        // Space maps to the classic 'Ġ'.
        assert_eq!(b2c[0x20], 'Ġ');
    }
}
