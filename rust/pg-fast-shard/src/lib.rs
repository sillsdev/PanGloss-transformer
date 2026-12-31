//! Core library for `pg-fast-shard`: zero-dependency Rust front-end for `FastSpacyExactGPU`.

pub mod hash;
pub mod safetensors;
pub mod tokenize;

use std::path::Path;

use crate::hash::{
    extract_token_raw_features, hash_raw_to_buckets, FastU64Set, FeatureOverrides, FeatureScratch,
    HashConfig, NUM_COLS, NUM_HASHES,
};
use crate::safetensors::{write_safetensors_file, TensorView};
use crate::tokenize::{normalized_sentence_hash, split_pretokenized, tokenize_line, Lang, TokenSpan};

/// Options controlling batch tokenization, deduplication, and feature extraction.
#[derive(Debug, Clone)]
pub struct ShardOptions {
    pub lang: Lang,
    pub pretokenized: bool,
    pub sep: char,
    pub dedup: bool,
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub keep_empty: bool,
    pub include_raw: bool,
    pub hash_cfg: HashConfig,
}

impl Default for ShardOptions {
    fn default() -> Self {
        Self {
            lang: Lang::En,
            pretokenized: false,
            sep: ' ',
            dedup: false,
            min_tokens: 0,
            max_tokens: 0,
            keep_empty: true,
            include_raw: false,
            hash_cfg: HashConfig::default(),
        }
    }
}

/// Packed CSR batch of tokenized sentences and MurmurHash3 bucket indices.
#[derive(Debug)]
pub struct PackedBatch {
    pub n_sents_in: usize,
    pub n_sents_kept: usize,
    pub n_deduped: usize,
    pub n_tokens: usize,
    pub include_raw: bool,
    pub feat_ids: Vec<i32>,     // [n_tokens, 6, 4]
    pub feat_raw: Vec<u64>,     // [n_tokens, 6] (empty unless include_raw)
    pub sent_offsets: Vec<i32>, // [n_sents_kept + 1]
    pub ws_after: Vec<u8>,      // [n_tokens]
    pub tok_bytes: Vec<u8>,     // [total_utf8_bytes]
    pub tok_offsets: Vec<i32>,  // [n_tokens + 1]
}

impl PackedBatch {
    pub fn with_capacity(est_sents: usize, est_tokens: usize, include_raw: bool) -> Self {
        let mut sent_offsets = Vec::with_capacity(est_sents + 1);
        sent_offsets.push(0);
        let mut tok_offsets = Vec::with_capacity(est_tokens + 1);
        tok_offsets.push(0);
        Self {
            n_sents_in: 0,
            n_sents_kept: 0,
            n_deduped: 0,
            n_tokens: 0,
            include_raw,
            feat_ids: Vec::with_capacity(est_tokens * NUM_COLS * NUM_HASHES),
            feat_raw: if include_raw {
                Vec::with_capacity(est_tokens * NUM_COLS)
            } else {
                Vec::new()
            },
            sent_offsets,
            ws_after: Vec::with_capacity(est_tokens),
            tok_bytes: Vec::with_capacity(est_tokens * 6),
            tok_offsets,
        }
    }

    /// Write this batch to a `.safetensors` file.
    pub fn write_safetensors(
        &self,
        path: &Path,
        lang_code: &str,
        combined: bool,
    ) -> std::io::Result<()> {
        let n_tok = self.n_tokens;
        let mut tensors = Vec::with_capacity(6);
        tensors.push(TensorView::i32_slice(
            "feat_ids",
            vec![n_tok, NUM_COLS, NUM_HASHES],
            &self.feat_ids,
        ));
        if self.include_raw || !self.feat_raw.is_empty() {
            tensors.push(TensorView::u64_slice(
                "feat_raw",
                vec![n_tok, NUM_COLS],
                &self.feat_raw,
            ));
        }
        tensors.push(TensorView::i32_slice(
            "sent_offsets",
            vec![self.sent_offsets.len()],
            &self.sent_offsets,
        ));
        tensors.push(TensorView::u8_slice("ws_after", vec![n_tok], &self.ws_after));
        tensors.push(TensorView::u8_slice(
            "tok_bytes",
            vec![self.tok_bytes.len()],
            &self.tok_bytes,
        ));
        tensors.push(TensorView::i32_slice(
            "tok_offsets",
            vec![self.tok_offsets.len()],
            &self.tok_offsets,
        ));
        let combined_str = if combined { "1" } else { "0" };
        let metadata = [
            ("format", "pg-fast-shard-v1"),
            ("lang", lang_code),
            ("combined_offsets", combined_str),
        ];
        write_safetensors_file(path, &tensors, &metadata)
    }
}

/// Process an iterator of UTF-8 sentence lines into a `PackedBatch`, checking `i32` bounds.
pub fn try_process_lines<'a, I>(
    lines: I,
    opts: &ShardOptions,
    overrides: Option<&FeatureOverrides>,
) -> Result<PackedBatch, String>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut batch = PackedBatch::with_capacity(1024, 24_576, opts.include_raw);
    let mut seen = if opts.dedup {
        Some(FastU64Set::default())
    } else {
        None
    };
    let mut norm_buf = String::with_capacity(256);
    let mut scratch = FeatureScratch::default();
    let mut spans: Vec<TokenSpan<'a>> = Vec::with_capacity(64);

    for line in lines {
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        batch.n_sents_in += 1;

        if let Some(ref mut set) = seen {
            let h = normalized_sentence_hash(line, &mut norm_buf);
            if h != 0 && !set.insert(h) {
                batch.n_deduped += 1;
                continue;
            }
        }

        if opts.pretokenized {
            split_pretokenized(line, opts.sep, &mut spans);
        } else {
            tokenize_line(line, opts.lang, &mut spans);
        }

        let n_tok = spans.len();
        if n_tok == 0 && !opts.keep_empty {
            continue;
        }
        if opts.min_tokens > 0 && n_tok < opts.min_tokens {
            continue;
        }
        if opts.max_tokens > 0 && n_tok > opts.max_tokens {
            continue;
        }

        let next_tokens = batch
            .n_tokens
            .checked_add(n_tok)
            .ok_or_else(|| "token count overflow".to_string())?;
        let next_tokens_i32 =
            i32::try_from(next_tokens).map_err(|_| "token count exceeds i32::MAX".to_string())?;

        for sp in &spans {
            let next_bytes = batch
                .tok_bytes
                .len()
                .checked_add(sp.text.len())
                .ok_or_else(|| "tok_bytes length overflow".to_string())?;
            let next_bytes_i32 = i32::try_from(next_bytes)
                .map_err(|_| "tok_bytes length exceeds i32::MAX".to_string())?;
            let raw = extract_token_raw_features(sp.text, sp.ws_after, overrides, &mut scratch);
            if opts.include_raw {
                batch.feat_raw.extend_from_slice(&raw);
            }
            let buckets = hash_raw_to_buckets(&raw, &opts.hash_cfg);
            batch.feat_ids.extend_from_slice(&buckets);
            batch.ws_after.push(if sp.ws_after { 1 } else { 0 });
            batch.tok_bytes.extend_from_slice(sp.text.as_bytes());
            batch.tok_offsets.push(next_bytes_i32);
        }

        batch.n_tokens = next_tokens;
        batch.n_sents_kept += 1;
        batch.sent_offsets.push(next_tokens_i32);
    }

    Ok(batch)
}

/// Process an iterator of UTF-8 sentence lines into a `PackedBatch`.
pub fn process_lines<'a, I>(
    lines: I,
    opts: &ShardOptions,
    overrides: Option<&FeatureOverrides>,
) -> PackedBatch
where
    I: IntoIterator<Item = &'a str>,
{
    try_process_lines(lines, opts, overrides).expect("process_lines failed")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_lines_pretokenized_and_dedup() {
        let lines = ["The cat sat .", "the   cat sat .", "Dogs run ."];
        let opts = ShardOptions {
            lang: Lang::En,
            pretokenized: true,
            dedup: true,
            include_raw: true,
            ..Default::default()
        };
        let batch = process_lines(lines, &opts, None);
        assert_eq!(batch.n_sents_in, 3);
        assert_eq!(batch.n_sents_kept, 2);
        assert_eq!(batch.n_deduped, 1);
        assert_eq!(batch.n_tokens, 7);
        assert_eq!(batch.sent_offsets, vec![0, 4, 7]);
        assert_eq!(batch.feat_ids.len(), 7 * 6 * 4);
        assert_eq!(batch.feat_raw.len(), 7 * 6);
        assert_eq!(batch.ws_after, vec![1, 1, 1, 0, 1, 1, 0]);
        let s0 = std::str::from_utf8(
            &batch.tok_bytes[batch.tok_offsets[0] as usize..batch.tok_offsets[1] as usize],
        )
        .unwrap();
        assert_eq!(s0, "The");
    }

    #[test]
    fn zero_token_batch_still_emits_feat_raw_when_requested() {
        let opts = ShardOptions {
            lang: Lang::En,
            include_raw: true,
            keep_empty: false,
            ..Default::default()
        };
        let batch = try_process_lines(["", "   "], &opts, None).unwrap();
        assert_eq!(batch.n_tokens, 0);
        let dir = std::env::temp_dir();
        let path = dir.join(format!("pg_fast_shard_empty_{}.safetensors", std::process::id()));
        batch.write_safetensors(&path, "en", false).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let hdr = std::str::from_utf8(&bytes[8..8 + hlen]).unwrap();
        assert!(hdr.contains("\"feat_raw\":{\"dtype\":\"U64\",\"shape\":[0,6]"));
        assert!(hdr.contains("\"feat_ids\":{\"dtype\":\"I32\",\"shape\":[0,6,4]"));
    }
}
