//! Exact spaCy / Thinc hashing, orthographic word shape, and feature extraction.
//!
//! Bit-exact match to `pangloss_transformer.fast_parse.spacy_exact_gpu`:
//! - `murmurhash64a` (default seed=1 in spaCy `strings.hash_string`)
//! - `murmur3_x64_128_u64` (Thinc `NumpyOps.hash` for 8-byte `u64` keys)
//! - `word_shape` (spaCy `lex_attrs.word_shape`)
//! - 6-column feature layout: `NORM`, `PREFIX`, `SUFFIX`, `SHAPE`, `SPACY`, `IS_SPACE`

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub const DEFAULT_HASH_SEEDS: [u64; 6] = [8, 9, 10, 11, 12, 13];
pub const DEFAULT_TABLE_ROWS: [u32; 6] = [5000, 1000, 2500, 2500, 50, 50];
pub const NUM_COLS: usize = 6;
pub const NUM_HASHES: usize = 4;

const M64A: u64 = 0xC6A4_A793_5BD1_E995;
const M64A_R: u32 = 47;

const MURMUR3_C1: u64 = 0x87C3_7B91_1142_53D5;
const MURMUR3_C2: u64 = 0x4CF5_AD43_2745_937F;
const FMIX64_C1: u64 = 0xFF51_AFD7_ED55_8CCD;
const FMIX64_C2: u64 = 0xC4CE_B9FE_1A85_EC53;

/// Fast pass-through hasher for already-hashed `u64` keys (e.g. MurmurHash64A outputs).
#[derive(Default)]
pub struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut val = 0u64;
        for (i, &b) in bytes.iter().take(8).enumerate() {
            val |= (b as u64) << (8 * i);
        }
        self.0 = val;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

pub type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<IdentityHasher>>;
pub type FastU64Set = std::collections::HashSet<u64, BuildHasherDefault<IdentityHasher>>;

/// Compute MurmurHash64A matching `spacy.strings.hash_string` (default `seed = 1`).
#[inline]
pub fn murmurhash64a(data: &[u8], seed: u64) -> u64 {
    let len = data.len() as u64;
    let mut h = seed ^ len.wrapping_mul(M64A);

    let (chunks, tail) = data.as_chunks::<8>();
    for chunk in chunks {
        let mut k = u64::from_le_bytes(*chunk);
        k = k.wrapping_mul(M64A);
        k ^= k >> M64A_R;
        k = k.wrapping_mul(M64A);
        h ^= k;
        h = h.wrapping_mul(M64A);
    }

    for (idx, &byte) in tail.iter().enumerate().rev() {
        h ^= (byte as u64) << (8 * idx);
    }
    if !tail.is_empty() {
        h = h.wrapping_mul(M64A);
    }

    h ^= h >> M64A_R;
    h = h.wrapping_mul(M64A);
    h ^= h >> M64A_R;
    h
}

/// Hash a UTF-8 string with spaCy's exact MurmurHash64A (`seed = 1`).
#[inline]
pub fn hash_string(text: &str) -> u64 {
    murmurhash64a(text.as_bytes(), 1)
}

/// Compute Thinc's `MurmurHash3_x64_128` for a single 8-byte `u64` key.
#[inline]
pub fn murmur3_x64_128_u64(key: u64, seed: u64) -> [u32; 4] {
    let mut k1 = key.wrapping_mul(MURMUR3_C1);
    k1 = k1.rotate_left(31);
    k1 = k1.wrapping_mul(MURMUR3_C2);

    let mut h1 = (seed ^ k1) ^ 8;
    let mut h2 = seed ^ 8;

    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(FMIX64_C1);
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(FMIX64_C2);
    h1 ^= h1 >> 33;

    h2 ^= h2 >> 33;
    h2 = h2.wrapping_mul(FMIX64_C1);
    h2 ^= h2 >> 33;
    h2 = h2.wrapping_mul(FMIX64_C2);
    h2 ^= h2 >> 33;

    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    [
        h1 as u32,
        (h1 >> 32) as u32,
        h2 as u32,
        (h2 >> 32) as u32,
    ]
}

// Exact non-ASCII Unicode ranges matching Python `str.isdigit()` (Nd + digit No).
// Excludes vulgar fractions such as U+00BD that Rust `char::is_numeric()` includes.
const UNICODE_DIGIT_RANGES: [(u32, u32); 89] = [
    (0x00B2, 0x00B3), (0x00B9, 0x00B9), (0x0660, 0x0669), (0x06F0, 0x06F9), (0x07C0, 0x07C9),
    (0x0966, 0x096F), (0x09E6, 0x09EF), (0x0A66, 0x0A6F), (0x0AE6, 0x0AEF), (0x0B66, 0x0B6F),
    (0x0BE6, 0x0BEF), (0x0C66, 0x0C6F), (0x0CE6, 0x0CEF), (0x0D66, 0x0D6F), (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59), (0x0ED0, 0x0ED9), (0x0F20, 0x0F29), (0x1040, 0x1049), (0x1090, 0x1099),
    (0x1369, 0x1371), (0x17E0, 0x17E9), (0x1810, 0x1819), (0x1946, 0x194F), (0x19D0, 0x19DA),
    (0x1A80, 0x1A89), (0x1A90, 0x1A99), (0x1B50, 0x1B59), (0x1BB0, 0x1BB9), (0x1C40, 0x1C49),
    (0x1C50, 0x1C59), (0x2070, 0x2070), (0x2074, 0x2079), (0x2080, 0x2089), (0x2460, 0x2468),
    (0x2474, 0x247C), (0x2488, 0x2490), (0x24EA, 0x24EA), (0x24F5, 0x24FD), (0x24FF, 0x24FF),
    (0x2776, 0x277E), (0x2780, 0x2788), (0x278A, 0x2792), (0xA620, 0xA629), (0xA8D0, 0xA8D9),
    (0xA900, 0xA909), (0xA9D0, 0xA9D9), (0xA9F0, 0xA9F9), (0xAA50, 0xAA59), (0xABF0, 0xABF9),
    (0xFF10, 0xFF19), (0x104A0, 0x104A9), (0x10A40, 0x10A43), (0x10D30, 0x10D39),
    (0x10D40, 0x10D49), (0x10E60, 0x10E68), (0x11052, 0x1105A), (0x11066, 0x1106F),
    (0x110F0, 0x110F9), (0x11136, 0x1113F), (0x111D0, 0x111D9), (0x112F0, 0x112F9),
    (0x11450, 0x11459), (0x114D0, 0x114D9), (0x11650, 0x11659), (0x116C0, 0x116C9),
    (0x116D0, 0x116E3), (0x11730, 0x11739), (0x118E0, 0x118E9), (0x11950, 0x11959),
    (0x11BF0, 0x11BF9), (0x11C50, 0x11C59), (0x11D50, 0x11D59), (0x11DA0, 0x11DA9),
    (0x11F50, 0x11F59), (0x16130, 0x16139), (0x16A60, 0x16A69), (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59), (0x16D70, 0x16D79), (0x1CCF0, 0x1CCF9), (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149), (0x1E2F0, 0x1E2F9), (0x1E4F0, 0x1E4F9), (0x1E5F1, 0x1E5FA),
    (0x1E950, 0x1E959), (0x1F100, 0x1F10A), (0x1FBF0, 0x1FBF9),
];

/// Match Python's `str.isdigit()` for ASCII and Unicode digit categories.
#[inline]
fn is_python_digit(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    let cp = c as u32;
    UNICODE_DIGIT_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Compute spaCy's exact `lex_attrs.word_shape` into a reusable buffer.
#[inline]
pub fn word_shape_into(text: &str, out: &mut String) {
    out.clear();
    if text.len() >= 100 && (text.is_ascii() || text.chars().count() >= 100) {
        out.push_str("LONG");
        return;
    }
    let mut last: Option<char> = None;
    let mut seq = 0u32;
    for ch in text.chars() {
        let shape_char = if ch.is_alphabetic() {
            if ch.is_uppercase() {
                'X'
            } else {
                'x'
            }
        } else if is_python_digit(ch) {
            'd'
        } else {
            ch
        };
        if last == Some(shape_char) {
            seq += 1;
        } else {
            seq = 0;
            last = Some(shape_char);
        }
        if seq < 4 {
            out.push(shape_char);
        }
    }
}

/// Compute spaCy's exact `lex_attrs.word_shape`.
pub fn word_shape(text: &str) -> String {
    let mut out = String::with_capacity(text.len().min(16));
    word_shape_into(text, &mut out);
    out
}

/// Return the slice of the first Unicode scalar value, or `""` if empty.
#[inline]
pub fn prefix_slice(text: &str) -> &str {
    match text.chars().next() {
        Some(ch) => &text[..ch.len_utf8()],
        None => "",
    }
}

/// Return the slice of the last up to 3 Unicode scalar values, or `""` if empty.
#[inline]
pub fn suffix_slice(text: &str) -> &str {
    let mut iter = text.char_indices().rev();
    let mut start = 0;
    for _ in 0..3 {
        match iter.next() {
            Some((idx, _)) => start = idx,
            None => return text,
        }
    }
    &text[start..]
}

/// Optional symbol ID and lexeme norm override tables matching a loaded spaCy pipeline.
///
/// File format (UTF-8, one record per line, `#` comments and blank lines skipped):
/// - `S\t<text>\t<symbol_id_u64>` (text may use `\\`, `\t`, `\n`, `\r` escapes)
/// - `N\t<lower_hash_u64>\t<norm_hash_u64>`
#[derive(Debug, Default, Clone)]
pub struct FeatureOverrides {
    pub symbol_ids: HashMap<String, u64>,
    pub lexeme_norm: FastU64Map<u64>,
}

impl FeatureOverrides {
    pub fn load_tsv(path: &std::path::Path) -> std::io::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::parse_tsv(&content)
    }

    pub fn parse_tsv(content: &str) -> std::io::Result<Self> {
        let mut out = Self::default();
        for (lineno, line) in content.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.splitn(3, '\t');
            let kind = parts.next().unwrap_or("");
            let a = parts.next().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("overrides line {}: missing field 2", lineno + 1),
                )
            })?;
            let b = parts.next().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("overrides line {}: missing field 3", lineno + 1),
                )
            })?;
            match kind {
                "S" => {
                    let text = unescape_field(a);
                    let id = b.parse::<u64>().map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("overrides line {}: bad symbol id: {e}", lineno + 1),
                        )
                    })?;
                    out.symbol_ids.insert(text, id);
                }
                "N" => {
                    let k = a.parse::<u64>().map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("overrides line {}: bad norm key: {e}", lineno + 1),
                        )
                    })?;
                    let v = b.parse::<u64>().map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("overrides line {}: bad norm value: {e}", lineno + 1),
                        )
                    })?;
                    out.lexeme_norm.insert(k, v);
                }
                _ => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("overrides line {}: unknown record kind {kind:?}", lineno + 1),
                    ));
                }
            }
        }
        Ok(out)
    }

    #[inline]
    pub fn lookup_or_hash(&self, text: &str) -> u64 {
        if !self.symbol_ids.is_empty() {
            if let Some(&hit) = self.symbol_ids.get(text) {
                return hit;
            }
        }
        hash_string(text)
    }
}

fn unescape_field(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Configuration for hashing the 6 token feature columns into `MultiHashEmbed` buckets.
#[derive(Debug, Clone)]
pub struct HashConfig {
    pub seeds: [u64; NUM_COLS],
    pub table_rows: [u32; NUM_COLS],
    pub offsets: [i32; NUM_COLS],
    pub combined_offsets: bool,
}

impl Default for HashConfig {
    fn default() -> Self {
        Self::new(DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, false)
    }
}

impl HashConfig {
    pub fn try_new(
        seeds: [u64; NUM_COLS],
        table_rows: [u32; NUM_COLS],
        combined_offsets: bool,
    ) -> Result<Self, String> {
        let mut offsets = [0i32; NUM_COLS];
        let mut acc = 0i32;
        for (col, &n_rows) in table_rows.iter().enumerate() {
            if n_rows == 0 {
                return Err(format!("table_rows[{col}] must be positive, got 0"));
            }
            let n_rows_i32 = i32::try_from(n_rows).map_err(|_| {
                format!("table_rows[{col}] ({n_rows}) exceeds i32::MAX")
            })?;
            if combined_offsets {
                offsets[col] = acc;
                acc = acc.checked_add(n_rows_i32).ok_or_else(|| {
                    format!("cumulative table_rows exceeds i32::MAX at col {col}")
                })?;
            }
        }
        Ok(Self {
            seeds,
            table_rows,
            offsets,
            combined_offsets,
        })
    }

    pub fn new(
        seeds: [u64; NUM_COLS],
        table_rows: [u32; NUM_COLS],
        combined_offsets: bool,
    ) -> Self {
        Self::try_new(seeds, table_rows, combined_offsets)
            .expect("invalid HashConfig table_rows")
    }
}

/// Reusable scratch buffers for zero-alloc per-token feature extraction.
#[derive(Default)]
pub struct FeatureScratch {
    lower: String,
    shape: String,
}

/// Lowercase `text` into `out` using a fast ASCII path.
#[inline]
pub fn to_lowercase_into(text: &str, out: &mut String) {
    out.clear();
    if text.is_ascii() {
        out.reserve(text.len());
        for b in text.bytes() {
            out.push(b.to_ascii_lowercase() as char);
        }
    } else {
        for c in text.chars() {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

/// Extract exact 6-column spaCy `u64` feature IDs:
/// `[NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE]`.
#[inline]
pub fn extract_token_raw_features(
    text: &str,
    has_ws: bool,
    overrides: Option<&FeatureOverrides>,
    scratch: &mut FeatureScratch,
) -> [u64; NUM_COLS] {
    if text.is_empty() {
        return [0, 0, 0, 0, if has_ws { 1 } else { 0 }, 0];
    }

    // Fast path for NORM: avoid lowercase allocation when already lowercase ASCII.
    let norm = if text.is_ascii() && !text.bytes().any(|b| b.is_ascii_uppercase()) {
        let mut h = match overrides {
            Some(ov) => ov.lookup_or_hash(text),
            None => hash_string(text),
        };
        if let Some(ov) = overrides {
            if !ov.lexeme_norm.is_empty() {
                if let Some(&mapped) = ov.lexeme_norm.get(&h) {
                    h = mapped;
                }
            }
        }
        h
    } else {
        to_lowercase_into(text, &mut scratch.lower);
        let mut h = match overrides {
            Some(ov) => ov.lookup_or_hash(&scratch.lower),
            None => hash_string(&scratch.lower),
        };
        if let Some(ov) = overrides {
            if !ov.lexeme_norm.is_empty() {
                if let Some(&mapped) = ov.lexeme_norm.get(&h) {
                    h = mapped;
                }
            }
        }
        h
    };

    let pre_s = prefix_slice(text);
    let suf_s = suffix_slice(text);
    word_shape_into(text, &mut scratch.shape);

    let (prefix, suffix, shape) = match overrides {
        Some(ov) => (
            ov.lookup_or_hash(pre_s),
            ov.lookup_or_hash(suf_s),
            ov.lookup_or_hash(&scratch.shape),
        ),
        None => (
            hash_string(pre_s),
            hash_string(suf_s),
            hash_string(&scratch.shape),
        ),
    };

    let spacy_ws = if has_ws { 1u64 } else { 0u64 };
    let is_space = if text.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
        || (!text.is_ascii() && text.chars().all(|c| c.is_whitespace()))
    {
        1u64
    } else {
        0u64
    };

    [norm, prefix, suffix, shape, spacy_ws, is_space]
}

/// Convert 6 raw `u64` feature IDs into `[6][4]` `i32` `MultiHashEmbed` bucket indices.
#[inline]
pub fn hash_raw_to_buckets(
    raw: &[u64; NUM_COLS],
    cfg: &HashConfig,
) -> [i32; NUM_COLS * NUM_HASHES] {
    let mut out = [0i32; NUM_COLS * NUM_HASHES];
    for (col, &raw_val) in raw.iter().enumerate() {
        let words = murmur3_x64_128_u64(raw_val, cfg.seeds[col]);
        let n_rows = cfg.table_rows[col];
        let off = cfg.offsets[col];
        let base = col * NUM_HASHES;
        out[base] = (words[0] % n_rows) as i32 + off;
        out[base + 1] = (words[1] % n_rows) as i32 + off;
        out[base + 2] = (words[2] % n_rows) as i32 + off;
        out[base + 3] = (words[3] % n_rows) as i32 + off;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn murmurhash64a_known_vectors() {
        // Matches tests/test_fast_spacy_gpu.py::test_murmurhash64a_known_vectors
        assert_eq!(murmurhash64a(b"", 1), 14_313_749_767_032_693_980);
        assert_eq!(hash_string("the"), 7_425_985_699_627_899_538);
        assert_eq!(hash_string("Hello"), 15_777_305_708_150_031_551);
        assert_eq!(hash_string("Häuser"), 12_505_944_960_515_940_682);
        // Seed=0 sanity check (empty input)
        assert_eq!(murmurhash64a(b"", 0), 0);
        assert_ne!(murmurhash64a(b"abc", 0), murmurhash64a(b"abc", 1));
    }

    #[test]
    fn murmur3_x64_128_known_vectors() {
        // Matches tests/test_fast_spacy_gpu.py::test_murmur3_x64_128_u64_zero_and_known_vectors
        assert_eq!(murmur3_x64_128_u64(0, 8), [0, 0, 0, 0]);
        assert_eq!(
            murmur3_x64_128_u64(1, 8),
            [1_161_550_108, 2_247_783_286, 1_742_325_162, 1_224_191_281]
        );
        assert_eq!(
            murmur3_x64_128_u64(2, 8),
            [180_622_166, 2_914_303_317, 2_418_416_897, 2_223_971_327]
        );
        assert_eq!(
            murmur3_x64_128_u64(123_456_789, 8),
            [847_689_176, 3_235_222_800, 1_271_533_764, 557_866_904]
        );
        assert_eq!(
            murmur3_x64_128_u64(0, 12),
            [3_628_889_788, 3_483_432_925, 485_828_337, 1_486_234_390]
        );
        assert_eq!(
            murmur3_x64_128_u64(0, 13),
            [1_041_741_114, 1_039_425_791, 1_457_952_615, 394_743_738]
        );
    }

    #[test]
    fn word_shape_spacy_rules() {
        // Matches tests/test_fast_spacy_gpu.py::test_word_shape_spacy_rules
        assert_eq!(word_shape("Die"), "Xxx");
        assert_eq!(word_shape("beschloss"), "xxxx");
        assert_eq!(word_shape("ABCDEFGHI"), "XXXX");
        assert_eq!(word_shape("2025"), "dddd");
        assert_eq!(word_shape("123456"), "dddd");
        assert_eq!(word_shape("a-b."), "x-x.");
        assert_eq!(word_shape(&"a".repeat(100)), "LONG");
        assert_eq!(word_shape("Ευρωπαϊκή"), "Xxxxx");
        assert_eq!(word_shape("½"), "½");
    }

    #[test]
    fn extract_features_matches_python_test() {
        let mut ov = FeatureOverrides::default();
        ov.lexeme_norm
            .insert(hash_string("cant"), hash_string("cannot"));
        let mut scratch = FeatureScratch::default();

        let f0 = extract_token_raw_features("Cant", false, Some(&ov), &mut scratch);
        let f1 = extract_token_raw_features(" ", false, Some(&ov), &mut scratch);
        let f2 = extract_token_raw_features("run", true, Some(&ov), &mut scratch);
        let fe = extract_token_raw_features("", false, Some(&ov), &mut scratch);

        assert_eq!(f0[0], hash_string("cannot"));
        assert_eq!(f0[1], hash_string("C"));
        assert_eq!(f0[2], hash_string("ant"));
        assert_eq!(f0[3], hash_string("Xxxx"));
        assert_eq!(f0[4], 0);
        assert_eq!(f0[5], 0);
        assert_eq!(f1[5], 1);
        assert_eq!(f2[4], 1);
        assert_eq!(fe[0], 0);
    }

    #[test]
    fn prefix_suffix_multibyte() {
        assert_eq!(prefix_slice("Ευρώπη"), "Ε");
        assert_eq!(suffix_slice("Ευρώπη"), "ώπη");
        assert_eq!(suffix_slice("ab"), "ab");
        assert_eq!(prefix_slice(""), "");
        assert_eq!(suffix_slice(""), "");
    }

    #[test]
    fn combined_offsets_shift_buckets() {
        let cfg_raw = HashConfig::new(DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, false);
        let cfg_off = HashConfig::new(DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, true);
        let mut scratch = FeatureScratch::default();
        let raw = extract_token_raw_features("Hello", true, None, &mut scratch);
        let b_raw = hash_raw_to_buckets(&raw, &cfg_raw);
        let b_off = hash_raw_to_buckets(&raw, &cfg_off);
        let mut off = 0i32;
        for col in 0..NUM_COLS {
            for h in 0..NUM_HASHES {
                assert!(b_raw[col * 4 + h] >= 0);
                assert!((b_raw[col * 4 + h] as u32) < DEFAULT_TABLE_ROWS[col]);
                assert_eq!(b_off[col * 4 + h], b_raw[col * 4 + h] + off);
            }
            off += DEFAULT_TABLE_ROWS[col] as i32;
        }
    }

    #[test]
    fn overrides_tsv_roundtrip() {
        let txt = "# comment\nS\tX\t101\nS\t\\t\t99\nN\t123\t456\n";
        let ov = FeatureOverrides::parse_tsv(txt).unwrap();
        assert_eq!(ov.lookup_or_hash("X"), 101);
        assert_eq!(ov.lookup_or_hash("\t"), 99);
        assert_eq!(ov.lexeme_norm.get(&123), Some(&456));
    }

    #[test]
    fn hash_config_rejects_zero_and_overflow() {
        let err_zero =
            HashConfig::try_new(DEFAULT_HASH_SEEDS, [0, 10, 10, 10, 10, 10], false).unwrap_err();
        assert!(err_zero.contains("must be positive"));

        let err_row =
            HashConfig::try_new(DEFAULT_HASH_SEEDS, [u32::MAX, 1, 1, 1, 1, 1], false).unwrap_err();
        assert!(err_row.contains("exceeds i32::MAX"));

        let err_sum = HashConfig::try_new(
            DEFAULT_HASH_SEEDS,
            [i32::MAX as u32, 1, 1, 1, 1, 1],
            true,
        )
        .unwrap_err();
        assert!(err_sum.contains("cumulative table_rows exceeds i32::MAX"));
    }

    #[test]
    fn unicode_digits_match_python_isdigit() {
        assert_eq!(word_shape("٣٤"), "dd"); // Arabic-Indic
        assert_eq!(word_shape("०१"), "dd"); // Devanagari
        assert_eq!(word_shape("０９"), "dd"); // Fullwidth
        assert_eq!(word_shape("②"), "d"); // Circled digit (Python str.isdigit() == True)
        assert_eq!(word_shape("²³"), "dd"); // Superscript digits
        assert_eq!(word_shape("½"), "½"); // Vulgar fraction (Python str.isdigit() == False)
    }
}
