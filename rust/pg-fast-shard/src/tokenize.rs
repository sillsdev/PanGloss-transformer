//! Fast UTF-8 multilingual tokenizer and normalized sentence hash for deduplication.
//!
//! Designed for high-throughput (`>= 4M tok/s` on 1-2 CPU cores) zero-dependency
//! processing across `en`, `de`, `fi`, `pl`, `el`, and `es`.

use crate::hash::murmurhash64a;

/// Supported language codes for minor punctuation/contraction rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    En,
    De,
    Fi,
    Pl,
    El,
    Es,
    Generic,
}

impl Lang {
    pub fn parse(code: &str) -> Self {
        match code.to_ascii_lowercase().as_str() {
            "en" => Self::En,
            "de" => Self::De,
            "fi" => Self::Fi,
            "pl" => Self::Pl,
            "el" => Self::El,
            "es" => Self::Es,
            _ => Self::Generic,
        }
    }
}

/// A borrowed token span inside an input sentence `&str`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan<'a> {
    pub text: &'a str,
    pub ws_after: bool,
}

/// Compute a normalized sentence hash (trim + collapse whitespace + lowercase -> MurmurHash64A)
/// for exact-line deduplication without heap allocation on ASCII lines.
pub fn normalized_sentence_hash(line: &str, buf: &mut String) -> u64 {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return 0;
    }
    buf.clear();
    buf.reserve(trimmed.len());
    let mut prev_ws = false;
    if trimmed.is_ascii() {
        for b in trimmed.bytes() {
            if b.is_ascii_whitespace() {
                if !prev_ws {
                    buf.push(' ');
                    prev_ws = true;
                }
            } else {
                buf.push(b.to_ascii_lowercase() as char);
                prev_ws = false;
            }
        }
    } else {
        for c in trimmed.chars() {
            if c.is_whitespace() {
                if !prev_ws {
                    buf.push(' ');
                    prev_ws = true;
                }
            } else {
                for lc in c.to_lowercase() {
                    buf.push(lc);
                }
                prev_ws = false;
            }
        }
    }
    murmurhash64a(buf.as_bytes(), 1)
}

#[inline]
fn is_split_punct_ascii(b: u8) -> bool {
    matches!(
        b,
        b',' | b'.'
            | b';'
            | b':'
            | b'!'
            | b'?'
            | b'('
            | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'"'
            | b'\''
            | b'`'
            | b'<'
            | b'>'
            | b'/'
            | b'\\'
            | b'|'
            | b'@'
            | b'#'
            | b'$'
            | b'%'
            | b'^'
            | b'&'
            | b'*'
            | b'+'
            | b'='
            | b'~'
    )
}

#[inline]
fn is_split_punct_char(c: char) -> bool {
    if c.is_ascii() {
        return is_split_punct_ascii(c as u8);
    }
    let cp = c as u32;
    matches!(
        cp,
        0x00A1 // ¡
        | 0x00AB // «
        | 0x00BB // »
        | 0x00BF // ¿
        | 0x037E // Greek question mark ;
        | 0x0387 // Greek ano teleia ·
        | 0x2010..=0x2027 // hyphens, dashes, smart quotes, ellipsis
        | 0x2030..=0x203E // per mille, prime, guillemets
        | 0x20AC // €
    )
}

#[inline]
fn is_en_contraction_suffix(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len >= 4 {
        let tail3 = &bytes[len - 3..];
        if (tail3[0] == b'n' || tail3[0] == b'N')
            && tail3[1] == b'\''
            && (tail3[2] == b't' || tail3[2] == b'T')
        {
            return Some(len - 3);
        }
        // Smart apostrophe U+2019 (3 bytes: E2 80 99)
        if len >= 6
            && (bytes[len - 5] == b'n' || bytes[len - 5] == b'N')
            && bytes[len - 4..len - 1] == [0xE2, 0x80, 0x99]
            && (bytes[len - 1] == b't' || bytes[len - 1] == b'T')
        {
            return Some(len - 5);
        }
    }
    if len >= 3 && bytes[len - 2] == b'\'' {
        let c = bytes[len - 1].to_ascii_lowercase();
        if matches!(c, b's' | b'd' | b'm') {
            return Some(len - 2);
        }
    }
    if len >= 4 && bytes[len - 3] == b'\'' {
        let c1 = bytes[len - 2].to_ascii_lowercase();
        let c2 = bytes[len - 1].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(len - 3);
        }
    }
    None
}

#[inline]
fn is_leading_punct(c: char) -> bool {
    is_split_punct_char(c) || c == '-'
}

#[inline]
fn is_trailing_punct(c: char) -> bool {
    is_split_punct_char(c) || c == '-'
}

/// Tokenize a whitespace-delimited chunk into `out`, setting `ws_after` on the last emitted token.
#[inline]
fn emit_chunk<'a>(chunk: &'a str, ws_after: bool, lang: Lang, out: &mut Vec<TokenSpan<'a>>) {
    let start_idx = out.len();
    let mut s = chunk;

    // 1. Peel leading punctuation (keep multi-char '...' or '--' grouped).
    while let Some(c) = s.chars().next() {
        if !is_leading_punct(c) {
            break;
        }
        // Keep leading decimal sign attached to numbers like .5 or -5.
        if (c == '-' || c == '+')
            && s.len() > 1
            && s.as_bytes()[1].is_ascii_digit()
            && out.len() == start_idx
        {
            break;
        }
        if c == '.' && s.starts_with("...") {
            out.push(TokenSpan {
                text: &s[..3],
                ws_after: false,
            });
            s = &s[3..];
        } else if c == '-' && s.starts_with("--") {
            let mut end = 2;
            while end < s.len() && s.as_bytes()[end] == b'-' {
                end += 1;
            }
            out.push(TokenSpan {
                text: &s[..end],
                ws_after: false,
            });
            s = &s[end..];
        } else {
            let clen = c.len_utf8();
            out.push(TokenSpan {
                text: &s[..clen],
                ws_after: false,
            });
            s = &s[clen..];
        }
    }

    // 2. Peel trailing punctuation (remember byte offset, emit in original order).
    let mut trail: [(&'a str, ()); 16] = [("", ()); 16];
    let mut n_trail = 0usize;
    let mut extra_trail: Vec<&'a str> = Vec::new();
    let mut body = s;

    while let Some(c) = body.chars().next_back() {
        if !is_trailing_punct(c) {
            break;
        }
        let slice_len = if c == '.' && body.ends_with("...") {
            3
        } else if c == '-' && body.ends_with("--") {
            let mut len = 2;
            let bytes = body.as_bytes();
            while len < bytes.len() && bytes[bytes.len() - 1 - len] == b'-' {
                len += 1;
            }
            len
        } else {
            c.len_utf8()
        };
        let tok = &body[body.len() - slice_len..];
        body = &body[..body.len() - slice_len];
        if n_trail < trail.len() {
            trail[n_trail] = (tok, ());
            n_trail += 1;
        } else {
            extra_trail.push(tok);
        }
    }

    // 3. Emit body, handling ASCII internal punctuation splits (`/` or `:` between words)
    //    and English contractions (`don't` -> `do`, `n't`).
    if !body.is_empty() {
        if lang == Lang::En {
            if let Some(split_at) = is_en_contraction_suffix(body) {
                if split_at > 0 {
                    out.push(TokenSpan {
                        text: &body[..split_at],
                        ws_after: false,
                    });
                    out.push(TokenSpan {
                        text: &body[split_at..],
                        ws_after: false,
                    });
                } else {
                    out.push(TokenSpan {
                        text: body,
                        ws_after: false,
                    });
                }
            } else {
                emit_body_slashes(body, out);
            }
        } else {
            emit_body_slashes(body, out);
        }
    }

    // 4. Emit peeled trailing punctuation in forward order.
    for tok in extra_trail.iter().rev() {
        out.push(TokenSpan {
            text: tok,
            ws_after: false,
        });
    }
    for i in (0..n_trail).rev() {
        out.push(TokenSpan {
            text: trail[i].0,
            ws_after: false,
        });
    }

    if out.len() > start_idx {
        if let Some(last) = out.last_mut() {
            last.ws_after = ws_after;
        }
    }
}

#[inline]
fn emit_body_slashes<'a>(body: &'a str, out: &mut Vec<TokenSpan<'a>>) {
    // Fast path: no slash/semicolon/em-dash inside body.
    if !body.bytes().any(|b| matches!(b, b'/' | b';')) {
        out.push(TokenSpan {
            text: body,
            ws_after: false,
        });
        return;
    }
    // Split on '/' and ';' while keeping digits like "2024/2025" split cleanly like spaCy.
    let mut start = 0;
    let bytes = body.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'/' || b == b';' {
            if i > start {
                out.push(TokenSpan {
                    text: &body[start..i],
                    ws_after: false,
                });
            }
            out.push(TokenSpan {
                text: &body[i..i + 1],
                ws_after: false,
            });
            start = i + 1;
        }
    }
    if start < body.len() {
        out.push(TokenSpan {
            text: &body[start..],
            ws_after: false,
        });
    }
}

/// Tokenize a raw UTF-8 line into `out` (cleared first), borrowing directly from `line`.
pub fn tokenize_line<'a>(line: &'a str, lang: Lang, out: &mut Vec<TokenSpan<'a>>) {
    out.clear();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    // Skip leading whitespace.
    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_whitespace() {
                i += 1;
            } else {
                break;
            }
        } else {
            let ch = line[i..].chars().next().unwrap();
            if ch.is_whitespace() {
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    while i < len {
        let start = i;
        // Scan until whitespace.
        while i < len {
            let b = bytes[i];
            if b < 0x80 {
                if b.is_ascii_whitespace() {
                    break;
                }
                i += 1;
            } else {
                let ch = line[i..].chars().next().unwrap();
                if ch.is_whitespace() {
                    break;
                }
                i += ch.len_utf8();
            }
        }
        let chunk = &line[start..i];
        let ws_start = i;
        // Skip following whitespace.
        while i < len {
            let b = bytes[i];
            if b < 0x80 {
                if b.is_ascii_whitespace() {
                    i += 1;
                } else {
                    break;
                }
            } else {
                let ch = line[i..].chars().next().unwrap();
                if ch.is_whitespace() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
        }
        // Set ws_after=true whenever whitespace followed the chunk and more text follows.
        let ws_after = i > ws_start && i < len;
        emit_chunk(chunk, ws_after, lang, out);
    }
}

/// Split a pre-tokenized line on `sep` (default `' '`), setting `ws_after` for non-final tokens.
pub fn split_pretokenized<'a>(line: &'a str, sep: char, out: &mut Vec<TokenSpan<'a>>) {
    out.clear();
    if line.is_empty() {
        return;
    }
    let parts = line.split(sep).filter(|p| !p.is_empty());
    for part in parts {
        out.push(TokenSpan {
            text: part,
            ws_after: true,
        });
    }
    if let Some(last) = out.last_mut() {
        last.ws_after = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts<'a>(spans: &[TokenSpan<'a>]) -> Vec<&'a str> {
        spans.iter().map(|s| s.text).collect()
    }

    #[test]
    fn tokenize_english_contractions_and_punct() {
        let mut out = Vec::new();
        tokenize_line("We don't ignore (rules), Mr.!", Lang::En, &mut out);
        assert_eq!(
            texts(&out),
            vec!["We", "do", "n't", "ignore", "(", "rules", ")", ",", "Mr", ".", "!"]
        );
        assert!(out[0].ws_after); // "We "
        assert!(!out[1].ws_after); // "do" before "n't"
        assert!(out[2].ws_after); // "n't "
        assert!(!out[4].ws_after); // "(" before "rules"
        assert!(!out[10].ws_after); // final "!"
    }

    #[test]
    fn tokenize_multilingual_europarl() {
        let mut out = Vec::new();

        // German
        tokenize_line("„Die EU“, sagte er (2025).", Lang::De, &mut out);
        assert_eq!(
            texts(&out),
            vec!["„", "Die", "EU", "“", ",", "sagte", "er", "(", "2025", ")", "."]
        );

        // Greek
        tokenize_line("Τι συμβαίνει; Είμαστε εδώ…", Lang::El, &mut out);
        assert_eq!(
            texts(&out),
            vec!["Τι", "συμβαίνει", ";", "Είμαστε", "εδώ", "…"]
        );

        // Spanish
        tokenize_line("¿Cómo está usted?", Lang::Es, &mut out);
        assert_eq!(texts(&out), vec!["¿", "Cómo", "está", "usted", "?"]);

        // Finnish & Polish
        tokenize_line("Euroopan unioni hyväksyi säännöt.", Lang::Fi, &mut out);
        assert_eq!(
            texts(&out),
            vec!["Euroopan", "unioni", "hyväksyi", "säännöt", "."]
        );
        tokenize_line("W związku z tym, mówimy: tak!", Lang::Pl, &mut out);
        assert_eq!(
            texts(&out),
            vec!["W", "związku", "z", "tym", ",", "mówimy", ":", "tak", "!"]
        );
    }

    #[test]
    fn normalized_sentence_hash_dedup() {
        let mut buf = String::new();
        let h1 = normalized_sentence_hash("  Hello   World! ", &mut buf);
        let h2 = normalized_sentence_hash("hello world!", &mut buf);
        let h3 = normalized_sentence_hash("hello world?", &mut buf);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn pretokenized_split() {
        let mut out = Vec::new();
        split_pretokenized("The cat sat .", ' ', &mut out);
        assert_eq!(texts(&out), vec!["The", "cat", "sat", "."]);
        assert!(out[0].ws_after);
        assert!(!out[3].ws_after);
    }
}
