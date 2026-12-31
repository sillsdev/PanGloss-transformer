//! Minimal zero-dependency `.safetensors` writer implementing the HuggingFace wire format.
//!
//! Wire format:
//! - 8-byte little-endian `u64` header length `N` (padded with ASCII spaces to 8-byte alignment)
//! - `N`-byte UTF-8 JSON header mapping tensor names to `{"dtype","shape","data_offsets"}`
//! - Concatenated little-endian row-major tensor byte payloads

use std::io::{self, BufWriter, Write};
use std::path::Path;

/// A single tensor view to serialize into a `.safetensors` file.
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn i32_slice(name: &'a str, shape: Vec<usize>, values: &'a [i32]) -> Self {
        let byte_len = std::mem::size_of_val(values);
        // SAFETY: `i32` is plain old data; on little-endian hosts this is zero-copy.
        #[cfg(target_endian = "little")]
        let data = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, byte_len) };
        #[cfg(not(target_endian = "little"))]
        compile_error!("pg-fast-shard safetensors writer expects a little-endian host");
        Self {
            name,
            dtype: "I32",
            shape,
            data,
        }
    }

    pub fn u64_slice(name: &'a str, shape: Vec<usize>, values: &'a [u64]) -> Self {
        let byte_len = std::mem::size_of_val(values);
        // SAFETY: `u64` is plain old data; on little-endian hosts this is zero-copy.
        #[cfg(target_endian = "little")]
        let data = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, byte_len) };
        #[cfg(not(target_endian = "little"))]
        compile_error!("pg-fast-shard safetensors writer expects a little-endian host");
        Self {
            name,
            dtype: "U64",
            shape,
            data,
        }
    }

    pub fn u8_slice(name: &'a str, shape: Vec<usize>, values: &'a [u8]) -> Self {
        Self {
            name,
            dtype: "U8",
            shape,
            data: values,
        }
    }
}

pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Build the 8-byte-aligned JSON header string, checking offset arithmetic for overflow.
pub fn try_build_header(
    tensors: &[TensorView<'_>],
    metadata: &[(&str, &str)],
) -> io::Result<String> {
    let mut header = String::with_capacity(256);
    header.push('{');
    let mut first = true;

    if !metadata.is_empty() {
        first = false;
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            push_json_str(&mut header, k);
            header.push(':');
            push_json_str(&mut header, v);
        }
        header.push('}');
    }

    let mut offset = 0usize;
    for t in tensors {
        if !first {
            header.push(',');
        }
        first = false;
        push_json_str(&mut header, t.name);
        header.push_str(":{\"dtype\":\"");
        header.push_str(t.dtype);
        header.push_str("\",\"shape\":[");
        for (i, dim) in t.shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            use std::fmt::Write as _;
            let _ = write!(header, "{dim}");
        }
        let end = offset.checked_add(t.data.len()).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("safetensors payload offset overflow at tensor {:?}", t.name),
            )
        })?;
        use std::fmt::Write as _;
        let _ = write!(header, "],\"data_offsets\":[{offset},{end}]}}");
        offset = end;
    }
    header.push('}');

    // Pad JSON header with ASCII spaces to an 8-byte boundary for aligned mmap/tensor reads.
    let pad = (8 - (header.len() % 8)) % 8;
    for _ in 0..pad {
        header.push(' ');
    }
    Ok(header)
}

/// Build the 8-byte-aligned JSON header string and validate data lengths.
pub fn build_header(tensors: &[TensorView<'_>], metadata: &[(&str, &str)]) -> String {
    try_build_header(tensors, metadata).expect("safetensors header overflow")
}

/// Write tensors and optional string metadata to any `Write` sink in `.safetensors` format.
pub fn write_safetensors<W: Write>(
    writer: &mut W,
    tensors: &[TensorView<'_>],
    metadata: &[(&str, &str)],
) -> io::Result<()> {
    let header = try_build_header(tensors, metadata)?;
    let header_len = header.len() as u64;
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(header.as_bytes())?;
    for t in tensors {
        writer.write_all(t.data)?;
    }
    writer.flush()
}

/// Write tensors and optional metadata to a file path.
pub fn write_safetensors_file(
    path: &Path,
    tensors: &[TensorView<'_>],
    metadata: &[(&str, &str)],
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = std::fs::File::create(path)?;
    let mut bw = BufWriter::with_capacity(1 << 20, file);
    write_safetensors(&mut bw, tensors, metadata)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_is_8_byte_aligned_and_valid() {
        let a = [1i32, 2, 3, 4];
        let b = [10u8, 20, 30];
        let tensors = [
            TensorView::i32_slice("a", vec![2, 2], &a),
            TensorView::u8_slice("b", vec![3], &b),
        ];
        let mut buf = Vec::new();
        write_safetensors(&mut buf, &tensors, &[("lang", "en")]).unwrap();

        let hlen = u64::from_le_bytes(buf[..8].try_into().unwrap()) as usize;
        assert_eq!(hlen % 8, 0);
        let hstr = std::str::from_utf8(&buf[8..8 + hlen]).unwrap();
        assert!(hstr.contains("\"__metadata__\":{\"lang\":\"en\"}"));
        assert!(hstr.contains("\"a\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,16]}"));
        assert!(hstr.contains("\"b\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[16,19]}"));
        assert_eq!(buf.len(), 8 + hlen + 19);
        let data = &buf[8 + hlen..];
        assert_eq!(i32::from_le_bytes(data[0..4].try_into().unwrap()), 1);
        assert_eq!(i32::from_le_bytes(data[12..16].try_into().unwrap()), 4);
        assert_eq!(&data[16..19], &[10, 20, 30]);
    }
}
