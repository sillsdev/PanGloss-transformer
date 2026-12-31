//! CLI entry point for `pg-fast-shard`.
//!
//! Subcommands:
//! - `hash-tokens`: tokenize (or accept pre-tokenized lines) and write `.safetensors`
//! - `bench`: measure single/dual-thread throughput on raw text or CoNLL-U `# text =` lines

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use pg_fast_shard::hash::{
    FeatureOverrides, HashConfig, DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, NUM_COLS,
};
use pg_fast_shard::safetensors::push_json_str;
use pg_fast_shard::tokenize::Lang;
use pg_fast_shard::{try_process_lines, PackedBatch, ShardOptions};

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         pg-fast-shard hash-tokens --input <path|-> --output <path.safetensors> [options]\n    \
           --lang <code>            (en|de|fi|pl|el|es, default: en)\n    \
           --pretokenized           input lines are already tokenized\n    \
           --sep <char>             token separator for --pretokenized (default: space)\n    \
           --dedup                  drop exact duplicate normalized lines\n    \
           --min-tokens <N>         minimum tokens per sentence (default: 0)\n    \
           --max-tokens <N>         maximum tokens per sentence (default: 0 = unlimited)\n    \
           --drop-empty             drop empty lines\n    \
           --combined-offsets       shift bucket IDs by cumulative table_rows offsets\n    \
           --include-raw            include feat_raw U64 [N_tok, 6] tensor\n    \
           --overrides <path>       TSV symbol_ids/lexeme_norm overrides\n    \
           --seeds <s0,...,s5>      override 6 hash seeds\n    \
           --rows <r0,...,r5>       override 6 table row counts\n  \
         pg-fast-shard bench --input <path> [options]\n    \
           --lang <code>            (default: en)\n    \
           --format <auto|text|conllu>  extract `# text = ...` for conllu (default: auto)\n    \
           --threads <1|2>          worker threads (default: 1)\n    \
           --dedup                  enable normalized exact-line dedup (default: on)\n    \
           --no-dedup               disable dedup\n    \
           --repeat <N>             repeat input lines N times (default: 1)\n    \
           --output <path>          also write .safetensors output and time it"
    );
}

fn parse_u64_6(spec: &str) -> Result<[u64; NUM_COLS], String> {
    let vals: Vec<u64> = spec
        .split(',')
        .map(|s| s.trim().parse::<u64>().map_err(|e| format!("bad integer {s:?}: {e}")))
        .collect::<Result<_, _>>()?;
    vals.try_into()
        .map_err(|_| format!("expected {NUM_COLS} comma-separated integers, got {spec:?}"))
}

fn parse_u32_6(spec: &str) -> Result<[u32; NUM_COLS], String> {
    let vals: Vec<u32> = spec
        .split(',')
        .map(|s| s.trim().parse::<u32>().map_err(|e| format!("bad integer {s:?}: {e}")))
        .collect::<Result<_, _>>()?;
    vals.try_into()
        .map_err(|_| format!("expected {NUM_COLS} comma-separated integers, got {spec:?}"))
}

fn read_input(path: &str) -> io::Result<String> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        Ok(buf)
    } else {
        std::fs::read_to_string(path)
    }
}

fn extract_conllu_texts(content: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("# text = ") {
            lines.push(rest);
        }
    }
    lines
}

fn cmd_hash_tokens(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut lang_code = String::from("en");
    let mut pretokenized = false;
    let mut sep = ' ';
    let mut dedup = false;
    let mut min_tokens = 0usize;
    let mut max_tokens = 0usize;
    let mut keep_empty = true;
    let mut combined_offsets = false;
    let mut include_raw = false;
    let mut overrides_path: Option<PathBuf> = None;
    let mut seeds = DEFAULT_HASH_SEEDS;
    let mut table_rows = DEFAULT_TABLE_ROWS;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--input" => input = Some(next(&mut i)?),
            "--output" => output = Some(PathBuf::from(next(&mut i)?)),
            "--lang" => lang_code = next(&mut i)?,
            "--pretokenized" => pretokenized = true,
            "--sep" => {
                let s = next(&mut i)?;
                sep = match s.as_str() {
                    "\\t" => '\t',
                    other => other
                        .chars()
                        .next()
                        .ok_or_else(|| "empty --sep value".to_string())?,
                };
            }
            "--dedup" => dedup = true,
            "--min-tokens" => {
                min_tokens = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --min-tokens: {e}"))?
            }
            "--max-tokens" => {
                max_tokens = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --max-tokens: {e}"))?
            }
            "--drop-empty" => keep_empty = false,
            "--combined-offsets" => combined_offsets = true,
            "--include-raw" => include_raw = true,
            "--overrides" => overrides_path = Some(PathBuf::from(next(&mut i)?)),
            "--seeds" => seeds = parse_u64_6(&next(&mut i)?)?,
            "--rows" => table_rows = parse_u32_6(&next(&mut i)?)?,
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let input = input.ok_or("missing --input")?;
    let output = output.ok_or("missing --output")?;
    let overrides = match overrides_path {
        Some(ref p) => Some(FeatureOverrides::load_tsv(p).map_err(|e| format!("overrides: {e}"))?),
        None => None,
    };

    let hash_cfg = HashConfig::try_new(seeds, table_rows, combined_offsets)?;
    let content = read_input(&input).map_err(|e| format!("read input: {e}"))?;
    let opts = ShardOptions {
        lang: Lang::parse(&lang_code),
        pretokenized,
        sep,
        dedup,
        min_tokens,
        max_tokens,
        keep_empty,
        include_raw,
        hash_cfg,
    };

    let batch = try_process_lines(content.lines(), &opts, overrides.as_ref())?;
    batch
        .write_safetensors(&output, &lang_code, combined_offsets)
        .map_err(|e| format!("write safetensors: {e}"))?;
    let mut out_json = String::new();
    push_json_str(&mut out_json, &output.display().to_string());
    println!(
        "{{\"sents_in\":{},\"sents_kept\":{},\"deduped\":{},\"tokens\":{},\"output\":{out_json}}}",
        batch.n_sents_in, batch.n_sents_kept, batch.n_deduped, batch.n_tokens,
    );
    Ok(())
}

fn run_parallel_bench(
    lines: &[&str],
    opts: &ShardOptions,
    threads: usize,
) -> Result<(usize, usize, usize, usize, Option<PackedBatch>), String> {
    if threads <= 1 || lines.len() < 1024 {
        let b = try_process_lines(lines.iter().copied(), opts, None)?;
        return Ok((
            b.n_sents_in,
            b.n_sents_kept,
            b.n_deduped,
            b.n_tokens,
            Some(b),
        ));
    }
    let chunk_size = lines.len().div_ceil(threads);
    let mut s_in = 0usize;
    let mut s_kept = 0usize;
    let mut deduped = 0usize;
    let mut tokens = 0usize;
    let results: Vec<Result<PackedBatch, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = lines
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || try_process_lines(chunk.iter().copied(), opts, None))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .collect()
    });
    for res in results {
        let b = res?;
        s_in += b.n_sents_in;
        s_kept += b.n_sents_kept;
        deduped += b.n_deduped;
        tokens += b.n_tokens;
    }
    Ok((s_in, s_kept, deduped, tokens, None))
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut lang_code = String::from("en");
    let mut format = String::from("auto");
    let mut threads = 1usize;
    let mut dedup = true;
    let mut repeat = 1usize;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--input" => input = Some(next(&mut i)?),
            "--output" => output = Some(PathBuf::from(next(&mut i)?)),
            "--lang" => lang_code = next(&mut i)?,
            "--format" => format = next(&mut i)?,
            "--threads" => {
                threads = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --threads: {e}"))?
            }
            "--dedup" => dedup = true,
            "--no-dedup" => dedup = false,
            "--repeat" => {
                repeat = next(&mut i)?
                    .parse()
                    .map_err(|e| format!("bad --repeat: {e}"))?
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let input = input.ok_or("missing --input")?;
    let threads = threads.clamp(1, 2);
    let repeat = repeat.max(1);
    let content = std::fs::read_to_string(&input).map_err(|e| format!("read input: {e}"))?;
    let is_conllu = match format.as_str() {
        "conllu" => true,
        "text" => false,
        _ => Path::new(&input)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("conllu")),
    };

    let base_lines: Vec<&str> = if is_conllu {
        extract_conllu_texts(&content)
    } else {
        content.lines().collect()
    };
    let mut all_lines = Vec::with_capacity(base_lines.len() * repeat);
    for _ in 0..repeat {
        all_lines.extend_from_slice(&base_lines);
    }
    let total_bytes: usize = all_lines.iter().map(|s| s.len() + 1).sum();

    let opts = ShardOptions {
        lang: Lang::parse(&lang_code),
        pretokenized: false,
        sep: ' ',
        dedup,
        min_tokens: 0,
        max_tokens: 0,
        keep_empty: false,
        include_raw: false,
        hash_cfg: HashConfig::try_new(DEFAULT_HASH_SEEDS, DEFAULT_TABLE_ROWS, true)?,
    };

    let t0 = Instant::now();
    let (s_in, s_kept, deduped, tokens, maybe_batch) =
        run_parallel_bench(&all_lines, &opts, threads)?;
    let parse_secs = t0.elapsed().as_secs_f64();

    let mut write_secs = 0.0f64;
    if let Some(ref out_path) = output {
        let tw = Instant::now();
        if let Some(ref b) = maybe_batch {
            b.write_safetensors(out_path, &lang_code, true)
                .map_err(|e| format!("write safetensors: {e}"))?;
        } else {
            let b = try_process_lines(all_lines.iter().copied(), &opts, None)?;
            b.write_safetensors(out_path, &lang_code, true)
                .map_err(|e| format!("write safetensors: {e}"))?;
        }
        write_secs = tw.elapsed().as_secs_f64();
    }

    let tok_per_s = if parse_secs > 0.0 {
        tokens as f64 / parse_secs
    } else {
        0.0
    };
    let sent_per_s = if parse_secs > 0.0 {
        s_in as f64 / parse_secs
    } else {
        0.0
    };
    let mb_per_s = if parse_secs > 0.0 {
        (total_bytes as f64 / (1024.0 * 1024.0)) / parse_secs
    } else {
        0.0
    };
    let proj_1m_s = if sent_per_s > 0.0 {
        1_000_000.0 / sent_per_s
    } else {
        0.0
    };
    let proj_27m_s = if tok_per_s > 0.0 {
        27_000_000.0 / tok_per_s
    } else {
        0.0
    };

    let mut lang_json = String::new();
    push_json_str(&mut lang_json, &lang_code);
    println!(
        "{{\"lang\":{lang_json},\"threads\":{threads},\"dedup\":{dedup},\
         \"sents_in\":{s_in},\"sents_kept\":{s_kept},\"deduped\":{deduped},\
         \"tokens\":{tokens},\"bytes\":{total_bytes},\
         \"parse_secs\":{parse_secs:.4},\"write_secs\":{write_secs:.4},\
         \"tok_per_s\":{tok_per_s:.0},\"sent_per_s\":{sent_per_s:.0},\
         \"mb_per_s\":{mb_per_s:.1},\"proj_1m_sents_s\":{proj_1m_s:.2},\
         \"proj_27m_toks_s\":{proj_27m_s:.2}}}"
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print_usage();
        std::process::exit(2);
    };
    let res = match cmd.as_str() {
        "hash-tokens" => cmd_hash_tokens(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        print_usage();
        std::process::exit(1);
    }
}
