//! Greedy text generation from a Bonsai MLX pack.
//!
//!   cargo run --release --example bonsai_generate -- PACK_DIR [--prompt TEXT] [--max-tokens N]
//!       [--int8] [--metal] [--think] [--raw] [--profile]
//!       [--chunks a,b,c,...] [--mass-out FILE] [--da] [--hide a-b,...] [--block N]
//!
//! `--metal` (macOS): CPU prefill, then the whole-token Metal decoder (`GpuDecoder`)
//! seeded with the prefill state; needs `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`
//! when `xcode-select` points at the command-line tools. Not combinable with the
//! attention-control surfaces (`--da`, `--hide`, `--mass-out`).
//!
//! Declarative-attention surfaces: `--chunks` gives context chunk boundaries as token
//! positions (chunk i = [p_i, p_{i+1})); `--mass-out` writes per-step, per-layer,
//! per-head softmax mass per chunk (JSON lines) during decode; `--da` parses
//! <global>/<focus magic_chunks="..">/<local> tags from the output and hides the
//! undeclared chunks from the attention layers; `--hide` applies a fixed mask.
//!
//! Renders the pack's `chat_template.jinja` (thinking off unless `--think`; `--raw`
//! skips the template), prefills, then decodes one token per step, streaming text.
//! Reports prefill and decode tok/s.

use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use hf_chat_template::{minijinja::context, ChatTemplate};
use ndarray::s;
use sds_quantization::bonsai::attention_ctl::{self, Mode};
use sds_quantization::bonsai::{
    finish_profile, set_int8_activations, start_profile, BonsaiModel, ProfileEntry,
};
use tokenizers::Tokenizer;

fn render_prompt(
    dir: &Path,
    prompt: &str,
    think: bool,
) -> Result<String, Box<dyn Error + Send + Sync>> {
    let template = ChatTemplate::from_str(&fs::read_to_string(dir.join("chat_template.jinja"))?)?;
    Ok(template.render_value(context! {
        messages => vec![context! { role => "user", content => prompt }],
        add_generation_prompt => true,
        enable_thinking => think,
    })?)
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().ok_or("usage: bonsai_generate PACK_DIR [--prompt TEXT] [--max-tokens N] [--int8] [--metal] [--think] [--raw] [--profile] [--chunks a,b,..] [--mass-out FILE] [--da] [--hide a-b,..]")?);
    let mut prompt = "What is the capital of France? Answer in one sentence.".to_string();
    let mut max_tokens = 64usize;
    let (mut think, mut raw, mut profile, mut da) = (false, false, false, false);
    let mut metal = false;
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut mass_out: Option<PathBuf> = None;
    let mut hide: Vec<(usize, usize)> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                prompt = args[i + 1].clone();
                i += 1;
            }
            "--max-tokens" => {
                max_tokens = args[i + 1].parse()?;
                i += 1;
            }
            "--int8" => set_int8_activations(true),
            "--metal" => metal = true,
            "--think" => think = true,
            "--raw" => raw = true,
            "--profile" => profile = true,
            "--da" => da = true,
            "--block" => {
                attention_ctl::set_block_size(args[i + 1].parse()?);
                i += 1;
            }
            "--chunks" => {
                let b: Vec<usize> = args[i + 1]
                    .split(',')
                    .map(|v| v.trim().parse())
                    .collect::<Result<_, _>>()?;
                chunks = b.windows(2).map(|w| (w[0], w[1])).collect();
                i += 1;
            }
            "--mass-out" => {
                mass_out = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--hide" => {
                for r in args[i + 1].split(',') {
                    let (a, b) = r.split_once('-').ok_or("--hide expects a-b,...")?;
                    hide.push((a.trim().parse()?, b.trim().parse()?));
                }
                i += 1;
            }
            other => return Err(format!("unknown arg {other}").into()),
        }
        i += 1;
    }

    let text = if raw {
        prompt.clone()
    } else {
        render_prompt(&dir, &prompt, think)?
    };
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let ids = tokenizer.encode(text.as_str(), false)?.get_ids().to_vec();
    let cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
    let eos = cfg["eos_token"]
        .as_str()
        .and_then(|t| tokenizer.token_to_id(t))
        .ok_or("eos_token missing from tokenizer_config.json")?;

    if da && chunks.is_empty() {
        return Err("--da needs --chunks".into());
    }
    if metal && (da || !hide.is_empty() || mass_out.is_some()) {
        return Err("--metal cannot be combined with --da/--hide/--mass-out".into());
    }
    if metal && !cfg!(target_os = "macos") {
        return Err("--metal needs macOS".into());
    }
    attention_ctl::set_hidden(hide.clone());
    let t0 = Instant::now();
    let model = BonsaiModel::load(&dir, None)?;
    let lm_head = model.lm_head.as_ref().ok_or("lm_head not loaded")?;
    eprintln!(
        "loaded {} layers in {:.1}s; prompt {} tokens",
        model.layers.len(),
        t0.elapsed().as_secs_f32(),
        ids.len()
    );

    let mut state = model.new_state();
    let mut out = std::io::stdout().lock();
    let mut generated: Vec<u32> = Vec::new();
    let mut printed = 0usize;
    let mut next = {
        let t = Instant::now();
        if profile {
            start_profile();
        }
        let hn = model.forward_final_norm(&ids, &mut state);
        let logits = lm_head.matmul(&hn.slice(s![-1.., ..]).to_owned());
        if profile {
            report(
                "prefill",
                ids.len(),
                finish_profile(),
                t.elapsed().as_secs_f64(),
            );
        }
        eprintln!(
            "prefill {:.2}s = {:.1} tok/s",
            t.elapsed().as_secs_f32(),
            ids.len() as f32 / t.elapsed().as_secs_f32()
        );
        argmax(logits.row(0).as_slice().unwrap())
    };
    #[cfg(target_os = "macos")]
    let mut gpu = if metal {
        let t = Instant::now();
        let mut g = sds_quantization::bonsai::metal_decode::GpuDecoder::new(
            &model,
            (ids.len() + max_tokens + 8).min(4096),
        )?;
        g.load_state(&state)?;
        eprintln!(
            "Metal decoder on {} ready in {:.1}s ({:.2} GB packed weights/token)",
            g.device_name(),
            t.elapsed().as_secs_f32(),
            g.weight_bytes() as f64 / 1e9
        );
        Some(g)
    } else {
        None
    };
    let t = Instant::now();
    if profile {
        start_profile();
    }
    if mass_out.is_some() {
        attention_ctl::start_mass(chunks.clone());
    }
    let (prefill_attended, prefill_skipped) = attention_ctl::take_stats();
    // A tag already in the prompt seeds the state, so a run can start under a declared mask.
    let mut mode = Mode::Global;
    if da {
        if let Some(m) = attention_ctl::parse_mode(&text) {
            attention_ctl::set_hidden(attention_ctl::hidden_for(&m, &chunks));
            mode = m;
        }
    }
    let mut steps: Vec<(usize, Mode)> = Vec::new();
    while generated.len() < max_tokens && next != eos {
        generated.push(next);
        let s = tokenizer.decode(&generated, true)?;
        if da {
            // Transition on the last complete tag; the mask applies from the next step.
            if let Some(m) = attention_ctl::parse_mode(&s) {
                if m != mode {
                    attention_ctl::set_hidden(attention_ctl::hidden_for(&m, &chunks));
                    mode = m;
                }
            }
            steps.push((ids.len() + generated.len(), mode.clone()));
        }
        // Only flush text that later tokens can no longer alter (multi-byte pieces).
        if s.len() > printed && !s.ends_with('\u{fffd}') {
            write!(out, "{}", &s[printed..])?;
            out.flush()?;
            printed = s.len();
        }
        #[cfg(target_os = "macos")]
        if let Some(g) = gpu.as_mut() {
            next = argmax(g.step(next)?);
            continue;
        }
        let logits = model.forward_logits(&[next], &mut state)?;
        next = argmax(logits.row(0).as_slice().unwrap());
    }
    let dt = t.elapsed().as_secs_f32();
    writeln!(out)?;
    out.flush()?;
    if profile {
        report("decode", generated.len(), finish_profile(), dt as f64);
    }
    let (attended, skipped) = attention_ctl::take_stats();
    eprintln!(
        "attended keys: prefill {prefill_attended} (skipped {prefill_skipped}), decode {attended} (skipped {skipped}, {:.1}%)",
        100.0 * skipped as f64 / (attended + skipped).max(1) as f64
    );
    if let Some(path) = mass_out {
        let r = attention_ctl::finish_mass();
        let mut f = std::io::BufWriter::new(fs::File::create(&path)?);
        for row in &r.rows {
            let m: Vec<String> = row.mass.iter().map(|v| format!("{v:.5}")).collect();
            writeln!(
                f,
                "{{\"layer\":{},\"head\":{},\"pos\":{},\"mass\":[{}]}}",
                row.layer,
                row.head,
                row.query_position,
                m.join(",")
            )?;
        }
        eprintln!(
            "attention mass: {} rows over {} chunks -> {}",
            r.rows.len(),
            r.chunks.len(),
            path.display()
        );
    }
    if da {
        let mut runs: Vec<(usize, usize, Mode)> = Vec::new();
        for (pos, m) in steps {
            match runs.last_mut() {
                Some((_, end, last)) if *last == m => *end = pos,
                _ => runs.push((pos, pos, m)),
            }
        }
        for (a, b, m) in runs {
            eprintln!("da: positions {a}..={b} {m:?}");
        }
        attention_ctl::set_hidden(Vec::new());
    }
    eprintln!(
        "decode {} tokens in {dt:.2}s = {:.2} tok/s{}",
        generated.len(),
        generated.len() as f32 / dt,
        if next == eos { " (eos)" } else { "" }
    );
    Ok(())
}

/// Calling-thread wall time per phase, ms per token; `_subset` entries nest inside others.
fn report(phase: &str, tokens: usize, mut entries: Vec<ProfileEntry>, wall: f64) {
    entries.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
    let mut accounted = 0.0;
    for e in &entries {
        if !e.name.ends_with("_subset") {
            accounted += e.seconds;
        }
        eprintln!(
            "{phase:8} {:28} calls={:<5} ms/tok={:8.3} {:5.1}%",
            e.name,
            e.calls,
            e.seconds * 1e3 / tokens.max(1) as f64,
            100.0 * e.seconds / wall
        );
    }
    eprintln!(
        "{phase:8} {:28} {:11} ms/tok={:8.3} {:5.1}%",
        "other",
        "",
        (wall - accounted) * 1e3 / tokens.max(1) as f64,
        100.0 * (wall - accounted) / wall
    );
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &x)| if x > b.1 { (i, x) } else { b },
        )
        .0 as u32
}
