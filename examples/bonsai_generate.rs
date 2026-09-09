//! Greedy text generation from a Bonsai MLX pack.
//!
//!   cargo run --release --example bonsai_generate -- PACK_DIR [--prompt TEXT] [--max-tokens N]
//!       [--int8] [--think] [--raw]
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
use sds_quantization::bonsai::{set_int8_activations, BonsaiModel};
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
    let dir = PathBuf::from(args.first().ok_or("usage: bonsai_generate PACK_DIR [--prompt TEXT] [--max-tokens N] [--int8] [--think] [--raw]")?);
    let mut prompt = "What is the capital of France? Answer in one sentence.".to_string();
    let mut max_tokens = 64usize;
    let (mut think, mut raw) = (false, false);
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
            "--think" => think = true,
            "--raw" => raw = true,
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
        let hn = model.forward_final_norm(&ids, &mut state);
        let logits = lm_head.matmul(&hn.slice(s![-1.., ..]).to_owned());
        eprintln!(
            "prefill {:.2}s = {:.1} tok/s",
            t.elapsed().as_secs_f32(),
            ids.len() as f32 / t.elapsed().as_secs_f32()
        );
        argmax(logits.row(0).as_slice().unwrap())
    };
    let t = Instant::now();
    while generated.len() < max_tokens && next != eos {
        generated.push(next);
        let s = tokenizer.decode(&generated, true)?;
        // Only flush text that later tokens can no longer alter (multi-byte pieces).
        if s.len() > printed && !s.ends_with('\u{fffd}') {
            write!(out, "{}", &s[printed..])?;
            out.flush()?;
            printed = s.len();
        }
        let logits = model.forward_logits(&[next], &mut state)?;
        next = argmax(logits.row(0).as_slice().unwrap());
    }
    let dt = t.elapsed().as_secs_f32();
    writeln!(out)?;
    eprintln!(
        "decode {} tokens in {dt:.2}s = {:.2} tok/s{}",
        generated.len(),
        generated.len() as f32 / dt,
        if next == eos { " (eos)" } else { "" }
    );
    Ok(())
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
