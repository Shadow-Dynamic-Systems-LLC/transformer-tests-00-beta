//! BitNet B1.58 generation smoke test.
//!
//! Loads the full model, runs greedy generation on a short prompt, and
//! prints the output token IDs (decode manually or pipe to a tokenizer).
//!
//! Run with:
//!   cargo run --release --example bitnet_generate

use sds_quantization::bitnet::BitNetModel;
use std::path::Path;
use std::time::Instant;

fn main() {
    let dir = Path::new(
        "experiments/\
         bitnet-b1.58-2B-4T",
    );

    println!("Loading BitNet B1.58 2B model from {}...", dir.display());
    let t0 = Instant::now();

    let model = match BitNetModel::load(dir) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    };

    println!("Model loaded in {:.1}s", t0.elapsed().as_secs_f32());

    // Prompt: "The capital of France is"
    // Tokenized with LLaMA-3 BPE tokenizer (tokenizers library):
    //   [128000, 791, 6864, 315, 9822, 374]
    //    ^BOS    The  cap   of   France is
    let prompt_ids: Vec<u32> = vec![128000, 791, 6864, 315, 9822, 374];
    let eos = 128001u32;

    println!("\nPrompt token IDs: {:?}", prompt_ids);
    println!("Generating up to 20 tokens (greedy)...\n");

    let t_gen = Instant::now();
    let output = model.generate(&prompt_ids, 20, eos);
    let gen_time = t_gen.elapsed().as_secs_f32();

    let new_tokens = &output[prompt_ids.len()..];
    println!("Generated token IDs: {:?}", new_tokens);
    println!("Full sequence:       {:?}", output);
    println!(
        "\nGenerated {} tokens in {:.2}s ({:.1} tok/s)",
        new_tokens.len(),
        gen_time,
        new_tokens.len() as f32 / gen_time.max(0.001)
    );

    // Sanity checks
    let all_valid = output
        .iter()
        .all(|&t| (t as usize) < model.config.vocab_size);
    println!("All tokens in vocab range: {}", all_valid);
    let all_unique_ish = new_tokens
        .windows(5)
        .all(|w| !(w[0] == w[1] && w[1] == w[2] && w[2] == w[3] && w[3] == w[4]));
    println!("No 5-in-a-row repetition:  {}", all_unique_ish);
}
