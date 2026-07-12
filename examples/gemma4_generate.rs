//! Run the Gemma 4 text path from integer token IDs.
//!
//! Usage:
//!   cargo run --release --example gemma4_generate -- MODEL_DIR 2,3,4 16

use std::path::Path;

use sds_quantization::gemma4_generate::{Gemma4Model, GenerationConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: {} MODEL_DIR TOKEN_ID[,TOKEN_ID...] [MAX_NEW_TOKENS]",
            args[0]
        );
        std::process::exit(2);
    }
    let token_ids: Vec<u32> = args[2]
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let max_new_tokens = args
        .get(3)
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(16);

    let model = Gemma4Model::from_dir(Path::new(&args[1]))?;
    let output = model.generate(&token_ids, &GenerationConfig::greedy(max_new_tokens))?;
    println!(
        "{}",
        output
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    Ok(())
}
