//! Run the Gemma 4 text path from either integer token IDs or raw text.
//!
//! Usage:
//!   cargo run --release --example gemma4_generate -- MODEL_DIR 2,3,4 16
//!   cargo run --release --example gemma4_generate -- MODEL_DIR --text "Hello" 16

use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use hf_chat_template::{minijinja::context, ChatTemplate};
use sds_quantization::gemma4_generate::{load_recommended_generation_config, Gemma4Model};
use tokenizers::Tokenizer;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: {} MODEL_DIR TOKEN_ID[,TOKEN_ID...] [MAX_NEW_TOKENS] | {} MODEL_DIR --text PROMPT [MAX_NEW_TOKENS]",
            args[0],
            args[0]
        );
        std::process::exit(2);
    }

    let model_dir = PathBuf::from(&args[1]);
    let (token_ids, max_new_tokens) = if args[2] == "--text" {
        if args.len() < 4 {
            eprintln!("--text requires MODEL_DIR --text PROMPT [MAX_NEW_TOKENS]");
            std::process::exit(2);
        }
        let prompt = args[3].as_str();
        let max_new_tokens = args.get(4).map(|value| value.parse()).transpose()?;
        let token_ids = tokenize_prompt(&model_dir, prompt)?;
        (token_ids, max_new_tokens.unwrap_or(16))
    } else {
        let token_ids: Vec<u32> = args[2]
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let max_new_tokens = args.get(3).map(|value| value.parse()).transpose()?;
        (token_ids, max_new_tokens.unwrap_or(16))
    };

    let model = Gemma4Model::from_dir(Path::new(&model_dir))?;
    let logits = model.forward(&token_ids)?;
    if !logits.iter().all(|value| value.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "non-finite logits from Gemma4 forward",
        )
        .into());
    }

    let last = logits.row(logits.nrows() - 1);
    let mut ranked: Vec<(usize, f32)> = last
        .iter()
        .enumerate()
        .map(|(idx, &value)| (idx, value))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    println!(
        "initial_top10: {:?}",
        ranked
            .into_iter()
            .take(10)
            .map(|(idx, score)| format!("{idx}:{score:.4}"))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let generation_config = load_recommended_generation_config(&model_dir, max_new_tokens);
    let output = model.generate(&token_ids, &generation_config)?;
    let continuation = &output[token_ids.len()..];

    println!(
        "input_tokens: {}",
        token_ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    println!(
        "generated_tokens: {}",
        output
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );

    if !continuation.is_empty() {
        let continuation_text = decode_tokens(&model_dir, continuation)?;
        println!("generated_text: {}", continuation_text.trim_end());
    }

    Ok(())
}

fn tokenize_prompt(model_dir: &Path, prompt: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let tokenizer_path = model_dir.join("tokenizer.json");
    let tokenizer_json = fs::read_to_string(&tokenizer_path)?;
    let tokenizer_spec: serde_json::Value = serde_json::from_str(&tokenizer_json)?;

    let token_text = if let Some(template_text) = preferred_chat_template_text(model_dir) {
        match tokenize_with_template(prompt, &template_text, &tokenizer_spec) {
            Ok(Some(prompt_text)) => prompt_text,
            Ok(None) => prompt.to_string(),
            Err(_) => prompt.to_string(),
        }
    } else {
        prompt.to_string()
    };

    let tokenizer = Tokenizer::from_file(tokenizer_path.to_str().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "tokenizer.json path is not valid utf-8",
        )
    })?)
    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;

    let encoded = tokenizer
        .encode(token_text, false)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    Ok(encoded.get_ids().to_vec())
}

fn preferred_chat_template_text(model_dir: &Path) -> Option<String> {
    let candidate = model_dir.join("chat_template.jinja");
    if candidate.exists() {
        return fs::read_to_string(candidate).ok();
    }

    let model_config_path = model_dir.join("tokenizer_config.json");
    let config_body = fs::read_to_string(model_config_path).ok()?;
    let config = serde_json::from_str::<serde_json::Value>(&config_body).ok()?;
    config
        .get("chat_template")
        .and_then(serde_json::Value::as_str)
        .map(ToString::to_string)
}

fn decode_tokens(model_dir: &Path, token_ids: &[u32]) -> Result<String, Box<dyn Error>> {
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    let rendered = tokenizer
        .decode(token_ids, true)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    Ok(rendered)
}

fn tokenize_with_template(
    prompt: &str,
    template_text: &str,
    tokenizer_spec: &serde_json::Value,
) -> Result<Option<String>, Box<dyn Error>> {
    let template = ChatTemplate::from_str(template_text)?;

    let bos_token = token_field_to_string(tokenizer_spec, "bos_token");
    let eos_token = token_field_to_string(tokenizer_spec, "eos_token");

    let rendered = template.render_value(context! {
        messages => vec![context! { role => "user", content => prompt }],
        add_generation_prompt => true,
        bos_token => bos_token.unwrap_or_default(),
        eos_token => eos_token.unwrap_or_default(),
    })?;

    Ok(Some(rendered))
}

fn token_field_to_string(tokenizer_spec: &serde_json::Value, key: &str) -> Option<String> {
    fn as_token_string(value: &serde_json::Value) -> Option<String> {
        match value {
            serde_json::Value::String(value) => Some(value.clone()),
            serde_json::Value::Object(obj) => obj
                .get("content")
                .and_then(|value| value.as_str())
                .map(ToString::to_string),
            _ => None,
        }
    }

    tokenizer_spec
        .get(key)
        .and_then(as_token_string)
        .or_else(|| {
            tokenizer_spec
                .get("special_tokens_map")
                .and_then(|entry| entry.get(key))
                .and_then(as_token_string)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn token_field_to_string_prefers_top_level_then_falls_back_to_special_map() {
        let direct = json!({
            "bos_token": "<|start|>",
            "special_tokens_map": {
                "bos_token": "SHOULD_NOT_PREVAIL",
                "eos_token": {"content": "<|end|>"},
            }
        });

        let from_top_level = token_field_to_string(&direct, "bos_token");
        assert_eq!(from_top_level.as_deref(), Some("<|start|>"));

        let fallback = token_field_to_string(&direct, "eos_token");
        assert_eq!(fallback.as_deref(), Some("<|end|>"));
    }

    #[test]
    fn tokenize_with_template_renders_chat_prompt() {
        let dir = tempdir().unwrap();
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(
            &template_path,
            "{{ bos_token }}{% for message in messages %}[{{ message.role }}]{{ message.content }}{% endfor %}{% if add_generation_prompt %} <assistant>{% endif %}",
        )
        .unwrap();

        let tokenizer_spec = json!({
            "bos_token": "<|start|>",
            "special_tokens_map": {"eos_token": "<|end|>"}
        });

        let rendered = tokenize_with_template(
            "how are you",
            &fs::read_to_string(&template_path).unwrap(),
            &tokenizer_spec,
        )
        .unwrap();
        assert_eq!(rendered.unwrap(), "<|start|>[user]how are you <assistant>");
    }

    #[test]
    fn preferred_chat_template_text_prefers_file_then_config_entry() {
        let dir = tempdir().unwrap();
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(&template_path, "{{ bos_token }}file{{ eos_token }}").unwrap();
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"chat_template":"{{ bos_token }}config{{ eos_token }}"}"#,
        )
        .unwrap();
        let discovered = preferred_chat_template_text(dir.path()).unwrap();
        assert_eq!(discovered, "{{ bos_token }}file{{ eos_token }}");
    }

    #[test]
    fn tokenize_with_template_rejects_invalid_template() {
        let tokenizer_spec = json!({"bos_token": "<|start|>"});
        let result = tokenize_with_template("bad", "{{ bos_token", &tokenizer_spec);
        assert!(result.is_err());
    }
}
