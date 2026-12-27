//! Text-only Qwen3-VL: all three rotary axes share the same positions.
use crate::layers::{Rope, attention, linear, read_json, rms, weights};
use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::silu;
use serde::Deserialize;
use std::path::Path;
use tokenizers::Tokenizer;

const TAPS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

#[derive(Deserialize)]
struct Config {
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    rope_parameters: Option<serde_json::Value>,
    num_hidden_layers: usize,
    #[serde(default)]
    attention_bias: bool,
}

pub fn encode(root: &Path, prompt: &str, limit: usize) -> Result<Tensor> {
    let mut tokenizer =
        Tokenizer::from_file(root.join("tokenizer/tokenizer.json")).map_err(anyhow::Error::msg)?;
    tokenizer
        .with_padding(None)
        .with_truncation(None)
        .map_err(anyhow::Error::msg)?;
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let tokens = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
    let n = tokens.len();
    ensure!(
        n > 0 && n <= limit,
        "prompt has {n} tokens; supported range is 1..={limit}"
    );
    let dir = root.join("text_encoder");
    let cfg: serde_json::Value = read_json(&dir.join("config.json"))?;
    let c: Config = serde_json::from_value(cfg.get("text_config").unwrap_or(&cfg).clone())?;
    ensure!(
        c.num_hidden_layers >= 36,
        "Ideogram 4.6 needs Qwen3-VL layers 0 through 35"
    );
    let vb = weights(&dir)?;
    let prefix = ["language_model", "model.language_model", "model", ""]
        .into_iter()
        .map(|p| if p.is_empty() { vb.clone() } else { vb.pp(p) })
        .find(|v| v.contains_tensor("embed_tokens.weight"))
        .ok_or_else(|| anyhow::anyhow!("missing Qwen3-VL embed_tokens.weight"))?;
    let ids = Tensor::new(tokens.get_ids(), &Device::Cpu)?;
    // In Q4 mode, upcast only the selected rows of the large embedding table.
    let dtype = if mage_inference::candle::enabled() {
        DType::BF16
    } else {
        DType::F32
    };
    let mut x = prefix
        .get_unchecked_dtype("embed_tokens.weight", dtype)?
        .index_select(&ids, 0)?
        .to_dtype(DType::F32)?;
    let theta = c
        .rope_parameters
        .as_ref()
        .and_then(|r| r["rope_theta"].as_f64())
        .map(|t| t as f32)
        .or(c.rope_theta)
        .unwrap_or(5_000_000.);
    let d = c.head_dim;
    let rope = Rope::new(n, (0, 0), d, theta, [0; 3])?;
    let eps = c.rms_norm_eps;
    let mut features = Vec::new();
    eprintln!("ARCANA_PROGRESS|Text encoder|0|36");
    for i in 0..36 {
        let layer = prefix.pp(format!("layers.{i}"));
        let y = rms(layer.pp("input_layernorm"), &x, eps)?;
        let attn = layer.pp("self_attn");
        let project = |name, heads| -> Result<Tensor> {
            Ok(linear(attn.pp(name), &y, c.attention_bias)?.reshape((n, heads, d))?)
        };
        let q = project("q_proj", c.num_attention_heads)?;
        let k = project("k_proj", c.num_key_value_heads)?;
        let v = project("v_proj", c.num_key_value_heads)?;
        let q = rope.apply(&rms(attn.pp("q_norm"), &q, eps)?)?;
        let k = rope.apply(&rms(attn.pp("k_norm"), &k, eps)?)?;
        x = (x + linear(
            attn.pp("o_proj"),
            &attention(q, k, v, true)?,
            c.attention_bias,
        )?)?;
        let y = rms(layer.pp("post_attention_layernorm"), &x, eps)?;
        let mlp = layer.pp("mlp");
        let gate = silu(&linear(mlp.pp("gate_proj"), &y, false)?)?;
        let y = (gate * linear(mlp.pp("up_proj"), &y, false)?)?;
        x = (x + linear(mlp.pp("down_proj"), &y, false)?)?;
        if TAPS.contains(&i) {
            features.push(x.clone());
        }
        eprintln!("ARCANA_PROGRESS|Text encoder|{}|36", i + 1);
    }
    // Taps vary fastest; the final tap is taken *before* the decoder's final norm.
    Ok(Tensor::stack(&features, 2)?.flatten_from(1)?)
}
