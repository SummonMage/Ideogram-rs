use std::{collections::HashMap, fs, path::Path, process::Command};

use anyhow::Result;
use candle_core::{DType, Device, Tensor, safetensors};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde_json::{Value, json};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

fn cli(root: &Path, prompt: &str, seed: u64) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ideogram"));
    command
        .env("RAYON_NUM_THREADS", "2")
        .arg("--weights")
        .arg(root)
        .arg("--prompt")
        .arg(prompt)
        .arg("--seed")
        .arg(seed.to_string())
        .arg("--output")
        .arg(root.join("result.png"));
    command
}

#[test]
fn bad_arguments_and_missing_weights_do_not_write_an_image() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (prompt, args, error) in [
        (" ", vec![], "prompt must not be blank"),
        ("tree", vec!["--steps", "0"], "steps must be in"),
        ("tree", vec!["--guidance", "NaN"], "guidance must be finite"),
        (
            "tree",
            vec!["--negative-prompt", "sky"],
            "requires --guidance",
        ),
        ("tree", vec![], "model_index.json"),
    ] {
        let output = cli(dir.path(), prompt, 42).args(args).output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(error), "{stderr}");
        assert!(!dir.path().join("result.png").exists());
    }
    Ok(())
}

// Local test tensors only: retain the full text tap structure but shrink the
// hidden width to four, and use a single joint transformer and decoder stage.
struct Fixture {
    tensors: HashMap<String, Tensor>,
    rng: ChaCha20Rng,
}

impl Fixture {
    fn add(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        let tensor = if name.ends_with("bias") || name.ends_with("running_mean") {
            Tensor::zeros(shape, DType::F32, &Device::Cpu)?
        } else if shape.len() == 1 {
            Tensor::ones(shape, DType::F32, &Device::Cpu)?
        } else {
            let values: Vec<f32> = (0..shape.iter().product::<usize>())
                .map(|_| self.rng.random_range(-0.3..0.3))
                .collect();
            Tensor::from_vec(values, shape, &Device::Cpu)?
        };
        self.tensors.insert(name.to_owned(), tensor);
        Ok(())
    }

    fn affine(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        self.add(&format!("{name}.weight"), shape)?;
        self.add(&format!("{name}.bias"), &shape[..1])
    }

    fn save(&mut self, dir: &Path, config: Value) -> Result<()> {
        fs::create_dir(dir)?;
        fs::write(dir.join("config.json"), config.to_string())?;
        safetensors::save(&self.tensors, dir.join("model.safetensors"))?;
        self.tensors.clear();
        Ok(())
    }
}

fn checkpoint(root: &Path) -> Result<()> {
    fs::write(root.join("model_index.json"), r#"{"min_image_side":2}"#)?;
    fs::create_dir(root.join("scheduler"))?;
    fs::write(root.join("scheduler/scheduler_config.json"), "{}")?;
    fs::create_dir(root.join("tokenizer"))?;
    let model = WordLevel::builder()
        .vocab(
            [("[UNK]".into(), 0), ("sun".into(), 1), ("moon".into(), 2)]
                .into_iter()
                .collect(),
        )
        .unk_token("[UNK]".into())
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .save(root.join("tokenizer/tokenizer.json"), false)
        .map_err(anyhow::Error::msg)?;

    let mut f = Fixture {
        tensors: HashMap::new(),
        rng: ChaCha20Rng::seed_from_u64(17),
    };
    f.add("embed_tokens.weight", &[3, 4])?;
    for i in 0..36 {
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ] {
            f.add(&format!("layers.{i}.{name}.weight"), &[4])?;
        }
        for name in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.up_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ] {
            f.add(&format!("layers.{i}.{name}.weight"), &[4, 4])?;
        }
    }
    f.save(
        &root.join("text_encoder"),
        json!({
            "num_hidden_layers":36, "num_attention_heads":1, "num_key_value_heads":1,
            "head_dim":4, "rms_norm_eps":1e-6
        }),
    )?;

    f.add("llm_cond_norm.weight", &[52])?;
    f.affine("llm_cond_proj", &[4, 52])?;
    f.add("embed_image_indicator.weight", &[2, 4])?;
    f.add("reference_latent_indicator.weight", &[2, 4])?;
    for name in [
        "input_proj",
        "t_embedding.mlp_in",
        "t_embedding.mlp_out",
        "adaln_proj",
        "final_layer.adaln_modulation",
        "final_layer.linear",
    ] {
        f.affine(name, &[4, 4])?;
    }
    f.add("layers.0.adaln_modulation.weight", &[16, 4])?;
    // Keep the joint-attention gate open: tiny random modulation weights
    // otherwise attenuate the prompt signal below 8-bit PNG precision.
    let mut bias = [0_f32; 16];
    bias[4..8].fill(1.);
    f.tensors.insert(
        "layers.0.adaln_modulation.bias".into(),
        Tensor::new(&bias, &Device::Cpu)?,
    );
    for name in [
        "attention_norm1",
        "attention_norm2",
        "ffn_norm1",
        "ffn_norm2",
        "attention.norm_q",
        "attention.norm_k",
    ] {
        f.add(&format!("layers.0.{name}.weight"), &[4])?;
    }
    for name in [
        "attention.to_q",
        "attention.to_k",
        "attention.to_v",
        "attention.to_out.0",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
    ] {
        f.add(&format!("layers.0.{name}.weight"), &[4, 4])?;
    }
    f.save(
        &root.join("transformer"),
        json!({
            "num_layers":1, "num_attention_heads":1, "attention_head_dim":4, "in_channels":4,
            "llm_features_dim":52, "mrope_section":[1,1,0], "rope_theta":10000., "norm_eps":1e-6
        }),
    )?;

    f.add("bn.running_mean", &[4])?;
    f.add("bn.running_var", &[4])?;
    f.affine("decoder.conv_in", &[4, 1, 3, 3])?;
    for block in [
        "mid_block.resnets.0",
        "mid_block.resnets.1",
        "up_blocks.0.resnets.0",
    ] {
        for i in 1..=2 {
            f.affine(&format!("decoder.{block}.norm{i}"), &[4])?;
            f.affine(&format!("decoder.{block}.conv{i}"), &[4, 4, 3, 3])?;
        }
    }
    f.affine("decoder.conv_norm_out", &[4])?;
    f.affine("decoder.conv_out", &[3, 4, 3, 3])?;
    f.save(
        &root.join("vae"),
        json!({
            "latent_channels":1, "block_out_channels":[4], "norm_num_groups":1,
            "layers_per_block":0, "batch_norm_eps":1e-5, "use_post_quant_conv":false,
            "mid_block_add_attention":false
        }),
    )
}

#[test]
fn tiny_local_pipeline_produces_seeded_prompt_dependent_pngs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    checkpoint(dir.path())?;
    let render = |prompt, seed, extra: &[&str]| -> Result<image::RgbImage> {
        let output = cli(dir.path(), prompt, seed)
            .args(["--width", "8", "--height", "6", "--steps", "2"])
            .args(extra)
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let path = dir.path().join("result.png");
        let image =
            image::load_from_memory_with_format(&fs::read(&path)?, image::ImageFormat::Png)?;
        fs::remove_file(path)?;
        assert_eq!((image.width(), image.height()), (8, 6));
        Ok(image.into_rgb8())
    };
    let reference = render("sun", 13, &[])?;
    assert_eq!(reference, render("sun", 13, &[])?);
    assert_ne!(reference, render("sun", 14, &[])?);
    let moon = render("moon", 13, &[])?;
    assert_ne!(reference, moon);
    // Zero guidance must reproduce the negative prompt's standalone image.
    assert_eq!(
        moon,
        render("sun", 13, &["--guidance", "0", "--negative-prompt", "moon"])?
    );
    Ok(())
}
