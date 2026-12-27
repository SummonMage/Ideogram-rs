//! Text-to-image subset of the Ideogram 4.6 joint transformer.
use crate::layers::{Rope, attention, linear, projection, read_json, rms, weights};
use anyhow::{Result, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{
    VarBuilder,
    ops::{layer_norm, silu},
};
use mage_inference::candle::{Linear, enabled, gemm::DenseCache};
use serde::Deserialize;
use std::{
    collections::{HashMap, hash_map::Entry},
    path::Path,
};

#[derive(Deserialize)]
struct Config {
    num_layers: usize,
    num_attention_heads: usize,
    attention_head_dim: usize,
    in_channels: usize,
    llm_features_dim: usize,
    mrope_section: [usize; 3],
    rope_theta: f32,
    norm_eps: f32,
}

// Relative checkpoint paths for prefetching the next DiT block.
const BLOCK_PROJECTIONS: &[&str] = &[
    "adaln_modulation",
    "attention.to_q",
    "attention.to_k",
    "attention.to_v",
    "attention.to_out.0",
    "feed_forward.w1",
    "feed_forward.w3",
    "feed_forward.w2",
];

#[derive(Default)]
pub struct Projections {
    packed: HashMap<String, Linear>,
    dense: DenseCache,
}

impl Projections {
    fn linear(&mut self, vb: VarBuilder, x: &Tensor, bias: bool) -> Result<Tensor> {
        if let Some(y) = self.dense.linear(&vb, x, bias)? {
            return Ok(y);
        }
        if !enabled() {
            return Ok(projection(vb, bias)?.forward(x)?);
        }
        let layer = match self.packed.entry(vb.prefix()) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let layer = projection(vb, bias)?;
                if !layer.is_packed() {
                    return Ok(layer.forward(x)?);
                }
                e.insert(layer)
            }
        };
        Ok(layer.forward(x)?)
    }
}

pub struct Transformer {
    vb: VarBuilder<'static>,
    cfg: Config,
    rope: Rope,
    text: Tensor,
    image_bias: Tensor,
}

impl Transformer {
    pub fn load(
        dir: &Path,
        features: Tensor,
        grid: (usize, usize),
        channels: usize,
    ) -> Result<Self> {
        let cfg: Config = read_json(&dir.join("config.json"))?;
        ensure!(
            cfg.in_channels == channels,
            "VAE and transformer channels do not match"
        );
        ensure!(
            cfg.num_layers > 0 && cfg.num_attention_heads > 0,
            "empty transformer"
        );
        ensure!(
            features.dim(1)? == cfg.llm_features_dim,
            "unexpected text feature width"
        );
        let rope = Rope::new(
            features.dim(0)?,
            grid,
            cfg.attention_head_dim,
            cfg.rope_theta,
            cfg.mrope_section,
        )?;
        let vb = weights(dir)?;
        let features = rms(vb.pp("llm_cond_norm"), &features, 1e-6)?;
        let text = linear(vb.pp("llm_cond_proj"), &features, true)?;
        let h = cfg.num_attention_heads * cfg.attention_head_dim;
        ensure!(h > 2, "invalid hidden size");
        let image = vb.get((2, h), "embed_image_indicator.weight")?;
        let reference = vb
            .get((2, h), "reference_latent_indicator.weight")?
            .get(0)?;
        let text = text
            .broadcast_add(&image.get(0)?)?
            .broadcast_add(&reference)?;
        let image_bias = (image.get(1)? + reference)?;
        Ok(Self {
            vb,
            cfg,
            rope,
            text,
            image_bias,
        })
    }

    pub fn blocks(&self) -> usize {
        self.cfg.num_layers
    }

    fn time_embedding(&self, t: f32, packed: &mut Projections) -> Result<Tensor> {
        let dim = self.text.dim(1)?;
        let args: Vec<_> = (0..dim / 2)
            .map(|i| {
                let freq = (-(10000_f32.ln() / (dim / 2 - 1) as f32) * i as f32).exp();
                (t * 10000.) * freq
            })
            .collect();
        let emb: Vec<_> = args
            .iter()
            .map(|v| v.sin())
            .chain(args.iter().map(|v| v.cos()))
            .collect();
        let emb = Tensor::from_vec(emb, (1, dim), &Device::Cpu)?;
        let emb = silu(&packed.linear(self.vb.pp("t_embedding.mlp_in"), &emb, true)?)?;
        let emb = packed.linear(self.vb.pp("t_embedding.mlp_out"), &emb, true)?;
        let emb = packed.linear(self.vb.pp("adaln_proj"), &emb, true)?;
        Ok(silu(&emb)?)
    }

    fn joint_attention(
        &self,
        vb: VarBuilder,
        x: &Tensor,
        packed: &mut Projections,
    ) -> Result<Tensor> {
        let shape = (
            x.dim(0)?,
            self.cfg.num_attention_heads,
            self.cfg.attention_head_dim,
        );
        let q = packed.linear(vb.pp("to_q"), x, false)?.reshape(shape)?;
        let k = packed.linear(vb.pp("to_k"), x, false)?.reshape(shape)?;
        let v = packed.linear(vb.pp("to_v"), x, false)?.reshape(shape)?;
        let q = self.rope.apply(&rms(vb.pp("norm_q"), &q, 1e-5)?)?;
        let k = self.rope.apply(&rms(vb.pp("norm_k"), &k, 1e-5)?)?;
        packed.linear(vb.pp("to_out.0"), &attention(q, k, v, false)?, false)
    }

    pub fn velocity(
        &self,
        z: &Tensor,
        t: f32,
        packed: &mut Projections,
        mut progress: impl FnMut(usize),
    ) -> Result<Tensor> {
        let image = packed
            .linear(self.vb.pp("input_proj"), z, true)?
            .broadcast_add(&self.image_bias)?;
        let mut x = Tensor::cat(&[&self.text, &image], 0)?;
        let cond = self.time_embedding(t, packed)?;
        let eps = self.cfg.norm_eps;
        for i in 0..self.cfg.num_layers {
            let next =
                (i + 1 < self.cfg.num_layers).then(|| self.vb.pp(format!("layers.{}", i + 1)));
            packed.dense.next_block(next, BLOCK_PROJECTIONS);
            let block = self.vb.pp(format!("layers.{i}"));
            let m = packed
                .linear(block.pp("adaln_modulation"), &cond, true)?
                .chunk(4, 1)?;
            let y = rms(block.pp("attention_norm1"), &x, eps)?.broadcast_mul(&(&m[0] + 1.)?)?;
            let y = self.joint_attention(block.pp("attention"), &y, packed)?;
            x = (x + rms(block.pp("attention_norm2"), &y, eps)?.broadcast_mul(&m[1].tanh()?)?)?;
            let y = rms(block.pp("ffn_norm1"), &x, eps)?.broadcast_mul(&(&m[2] + 1.)?)?;
            let ff = block.pp("feed_forward");
            let y = (silu(&packed.linear(ff.pp("w1"), &y, false)?)?
                * packed.linear(ff.pp("w3"), &y, false)?)?;
            let y = packed.linear(ff.pp("w2"), &y, false)?;
            x = (x + rms(block.pp("ffn_norm2"), &y, eps)?.broadcast_mul(&m[3].tanh()?)?)?;
            progress(i + 1);
        }
        let x = x.narrow(0, self.text.dim(0)?, z.dim(0)?)?.contiguous()?;
        let last = self.vb.pp("final_layer");
        let scale = (packed.linear(last.pp("adaln_modulation"), &silu(&cond)?, true)? + 1.)?;
        let h = x.dim(1)?;
        let ones = Tensor::ones(h, DType::F32, x.device())?;
        let y = layer_norm(&x, &ones, &ones.zeros_like()?, 1e-6)?;
        packed.linear(last.pp("linear"), &y.broadcast_mul(&scale)?, true)
    }
}
