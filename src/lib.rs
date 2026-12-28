//! Local, text-only Ideogram 4.6 inference on CPU or Vulkan.
mod dit;
mod layers;
mod text;
mod vae;

use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use image::RgbImage;
use layers::read_json;
use mage_inference::candle::{Projections, device};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::Deserialize;
use std::path::Path;

pub struct Params<'a> {
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub guidance: f64,
    pub steps: usize,
}

#[derive(Deserialize)]
#[serde(default)]
struct Pipeline {
    mu: f64,
    std: f64,
    alpha: f64,
    min_image_side: usize,
    max_sequence_length: usize,
}

impl Default for Pipeline {
    fn default() -> Self {
        Self {
            mu: 1.25,
            std: 2.25,
            alpha: 0.25,
            min_image_side: 256,
            max_sequence_length: 2048,
        }
    }
}

fn quantile(p: f64) -> f64 {
    let (mut lo, mut hi) = (-12., 12.);
    for _ in 0..60 {
        let x = (lo + hi) / 2.;
        if 0.5 * libm::erfc(-x / std::f64::consts::SQRT_2) < p {
            lo = x;
        } else {
            hi = x;
        }
    }
    (lo + hi) / 2.
}

fn schedule(steps: usize, mu: f64, std: f64, shift: f32) -> Vec<f32> {
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in (1..=steps).rev() {
        let logit = if i == steps {
            9.
        } else {
            mu + std * quantile(i as f64 / steps as f64)
        };
        let s = (1. / (1. + (-logit.clamp(-7.5, 9.)).exp())) as f32;
        sigmas.push(shift * s / (1. + (shift - 1.) * s));
    }
    sigmas.push(0.);
    sigmas
}

fn noise(seed: u64, shape: (usize, usize)) -> Result<Tensor> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let values: Vec<f32> = StandardNormal
        .sample_iter(&mut rng)
        .take(shape.0 * shape.1)
        .collect();
    Ok(Tensor::from_vec(values, shape, &device()?)?)
}

pub fn generate(root: &Path, p: &Params<'_>) -> Result<RgbImage> {
    ensure!((1..=10000).contains(&p.steps), "steps must be in 1..=10000");
    ensure!(p.guidance.is_finite(), "guidance must be finite");
    ensure!(!p.prompt.trim().is_empty(), "prompt must not be blank");
    let cfg: Pipeline = read_json(&root.join("model_index.json"))?;
    let vae_dir = root.join("vae");
    let vae: vae::Config = read_json(&vae_dir.join("config.json"))?;
    let stages = vae.block_out_channels.len();
    ensure!(
        (1..=8).contains(&stages) && (1..=256).contains(&vae.latent_channels),
        "invalid VAE dimensions"
    );
    let factor = 1 << stages;
    for dim in [p.height, p.width] {
        ensure!(
            (cfg.min_image_side.max(1)..=8192).contains(&dim) && dim.is_multiple_of(factor),
            "dimensions must be multiples of {factor} between {} and 8192",
            cfg.min_image_side
        );
    }
    let scheduler: serde_json::Value = read_json(&root.join("scheduler/scheduler_config.json"))?;
    for key in [
        "use_dynamic_shifting",
        "invert_sigmas",
        "use_karras_sigmas",
        "use_beta_sigmas",
        "use_exponential_sigmas",
        "stochastic_sampling",
    ] {
        ensure!(scheduler[key] != true, "unsupported scheduler mode: {key}");
    }
    let shift = scheduler["shift"].as_f64().unwrap_or(1.) as f32;
    let train = scheduler["num_train_timesteps"].as_f64().unwrap_or(1000.) as f32;
    ensure!(
        shift > 0. && train > 0. && cfg.std > 0.,
        "invalid scheduler parameters"
    );
    let grid = (p.height / factor, p.width / factor);
    let channels = vae.latent_channels * 4;
    let load = |prompt| -> Result<dit::Transformer> {
        let features =
            text::encode(root, prompt, cfg.max_sequence_length).context("encoding prompt")?;
        dit::Transformer::load(&root.join("transformer"), features, grid, channels)
    };
    let model = load(p.prompt)?;
    let negative = if p.guidance != 1. {
        Some(load(p.negative_prompt)?)
    } else {
        None
    };
    let mut z = noise(p.seed, (grid.0 * grid.1, channels))?;
    let mu = cfg.mu + cfg.alpha * ((p.height * p.width) as f64 / (512. * 512.)).ln();
    let sigmas = schedule(p.steps, mu, cfg.std, shift);
    // Both prompts use the same checkpoint. Release the cache before VAE decode.
    let mut packed = Projections::default();
    let total = model.blocks() * if negative.is_some() { 2 } else { 1 };
    for (step, pair) in sigmas.windows(2).enumerate() {
        let progress = |done| {
            eprintln!(
                "ARCANA_PROGRESS|Denoise {}/{}|{done}|{total}",
                step + 1,
                p.steps
            );
        };
        progress(0);
        let t = 1. - pair[0] * train / train;
        let mut v = model
            .velocity(&z, t, &mut packed, progress)
            .context("evaluating transformer")?;
        if let Some(neg) = &negative {
            let uncond = neg.velocity(&z, t, &mut packed, |i| progress(model.blocks() + i))?;
            v = (&uncond + ((v - &uncond)? * p.guidance)?)?;
        }
        z = (z + (v * (pair[0] - pair[1]) as f64)?)?;
    }
    drop((model, negative, packed));
    vae.decode(&vae_dir, z, grid).context("decoding latents")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_tracks_normal_quartiles_and_shifted_median() {
        let sigmas = schedule(4, 0., 1., 1.);
        assert_eq!(sigmas.len(), 5);
        assert!(sigmas.windows(2).all(|pair| pair[0] > pair[1]));
        assert_eq!(sigmas[4], 0.);
        let upper = 1. / (1. + (-0.67448975_f32).exp());
        assert!((sigmas[1] - upper).abs() < 1e-6);
        assert!((sigmas[3] - (1. - upper)).abs() < 1e-6);
        assert_eq!(sigmas[2], 0.5);
        let shifted = schedule(4, 0., 1., 3.);
        assert_eq!(shifted[2], 0.75);
        assert_eq!(shifted[4], 0.);
    }
}
