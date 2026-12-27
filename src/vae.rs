//! AutoencoderKLFlux2 decoder and Ideogram's channel-last 2x2 latent packing.
use crate::layers::{attention, linear, weights};
use anyhow::{Result, ensure};
use candle_core::{Module, Tensor};
use candle_nn::{Conv2dConfig, VarBuilder, conv2d, group_norm, ops::silu};
use image::RgbImage;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
pub struct Config {
    pub latent_channels: usize,
    pub block_out_channels: Vec<usize>,
    norm_num_groups: usize,
    layers_per_block: usize,
    batch_norm_eps: f64,
    use_post_quant_conv: bool,
    mid_block_add_attention: bool,
}

fn conv(vb: VarBuilder, x: &Tensor, k: usize) -> Result<Tensor> {
    if let Some(y) = mage_inference::candle::gemm::vae_conv(&vb, x, k)? {
        return Ok(y);
    }
    let channels = vb.get_unchecked("bias")?.dim(0)?;
    let cfg = Conv2dConfig {
        padding: k / 2,
        ..Default::default()
    };
    Ok(conv2d(x.dim(1)?, channels, k, cfg, vb)?.forward(x)?)
}

impl Config {
    fn norm(&self, vb: VarBuilder, x: &Tensor) -> Result<Tensor> {
        Ok(group_norm(self.norm_num_groups, x.dim(1)?, 1e-6, vb)?.forward(x)?)
    }

    fn resnet(&self, vb: VarBuilder, x: &Tensor) -> Result<Tensor> {
        let y = conv(vb.pp("conv1"), &silu(&self.norm(vb.pp("norm1"), x)?)?, 3)?;
        let y = conv(vb.pp("conv2"), &silu(&self.norm(vb.pp("norm2"), &y)?)?, 3)?;
        let skip = if y.dim(1)? == x.dim(1)? {
            x.clone()
        } else {
            conv(vb.pp("conv_shortcut"), x, 1)?
        };
        Ok((skip + y)?)
    }

    fn attention(&self, vb: VarBuilder, x: &Tensor) -> Result<Tensor> {
        let (_, channels, h, w) = x.dims4()?;
        let y = self
            .norm(vb.pp("group_norm"), x)?
            .reshape((channels, h * w))?
            .t()?
            .contiguous()?;
        let proj = |name| -> Result<Tensor> { Ok(linear(vb.pp(name), &y, true)?.unsqueeze(1)?) };
        let y = attention(proj("to_q")?, proj("to_k")?, proj("to_v")?, false)?;
        let y = linear(vb.pp("to_out.0"), &y, true)?
            .t()?
            .reshape(x.shape())?;
        Ok((x + y)?)
    }

    pub fn decode(&self, dir: &Path, z: Tensor, (h, w): (usize, usize)) -> Result<RgbImage> {
        let total = self.block_out_channels.len() + 2;
        eprintln!("ARCANA_PROGRESS|VAE decode|0|{total}");
        let vb = weights(dir)?;
        let c = self.latent_channels;
        let mean = vb.get(c * 4, "bn.running_mean")?;
        let std = (vb.get(c * 4, "bn.running_var")? + self.batch_norm_eps)?.sqrt()?;
        let z = z.broadcast_mul(&std)?.broadcast_add(&mean)?;
        let mut x = z
            .reshape((h, w, 2, 2, c))?
            .permute((4, 0, 2, 1, 3))?
            .contiguous()?
            .reshape((1, c, 2 * h, 2 * w))?;
        if self.use_post_quant_conv {
            x = conv(vb.pp("post_quant_conv"), &x, 1)?;
        }
        let vb = vb.pp("decoder");
        x = conv(vb.pp("conv_in"), &x, 3)?;
        x = self.resnet(vb.pp("mid_block.resnets.0"), &x)?;
        if self.mid_block_add_attention {
            x = self.attention(vb.pp("mid_block.attentions.0"), &x)?;
        }
        x = self.resnet(vb.pp("mid_block.resnets.1"), &x)?;
        eprintln!("ARCANA_PROGRESS|VAE decode|1|{total}");
        for i in 0..self.block_out_channels.len() {
            let block = vb.pp(format!("up_blocks.{i}"));
            for j in 0..=self.layers_per_block {
                x = self.resnet(block.pp(format!("resnets.{j}")), &x)?;
            }
            if i + 1 < self.block_out_channels.len() {
                let (_, _, h, w) = x.dims4()?;
                x = x.upsample_nearest2d(h * 2, w * 2)?;
                x = conv(block.pp("upsamplers.0.conv"), &x, 3)?;
            }
            eprintln!("ARCANA_PROGRESS|VAE decode|{}|{total}", i + 2);
        }
        x = silu(&self.norm(vb.pp("conv_norm_out"), &x)?)?;
        x = conv(vb.pp("conv_out"), &x, 3)?;
        eprintln!("ARCANA_PROGRESS|VAE decode|{total}|{total}");
        let (_, channels, h, w) = x.dims4()?;
        ensure!(channels == 3, "expected an RGB VAE");
        let values = x.permute((0, 2, 3, 1))?.flatten_all()?.to_vec1::<f32>()?;
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite VAE output"
        );
        let data = values
            .iter()
            .map(|v| ((v * 0.5 + 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8)
            .collect();
        RgbImage::from_raw(w.try_into()?, h.try_into()?, data)
            .ok_or_else(|| anyhow::anyhow!("invalid RGB buffer"))
    }
}
