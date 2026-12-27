//! Common single-sequence primitives. Attention is tiled on the query axis.
use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{VarBuilder, ops, rotary_emb};
use mage_inference::candle::{Linear, gemm};
use serde::de::DeserializeOwned;
use std::{fs, path::Path};

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&data).with_context(|| format!("parsing {}", path.display()))
}

pub fn weights(dir: &Path) -> Result<VarBuilder<'static>> {
    let mut paths = Vec::new();
    for file in fs::read_dir(dir).with_context(|| format!("opening {}", dir.display()))? {
        let path = file?.path();
        if path.extension().is_some_and(|s| s == "safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    ensure!(!paths.is_empty(), "no safetensors in {}", dir.display());
    // SAFETY: the local checkpoint must remain unchanged for the duration of inference.
    Ok(unsafe { VarBuilder::from_mmaped_safetensors(&paths, DType::F32, &Device::Cpu)? })
}

pub fn linear(vb: VarBuilder, x: &Tensor, bias: bool) -> Result<Tensor> {
    if let Some(y) = gemm::DenseCache::default().linear(&vb, x, bias)? {
        return Ok(y);
    }
    Ok(projection(vb, bias)?.forward(x)?)
}

pub fn projection(vb: VarBuilder, bias: bool) -> Result<Linear> {
    let w = vb.get_unchecked("weight")?;
    let b = if bias {
        Some(vb.get(w.dim(0)?, "bias")?)
    } else {
        None
    };
    Ok(Linear::new(&w, b)?)
}

pub fn rms(vb: VarBuilder, x: &Tensor, eps: f32) -> Result<Tensor> {
    Ok(ops::rms_norm(
        &x.contiguous()?,
        &vb.get(x.dim(D::Minus1)?, "weight")?,
        eps,
    )?)
}

pub struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    pub fn new(
        text: usize,
        grid: (usize, usize),
        dim: usize,
        theta: f32,
        sections: [usize; 3],
    ) -> Result<Self> {
        ensure!(
            dim > 0 && dim.is_multiple_of(2) && theta > 0.,
            "invalid rotary dimensions"
        );
        let (h, w) = grid;
        let mut angles = Vec::with_capacity((text + h * w) * dim / 2);
        for pos in 0..text + h * w {
            let coord = if pos < text {
                [pos; 3]
            } else {
                let i = pos - text;
                [65536, 65536 + i / w, 65536 + i % w]
            };
            for j in 0..dim / 2 {
                let axis = if j / 3 < sections[j % 3] { j % 3 } else { 0 };
                let freq = 1. / theta.powf(2. * j as f32 / dim as f32);
                angles.push(coord[axis] as f32 * freq);
            }
        }
        let angles = Tensor::from_vec(angles, (text + h * w, 1, dim / 2), &Device::Cpu)?;
        Ok(Self {
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }

    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        // Treat tokens as batches of length one. Candle can then rotate contiguous
        // heads in parallel without a transpose or broadcast temporaries.
        let x = x.contiguous()?.unsqueeze(2)?;
        Ok(rotary_emb::rope(&x, &self.cos, &self.sin)?.squeeze(2)?)
    }
}

/// Inputs have shape [tokens, heads, channels]; return [tokens, heads * channels].
pub fn attention(q: Tensor, k: Tensor, v: Tensor, causal: bool) -> Result<Tensor> {
    if let Some(y) = gemm::attention(&q, &k, &v, causal)? {
        return Ok(y);
    }
    let (n, heads, d) = q.dims3()?;
    let kv = k.dim(1)?;
    ensure!(
        kv > 0 && heads.is_multiple_of(kv),
        "invalid grouped-query dimensions"
    );
    let expand = |x: Tensor| -> Result<Tensor> {
        let x = x.transpose(0, 1)?;
        if kv == heads {
            Ok(x.contiguous()?)
        } else {
            Ok(x.unsqueeze(1)?
                .expand((kv, heads / kv, n, d))?
                .contiguous()?
                .reshape((heads, n, d))?)
        }
    };
    let k = expand(k)?.transpose(1, 2)?;
    let v = expand(v)?;
    let q = q.transpose(0, 1)?.contiguous()?;
    let mut chunks = Vec::new();
    let rows = (8_388_608 / (heads * n)).clamp(1, 256);
    for start in (0..n).step_by(rows) {
        let len = rows.min(n - start);
        let mut scores = (q.narrow(1, start, len)?.matmul(&k)? / (d as f64).sqrt())?;
        if causal {
            let mask: Vec<_> = (0..len * n)
                .map(|i| {
                    if i % n > start + i / n {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
                .collect();
            scores = scores.broadcast_add(&Tensor::from_vec(mask, (len, n), q.device())?)?;
        }
        chunks.push(ops::softmax_last_dim(&scores)?.matmul(&v)?);
    }
    Ok(Tensor::cat(&chunks, 1)?
        .transpose(0, 1)?
        .reshape((n, heads * d))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_grouped_attention_uses_global_rows_across_tiles() -> Result<()> {
        // Zero logits give the running mean of each KV head, including row 256
        // which starts a new query tile but must still see all earlier keys.
        let n = 257;
        let q = Tensor::zeros((n, 4, 1), DType::F32, &Device::Cpu)?;
        let k = Tensor::zeros((n, 2, 1), DType::F32, &Device::Cpu)?;
        let values: Vec<_> = (0..n).flat_map(|i| [i as f32, -(i as f32)]).collect();
        let v = Tensor::from_vec(values, (n, 2, 1), &Device::Cpu)?;
        let y = attention(q, k, v, true)?.to_vec2::<f32>()?;
        assert_eq!(y.len(), n);
        for (i, row) in y.iter().enumerate() {
            let mean = i as f32 / 2.;
            assert_eq!(row.len(), 4);
            for (actual, expected) in row.iter().zip([mean, mean, -mean, -mean]) {
                assert!((actual - expected).abs() < 0.001, "row {i}: {row:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn joint_attention_scales_scores_and_sees_future_keys() -> Result<()> {
        let input = |values: Vec<f32>| Tensor::from_vec(values, (2, 1, 4), &Device::Cpu);
        let q = input(vec![1., 0., 0., 0., -1., 0., 0., 0.])?;
        let k = input(vec![0., 0., 0., 0., 2., 0., 0., 0.])?;
        let v = input(vec![0., 0., 0., 0., 1., 1., 1., 1.])?;
        let y = attention(q, k, v, false)?.to_vec2::<f32>()?;
        let p = 1. / (1. + (-1_f32).exp());
        assert!((y[0][0] - p).abs() < 1e-6);
        assert!((y[1][0] - (1. - p)).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn rotary_positions_use_text_then_image_row_and_column() -> Result<()> {
        let rope = Rope::new(2, (2, 2), 6, 1., [1, 1, 1])?;
        let x = Tensor::from_vec(
            [1_f32, 1., 1., 0., 0., 0., 0., 0., 0., 1., 1., 1.].repeat(6),
            (6, 2, 6),
            &Device::Cpu,
        )?;
        let rotated = rope.apply(&x)?.to_vec3::<f32>()?;
        for (i, angles) in [
            [0_f32; 3],
            [1.; 3],
            [65536.; 3],
            [65536., 65536., 65537.],
            [65536., 65537., 65536.],
            [65536., 65537., 65537.],
        ]
        .iter()
        .enumerate()
        {
            for (j, angle) in angles.iter().enumerate() {
                assert!((rotated[i][0][j] - angle.cos()).abs() < 1e-5);
                assert!((rotated[i][0][j + 3] - angle.sin()).abs() < 1e-5);
                assert!((rotated[i][1][j] + angle.sin()).abs() < 1e-5);
                assert!((rotated[i][1][j + 3] - angle.cos()).abs() < 1e-5);
            }
        }
        Ok(())
    }
}
