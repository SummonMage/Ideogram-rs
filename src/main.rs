use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::Parser;
use image::ImageFormat;

#[derive(Parser)]
#[command(about = "Run a local Diffusers Ideogram 4.6 text-to-image checkpoint")]
struct Args {
    /// Local model root. No downloads or authentication.
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 512)]
    width: usize,
    #[arg(long, default_value_t = 512)]
    height: usize,
    #[arg(long, default_value_t = 12)]
    steps: usize,
    /// Classifier-free guidance; 1 disables the second forward pass.
    #[arg(long, default_value_t = 1.0)]
    guidance: f64,
    #[arg(long, default_value = "")]
    negative_prompt: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    mage_inference::candle::init_worker()?;
    ensure!(
        args.guidance != 1. || args.negative_prompt.is_empty(),
        "--negative-prompt requires --guidance other than 1"
    );
    let params = ideogram::Params {
        prompt: &args.prompt,
        negative_prompt: &args.negative_prompt,
        width: args.width,
        height: args.height,
        seed: args.seed,
        guidance: args.guidance,
        steps: args.steps,
    };
    let image = ideogram::generate(&args.weights, &params)?;
    image.save_with_format(args.output, ImageFormat::Png)?;
    Ok(())
}
