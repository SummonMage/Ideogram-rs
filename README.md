# Ideogram 4.6

Run text-to-image inference from a local Diffusers checkpoint. Set `--weights` to the
checkpoint directory; the CLI does not download weights.

CPU is the default:

```sh
cargo run --release -- --weights /path/to/ideogram --prompt "A glass lighthouse" --output image.png
```

For a Vulkan compute adapter, build with `--features vulkan` and set the GPU
memory budget in GiB. MAGE stages projections, attention and VAE convolutions
on the GPU while Candle tensors remain on the host.

```sh
MAGE_BACKEND=vulkan ARCANA_VRAM_GIB=12 \
  cargo run --release --features vulkan -- \
  --weights /path/to/ideogram --prompt "A glass lighthouse" --output image.png
```
