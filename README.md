# Ideogram 4.6

Run text-to-image inference from a local Diffusers checkpoint. Set `--weights` to the
checkpoint directory; the CLI does not download weights.

CPU is the default:

```sh
cargo run --release -- --weights /path/to/ideogram --prompt "A glass lighthouse" --output image.png
```

For an AMD GPU with ROCm installed, build with `--features rocm` and enable Q4 and ROCm
at runtime. Set `ARCANA_VRAM_GIB` to the GPU memory budget in GiB (12 in this example):

```sh
ARCANA_GENERATOR_Q4=1 ARCANA_Q4_ROCM=1 ARCANA_VRAM_GIB=12 \
  cargo run --release --features rocm -- \
  --weights /path/to/ideogram --prompt "A glass lighthouse" --output image.png
```
