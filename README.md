# Iris-360 on Snapdragon X2

**License** — [MIT](LICENSE) covers independent contributions only. [Third-party terms](THIRD_PARTY_NOTICES.md) apply to upstream components, modifications and model weights.

An independent ARM64 Linux experiment with [Iris-360 Fast](https://github.com/speridlabs/iris-360). The launcher accepts a prompt, up to four photos, or both. Its target output is a 3200 × 1600 panorama for [Mundus on Snapdragon X2](https://github.com/JLuethe/snapdragon-x2-mundus).

## Full Fast run on Snapdragon X2

The [experimental hybrid backend](x2/README.md) completed all eight steps on an ASUS Zenbook A16. It uses Hexagon v81 for INT8 projections, Adreno Vulkan for attention and decoder convolutions, and Oryon CPU for the remaining work. The official weights are unchanged.

![AI-generated Tuscan courtyard from Iris-360 Fast](docs/courtyard.jpg)

The full 3200 × 1600 PNG took **94 minutes 38 seconds** with a peak process RSS of 18.92 GiB. The thermal guard recorded a maximum of 74.9°C. One matching denoising step took 11 minutes 3 seconds on hybrid and 42 minutes 51 seconds on CPU. The CPU-only run was incomplete. See [setup, benchmarks and limitations](x2/README.md).

Use the [companion scene command](https://github.com/JLuethe/snapdragon-x2-mundus/tree/main/x2) for a prompt-to-3D workflow. The CPU launcher below also accepts photo guidance.

## Setup and offline checks

Review the [Iris-360](licenses/Iris-360.md) and [FLUX](licenses/FLUX.md) noncommercial terms before installing. Start with Git and uv on ARM64 Linux.

```bash
git clone https://github.com/JLuethe/snapdragon-x2-iris-360.git
cd snapdragon-x2-iris-360
./setup.sh
./check.sh
```

Setup checks out the [pinned SDK](https://github.com/speridlabs/iris-360/tree/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e) and creates a Python 3.12 environment. The checks build miniature weights locally. Neither command downloads production weights.

## CPU generation

The first run downloads the selected [model files](https://huggingface.co/speridlabs/iris-360) into the Hugging Face cache. The upstream SDK estimates about 15 GiB of weights for this configuration. Allow additional memory for inference. Use `--weights /path/to/local/repository` with an existing model directory.

```bash
OMP_NUM_THREADS=10 .venv/bin/python generate.py \
  "A quiet harbour at dusk, fishing boats to the left, a lighthouse ahead" \
  --seed 7 --out output/harbour.png
```

Repeat `--image path/to/photo.jpg` for photo guidance. The launcher selects CPU, eight Fast steps, INT8 weight storage and tiled VAE decoding. The SDK widens quantized weights for computation. Prompt rewriting is disabled. The launcher reports load time, render time including PNG export, and peak process memory. It does not use Hexagon or Adreno.

## Reconstruct a scene

With the Mundus companion installed alongside this checkout, pass the generated panorama to the reconstruction script.

```bash
../snapdragon-x2-mundus/env.sh ../snapdragon-x2-mundus/scene.py \
  output/harbour.png --out output/harbour
```

Open `output/harbour/preview.html` locally or load `output/harbour/world.ply` in a Gaussian splat viewer.
