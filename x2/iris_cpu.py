"""Tiled full-context CPU attention, step checkpoints and timings for Iris Fast."""

import argparse
import json
import os
import resource
from pathlib import Path

import torch
from diffusers.models.transformers import transformer_flux2 as flux
from iris360 import Iris360Pipeline
from PIL import Image

from attention import attention


def install_attention():
    original = flux.dispatch_attention_fn

    def dispatch(q, k, v, **kwargs):
        if (
            q.device.type == "cpu"
            and q.ndim == 4
            and q.size(1) >= 1024
            and all(value is None for value in kwargs.values())
        ):
            return attention(q, k, v, 1024)
        return original(q, k, v, **kwargs)

    flux.dispatch_attention_fn = dispatch


def memory():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


def generate(prompt, weights, seed, out, backend):
    from time import monotonic as now

    start = now()
    cache = out.parent / "steps"
    cache.mkdir(parents=True, exist_ok=True)
    ident = {
        "prompt": prompt,
        "seed": seed,
        "weights": str(weights.resolve()),
        "mode": "fast-int8-tiled-v1",
    }
    if backend == "hybrid":
        ident["mode"] = "x2-q8-flash-v1"
        if os.environ.get("X2_VK_FP16") == "1":
            ident["mode"] += "-vkfp16"
    manifest = cache / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != ident:
        raise ValueError("Different request. Choose a new output folder.")
    manifest.write_text(json.dumps(ident))
    if backend == "cpu":
        install_attention()
    pipe = Iris360Pipeline.from_pretrained(
        weights, variant="fast", device="cpu", precision="int8", enhancer=None
    )
    pipe.model.enable_vae_tiling()
    runtime = None
    if backend == "hybrid":
        from iris_runtime import Runtime

        runtime = Runtime()
        runtime.install(pipe.model)
    loaded = now()
    print(
        "Loaded s",
        loaded - start,
        "peak GiB",
        memory(),
        "threads",
        torch.get_num_threads(),
    )
    net = pipe.model.denoiser.transformer
    calls = 0

    def done(label):
        return lambda *args: print(
            label, round(now() - start, 2), "s peak GiB", memory()
        )

    for i, block in enumerate(
        [*net.transformer_blocks, *net.single_transformer_blocks]
    ):
        block.register_forward_hook(done(f"block {i + 1}"))
    # Retain one block boundary for the current step. All text and image
    # states needed by the next block travel together in the saved tuple.
    pending = cache / "block.pt"
    resume = (
        torch.load(pending, map_location="cpu", weights_only=True)
        if pending.exists()
        else None
    )

    def wrap(block, index):
        forward = block.forward

        def wrapped(*args, **kwargs):
            nonlocal resume
            if resume and resume["step"] == calls and index <= resume["index"]:
                if index == resume["index"]:
                    answer = resume["hidden"]
                    resume = None
                    return answer
                if index < 8:
                    return kwargs["encoder_hidden_states"], kwargs["hidden_states"]
                return kwargs["hidden_states"]
            value = forward(*args, **kwargs)
            if index % 4 == 3:
                tmp = pending.with_suffix(".part")
                torch.save(dict(step=calls, index=index, hidden=value), tmp)
                tmp.replace(pending)
            return value

        block.forward = wrapped

    for i, block in enumerate(
        [*net.transformer_blocks, *net.single_transformer_blocks]
    ):
        wrap(block, i)
    old = net.forward

    def checkpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        p = cache / f"step-{calls}.pt"
        if p.exists():
            print("Resuming", p)
            return (torch.load(p, weights_only=True, map_location="cpu"),)
        done(f"step {calls} start")()
        result = old(*args, **kwargs)
        assert len(result) == 1 and torch.isfinite(result[0]).all()
        tmp = p.with_suffix(".part")
        torch.save(result[0].contiguous().clone(), tmp)
        tmp.replace(p)
        pending.unlink(missing_ok=True)
        done(f"step {calls} done")()
        return result

    net.forward = checkpoint
    encoder = pipe.model.text_encoder
    encode = encoder.forward

    def encode_cpu(*args, **kwargs):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return encode(*args, **kwargs)

    encoder.forward = encode_cpu
    pipe.model.decoder.register_forward_pre_hook(done("VAE begin"))
    try:
        with torch.inference_mode():
            image = pipe(prompt, seed=seed, enhance=False)
    finally:
        if runtime:
            runtime.close()
    assert calls == 8
    staged = out.with_suffix(".part.png")
    image.save(staged)
    with Image.open(staged) as im:
        assert (
            im.size == (3200, 1600)
            and "equirectangular" in im.info["XML:com.adobe.xmp"]
        )
        im.verify()
    staged.replace(out)
    print(
        "saved",
        out,
        "load s",
        loaded - start,
        "generate s",
        now() - loaded,
        "peak GiB",
        memory(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--backend", choices=["cpu", "hybrid"], default="cpu")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output exists")
    generate(a.prompt, a.weights, a.seed, a.out, a.backend)
