"""Real weights, short token sequences. Test device overlap and VAE decoding."""

import torch
from iris360 import Iris360Pipeline

from iris_check import check, measure, root
from iris_runtime import Runtime


@torch.inference_mode()
def test():
    torch.manual_seed(2026)
    pipe = Iris360Pipeline.from_pretrained(
        root, variant="fast", device="cpu", precision="int8", enhancer=None
    )
    model = pipe.model
    net = model.denoiser.transformer
    x = torch.randn(1, 256, 4096, dtype=torch.bfloat16)
    text = x[:, :32]
    latent = torch.randn(1, 32, 12, 12)
    vae = model.decoder.autoencoder
    work = [
        (
            "dual attention",
            lambda: net.transformer_blocks[0].attn(x, encoder_hidden_states=text)[0],
        ),
        ("dual mlp", lambda: net.transformer_blocks[1].ff(x)),
        ("single 0", lambda: net.single_transformer_blocks[0].attn(x)),
        ("single 23", lambda: net.single_transformer_blocks[23].attn(x)),
        ("vae", lambda: vae.decode(latent)),
    ]
    refs = []
    for name, fn in work:
        ref, ms = measure(fn)
        refs.append(ref)
        print(name, "cpu", ms, ref.shape)
    rt = Runtime()
    try:
        rt.install(model)
        for _ in range(2):
            for (name, fn), ref in zip(work, refs):
                y, ms = measure(fn)
                print(name, "hybrid", ms)
                check(y, ref, 0.04 if name != "vae" else 0.01)
    finally:
        rt.close()


test()
