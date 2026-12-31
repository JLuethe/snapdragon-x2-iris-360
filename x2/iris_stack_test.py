"""Exercise all 32 official blocks at reduced sequence length."""

import os

import torch
from iris360 import Iris360Pipeline
from iris360.utils.latents import latent_ids

from iris_check import check, measure, root
from iris_runtime import Runtime


@torch.inference_mode()
def test():
    torch.manual_seed(17)
    pipe = Iris360Pipeline.from_pretrained(
        root, variant="fast", device="cpu", precision="int8", enhancer=None
    )
    net = pipe.model.denoiser.transformer
    dtype = torch.bfloat16
    side = int(os.environ.get("IRIS_TEST_SIDE", "15"))
    words = 8 if side < 8 else 32
    print("image grid", side, "text tokens", words)
    x = torch.randn(1, side * side, 128, dtype=dtype)
    text = torch.randn(1, words, 12288, dtype=dtype)

    def infer():
        return net(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=torch.ones(1, dtype=dtype),
            img_ids=latent_ids(side, side),
            txt_ids=latent_ids(1, words),
            return_dict=False,
        )[0]

    for i, b in enumerate([*net.transformer_blocks, *net.single_transformer_blocks]):
        if i % 4 == 3:
            b.register_forward_hook(lambda *_, i=i: print("block", i + 1))
    if os.environ.get("DEV_ONLY"):
        ref, ms = None, 0
    else:
        ref, ms = measure(infer)
    print("CPU ms", ms)
    rt = Runtime()
    try:
        rt.install(pipe.model)
        first = None
        for i in range(2):
            y, ms = measure(infer)
            print("Hybrid ms", ms)
            if ref is not None:
                check(y, ref, 0.15)
            if first is not None:
                check(y, first, 0.001)
            first = y
    finally:
        rt.close()


test()
