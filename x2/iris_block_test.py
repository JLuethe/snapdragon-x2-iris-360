"""One full-sized parallel block, with sampled full-context CPU reference rows."""

import torch
from iris360 import Iris360Pipeline
from torch.nn import functional as F

from iris_check import check, measure, root
from iris_runtime import Runtime


@torch.inference_mode()
def test():
    torch.manual_seed(355)
    pipe = Iris360Pipeline.from_pretrained(
        root, variant="fast", device="cpu", precision="int8", enhancer=None
    )
    a = pipe.model.denoiser.transformer.single_transformer_blocks[0].attn
    x = torch.randn(1, 20712, 4096, dtype=torch.bfloat16)
    rt = Runtime()
    try:
        rt.install(pipe.model)
        y, ms = measure(lambda: a(x))
        print("full block hybrid ms", ms)
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite block")
        # Evaluate every key and value for the sampled queries, including the tail.
        ids = torch.tensor(
            [0, 255, 256, 511, 512, 1024, 2048, 4096, 8192, 14000, 20711]
        )
        m = a.to_qkv_mlp_proj
        qkv = (
            F.linear(x, m.weight[:12288].bfloat16()) * m.weight_scale[:12288].bfloat16()
        )
        q, k, v = [z.unflatten(-1, (-1, 128)) for z in qkv.chunk(3, -1)]
        q = a.norm_q(q[:, ids])
        k = a.norm_k(k)
        attn = (
            F.scaled_dot_product_attention(
                *[t.transpose(1, 2).float() for t in (q, k, v)]
            )
            .transpose(1, 2)
            .flatten(2)
            .bfloat16()
        )
        mlp = a.mlp_act_fn(m(x[:, ids])[..., 12288:])
        ref = a.to_out(torch.cat([attn, mlp], -1))
        check(y[:, ids], ref, 0.03)
    finally:
        rt.close()


test()
