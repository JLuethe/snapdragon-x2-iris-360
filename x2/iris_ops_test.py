import sys

import torch
from safetensors import safe_open
from torch.nn import functional as F

from iris_check import check, measure, root
from iris_devices import Accelerator


@torch.inference_mode()
def test_ff():
    d = Accelerator("HTP0")
    slots = [-1] * 3
    try:
        with safe_open(
            next((root / "Iris-360-fast-int8").glob("*00001-of*.safetensors")),
            framework="pt",
        ) as f:
            for idx in range(2):
                prefix = f"transformer_blocks.{idx}.ff.linear_"
                w, s = [
                    f.get_tensor(prefix + "in.weight" + suffix)
                    for suffix in ("", "_scale")
                ]
                down, scale = [
                    f.get_tensor(prefix + "out.weight" + suffix)
                    for suffix in ("", "_scale")
                ]
                x = torch.randn(1, 257, 4096, dtype=torch.bfloat16)
                g, u = (F.linear(x, w.bfloat16()) * s.bfloat16()).chunk(2, -1)
                ref = F.linear(F.silu(g) * u, down.bfloat16()) * scale.bfloat16()
                slots = [
                    d.upload_q8(a, b, i)
                    for a, b, i in zip((*w.chunk(2), down), (*s.chunk(2), scale), slots)
                ]
                y, ms = measure(lambda: d.feedforward(x, *slots, 4096))
                print("NPU fused FF ms", ms)
                for sub in (slice(0, 256), slice(256, None)):
                    check(y[:, sub], ref[:, sub], 0.025)
    finally:
        d.close()


@torch.inference_mode()
def test_conv():
    d = Accelerator("Vulkan0")
    try:
        with safe_open(
            root / "vae/diffusion_pytorch_model.safetensors", framework="pt"
        ) as f:
            for key in (
                "decoder.conv_in",
                "decoder.mid_block.resnets.0.conv1",
                "decoder.conv_out",
            ):
                w, b = [f.get_tensor(key + "." + k).float() for k in ("weight", "bias")]
                m = torch.nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1)
                m.load_state_dict(dict(weight=w, bias=b), assign=True)
                x = torch.randn(1, w.shape[1], 60, 64)
                ref, ms = measure(lambda: m(x))
                print(key, "CPU ms", ms)
                conv = d.convolution(m)
                for _ in range(2):
                    out, ms = measure(lambda: conv(x))
                    print("GPU ms", ms)
                    check(out, ref, 0.003)
    finally:
        d.close()


if __name__ == "__main__":
    torch.manual_seed(77)
    (test_ff if sys.argv[1] == "ff" else test_conv)()
