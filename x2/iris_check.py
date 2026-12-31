import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

from iris_devices import Accelerator

root = Path("../output/fast")


def measure(fn):
    start = time.perf_counter()
    output = fn()
    return output, round((time.perf_counter() - start) * 1000, 2)


def check(out, ref, limit):
    err = float((out.float() - ref.float()).norm() / ref.float().norm())
    print("relative L2", err)
    assert err < limit


def qkv():
    with safe_open(
        next((root / "Iris-360-fast-int8").glob("*00001-of*.safetensors")),
        framework="pt",
    ) as f:
        names = ["transformer_blocks.0.attn.to_" + c + ".weight" for c in "qkv"]
        return [
            torch.cat([f.get_tensor(n + suffix) for n in names])
            for suffix in ("", "_scale")
        ]


@torch.inference_mode()
def test(name):
    torch.manual_seed(42)
    dev = Accelerator(name)
    try:
        if name == "HTP0":
            w, s = qkv()
            print("weights", w.shape, w.dtype, s.shape)
            fn, ms = measure(lambda: dev.linear(w, s))
            print("upload ms", ms)
            x = torch.randn(512, 4096, dtype=torch.bfloat16)
            ref, ms = measure(
                lambda: torch.nn.functional.linear(x, w.bfloat16()) * s.bfloat16()
            )
            print("CPU ms", ms)
            limit = 0.035
            args = [x]
        else:
            args = [
                torch.randn(1, 1024, 4, 128, dtype=torch.bfloat16) for _ in range(3)
            ]
            ref, ms = measure(
                lambda: torch.nn.functional.scaled_dot_product_attention(
                    *[x.transpose(1, 2).float() for x in args]
                ).transpose(1, 2)
            )
            print("CPU ms", ms)
            fn = dev.attention
            limit = 0.01
        for _ in range(3):
            out, ms = measure(lambda: fn(*args))
            print(name, "ms", ms)
            check(out, ref, limit)
    finally:
        dev.close()


if __name__ == "__main__":
    test(sys.argv[1])
