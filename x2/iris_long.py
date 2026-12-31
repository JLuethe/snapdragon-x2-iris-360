import torch

from iris_check import check, measure
from iris_devices import Accelerator

torch.manual_seed(7)
d = Accelerator("Vulkan0")
try:
    for n in (4096, 20712):
        args = [torch.randn(1, n, 1, 128, dtype=torch.bfloat16) for _ in range(3)]
        q, k, v = [a.float().transpose(1, 2) for a in args]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, ::512], k, v
        ).transpose(1, 2)
        out, ms = measure(lambda: d.attention(*args))
        print(n, "ms", ms)
        check(out[:, ::512], ref, 0.01)
finally:
    d.close()
