"""Bound the workspace for exact, noncausal Iris transformer attention."""

import torch, math, time


def attention(q, k, v, rows=1024):
    # B, sequence, heads, channels. Each query chunk sees every key.
    out = torch.empty_like(q)
    for b in range(len(q)):
        for h in range(q.shape[2]):
            key = k[b, :, h].T.contiguous()
            val = v[b, :, h].contiguous()
            for start in range(0, q.shape[1], rows):
                sub = slice(start, start + rows)
                score = torch.mm(q[b, sub, h].contiguous(), key)
                score.mul_(1 / math.sqrt(q.size(-1)))
                prob = score.softmax(-1)
                out[b, sub, h] = torch.mm(prob, val)
    return out


if __name__ == "__main__":
    torch.manual_seed(72)
    x = [torch.randn(1, 512, 2, 128, dtype=torch.bfloat16) for i in range(3)]
    ref = torch.nn.functional.scaled_dot_product_attention(
        *[a.float().transpose(1, 2) for a in x]
    ).transpose(1, 2)
    print((attention(*x).float() - ref).norm() / ref.norm())
    q = torch.randn(1, 2048, 1, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 20712, 1, 128, dtype=torch.bfloat16)
    for n in [512, 1024, 2048]:
        t = time.monotonic()
        attention(q, k, k, n)
        print(n, time.monotonic() - t)
