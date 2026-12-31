"""Iris Fast inference only. One request owns both devices and all graph caches."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_flux2 as flux

from iris_devices import Accelerator


def attach_decoder(vae, gpu, stack):
    count = 0
    for m in vae.decoder.modules():
        if isinstance(m, torch.nn.Conv2d) and min(m.in_channels, m.out_channels) >= 128:
            stack.enter_context(patch.object(m, "forward", gpu.convolution(m)))
            count += 1
    print("Vulkan VAE layers", count)


class Runtime:
    def __init__(self):
        self.stack = ExitStack()
        self.gpu = Accelerator("Vulkan0")
        self.stack.callback(self.gpu.close)
        self.worker = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.qkv = {}
        self.ff_slots = [-1] * 3
        self.out_slot = -1

    def close(self):
        self.stack.close()

    @torch.inference_mode()
    def attend(self, q, k, v):
        return self.gpu.attention(q, k, v)

    def install(self, model):
        self.npu = Accelerator("HTP0")
        self.stack.callback(self.npu.close)
        net = model.denoiser.transformer
        slots = iter(
            first + j
            for _ in range(8)
            for first in [self.npu.reserve(4096, 12288, 4)]
            for j in range(4)
        )
        for block in net.transformer_blocks:
            a = block.attn
            linear = [a.to_q, a.to_k, a.to_v]
            if any(m.bias is not None for m in linear):
                raise ValueError("Unexpected QKV bias")
            w, s = [
                torch.cat([getattr(m, name) for m in linear])
                for name in ("weight", "weight_scale")
            ]
            self.qkv[a] = self.npu.linear(w, s, next(slots))
            self.stack.enter_context(
                patch.object(block.ff, "forward", self.dual_ff(block.ff))
            )
            self.stack.enter_context(
                patch.object(a.to_out[0], "forward", self.output(a.to_out[0]))
            )
        for block in net.single_transformer_blocks:
            a = block.attn
            m = a.to_qkv_mlp_proj
            if m.bias is not None or a.to_out.bias is not None:
                raise ValueError("Unexpected single block bias")
            n = 3 * a.inner_dim
            self.qkv[a] = self.npu.linear(m.weight[:n], m.weight_scale[:n], next(slots))
            self.stack.enter_context(patch.object(a, "processor", Parallel(self)))
        print("Resident QKV layers", len(self.qkv), "bytes", self.npu.bytes)
        original = flux._get_qkv_projections

        def project(a, x, encoder_hidden_states=None):
            if a not in self.qkv:
                return original(a, x, encoder_hidden_states)
            image = self.qkv[a](x).chunk(3, -1)
            text = (
                (None,) * 3
                if encoder_hidden_states is None
                else tuple(
                    m(encoder_hidden_states)
                    for m in (a.add_q_proj, a.add_k_proj, a.add_v_proj)
                )
            )
            return (*image, *text)

        self.stack.enter_context(patch.object(flux, "_get_qkv_projections", project))
        dispatch = flux.dispatch_attention_fn

        def attention(q, k, v, **kwargs):
            if q.shape == k.shape == v.shape and not any(
                x is not None for x in kwargs.values()
            ):
                return self.attend(q, k, v)
            return dispatch(q, k, v, **kwargs)

        self.stack.enter_context(patch.object(flux, "dispatch_attention_fn", attention))
        attach_decoder(model.decoder.autoencoder.vae, self.gpu, self.stack)

    def output(self, m):
        def forward(x):
            width = x.size(-1)
            self.out_slot = self.npu.upload_q8(
                m.weight[:, :width], m.weight_scale, self.out_slot
            )
            y = self.npu.matvec(self.out_slot, width, m.out_features)(x)
            return y if m.bias is None else y + m.bias.to(x.dtype)

        return forward

    def mlp(self, x, lin, down, start):
        w = lin.weight[start:]
        s = lin.weight_scale[start:]
        self.ff_slots = [
            self.npu.upload_q8(a, b, i)
            for a, b, i in zip(
                (*w.chunk(2), down.weight[:, -w.size(0) // 2 :]),
                (*s.chunk(2), down.weight_scale),
                self.ff_slots,
                strict=True,
            )
        ]
        return self.npu.feedforward(x, *self.ff_slots, down.out_features)

    def dual_ff(self, m):
        if m.linear_in.bias is not None or m.linear_out.bias is not None:
            raise ValueError("Unexpected FF bias")
        return lambda x: self.mlp(x, m.linear_in, m.linear_out, 0)


class Parallel:
    """Read-only Q/K/V storage is shared with the GPU worker until the join."""

    def __init__(self, runtime):
        self.rt = runtime

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        if attention_mask is not None:
            raise ValueError("Fast unmasked inference only")
        rt = self.rt
        q, k, v = [
            t.unflatten(-1, (-1, attn.head_dim))
            for t in rt.qkv[attn](hidden_states).chunk(3, -1)
        ]
        q, k = attn.norm_q(q), attn.norm_k(k)
        if image_rotary_emb is not None:
            q, k = [
                flux.apply_rotary_emb(t, image_rotary_emb, sequence_dim=1)
                for t in (q, k)
            ]
        job = rt.worker.submit(rt.attend, q, k, v)
        branch = rt.mlp(
            hidden_states, attn.to_qkv_mlp_proj, attn.to_out, 3 * attn.inner_dim
        )
        attended = job.result().flatten(2, 3)
        return branch + rt.output(attn.to_out)(attended)
