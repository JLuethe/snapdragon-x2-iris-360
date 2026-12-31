"""Synchronous device operations with a separate reusable arena per backend."""

import time
from pathlib import Path

import torch

from projections import Device, I, P, bind, lib

bind("iris_reserve", I, P, I, I, I)
bind("iris_upload", I, P, I, I, P, P, I)
bind("iris_mm", P, P, P, I, I)
bind("iris_attention", P, P, P, I, I, I)
bind("iris_pack_head", None, I, P, P, P, I, I, I, P, P, P)
bind("iris_attend", I, P, P, P, P, P)


def pace_gpu(sensors):
    # Separate long kernels when the GPU is warm. The external guard still
    # checks all zones and enforces the pause and stop limits independently.
    start = time.monotonic()
    temp = max(int(p.read_text()) for p in sensors)
    if temp >= 56500:
        while temp > 55000 and time.monotonic() - start < 0.45:
            time.sleep(0.05)
            temp = max(int(p.read_text()) for p in sensors)
    return time.monotonic() - start


class Accelerator(Device):
    def graph(self, key, build, *args):
        if key not in self.graphs:
            graph = self.call(build, self.handle, self.arena, *args)
            if not graph:
                raise RuntimeError(f"{self.name} rejected {key}")
            self.graphs[key] = graph
        return self.graphs[key]

    def upload_q8(self, w, scale, slot=-1):
        n, k = w.shape
        if (
            w.dtype != torch.int8
            or w.device.type != "cpu"
            or scale.numel() != n
            or scale.device.type != "cpu"
        ):
            raise ValueError("Expected INT8 weights and one CPU scale per output")
        w = w.contiguous()
        scale = scale.float().contiguous()
        index = self.call(
            lib.iris_upload, self.handle, k, n, w.data_ptr(), scale.data_ptr(), slot
        )
        if index < 0:
            raise RuntimeError("Unable to pack or upload Iris projection")
        if slot < 0:
            self.bytes += k * n // 32 * 34
        return index

    def reserve(self, k, n, count):
        first = self.call(lib.iris_reserve, self.handle, k, n, count)
        if first < 0:
            raise MemoryError("INT8 weight group allocation failed")
        self.bytes += k * n // 32 * 34 * count
        return first

    def linear(self, w, scale, slot=-1):
        n, k = w.shape
        index = self.upload_q8(w, scale, slot)
        return self.matvec(index, k, n)

    def matvec(self, index, k, n):
        def project(x):
            if x.device.type != "cpu" or x.size(-1) != k:
                raise ValueError("Wrong input shape or device")
            flat = x.reshape(-1, k)
            result = x.new_empty(len(flat), n)
            out = torch.empty(512, n)
            g = self.graph(("int8", index, 512), lib.iris_mm, index, 512)
            for offset in range(0, len(flat), 512):
                chunk = flat[offset : offset + 512].float().contiguous()
                rows = len(chunk)
                if rows < 512:
                    chunk = torch.nn.functional.pad(chunk, (0, 0, 0, 512 - rows))
                if self.call(lib.compute_group, g, chunk.data_ptr(), out.data_ptr()):
                    raise RuntimeError("INT8 matmul")
                result[offset : offset + rows].copy_(out[:rows])
                self.calls += 1
                self.projections += 1
            return result.view(*x.shape[:-1], n)

        return project

    def attention(self, q, k, v):
        if not (
            q.shape == k.shape == v.shape
            and all(x.device.type == "cpu" for x in (q, k, v))
        ):
            raise ValueError("Expected matching CPU self-attention tensors")
        batch, seq, heads, dim = q.shape
        result = torch.empty(q.shape, dtype=q.dtype)
        group = max(
            1, min(heads, 1 if seq > 8192 else 8, (76 << 20) // (12 * seq * dim))
        )
        neon = (
            group == 1
            and dim == 128
            and all(
                t.dtype == torch.bfloat16
                and t.stride(-1) == 1
                and t.stride(1) * seq < 2**31
                for t in (q, k, v)
            )
        )
        sensors = []
        if seq > 8192:
            sensors = [
                p.with_name("temp")
                for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
                if p.read_text().startswith("gpu")
            ]
        pacing = 0
        if neon:
            staging = [
                torch.empty(seq, dim, dtype=t)
                for t in (torch.float32, torch.float16, torch.float16)
            ]
        scratch = torch.empty(seq, group, dim)
        for b in range(batch):
            for first in range(0, heads, group):
                if sensors:
                    pacing += pace_gpu(sensors)
                take = slice(first, first + group)
                size = min(group, heads - first)
                g = self.graph(
                    ("attention", seq, size, dim), lib.iris_attention, seq, size, dim
                )
                if neon:
                    views = [t[b, :, first] for t in (q, k, v)]
                    lib.iris_pack_head(
                        seq,
                        *(x.data_ptr() for x in views),
                        *(x.stride(0) for x in views),
                        *(x.data_ptr() for x in staging),
                    )
                    inputs = staging
                else:
                    inputs = [
                        a[b, :, take].transpose(0, 1).to(dtype).contiguous()
                        for a, dtype in zip(
                            (q, k, v), (torch.float32, torch.float16, torch.float16)
                        )
                    ]
                out = scratch if size == group else torch.empty(seq, size, dim)
                if lib.iris_attend(g, *(x.data_ptr() for x in inputs), out.data_ptr()):
                    raise RuntimeError("Vulkan attention")
                result[b, :, take].copy_(out)
                self.calls += 1
        if sensors:
            print("GPU pacing s", round(pacing, 3))
        return result

    def feedforward(self, x, gate, up, down, width):
        flat = x.reshape(-1, x.size(-1))
        result = x.new_empty(len(flat), width)
        g = self.graph(
            ("ff", gate, up, down, 256),
            lib.iris_ff,
            gate,
            up,
            down,
            256,
        )
        out = torch.empty(256, width)
        for i in range(0, len(flat), 256):
            chunk = flat[i : i + 256].float().contiguous()
            rows = len(chunk)
            if rows < 256:
                chunk = torch.nn.functional.pad(chunk, (0, 0, 0, 256 - rows))
            if self.call(lib.compute_group, g, chunk.data_ptr(), out.data_ptr()):
                raise RuntimeError("INT8 MLP")
            result[i : i + rows].copy_(out[:rows])
            self.calls += 1
            self.projections += 3
        return result.view(*x.shape[:-1], width)

    def convolution(self, m):
        w = m.weight.detach().half().contiguous()
        b = m.bias.detach().float().contiguous()
        oc, ic, kh, kw = w.shape
        if (
            kh != kw
            or kh not in (1, 3)
            or m.groups != 1
            or m.stride != (1, 1)
            or m.padding != (kh // 2, kw // 2)
            or m.dilation != (1, 1)
        ):
            raise ValueError("Expected standard same-size VAE convolution")
        idx = lib.iris_kernel(self.handle, ic, oc, kh, w.data_ptr(), b.data_ptr())
        if idx < 0:
            raise MemoryError("VAE weights")
        self.bytes += w.numel() * 2 + b.numel() * 4
        halo = kw // 2
        tile = int(((72 << 20) / (4 * (ic * (1 + kw * kh) + 3 * oc))) ** 0.5) - 2 * halo

        def conv(x):
            if x.size(1) != ic or x.dtype != torch.float32 or x.device.type != "cpu":
                raise ValueError("Expected CPU float32 NCHW")
            batch, _, h, width = x.shape
            result = x.new_empty(batch, oc, h, width)
            for i in range(batch):
                for y in range(0, h, tile):
                    for col in range(0, width, tile):
                        top, left = max(y - halo, 0), max(col - halo, 0)
                        piece = x[
                            i, :, top : y + tile + halo, left : col + tile + halo
                        ].contiguous()
                        ph, pw = piece.shape[-2:]
                        g = self.graph(
                            ("conv", idx, ph, pw), lib.iris_conv, idx, ph, pw
                        )
                        out = x.new_empty(oc, ph, pw)
                        if self.call(
                            lib.compute_group, g, piece.data_ptr(), out.data_ptr()
                        ):
                            raise RuntimeError("VAE convolution")
                        target = result[i, :, y : y + tile, col : col + tile]
                        target.copy_(
                            out[
                                :,
                                y - top : y - top + target.size(1),
                                col - left : col - left + target.size(2),
                            ]
                        )
                        self.calls += 1
            return result

        return conv


bind("iris_ff", P, P, P, I, I, I, I)
bind("iris_kernel", I, P, I, I, I, P, P)
bind("iris_conv", P, P, P, I, I, I)
