import os

"""Serial, synchronous grouped MoGe projections. One weight upload per layer."""
import ctypes as C
from pathlib import Path

import torch

from htp_watch import device_call

P, I = C.c_void_p, C.c_int
lib = C.CDLL(str(Path(__file__).with_name("groups.so")))


def bind(name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = list(args)


bind("open_device", P, C.c_char_p, C.c_char_p)
bind("upload", I, P, I, P, P)
bind("scratch", P, P, C.c_size_t)
bind("build_group", P, P, P, I, I, I)
bind("compute_group", I, P, P, P)
for name in ["close_graph", "close_arena", "close_device"]:
    bind(name, None, P)
root = Path(os.environ["X2_ENGINE_ROOT"]) / "local"
plugins = {
    "HTP0": "hexagon/libggml-hexagon.so",
    "Vulkan0": "vulkan/bin/libggml-vulkan.so",
}


class Device:
    def call(self, fn, *args):
        return device_call(self.name, fn, *args)

    def __init__(self, name):
        self.name = name
        self.handle = self.call(
            lib.open_device, bytes(root / plugins[name]), name.encode()
        )
        if not self.handle:
            raise RuntimeError(name)
        self.arena = self.call(lib.scratch, self.handle, 80 << 20)
        if not self.arena:
            raise MemoryError(name)
        self.graphs = {}
        self.calls = self.bytes = self.projections = 0

    def close(self):
        print(
            self.name,
            "weight bytes",
            self.bytes,
            "groups",
            self.calls,
            "projections",
            self.projections,
        )
        for g in self.graphs.values():
            self.call(lib.close_graph, g)
        self.call(lib.close_arena, self.arena)
        self.call(lib.close_device, self.handle)

    def upload(self, modules):
        data = []
        dims = []
        for mod in modules:
            n, k = mod.weight.shape
            assert mod.bias is not None and mod.weight.device.type == "cpu"
            data.extend([mod.weight.half().contiguous(), mod.bias.float().contiguous()])
            dims.extend([k, n, n, 1])
        ptrs = (P * len(data))(*(t.data_ptr() for t in data))
        index = self.call(
            lib.upload, self.handle, len(data), (I * len(dims))(*dims), ptrs
        )
        if index < 0:
            raise MemoryError(self.name)
        self.bytes += sum(t.numel() * t.element_size() for t in data)
        return index

    def project(self, x, first, k, n, pairs):
        if x.device.type != "cpu" or x.size(-1) != k or x.dtype != torch.float32:
            raise ValueError(
                "Expected CPU float32 input with matching projection width"
            )
        flat = x.contiguous().view(-1, k)
        out = x.new_empty(len(flat), n)
        for i in range(0, len(flat), 1024):
            rows = min(len(flat) - i, 1024)
            key = (first, rows)
            if key not in self.graphs:
                g = self.call(
                    lib.build_group, self.handle, self.arena, first, rows, pairs
                )
                if not g:
                    raise RuntimeError(f"{self.name} rejected graph {key}")
                self.graphs[key] = g
            if self.call(
                lib.compute_group,
                self.graphs[key],
                flat[i].data_ptr(),
                out[i].data_ptr(),
            ):
                raise RuntimeError("Backend execution failed")
            self.calls += 1
            self.projections += pairs
        return out.view(*x.shape[:-1], n)

    def install(self, groups):
        # Bound allocation size on FastRPC. Multiple blocks share each buffer.
        for offset in range(0, len(groups), 12):
            batch = groups[offset : offset + 12]
            first = self.upload([m for _, mods in batch for m in mods])
            for target, mods in batch:
                k = mods[0].in_features
                n = mods[-1].out_features
                target.forward = lambda x, f=first, k=k, n=n, p=len(mods): self.project(
                    x, f, k, n, p
                )
                first += 2 * len(mods)


def attach(net, profile):
    blocks = list(net.depth.model.encoder.backbone.blocks)
    plan = {}
    for b in blocks:
        gpu = profile == "hybrid"
        attn = "HTP0" if gpu else profile
        mlp = "Vulkan0" if gpu else profile
        plan.setdefault(attn, []).extend([(m, [m]) for m in [b.attn.qkv, b.attn.proj]])
        if mlp == "HTP0" and os.environ.get("X2_GEGLU") != "1":
            plan.setdefault(mlp, []).extend([(m, [m]) for m in [b.mlp.fc1, b.mlp.fc2]])
        else:
            plan.setdefault(mlp, []).append((b.mlp, [b.mlp.fc1, b.mlp.fc2]))
    devices = []
    for name, group in plan.items():
        dev = Device(name)
        devices.append(dev)
        dev.install(group)
    return devices
