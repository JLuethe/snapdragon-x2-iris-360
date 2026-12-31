# Iris Fast on Oryon, Adreno and Hexagon

This experimental ARM64 Linux path was tested on a 48 GB ASUS Zenbook A16 with Snapdragon X2 Elite Extreme, Hexagon v81 and Adreno X2-90. The repository's original CPU launcher remains available independently. The X2 path accepts text prompts and uses the full INT8 Fast model, eight steps, tiled VAE decoding and no prompt rewriting.

## Prepare the machine

Run the [base setup](../README.md#setup-and-offline-checks) first. Review the [third-party terms](../THIRD_PARTY_NOTICES.md) before downloading the official weights. Run from the Iris repository root.

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "speridlabs/iris-360",
    revision="062d32569f5299e904003916be7141e9cce19244",
    allow_patterns=["Iris-360-fast-int8/*", "text_encoder-int8/*", "vae/*",
                    "tokenizer/*", "scheduler/*", "LICENSE*"],
    local_dir="output/fast",
)
PY
```

The tested subset comprised 28 files totaling 18,192,249,182 bytes. The runner works offline after setup. It never writes to the model files.

The native path requires GCC with ARM NEON, CMake, taskset, uclampset, a working Turnip Vulkan driver, Vulkan headers, glslc, SPIR-V headers and access to the GPU and FastRPC devices. Provide an absolute X2_RPC_LIB directory containing libcdsprpc.so. Set VK_DRIVER_FILES if the Turnip manifest is outside /usr/share/vulkan/icd.d/freedreno_icd.json.

Set X2_ENGINE_ROOT to a prepared GGML build directory. The default is the sibling snapdragon-x2-minicpm-o-5.5 directory. Only its native build is used. MiniCPM model weights are unnecessary.

| Relative path | Required files |
|---|---|
| engine/ggml/include | GGML headers |
| engine/build/bin | libggml.so and libggml-base.so |
| local/vulkan/bin | libggml-vulkan.so |
| local/hexagon | libggml-hexagon.so |
| local/hexagon/dsp | libggml-htp-v81.so |

For a separate build, set HEXAGON_SDK_ROOT and HEXAGON_TOOLS_ROOT to your installed Qualcomm SDK and compiler. The tested tools were 21.0.04. On ARM64, x86-hosted tools require a working emulator and matching sysroot. The helper uses the pinned [GGML source](https://github.com/tc-mb/llama.cpp-omni/tree/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2). It does not install drivers, firmware, SDKs or FastRPC. The measured run used existing native builds. A clean SDK rebuild with this helper has not been verified.

```bash
export X2_ENGINE_ROOT="$HOME/x2-ggml"
export X2_RPC_LIB=/absolute/path/to/rpc-lib
./x2/build-backends
```

Keep those exports for subsequent commands, including Mundus. Use one request at a time. All X2 launchers expect the A16 thermal zones and cores 0–5. The guard pauses at 63°C, resumes at 55°C and stops at 75°C or on a sensor read failure. It extends the cooldown after five pauses in a minute. These are process controls. Other loads and sensor lag can cause overshoot.

## Run and validate

```bash
./x2/run iris_check.py HTP0
./x2/run iris_check.py Vulkan0
./x2/run iris_ops_test.py ff
./x2/run iris_ops_test.py conv
./x2/run iris_stack_test.py
./x2/run iris_block_test.py
./x2/run iris_model_test.py
./x2/panorama 'A sunlit courtyard with a fountain and ochre buildings' \
  --backend hybrid --seed 7 --out "$PWD/output/courtyard/panorama.png"
```

Use an absolute PNG output path. The launcher runs inside x2. Keep the prompt, seed, model and backend unchanged to resume in the same folder. An interrupted run can reuse the last saved step and a rolling checkpoint every four blocks. For a complete prompt-to-scene example see [Mundus X2](https://github.com/JLuethe/snapdragon-x2-mundus/tree/main/x2).

## What runs where

- Hexagon keeps all 32 image query, key and value projection sets in eight buffers. Packing repeats each row scale in Q8_0 blocks and preserves the signed weights. Four reusable slots hold the current block's other projections. Total live NPU weight payload was 1,889,533,952 bytes plus scratch and runtime overhead. The feed-forward graph keeps the intermediate activations on Hexagon. Partial tiles use zero padding.
- Adreno runs unmasked FlashAttention over every key using FP32 queries, FP16 keys and values and FP32 accumulation. The decoder sends 33 convolutions to Vulkan and keeps the final RGB projection on CPU.
- CPU handles text, normalization, rotary encoding and scheduling. NEON gathers BF16 heads into reusable host staging buffers. In the 24 parallel blocks, one worker submits GPU attention while the NPU runs the feed-forward branch. Host transfers remain. Each device reuses its own 80 MiB scratch arena.

## Measurements

The seed-7 courtyard run completed all eight steps. Wall times include thermal pauses. Peak process RSS includes file-backed pages and can exclude device allocations. It is not the minimum RAM requirement.

| Measurement | Result |
|---|---:|
| 3200 × 1600 PNG, including model loading and decoding | 1 h 34 min 38 s |
| Process peak RSS | 18.923 GiB |
| Hottest sensor sample | 74.9°C |
| Thermal pauses | 177 |
| CPU step 2 on the same seed and prompt | 2,570.57 s |
| Hybrid step 2 | 662.60 s |

The observed 3.88× speedup covers one step under different background loads. The CPU-only run stopped after three saved steps. The corresponding denoiser outputs differed by 0.584%, 0.717% and 0.814% in relative L2. Later comparisons include accumulated differences. There is no full CPU image comparison.

In a separate synthetic 257-token test with real weights, the 32 blocks took 78.68 s on CPU and 5.21–5.40 s on hybrid after device setup. Relative L2 difference was 6.59%. A 96 × 96 test decode took 810 ms on CPU and 238–300 ms on hybrid. These short tests do not predict full generation time.

## Recovery from a missing Hexagon response

The [pinned engine](https://github.com/tc-mb/llama.cpp-omni/blob/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2124-L2143) retries expired reads while responses remain pending. An A16 run stopped advancing for over eight hours while FastRPC reported repeated response timeouts. The reason the DSP stopped replying is unknown.

The Linux guard times each serial HTP call in a separate process. It excludes thermal pauses and ignores concurrent Vulkan progress. After 120 active seconds without a return, it terminates the worker group and waits for it to exit. Only the Iris panorama and Mundus reconstruction launchers retry, at most twice per invocation. Each retry waits at least two minutes including a final minute at or below 55°C. Exhaustion returns code 86. Iris reuses complete checkpoints. A failed reconstruction starts the current stage again. A thermal protection stop is separate and exits without an internal retry.

Run `python3 -m unittest test_watch` from this directory. The integration test uses a fake hung worker with shortened timings on the A16. It does not require an actual DSP fault.

## Performance options

The guard adds a short delay before HTP calls as the hottest sensor rises above 57°C. The 63°C pause and 75°C stop remain in force. Projection, feed-forward and attention loops reuse output buffers across tiles.

Set `X2_VK_FP16=1` to let the Vulkan backend use its FP16 kernels. Use a fresh output directory for a different precision mode. A single A16 run of `iris_block_test.py` measured 15.80 seconds with the default and 11.05 seconds with FP16 enabled. Sampled relative L2 error was about 0.75% for both. These are single-block measurements. Sustained speed, thermal pauses and full-image quality need separate testing.
