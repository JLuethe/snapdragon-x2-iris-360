# Hexagon response queue stall on Snapdragon X2

## Observation

An ASUS Zenbook A16 with Snapdragon X2 Elite Extreme, Hexagon v81 and Adreno X2-90 ran Iris-360 Fast INT8 on ARM64 Linux. The hybrid runtime uses HTP for projections and feed-forward work and Vulkan for attention. The last completed operation logged at the model level was block 3 of denoising step 3. Steps 1 and 2 were on disk.

On December 31, 2026 the affected worker's systemd journal contained 29,176 matches for `wait_signal_locked(q, DSPQUEUE_SIGNAL_RESP_PACKET, timeout_ts)` between 00:41:37 and 08:47:59 Pacific. The guard kept sampling temperatures. Its reported pause counter stayed at 25 while model progress stopped. The process was alive, waiting on threads. Stopping the worker and starting a fresh process allowed inference to continue from step 3. A separate thermal stop later exercised the cooldown path.

The count is a count of log entries. It does not measure distinct lost packets or prove a failure in firmware. No tracing established which layer stopped delivering the response.

## Source

- [Pinned llama.cpp-omni engine at 0f7114f](https://github.com/tc-mb/llama.cpp-omni/blob/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2124-L2164). The local checkout includes additional operation support outside this function.
- [The same loop at 628c593](https://github.com/tc-mb/llama.cpp-omni/blob/628c5937391bb0a4594c90fc19c30b1600d38ad2/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2124-L2164).
- [The non-Windows timeout constant](https://github.com/tc-mb/llama.cpp-omni/blob/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2/ggml/src/ggml-hexagon/htp-drv.h#L85-L89).

In `ggml_hexagon_session::flush_pending`, the expired-read path goes straight back to the loop. Repeated expiration leaves the pending count unchanged. No elapsed-time limit applies to that sequence. This can explain the indefinite wait. It does not explain the initial loss of progress.

## Recovery and upstream test proposal

This integration guards a serial HTP call from outside the worker. It discards the worker and its session on timeout. No in-flight batch is treated as successfully completed. The launcher opens a new session and resumes saved work.

For backend tests, use a mock response queue. Cover an expiration followed by a valid reply, repeated expiration with no progress, valid replies interleaved with timeouts and nonblocking polling. Reset the deadline on actual completion. Surface a failed session to the caller once a configured interval expires. Avoid releasing buffers still owned by the DSP. Confirm the behavior on both Linux and Windows before changing default timeouts.

Run `python3 -m unittest test_watch` in this directory for the independent application watchdog tests. These tests simulate a worker hang. The original hardware stall has no deterministic reproducer yet.
