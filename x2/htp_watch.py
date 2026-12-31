"""Signal native HTP call boundaries to the thermal guard, outside the DSP."""

import mmap
import os
import time

FD = int(os.environ.get("X2_HTP_PIPE", "-1"))


heat = None
if "X2_HEAT_FD" in os.environ:
    heat = mmap.mmap(int(os.environ["X2_HEAT_FD"]), 1, access=mmap.ACCESS_READ)


def delay_ms(temp):
    # Smooth the approach to the 63 C hard pause without changing its threshold.
    return min(12, max(0, (temp - 57000) // 500))


def device_call(device, fn, *args):
    if FD < 0 or device != "HTP0":
        return fn(*args)
    # All HTP calls are serial. GPU operations on the other thread must
    # never clear a pending DSP timer.
    if heat is not None and heat[0]:
        time.sleep(heat[0] / 1000)
    os.write(FD, b"+")
    try:
        return fn(*args)
    finally:
        os.write(FD, b"-")


class Pending:
    def __init__(self, timeout=120):
        self.timeout = timeout
        self.age = None

    def update(self, events, elapsed, paused):
        if events:
            self.age = 0 if events[-1:] == b"+" else None
        elif self.age is not None and not paused:
            self.age += elapsed
        return self.age is not None and self.age >= self.timeout
