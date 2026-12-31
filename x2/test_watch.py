import os
import unittest
from unittest.mock import patch

import htp_watch as w


class TestGuard(unittest.TestCase):
    def test_timeout_excludes_thermal_pause(self):
        p = w.Pending()
        self.assertFalse(p.update(b"-+", 1, False))
        self.assertFalse(p.update(b"", 600, True))
        self.assertFalse(p.update(b"", 119, False))
        self.assertTrue(p.update(b"", 1, False))
        self.assertFalse(p.update(b"-", 1, False))
        self.assertFalse(p.update(b"", 900, False))

    def test_new_calls_reset(self):
        p = w.Pending()
        for _ in range(5):
            self.assertFalse(p.update(b"+-+", 1, False))
            self.assertFalse(p.update(b"", 100, False))

    def test_boundaries(self):
        r, fd = os.pipe()
        try:
            with patch.object(w, "FD", fd):

                def inside():
                    w.device_call("Vulkan0", lambda: None)
                    raise ValueError()

                with self.assertRaises(ValueError):
                    w.device_call("HTP0", inside)
                self.assertEqual(os.read(r, 20), b"+-")
        finally:
            os.close(r)
            os.close(fd)

    def test_heat(self):
        self.assertEqual(
            [w.delay_ms(t) for t in (32000, 57000, 60000, 63000, 75000)],
            [0, 0, 6, 12, 12],
        )

    @unittest.skipUnless(
        len(
            list(
                __import__("pathlib")
                .Path("/sys/class/thermal")
                .glob("thermal_zone*/temp")
            )
        )
        >= 90,
        "A16 only",
    )
    def test_hung_subprocess_and_retry_limit(self):
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        base = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shutil.copy(base / "htp_watch.py", d)
            # Compress only the watchdog timeout and retry delay in a test copy.
            script = (
                (base / "cool")
                .read_text()
                .replace("watch = Pending()", "watch = Pending(0.15)")
                .replace(
                    "now - start >= 120 and now - stable >= 60",
                    "now - start >= 0.1 and now - stable >= 0.1",
                )
            )
            (d / "cool").write_text(script)
            (d / "run").write_text("""#!/usr/bin/env python3
import os,time
with open('count','a') as f: f.write('x')
os.write(int(os.environ['X2_HTP_PIPE']),b'+')
time.sleep(25)
""")
            (d / "run").chmod(0o700)
            r = subprocess.run(
                ["python3", "cool", "./run", "iris_cpu.py"],
                cwd=d,
                timeout=12,
                capture_output=True,
            )
            self.assertEqual(r.returncode, 86, r.stderr)
            self.assertEqual((d / "count").read_text(), "xxx")
