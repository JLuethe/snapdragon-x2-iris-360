"""Run the Iris-360 Fast pipeline explicitly on CPU."""

import argparse
import resource
import time
from pathlib import Path

from iris360 import Iris360Pipeline


def generate(prompt, images, seed, output, repository):
    start = time.monotonic()
    pipe = Iris360Pipeline.from_pretrained(
        repository, variant="fast", device="cpu", precision="int8", enhancer=None
    )
    pipe.model.enable_vae_tiling()
    loaded = time.monotonic()
    panorama = pipe(prompt, images=images, seed=seed, enhance=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    path = panorama.save(output)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"{path} ({panorama.width} x {panorama.height})")
    print(
        f"Load {loaded - start:.2f}s, render and save {time.monotonic() - loaded:.2f}s, peak RSS {peak:.2f} GiB"
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("output/panorama.png"))
    parser.add_argument(
        "--weights", type=Path, help="Local Iris-360 repository directory"
    )
    args = parser.parse_args()
    if not args.prompt.strip() and not args.image:
        parser.error("Supply a prompt or one to four images")
    if len(args.image) > 4 or any(not image.is_file() for image in args.image):
        parser.error("Supply at most four existing image files")
    if args.out.exists() or args.out.suffix.lower() != ".png":
        parser.error("Choose a new .png output path")
    generate(
        args.prompt,
        args.image,
        args.seed,
        args.out,
        args.weights or "speridlabs/iris-360",
    )
