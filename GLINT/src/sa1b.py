from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data" / "ground_truth_512x512"
OUTPUT = ROOT / "GLINT" / "results" / "glint_local"
NOISE_STD = 0.1
NOISE_SEED = 3000
SAMPLE_SEED = 779289144
KEEP = np.ones((512, 512), dtype=bool)
KEEP[188:288, 52:460] = False


def observation(images, index):
    """Generate the same noisy image for every draw, without clipping the noise."""
    path = images / f"img_{index:03d}.png"
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError(f"{path}: expected a 512 x 512 image.")
        x = np.array(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.

    seed = NOISE_SEED + index
    noise = np.random.default_rng(seed).standard_normal(x.shape).astype(np.float32)
    y = x + NOISE_STD * noise
    y[:, ~KEEP] = 0
    return dict(x_true=x, y=y)
