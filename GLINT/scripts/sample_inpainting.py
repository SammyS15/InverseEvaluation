"""Draw four GLINT local samples from one masked, noisy observation of img_000."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.forward import Inpainting
from src.likelihood import glint_local
from src.sampling import load_model, sample_posterior


IMAGE = Path("../data/ground_truth_512x512/img_000.png")
NOISE_STD = 0.1                 # RGB in [-1, 1]
NOISE_SEED = 3000               # fixed for all four draws
SAMPLE_SEED = 779289144         # one generator per draw, starting here


def load_observation():
    """Reproduce the 512 x 512 observation, including its original noise."""
    here = Path(__file__).resolve().parent
    roots = (Path.cwd(), here, here.parent / "inverse_evaluation/source")
    path = next((root / IMAGE for root in roots if (root / IMAGE).is_file()), None)
    if path is None:
        raise FileNotFoundError(IMAGE)
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError("Expected a 512 x 512 image.")
        x = np.array(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.

    keep = torch.ones((512, 512), dtype=torch.bool)
    keep[188:288, 52:460] = False
    rng = np.random.default_rng(NOISE_SEED)
    noise = rng.standard_normal(x.shape).astype(np.float32)
    noisy = torch.from_numpy(x + NOISE_STD * noise)
    return noisy[:, keep].unsqueeze(0), keep   # [1, 3, 221344], [512, 512]


def save_rgb(path, rgb):
    pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte()
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=range(1, 5), default=2,
                        help="Parallel chains. The total number of draws is always four.")
    parser.add_argument("--output", type=Path, default=Path("samples_img_000"))
    args = parser.parse_args()
    y, keep = load_observation()
    out = args.output
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose an empty --output directory to preserve existing results.")

    model = load_model(device=args.device, offline=args.offline)
    forward = Inpainting(model.decode, keep).to(model.context.device)
    print(f"Drawing four samples in batches of {args.batch_size} on {model.context.device}.",
          flush=True)
    result = sample_posterior(
        model, forward, y, NOISE_STD, likelihood=glint_local,
        draws=4, batch_size=args.batch_size, steps=300, seed=SAMPLE_SEED,
        K=16, chunksize=1,
    )

    images = result.images[0]   # [4, 3, 512, 512]
    residual = (y.double() - forward.measure(images).double()) / NOISE_STD
    residual[result.flagged[0]] = torch.nan
    chi2 = residual.square().sum(dim=(1, 2))
    out.mkdir(parents=True, exist_ok=True)
    preview = torch.full((3, 512, 512), -1.)
    preview[:, keep] = y[0]    # observation display only
    save_rgb(out / "observation.png", preview)
    for i, rgb in enumerate(images):
        if result.flagged[0, i]:
            print(f"Sample {i+1} withheld by the model safety checker.")
            continue
        save_rgb(out / f"sample_{i+1}.png", rgb)
        print(f"Sample {i+1}   seed {result.seeds[0, i]}   chi2/N {chi2[i]/y.numel():.6f}")
    np.savez(out / "results.npz", images=images.numpy(), latents=result.latents[0].numpy(),
             seeds=result.seeds[0].numpy(), flagged=result.flagged[0].numpy(),
             observation=y.numpy(), keep=keep.numpy(), noise_std=NOISE_STD, noise_seed=NOISE_SEED,
             residual=residual.numpy(), chi2=chi2.numpy(), chi2_per=(chi2/y.numel()).numpy())


if __name__ == "__main__":
    main()
