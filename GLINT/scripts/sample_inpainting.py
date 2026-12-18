import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GLINT.src.forward import Inpainting
from GLINT.src.likelihood import glint_local
from GLINT.src.models import MODEL_NAMES, add_model_argument, load_model
from GLINT.src.sa1b import IMAGES, KEEP, NOISE_SEED, NOISE_STD, SAMPLE_SEED, observation
from GLINT.src.sampling import sample_posterior


def load_observation():
    """Reproduce the 512 x 512 observation, including its original noise."""
    y = observation(IMAGES, 0)["y"]
    return torch.from_numpy(y[:, KEEP]).unsqueeze(0), torch.from_numpy(KEEP)


def save_rgb(path, rgb):
    pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte()
    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_argument(parser)
    parser.add_argument("--device")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--steps", type=int, default=300, help="DDPM steps per draw (default 300).")
    parser.add_argument("--batch-size", type=int, choices=range(1, 5), default=2,
                        help="Parallel chains. The total number of draws is always four.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 2 <= args.steps <= 1000:
        parser.error("--steps must be between 2 and 1000")
    prior = MODEL_NAMES[args.model]
    y, keep = load_observation()
    out = args.output or Path("samples_img_000" if prior == "sd" else "samples_img_000_flux")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose an empty --output directory to preserve existing results.")

    model = load_model(prior, device=args.device, offline=args.offline)
    forward = Inpainting(model.decode, keep).to(model.device)
    print(f"Drawing four {prior} samples in batches of {args.batch_size} on {model.device}.",
          flush=True)
    result = sample_posterior(
        model, forward, y, NOISE_STD, likelihood=glint_local,
        draws=4, batch_size=args.batch_size, steps=args.steps, seed=SAMPLE_SEED,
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
             model=prior, steps=args.steps,
             seeds=result.seeds[0].numpy(), flagged=result.flagged[0].numpy(),
             observation=y.numpy(), keep=keep.numpy(), noise_std=NOISE_STD, noise_seed=NOISE_SEED,
             residual=residual.numpy(), chi2=chi2.numpy(), chi2_per=(chi2/y.numel()).numpy())


if __name__ == "__main__":
    main()
