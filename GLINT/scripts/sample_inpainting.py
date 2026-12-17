import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GLINT.src.forward import Inpainting
from GLINT.src.likelihood import glint_local
from GLINT.src.sa1b import IMAGES, KEEP, NOISE_SEED, NOISE_STD, SAMPLE_SEED, observation
from GLINT.src.sampling import load_model, sample_posterior


def load_observation():
    """Reproduce the 512 x 512 observation, including its original noise."""
    y = observation(IMAGES, 0)["y"]
    return torch.from_numpy(y[:, KEEP]).unsqueeze(0), torch.from_numpy(KEEP)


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
