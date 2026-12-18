"""Draw one fitted GLINT posterior sample per SA-1B observation with cached FLUX.2."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from GLINT.scripts.sample_sa1b import COUNT, GPUS, MAX_ATTEMPTS
from GLINT.src.models import load_model
from GLINT.src.sa1b import IMAGES, KEEP, NOISE_STD, RESULTS, SAMPLE_SEED, observation

LABEL = "GLINT fitted (FLUX)"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4, help="Concurrent observations per GPU.")
    parser.add_argument("--gpus", type=int, default=GPUS)
    parser.add_argument("--steps", type=int, default=50, help="Total DDPM steps per draw (default 50).")
    parser.add_argument("--vjp-steps", type=int, help="Initial VJP steps (default half), then moment guidance.")
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--output", type=Path, help="Separate folder for samples and plots.")
    parser.add_argument("--dry-run", action="store_true", help="Check the batch plan and inputs without GPUs.")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or not 1 <= args.gpus <= COUNT:
        parser.error(f"Use a positive batch size and 1 to {COUNT} GPUs.")
    if not 2 <= args.steps <= 300:
        parser.error("--steps must be between 2 and 300 for fitted GLINT.")
    if args.vjp_steps is None:
        args.vjp_steps = args.steps // 2
    if not 0 <= args.vjp_steps <= args.steps:
        parser.error(f"--vjp-steps must be between 0 and {args.steps}.")
    name = f"steps_{args.steps:03d}_vjp_{args.vjp_steps:03d}"
    args.output = args.output or RESULTS / "flux_fitted_preview" / name
    return args


def batches(rank, args):
    indices = range(rank, COUNT, args.gpus)
    for start in range(0, len(indices), args.batch_size):
        yield list(indices[start:start + args.batch_size])


def seed(index):
    # Match the first chain of the 64-draw experiment independently of batching.
    return SAMPLE_SEED + index * MAX_ATTEMPTS


def draw_batch(model, operator, measurements, indices, args, report):
    from GLINT.src.fitted_likelihood import glint_fitted
    from GLINT.src.sampling import sample_posterior

    def progress(step, total):
        if step % 10 == 0 or step in (args.vjp_steps, total):
            phase = "VJP" if step <= args.vjp_steps else "moment"
            report(f"DDPM {step}/{total} ({phase})")

    forward, initializer, coverage = operator
    result = sample_posterior(
        model, forward, measurements, NOISE_STD, likelihood=glint_fitted,
        initializer=initializer, coverage=coverage, vjp_steps=args.vjp_steps,
        draws=1, batch_size=len(indices), steps=args.steps, seed=[seed(i) for i in indices],
        on_step=progress,
    )
    if result.flagged.any():
        raise RuntimeError("A posterior draw was withheld. No samples from this batch were saved.")
    return result.images[:, 0].numpy()


def load_batch(args, indices):
    references, samples = {}, {}
    for i in indices:
        ref = references[i] = observation(args.images, i)
        path = args.output / f"fiducial_{i:03d}.npz"
        if path.exists():
            with np.load(path) as data:
                # Older previews always ran 300 steps.
                if (str(data.get("model")) != "flux" or data.get("steps", 300) != args.steps
                        or data.get("vjp_steps") != args.vjp_steps
                        or data.get("seed") != seed(i) or not np.array_equal(data["mask"], KEEP)
                        or not np.array_equal(data["x_true"], (ref["x_true"] + 1) / 2)
                        or data["samples"].shape != (1, *ref["x_true"].shape)):
                    raise ValueError(f"Incompatible sample in {path}. Choose another --output.")
                samples[i] = data["samples"][0] * 2 - 1
    return references, samples


def plot_batch(output, references, samples, filename, *, grids=True):
    import matplotlib
    matplotlib.use("Agg")
    from glint_vs_nsps.plots import plot_grid, plot_overview

    previews = {}
    for i, ref in references.items():
        sample = samples[i]
        name = f"i{i:03d}"
        previews[name] = {"Truth": ref["x_true"], "Observation": ref["y"], LABEL: sample}
        if grids:
            ref.update(mask=KEEP, config=json.dumps({"sigma": NOISE_STD}))
            plot_grid(name, ref, {LABEL: {0: sample}}, output, n_samples=1)
    # plot_overview always writes plots/overview.png. Render privately so
    # concurrent GPUs never overwrite each other or expose a partial PNG.
    target = output / "plots" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        path = plot_overview(previews, {LABEL: KEEP.shape[0]}, staging)
        return path.replace(target)


def worker(rank, args):
    import torch
    from GLINT.src.forward import fitted_inpainting

    torch.cuda.set_device(rank)
    model = None
    for number, indices in enumerate(batches(rank, args), 1):
        def report(message):
            print(f"[GPU {rank} | batch {number}] {message}", flush=True)

        references, samples = load_batch(args, indices)
        pending = [i for i in indices if i not in samples]
        if pending:
            if model is None:
                report("Loading cached FLUX.2 Klein Base 4B")
                model = load_model("flux", device=f"cuda:{rank}", offline=True)
                operator = fitted_inpainting(model, torch.from_numpy(KEEP).to(model.device))
            report("Sampling " + ", ".join(f"i{i:03d}" for i in pending))
            y = np.stack([references[i]["y"][:, KEEP] for i in pending])
            draws = draw_batch(model, operator, y, pending, args, report)
            for i, sample in zip(pending, draws, strict=True):
                samples[i] = sample
                with (args.output / f"fiducial_{i:03d}.npz").open("xb") as handle:
                    np.savez(handle, x_true=(references[i]["x_true"] + 1) / 2, samples=(sample[None] + 1) / 2,
                             mask=KEEP, model="flux", seed=seed(i), steps=args.steps, vjp_steps=args.vjp_steps)
        filename = f"batches/gpu_{rank}_batch_{number:02d}.png"
        path = plot_batch(args.output, references, samples, filename)
        report(f"Saved {path}")


def main():
    args = parse_args()
    print(f"FLUX.2 fitted GLINT | {COUNT} observations x 1 draw | {args.steps} DDPM steps "
          f"({args.vjp_steps} VJP, {args.steps - args.vjp_steps} moment)"
          f"\nOutput: {args.output}", flush=True)
    for rank in range(args.gpus):
        for number, indices in enumerate(batches(rank, args), 1):
            print(f"GPU {rank} batch {number}:", *(f"i{i:03d}" for i in indices), flush=True)
            if args.dry_run:
                load_batch(args, indices)
    if args.dry_run:
        return

    import torch
    if torch.cuda.device_count() < args.gpus:
        raise SystemExit(f"Requested {args.gpus} GPUs, found {torch.cuda.device_count()}.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.gpus)
    references, samples = load_batch(args, range(COUNT))
    print("Complete:", plot_batch(args.output, references, samples, "overview.png", grids=False), flush=True)


if __name__ == "__main__":
    main()
