import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GLINT.src.models import MODEL_NAMES, add_model_argument, load_model
from GLINT.src.sa1b import IMAGES, KEEP, NOISE_STD, RESULTS, SAMPLE_SEED, observation


GPUS = 4
COUNT = 16
DRAWS = 64
MAX_ATTEMPTS = 2 * DRAWS  # Reserve disjoint seeds for any withheld draws.
STEPS = 300
PROBES = 16
METHODS = ("glint_local", "glint_quadratic", "glint_fitted")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_argument(parser)
    parser.add_argument("--method", choices=(*METHODS, "fitted_likelihood"), default="glint_local",
                        help="Posterior sampler (default glint_local). fitted_likelihood selects glint_fitted.")
    parser.add_argument("--vjp-steps", type=int, metavar="N",
                        help="Use VJP for the first N of 300 fitted steps, then moment guidance "
                             "(default 210). Explicit N selects a separate results folder.")
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Maximum total parallel chains per GPU (default 2).")
    parser.add_argument("--observations-per-gpu", type=int, choices=range(1, COUNT // GPUS + 1),
                        default=1, help="Observations sharing each GPU batch (default 1).")
    parser.add_argument("--chunksize", type=int, default=1, choices=range(1, PROBES + 1),
                        help="Probes evaluated together per chain for glint_local only (default 1).")
    parser.add_argument("--images", type=Path, default=IMAGES, help="Input directory with img_NNN.png.")
    parser.add_argument("--output", type=Path,
                        help="HFLT_Metrics folder (default GLINT/results/<method> with a _flux suffix "
                             "for FLUX). With --vjp-steps, the parent folder for the sweep.")
    parser.add_argument("--offline", action="store_true", help="Use cached model weights only.")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and assignments without GPUs or writes.")
    args = parser.parse_args()
    args.model = MODEL_NAMES[args.model]
    suffix = "" if args.model == "sd" else "_flux"
    if args.method == "fitted_likelihood":
        args.method = "glint_fitted"
    if args.vjp_steps is not None:
        if args.method != "glint_fitted":
            parser.error("--vjp-steps requires --method glint_fitted or fitted_likelihood")
        if not 0 <= args.vjp_steps <= STEPS:
            parser.error(f"--vjp-steps must be between 0 and {STEPS}")
        args.output = (args.output or RESULTS) / f"glint_fitted_vjp_{args.vjp_steps:03d}{suffix}"
    else:
        name = args.method + suffix
        args.output = args.output or RESULTS / name
        output = args.output.resolve()
        if output.parent == RESULTS.resolve() and output.name != name and (
                output.name.removesuffix("_flux") in METHODS or output.name.startswith("glint_fitted_vjp_")):
            parser.error(f"Choose a separate output directory from {output.name}.")
    if args.batch_size < args.observations_per_gpu:
        parser.error("--batch-size must allow at least one chain per concurrent observation")
    return args


class Posterior:
    """Accumulate draws in RAM and write one complete HFLT_Metrics fiducial."""

    def __init__(self, folder, index, truth, model="sd"):
        self.path = folder / f"fiducial_{index:03d}.npz"
        self.model = model
        self.y = truth["y"][:, KEEP]
        self.x_true = (truth["x_true"] + 1) / 2
        self.seed = SAMPLE_SEED + index * MAX_ATTEMPTS
        self.attempts = self.count = 0
        self.samples = None
        if self.path.exists():
            with np.load(self.path) as saved:
                # Archives created before the choice of prior always used SD 1.5.
                if str(saved.get("model", "sd")) != self.model:
                    raise ValueError(f"Different model in {self.path}. Choose another --output.")
                if (not np.array_equal(saved["x_true"], self.x_true)
                        or not np.array_equal(saved["mask"], KEEP)
                        or saved["samples"].shape != (DRAWS, *self.x_true.shape)):
                    raise ValueError(f"Incompatible fiducial: {self.path}")
            self.count = DRAWS

    def append(self, images, flags):
        if self.samples is None:
            self.samples = np.empty((DRAWS, *self.x_true.shape), dtype=np.float32)
        accepted = images[~flags]
        self.samples[self.count:self.count + len(accepted)] = (accepted + 1) / 2
        self.count += len(accepted)
        self.attempts += len(flags)
        if self.count == DRAWS:
            with self.path.open("xb") as output:
                np.savez(output, x_true=self.x_true, samples=self.samples, mask=KEEP, model=self.model)
            self.samples = None


def run_batches(jobs, batch_size, observations_per_gpu, draw, report=print):
    """Round-robin within a batch, filling spare slots as observations finish."""
    while True:
        active = [job for job in jobs if job.count < DRAWS][:observations_per_gpu]
        if not active:
            return
        for job in active:
            if job.attempts >= MAX_ATTEMPTS:
                raise RuntimeError(f"Too many withheld samples for {job.path}")
        sizes = [0] * len(active)
        for _ in range(batch_size):
            available = [i for i, job in enumerate(active)
                         if job.count + sizes[i] < DRAWS and job.attempts + sizes[i] < MAX_ATTEMPTS]
            if not available:
                break
            i = min(available, key=lambda i: (sizes[i], active[i].count))
            sizes[i] += 1
        seeds = [job.seed + job.attempts + j for job, size in zip(active, sizes) for j in range(size)]
        y = np.stack([job.y for job, size in zip(active, sizes) for _ in range(size)])
        report("Starting " + ", ".join(f"{job.path.stem} x {size}" for job, size in zip(active, sizes) if size))
        images, flags = draw(y, seeds)
        start = 0
        for job, size in zip(active, sizes):
            if size:
                job.append(images[start:start + size], flags[start:start + size])
                start += size
        report(" | ".join(f"{job.path.stem} {job.count}/{DRAWS} accepted, "
                          f"{job.attempts - job.count} withheld" + (" (saved)" if job.count == DRAWS else "")
                          for job in active))


def worker(rank, args, counts):
    import torch
    from GLINT.src.fitted_likelihood import glint_fitted
    from GLINT.src.forward import Inpainting, fitted_inpainting, quadratic_inpainting
    from GLINT.src.likelihood import glint_local
    from GLINT.src.quadratic_likelihood import glint_quadratic
    from GLINT.src.sampling import sample_posterior

    torch.cuda.set_device(rank)
    jobs = [Posterior(args.output, i, observation(args.images, i), args.model)
            for i in range(rank, COUNT, GPUS)]

    def report(message):
        # Share only accepted counts and serialize whole lines across workers.
        with counts.get_lock():
            counts[rank] = sum(job.count for job in jobs)
            done = sum(counts)
            total = COUNT * DRAWS
            print(f"[GPU {rank} | {done}/{total} overall ({done / total:.1%})] {message}", flush=True)

    if all(job.count == DRAWS for job in jobs):
        report("All observations already complete.")
        return
    report(f"Loading {args.model}")
    model = load_model(args.model, device=f"cuda:{rank}", offline=args.offline)
    keep = torch.from_numpy(KEEP).to(model.device)
    quadratic = args.method == "glint_quadratic"
    if quadratic:
        forward, initializer, coverage = quadratic_inpainting(model, keep)
        options = dict(likelihood=glint_quadratic, initializer=initializer, coverage=coverage)
    elif args.method == "glint_fitted":
        forward, initializer, coverage = fitted_inpainting(model, keep)
        options = dict(likelihood=glint_fitted, initializer=initializer, coverage=coverage,
                       vjp_steps=args.vjp_steps)
    else:
        forward = Inpainting(model.decode, keep)
        options = dict(likelihood=glint_local, K=PROBES, chunksize=args.chunksize)

    def draw(y, seeds):
        started = time.monotonic()

        def on_step(step, total):
            if step % 50 == 0 or step == total:
                elapsed = time.monotonic() - started
                remaining = elapsed * (total - step) / step
                report(f"DDPM {step}/{total} | {elapsed:.0f}s elapsed | ~{remaining:.0f}s left in denoising")

        # The quadratic reference fits RGB in unit coordinates, without clipping noise.
        if quadratic:
            y = 0.5 * y + 0.5
        result = sample_posterior(
            model, forward, y, NOISE_STD / 2 if quadratic else NOISE_STD, draws=1,
            batch_size=args.batch_size, steps=STEPS, seed=seeds, on_step=on_step, **options,
        )
        return result.images[:, 0].numpy(), result.flagged[:, 0].numpy()

    run_batches(jobs, args.batch_size, args.observations_per_gpu, draw, report)


def main():
    args = parse_args()
    if args.vjp_steps is not None:
        print(f"Guidance: {args.vjp_steps} VJP steps followed by {STEPS - args.vjp_steps} moment steps.",
              flush=True)
    print(f"{args.method} ({args.model}): {COUNT} observations x {DRAWS} samples = {COUNT * DRAWS} at 512x512. "
          f"Per GPU: {args.batch_size} chains, {args.observations_per_gpu} observations. "
          f"Output: {args.output}", flush=True)
    for rank in range(GPUS):
        indices = range(rank, COUNT, GPUS)
        print(f"GPU {rank}:", *(f"i{i:03d}" for i in indices), flush=True)
        if args.dry_run:
            for index in indices:
                Posterior(args.output, index, observation(args.images, index), args.model)
    if args.dry_run:
        return

    import torch
    if torch.cuda.device_count() < GPUS:
        raise SystemExit(f"Expected {GPUS} visible CUDA GPUs, found {torch.cuda.device_count()}.")
    args.output.mkdir(parents=True, exist_ok=True)
    counts = torch.multiprocessing.get_context("spawn").Array("i", GPUS)
    torch.multiprocessing.spawn(worker, args=(args, counts), nprocs=GPUS)
    print(f"Complete. {sum(counts)} accepted samples across {COUNT} fiducials in {args.output}", flush=True)


if __name__ == "__main__":
    main()
