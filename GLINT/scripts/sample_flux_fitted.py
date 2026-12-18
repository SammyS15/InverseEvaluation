"""Sample GLINT posteriors with cached FLUX.2 and plot the draws on each GPU."""
import argparse
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from GLINT.scripts.sample_sa1b import COUNT, GPUS, MAX_ATTEMPTS, PROBES
from GLINT.src.models import load_model
from GLINT.src.sa1b import IMAGES, KEEP, NOISE_STD, RESULTS, SAMPLE_SEED, observation

METHODS = ("glint_fitted", "glint_quadratic", "glint_local", "glint", "glint_vjp")
PROBE_METHODS = ("glint_local", "glint", "glint_vjp")
PAGE_SIZE = 5


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*METHODS, "fitted_likelihood"), default="glint_fitted")
    parser.add_argument("--samples", "--draws", type=int, default=1, help="Draws per observation (default 1).")
    parser.add_argument("--batch-size", type=int, default=4, help="Maximum concurrent chains per GPU.")
    parser.add_argument("--gpus", type=int, default=GPUS)
    parser.add_argument("--steps", type=int, default=50, help="Total DDPM steps per draw (default 50).")
    parser.add_argument("--vjp-steps", type=int, help="Fitted only. Initial VJP steps (default half), then moments.")
    parser.add_argument("--probes", type=int, default=PROBES, help="Nodes for glint, glint_local and glint_vjp.")
    parser.add_argument("--chunksize", type=int, default=1, help="Nodes evaluated together per chain.")
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--output", type=Path, help="Separate folder for samples and plots.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Check the batch plan and inputs without GPUs.")
    mode.add_argument("--plots-only", action="store_true", help="Rebuild plots from saved draws without GPUs.")
    args = parser.parse_args(argv)
    if args.method == "fitted_likelihood":
        args.method = "glint_fitted"
    if min(args.samples, args.batch_size, args.probes, args.chunksize) < 1 or not 1 <= args.gpus <= COUNT:
        parser.error(f"Use positive counts and 1 to {COUNT} GPUs.")
    limit = 300 if args.method == "glint_fitted" else 1000
    if not 2 <= args.steps <= limit:
        parser.error(f"--steps must be between 2 and {limit} for {args.method}.")
    name = f"steps_{args.steps:03d}"
    if args.method == "glint_fitted":
        if args.vjp_steps is None:
            args.vjp_steps = args.steps // 2
        if not 0 <= args.vjp_steps <= args.steps:
            parser.error(f"--vjp-steps must be between 0 and {args.steps}.")
        name += f"_vjp_{args.vjp_steps:03d}"
    elif args.vjp_steps is not None:
        parser.error("--vjp-steps only applies to glint_fitted.")
    if args.method in PROBE_METHODS:
        name += f"_probes_{args.probes}"
    # Preserve the existing one-draw fitted preview directory.
    if args.method == "glint_fitted" and args.samples == 1:
        default = RESULTS / "flux_fitted_preview" / name
    else:
        default = RESULTS / "flux" / args.method / f"{name}_samples_{args.samples}"
    args.output = args.output or default
    variant = args.method.removeprefix("glint_").replace("vjp", "VJP") if args.method != "glint" else ""
    args.label = f"GLINT {variant}".strip() + " (FLUX)"
    return args


def batches(rank, args):
    """Round-robin over observations before taking another draw of the same one."""
    indices = range(rank, COUNT, args.gpus)
    chains = ((i, draw) for draw in range(args.samples) for i in indices)
    while batch := list(islice(chains, args.batch_size)):
        yield batch


def seed(index, draw=0):
    # Preserve the existing SA-1B seeds, allocating another block after 128 draws.
    block, offset = divmod(draw, MAX_ATTEMPTS)
    return SAMPLE_SEED + (block * COUNT + index) * MAX_ATTEMPTS + offset


def setup(model, args):
    import torch
    from GLINT.src.fitted_likelihood import glint_fitted
    from GLINT.src.forward import Inpainting, fitted_inpainting, quadratic_inpainting
    from GLINT.src.likelihood import glint, glint_local, glint_vjp
    from GLINT.src.quadratic_likelihood import glint_quadratic

    keep = torch.from_numpy(KEEP).to(model.device)
    if args.method == "glint_fitted":
        forward, initializer, coverage = fitted_inpainting(model, keep)
        return forward, dict(likelihood=glint_fitted, initializer=initializer, coverage=coverage,
                             vjp_steps=args.vjp_steps)
    if args.method == "glint_quadratic":
        forward, initializer, coverage = quadratic_inpainting(model, keep)
        return forward, dict(likelihood=glint_quadratic, initializer=initializer, coverage=coverage)
    likelihood = {"glint": glint, "glint_local": glint_local, "glint_vjp": glint_vjp}[args.method]
    return Inpainting(model.decode, keep), dict(likelihood=likelihood, K=args.probes, chunksize=args.chunksize)


def draw_batch(model, operator, jobs, pending, args, report):
    from GLINT.src.sampling import sample_posterior

    def progress(step, total):
        if step % 10 == 0 or step in (args.vjp_steps, total):
            phase = ""
            if args.method == "glint_fitted":
                phase = " (VJP)" if step <= args.vjp_steps else " (moment)"
            report(f"DDPM {step}/{total}{phase}")

    forward, options = operator
    y = np.stack([jobs[i].ref["y"][:, KEEP] for i, _ in pending])
    sigma = NOISE_STD
    if args.method == "glint_quadratic":
        # Quadratic fits use unit RGB, including the measurement standard deviation.
        y, sigma = (y + 1) / 2, sigma / 2
    result = sample_posterior(
        model, forward, y, sigma, draws=1, batch_size=len(pending), steps=args.steps,
        seed=[seed(i, draw) for i, draw in pending], on_step=progress, **options,
    )
    if result.flagged.any():
        raise RuntimeError("A posterior draw was withheld. No samples from this batch were saved.")
    return result.images[:, 0].numpy()


def save_archive(path, **arrays):
    """Publish only complete files, even if the job ends during a write."""
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        np.savez(tmp, **arrays)
        tmp.replace(path)


class Posterior:
    """Checkpoint a prefix of draws on disk, then publish one archive per observation."""

    def __init__(self, args, i):
        self.index = i
        self.ref = observation(args.images, i)
        self.path = args.output / f"fiducial_{i:03d}.npz"
        self.state = args.output / f".progress_{i:03d}.npz"
        self.buffer = args.output / f".samples_{i:03d}.npy"
        self.shape = (args.samples, *self.ref["x_true"].shape)
        self.metadata = dict(model="flux", method=args.method, steps=args.steps, seed=seed(i),
                             draws=args.samples, mask=KEEP, x_true=(self.ref["x_true"] + 1) / 2)
        if args.method == "glint_fitted":
            self.metadata["vjp_steps"] = args.vjp_steps
        if args.method in PROBE_METHODS:
            self.metadata["probes"] = args.probes
        self.count = 0
        self.data = None
        path = self.path if self.path.exists() else self.state
        if not path.exists():
            return
        with np.load(path) as saved:
            legacy = dict(method="glint_fitted", steps=300, draws=1)
            if any(not np.array_equal(saved.get(k, legacy.get(k)), v) for k, v in self.metadata.items()):
                raise ValueError(f"Incompatible sample in {path}. Choose another --output.")
            if path == self.path:
                self.count = args.samples
            else:
                self.count = int(saved["count"])
                self.data = np.load(self.buffer, mmap_mode="r+")
                if self.data.shape != self.shape or not 0 < self.count < args.samples:
                    raise ValueError(f"Invalid progress in {path}.")

    def append(self, draw, image):
        if draw != self.count:
            raise ValueError(f"Expected draw {self.count} for {self.path}.")
        if self.data is None:
            self.data = np.lib.format.open_memmap(self.buffer, mode="w+", dtype=np.float32, shape=self.shape)
        self.data[draw] = (image + 1) / 2
        self.count += 1

    def checkpoint(self):
        self.data.flush()
        if self.count < self.shape[0]:
            save_archive(self.state, count=self.count, **self.metadata)
            return
        save_archive(self.path, samples=self.data, **self.metadata)
        self.state.unlink(missing_ok=True)
        self.data = None
        self.buffer.unlink()

    def images(self, start, end):
        """Read the requested draw range in signed RGB for the plotting functions."""
        if end > self.count:
            raise ValueError(f"Missing draw {end} for {self.path}.")
        if self.data is None:
            with np.load(self.path) as saved:
                self.data = saved["samples"]
            if self.data.shape != self.shape:
                raise ValueError(f"Unexpected sample shape in {self.path}.")
        return self.data[start:end] * 2 - 1


def plot_batch(args, jobs, batch, rank, number):
    from glint_vs_nsps.plots import plot_grid, plot_overview, plot_sample_comparison

    resolutions = {args.label: KEEP.shape[0]}
    # Limit the size of each figure independently of the requested sample count.
    for start in range(0, len(batch), COUNT):
        previews = {}
        for i, draw in batch[start:start + COUNT]:
            job = jobs[i]
            name = f"i{i:03d}" if args.samples == 1 else f"i{i:03d}\n#{draw + 1}"
            previews[name] = {"Truth": job.ref["x_true"], "Observation": job.ref["y"],
                              args.label: job.images(draw, draw + 1)[0]}
        part = "" if len(batch) <= COUNT else f"_part_{start // COUNT + 1}"
        filename = f"batches/gpu_{rank}_batch_{number:02d}{part}.png"
        path = plot_overview(previews, resolutions, args.output, filename=filename,
                             title=f"FLUX.2   /   GPU {rank}   /   Batch {number}")
        print(f"Saved {path}", flush=True)

    for i, draw in batch:
        end = draw + 1
        if end % PAGE_SIZE and end != args.samples:
            continue
        start = draw // PAGE_SIZE * PAGE_SIZE
        job = jobs[i]
        name = f"i{i:03d}"
        if args.samples > PAGE_SIZE:
            name += f"_draws_{start + 1:03d}-{end:03d}"
        samples = {args.label: dict(enumerate(job.images(start, end)))}
        ref = dict(job.ref, mask=KEEP, config=json.dumps({"sigma": NOISE_STD}))
        plot_grid(name, ref, samples, args.output, end - start, first_draw=start + 1)
        plot_sample_comparison(samples, resolutions, name, args.output, end - start, first_draw=start + 1)


def worker(rank, args):
    import matplotlib
    matplotlib.use("Agg")

    jobs = {i: Posterior(args, i) for i in range(rank, COUNT, args.gpus)}
    model = None
    for number, batch in enumerate(batches(rank, args), 1):
        def report(message):
            print(f"[GPU {rank} | batch {number}] {message}", flush=True)

        pending = [(i, draw) for i, draw in batch if draw >= jobs[i].count]
        if pending:
            if args.plots_only:
                raise ValueError(f"Missing samples for {jobs[pending[0][0]].path}.")
            if model is None:
                import torch
                torch.cuda.set_device(rank)
                report("Loading cached FLUX.2 Klein Base 4B")
                model = load_model("flux", device=f"cuda:{rank}", offline=True)
                operator = setup(model, args)
            report("Sampling " + ", ".join(f"i{i:03d} #{d+1}" for i, d in pending))
            draws = draw_batch(model, operator, jobs, pending, args, report)
            for (i, draw), sample in zip(pending, draws, strict=True):
                jobs[i].append(draw, sample)
            for i in {i for i, _ in pending}:
                jobs[i].checkpoint()
        plot_batch(args, jobs, batch, rank, number)


def overview(args):
    import matplotlib
    matplotlib.use("Agg")
    from glint_vs_nsps.plots import plot_overview

    previews = {}
    for i in range(COUNT):
        job = Posterior(args, i)
        previews[f"i{i:03d}"] = {"Truth": job.ref["x_true"], "Observation": job.ref["y"],
                                 args.label: job.images(0, 1)[0]}
    return plot_overview(previews, {args.label: KEEP.shape[0]}, args.output)


def main():
    args = parse_args()
    split = ""
    if args.method == "glint_fitted":
        split = f" ({args.vjp_steps} VJP, {args.steps - args.vjp_steps} moment)"
    print(f"{args.label} | {COUNT} observations x {args.samples} draws = {COUNT * args.samples} samples"
          f" | {args.steps} DDPM steps{split}\nOutput: {args.output}", flush=True)
    for rank in range(args.gpus):
        indices = range(rank, COUNT, args.gpus)
        total = len(indices) * args.samples
        print(f"GPU {rank}: {total} samples in {(total + args.batch_size - 1) // args.batch_size} batches |",
              *(f"i{i:03d}" for i in indices), flush=True)
        if args.dry_run or args.plots_only:
            for i in indices:
                job = Posterior(args, i)
                if args.plots_only and job.count != args.samples:
                    raise SystemExit(f"Missing draws for {job.path} ({job.count}/{args.samples} saved).")
    if args.dry_run:
        return
    if args.plots_only:
        for rank in range(args.gpus):
            worker(rank, args)
    else:
        import torch
        if torch.cuda.device_count() < args.gpus:
            raise SystemExit(f"Requested {args.gpus} GPUs, found {torch.cuda.device_count()}.")
        args.output.mkdir(parents=True, exist_ok=True)
        torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.gpus)
    print("Complete:", overview(args), flush=True)


if __name__ == "__main__":
    main()
