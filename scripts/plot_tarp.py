"""Full-image TARP coverage for the fitted GLINT VJP sweep.

Install with python -m pip install tarp==0.1.1 deprecation tqdm
Run from the project root with python scripts/plot_tarp.py --out results/tarp_package
Uses Lemos et al. (2023) https://proceedings.mlr.press/v202/lemos23a.html.
TARP holds a full method and its temporary arrays in CPU memory.
"""
import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import tarp
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SUFFIXES = ("000", "001", "075", "150", "255", "300")
COLORS = ("#2459a8", "#d97706", "#08856c", "#9147ab", "#c44257", "#497b91")


def load_samples(folder, names, truths, shape, draws):
    """Return all draws for one method in TARP's (draw, fiducial, pixel) order."""
    samples = np.empty((draws, len(names), truths.shape[1]), dtype=np.float32)
    for i, name in enumerate(names):
        path = folder / name
        with np.load(path, allow_pickle=False) as archive:
            truth = archive["x_true"]
            if truth.shape != shape or not np.array_equal(truth.ravel(), truths[i]):
                raise ValueError(f"{path}: different ground truth")
            values = archive["samples"]
        if values.shape != (draws, *shape):
            raise ValueError(f"{path}: unexpected shape {values.shape}")
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError(f"{path}: expected finite samples on [0, 1]")
        # Match HFLT_Metrics MIRA's nearest-8-bit preprocessing of the draws.
        target = samples[:, i, :]
        np.multiply(values.reshape(draws, -1), 255, out=target)
        np.rint(target, out=target)
        target /= 255
        del values
    return samples


def evaluate(samples, truths, levels, ids, seeds):
    """Compute each original or resampled curve with the published TARP package."""
    def curve(draws, theta, seed):
        # tarp 0.1.1 passes num_alpha_bins to np.histogram. Explicit edges keep
        # every run on [0, 1] even when its observed ranks span a smaller range.
        ecp, alpha = tarp.get_tarp_coverage(
            samples=draws, theta=theta, references="random", metric="euclidean",
            num_alpha_bins=levels, norm=True, bootstrap=False, seed=int(seed),
        )
        if not np.array_equal(alpha, levels) or not np.isfinite(ecp).all():
            raise ValueError("TARP returned an unexpected credibility grid or nonfinite coverage")
        return ecp

    runs = len(seeds) - len(ids)
    mc = np.empty((runs, len(levels)))
    boot = np.empty((len(ids), len(levels)))
    for i in tqdm(range(runs), desc="TARP runs"):
        mc[i] = curve(samples, truths, seeds[i])
    # The PyPI 0.1.1 bootstrap mutates its inputs and resets the RNG each
    # iteration. Resample pairs from the original arrays with a fresh seed.
    for i, idx in enumerate(tqdm(ids, desc="TARP bootstraps")):
        boot[i] = curve(samples[:, idx, :], truths[idx], seeds[runs + i])
    return mc, boot


def draw_axes(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_axisbelow(True)
    ax.grid(color="#e5e9ee", linewidth=0.8)
    ax.plot([0, 1], [0, 1], "--", color="#253749", lw=1.5, label="Calibrated", zorder=4)
    ax.spines[["right", "top"]].set_visible(False)


def plot_curve(ax, label, color, curve):
    x, y, lo, hi = curve
    draw_axes(ax)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, y, color=color, lw=2.3)
    ax.set_title(label, color=color, weight="bold", pad=10)


def save_plot(fig, folder, name):
    path = folder / "plots" / name
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def run(data, out, runs, bootstrap, seed):
    folders = [data / f"glint_fitted_vjp_{suffix}" for suffix in SUFFIXES]
    names = sorted(p.name for p in folders[0].glob("fiducial_*.npz"))
    if len(names) < 2:
        raise ValueError(f"Need at least two fiducials in {folders[0]}")
    for folder in folders[1:]:
        if sorted(p.name for p in folder.glob("fiducial_*.npz")) != names:
            raise ValueError(f"{folder}: fiducial IDs do not match {folders[0]}")
    images = []
    for name in names:
        with np.load(folders[0] / name, allow_pickle=False) as archive:
            images.append(archive["x_true"])
            if len(images) == 1:
                draws = len(archive["samples"])
    shape = images[0].shape
    truths = np.stack(images).reshape(len(names), -1).astype(np.float32)
    if draws < 2 or not np.isfinite(truths).all() or truths.min() < 0 or truths.max() > 1:
        raise ValueError("Need at least two draws per image and finite unit-range truths")
    n = len(names)
    ids = np.random.default_rng(seed).integers(0, n, size=(bootstrap, n))
    # Reuse the same reference seeds and image selections for every method.
    seeds = np.arange(seed, seed + runs + bootstrap, dtype=np.uint32)
    # One bin for each possible rank including both endpoints.
    levels = np.linspace(0, 1, draws + 2)
    description = f"{n} images × {draws} draws  ·  {runs} random references per image"
    note = f"Shading shows pointwise 95% intervals from {bootstrap} image bootstraps."
    print(description, flush=True)
    if np.any(np.ptp(truths, axis=0) == 0):
        print("Warning: constant pixels across truths may dominate normalized distances.", flush=True)
    comparison = out / "glint_fitted_vjp_comparison"
    panels, axes = plt.subplots(2, 3, figsize=(12, 8.6), sharex=True, sharey=True)
    overlay, ax = plt.subplots(figsize=(7, 6))
    draw_axes(ax)
    for folder, suffix, color, panel in zip(folders, SUFFIXES, COLORS, axes.flat):
        print(folder.name, flush=True)
        samples = load_samples(folder, names, truths, shape, draws)
        mc, boot = evaluate(samples, truths, levels, ids, seeds)
        del samples
        mean = mc.mean(axis=0)
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        curve = (levels, mean, lo, hi)
        dest = out / folder.name
        raw = dest / "tarp"
        raw.mkdir(parents=True, exist_ok=True)
        np.savez(raw / "curves.npz", alpha=levels, ecp=mc, bootstrap_ecp=boot,
                 image_indices=ids, filenames=names, run_seeds=seeds[:runs], bootstrap_seeds=seeds[runs:])
        meta = dict(evaluator="tarp.get_tarp_coverage", tarp_version=version("tarp"),
                    fiducials=n, samples=draws, num_runs=runs, bootstrap=bootstrap, seed=seed, norm=True,
                    references="random", bins=draws + 1, sample_preprocessing="nearest 8-bit on [0,1]",
                    resampling="paired fiducials with replacement, one new TARP run per resample",
                    distance="euclidean", region="full", interval="pointwise 95% bootstrap percentile")
        (raw / "settings.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (raw / "coverage.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["credibility", "coverage", "lower_95", "upper_95"])
            writer.writerows(zip(*curve))

        label = f"VJP {suffix}"
        single, one = plt.subplots(figsize=(6, 6.5))
        plot_curve(one, f"TARP  ·  GLINT fitted {label}", color, curve)
        one.set(xlabel="Nominal credibility", ylabel="Empirical coverage")
        one.legend(frameon=False, loc="lower right")
        single.text(0.5, 0.015, description + "\n" + note, ha="center", fontsize=9)
        single.tight_layout(rect=(0, 0.075, 1, 1))
        save_plot(single, dest, "tarp.png")
        plot_curve(panel, label, color, curve)
        ax.plot(levels, mean, color=color, lw=2, label=label)

    panels.suptitle("TARP coverage  ·  GLINT fitted", fontsize=17, weight="bold")
    panels.supxlabel("Nominal credibility", y=0.065)
    panels.supylabel("Empirical coverage")
    panels.text(0.5, 0.02, description + "  ·  " + note, ha="center", fontsize=10)
    panels.subplots_adjust(left=0.074, right=0.985, bottom=0.135, top=0.89, hspace=0.27, wspace=0.12)
    save_plot(panels, comparison, "tarp.png")
    ax.set(title="TARP coverage  ·  GLINT fitted", xlabel="Nominal credibility", ylabel="Empirical coverage")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    overlay.text(0.5, 0.01, description, ha="center", fontsize=10)
    overlay.tight_layout(rect=(0, 0.04, 1, 1))
    save_plot(overlay, comparison, "tarp_overlay.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("GLINT/results"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--num-runs", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.num_runs < 1 or args.bootstrap < 2 or args.seed < 0:
        parser.error("Use at least one run, two bootstrap replicates and a nonnegative seed")
    if args.seed + args.num_runs + args.bootstrap > 2**32:
        parser.error("TARP reference seeds must fit in 32 bits")
    run(args.data, args.out, args.num_runs, args.bootstrap, args.seed)
