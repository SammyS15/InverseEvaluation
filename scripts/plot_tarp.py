"""Full-image TARP coverage for the fitted GLINT VJP sweep.

Run from the project root: python scripts/plot_tarp.py
Uses the Euclidean random-reference test of Lemos et al. (2023),
https://proceedings.mlr.press/v202/lemos23a.html. No model or GPU is needed.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SUFFIXES = ("000", "001", "075", "150", "255", "300")
COLORS = ("#2459a8", "#d97706", "#08856c", "#9147ab", "#c44257", "#497b91")


def normalizers(truths, bootstrap_ids):
    """Row zero uses all truths. Subsequent rows refit the ranges on resampled images."""
    low = np.empty((len(bootstrap_ids) + 1, truths.shape[1]), dtype=np.float32)
    span = np.empty_like(low)
    for i in range(len(low)):
        x = truths if i == 0 else truths[np.unique(bootstrap_ids[i - 1])]
        low[i] = x.min(axis=0)
        span[i] = x.max(axis=0) - low[i] + 1e-8
    return low, span


def ranks(samples, truth, low, span, rows, rng, block=16384):
    """Count draws closer than the truth to each independent uniform reference.

    For normalized draw s, truth t and reference r, compare
    ||s-r||² - ||t-r||² = ||s-t||² + 2 (s-t)·(t-r).
    Accumulate over pixel blocks without a references x draws x pixels tensor.
    """
    diff = np.zeros((len(samples), len(rows)), dtype=np.float64)
    for start in range(0, truth.size, block):
        pixels = slice(start, start + block)
        t = truth[pixels].astype(np.float64)
        delta = samples[:, pixels].astype(np.float64) - t
        inv = 1.0 / span[rows, pixels].astype(np.float64)
        refs = rng.random(inv.shape)
        centered = (t - low[rows, pixels]) * inv - refs
        diff += (delta * delta) @ (inv * inv).T
        diff += 2 * (delta @ (centered * inv).T)
    return (diff < 0).sum(axis=0)


def coverage(rank, draws):
    # A truth among S exchangeable draws has S+1 equally likely rank positions.
    edges = np.arange(draws + 2)
    return (rank[:, :, None] < edges).mean(axis=1)


def evaluate(folder, names, truths, shape, low, span, ids, runs, seed, expected_draws):
    n = len(names)
    mc = np.empty((runs, n), dtype=np.int32)
    boot = np.empty_like(ids)
    for i, name in enumerate(names):
        path = folder / name
        print(f"  {i+1}/{n}  {name}", flush=True)
        with np.load(path, allow_pickle=False) as archive:
            truth = archive["x_true"]
            if truth.shape != shape or not np.array_equal(truth.ravel(), truths[i]):
                raise ValueError(f"{path}: different ground truth")
            samples = archive["samples"]
        if samples.shape != (expected_draws, *shape):
            raise ValueError(f"{path}: unexpected shape {samples.shape}")
        if not np.isfinite(samples).all() or samples.min() < 0 or samples.max() > 1:
            raise ValueError(f"{path}: expected finite samples on [0, 1]")
        # Match HFLT_Metrics MIRA's nearest-8-bit preprocessing of the draws.
        samples = samples.reshape(len(samples), -1).astype(np.float32, copy=False)
        samples *= 255
        np.rint(samples, out=samples)
        samples /= 255
        # Each resampled occurrence gets a new reference, even for duplicate IDs.
        b, j = np.nonzero(ids == i)
        rows = np.concatenate((np.zeros(runs, dtype=int), b + 1))
        rng = np.random.default_rng([seed, i, 1])
        rank = ranks(samples, truths[i], low, span, rows, rng)
        mc[:, i], boot[b, j] = rank[:runs], rank[runs:]
        del samples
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
    low, span = normalizers(truths, ids)
    levels = np.linspace(0, 1, draws + 2)
    description = f"{n} images × {draws} draws  ·  {runs} random references per image"
    note = f"Shading shows pointwise 95% intervals from {bootstrap} image bootstraps."
    print(description, flush=True)
    if np.any(span <= 1e-8):
        print("Warning: some pixels have zero range across truths in at least one resample.", flush=True)
    comparison = out / "glint_fitted_vjp_comparison"
    panels, axes = plt.subplots(2, 3, figsize=(12, 8.6), sharex=True, sharey=True)
    overlay, ax = plt.subplots(figsize=(7, 6))
    draw_axes(ax)
    for folder, suffix, color, panel in zip(folders, SUFFIXES, COLORS, axes.flat):
        print(folder.name, flush=True)
        mc, boot = evaluate(folder, names, truths, shape, low, span, ids, runs, seed, draws)
        mean = coverage(mc, draws).mean(axis=0)
        lo, hi = np.quantile(coverage(boot, draws), [0.025, 0.975], axis=0)
        curve = (levels, mean, lo, hi)
        dest = out / folder.name
        raw = dest / "tarp"
        raw.mkdir(parents=True, exist_ok=True)
        np.savez(raw / "ranks.npz", ranks=mc, bootstrap_ranks=boot, image_indices=ids, filenames=names)
        meta = dict(fiducials=n, samples=draws, num_runs=runs, bootstrap=bootstrap, seed=seed, norm=True,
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
    run(args.data, args.out, args.num_runs, args.bootstrap, args.seed)
