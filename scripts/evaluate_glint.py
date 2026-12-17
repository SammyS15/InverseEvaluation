"""Score the SA-1B GLINT archives with HFLT_Metrics and render the project plots.

Run scripts/evaluate_glint.py with HFLT_Metrics/src on PYTHONPATH and
mira-score installed, or put evaluate_glint.pyz in the checkout root and run
python evaluate_glint.pyz. The default input is GLINT/results/glint_quadratic.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from GLINT.src.sa1b import IMAGES, KEEP, NOISE_STD, RESULTS, observation
from GLINT.scripts.sample_sa1b import COUNT, DRAWS
from glint_vs_nsps import plot_grids, plot_metrics, plot_samples
from glint_vs_nsps.metrics import COLUMNS


def prepare_plots(folder, data, shown):
    """Adapt only the displayed draws to the plotting package's signed format."""
    for i in range(COUNT):
        path = folder / f"fiducial_{i:03d}.npz"
        truth = observation(IMAGES, i)
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["mask"], KEEP):
                raise ValueError(f"{path}: mask differs from the SA-1B sampler")
            if not np.array_equal(saved["x_true"], (truth["x_true"] + 1) / 2):
                raise ValueError(f"{path}: ground truth differs from img_{i:03d}.png")
            samples = saved["samples"]
            if samples.shape != (DRAWS, *truth["x_true"].shape):
                raise ValueError(f"{path}: unexpected sample shape {samples.shape}")
            target = data / f"i{i:03d}"
            target.mkdir()
            np.savez(target / "truth.npz", **truth, mask=KEEP, config=json.dumps({"sigma": NOISE_STD}))
            np.savez(target / "posterior.npz", x=samples[:shown] * 2 - 1)
            del samples


def score(folder, out, name, runs, bootstrap):
    from hflt_metrics import mira, psnr

    calibration = mira.run(folder, out / "mira", data_range="unit", num_runs=runs, bootstrap=bootstrap)
    print(json.dumps(calibration, indent=2), flush=True)
    delta = (calibration["mira"] - calibration["calibrated"]) / calibration["calibrated_std"]
    print(f'MIRA {calibration["mira"]:.4f} vs calibrated 2/3 ({delta:+.2f} calibrated SDs)', flush=True)
    quality = psnr.run(folder, out / "psnr", data_range="unit")
    row = dict.fromkeys(COLUMNS)
    row.update(method=name, fiducials=calibration["fiducials"], samples=calibration["samples"],
               psnr_obs=quality["psnr_obs"], posterior_mean=quality["posterior_mean"],
               mira=calibration["mira"], mira_calibrated_std=calibration["calibrated_std"],
               mira_std=calibration["std_over_fiducials" if bootstrap else "std_over_runs"])
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    (out / "summary.json").write_text(json.dumps([row], indent=2) + "\n")
    plot_metrics(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RESULTS / "glint_quadratic")
    parser.add_argument("--out", type=Path, help="Defaults to results/<input directory name>")
    parser.add_argument("--show-draws", type=int, default=10, help="Draws in plots only")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--only", choices=["plots", "metrics"])
    args = parser.parse_args()
    if not 1 <= args.show_draws <= DRAWS or args.runs < 2 or args.bootstrap < 0 or args.bootstrap == 1:
        parser.error(f"Use 1–{DRAWS} displayed draws, at least 2 runs and either 0 or at least 2 bootstraps")
    expected = {f"fiducial_{i:03d}.npz" for i in range(COUNT)}
    found = {p.name for p in args.data.glob("*.npz")}
    if expected != found:
        parser.error(f"{args.data}: missing {sorted(expected - found)}, extra {sorted(found - expected)}")
    out = args.out or ROOT / "results" / args.data.name
    name = args.data.name.replace("glint_", "GLINT ")
    with TemporaryDirectory(prefix="glint-plots-") as tmp:
        data = Path(tmp)
        prepare_plots(args.data, data, args.show_draws)
        print(f"Verified all {COUNT} truths, masks and {DRAWS} draws per image.", flush=True)
        if args.only != "plots":
            score(args.data, out, name, args.runs, args.bootstrap)
        if args.only != "metrics":
            methods = {name: data}
            plot_samples(methods, out, data, n_samples=args.show_draws)
            plot_grids(methods, out, data, n_samples=args.show_draws)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
