"""Score the SA-1B GLINT archives with HFLT_Metrics and render the project plots.

Use --compare to render NSPS, GLINT quadratic and GLINT fitted from saved results.
For a single method, the default input is GLINT/results/glint_quadratic.
Only computing new scores requires HFLT_Metrics and mira-score.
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
from glint_vs_nsps.data import DATA, OUT, load_truth, posterior_paths
from glint_vs_nsps.metrics import COLUMNS
from glint_vs_nsps.plots import plot_grid, plot_overview, plot_sample_comparison, samples_by_index

RESOLUTIONS = {"NSPS": 256, "GLINT quadratic": 512, "GLINT fitted": 512}


def glint_draws(path, truth, shown, *, require_full=True):
    with np.load(path, allow_pickle=False) as saved:
        if not np.array_equal(saved["mask"], KEEP):
            raise ValueError(f"{path}: mask differs from the SA-1B sampler")
        if not np.array_equal(saved["x_true"], (truth["x_true"] + 1) / 2):
            raise ValueError(f"{path}: ground truth differs from the SA-1B sampler")
        samples = saved["samples"]
        if samples.ndim != 4 or samples.shape[1:] != truth["x_true"].shape or (require_full and len(samples) != DRAWS):
            raise ValueError(f"{path}: unexpected sample shape {samples.shape}")
        return samples[:shown] * 2 - 1


def prepare_plots(folder, data, shown):
    """Adapt only the displayed draws to the plotting package's signed format."""
    for i in range(COUNT):
        path = folder / f"fiducial_{i:03d}.npz"
        truth = observation(IMAGES, i)
        target = data / f"i{i:03d}"
        target.mkdir()
        np.savez(target / "truth.npz", **truth, mask=KEEP, config=json.dumps({"sigma": NOISE_STD}))
        np.savez(target / "posterior.npz", x=glint_draws(path, truth, shown))


def save_metrics(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    fields = [*COLUMNS, "resolution"] if "resolution" in rows[0] else COLUMNS
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    plot_metrics(out)


def metric_row(name, calibration, quality):
    row = dict.fromkeys(COLUMNS)
    row.update(method=name, fiducials=calibration["fiducials"], samples=calibration["samples"],
               psnr_obs=quality["psnr_obs"], posterior_mean=quality["posterior_mean"],
               mira=calibration["mira"], mira_calibrated_std=calibration["calibrated_std"],
               mira_std=calibration["std_over_fiducials" if calibration["bootstrap"] else "std_over_runs"])
    return row


def compare_metrics(results, glint, out):
    """Summarize scores from the original runs, never from the subset used for plotting."""
    with (results / "metrics.csv").open(newline="") as handle:
        nsps = next((row for row in csv.DictReader(handle) if row["method"] == "NSPS"), None)
    if nsps is None:
        raise ValueError(f"No NSPS scores in {results / 'metrics.csv'}")
    row = {key: float(nsps[key]) if nsps.get(key) else None for key in COLUMNS if key != "method"}
    row.update(method="NSPS", resolution=RESOLUTIONS["NSPS"], fiducials=int(nsps["fiducials"]),
               samples=int(nsps["samples"]))
    rows = [row]
    for name, folder in glint.items():
        source = results / folder.name
        calibration = json.loads((source / "mira/mira.json").read_text())
        quality = json.loads((source / "psnr/psnr.json").read_text())
        if calibration["fiducials"] != quality["fiducials"]:
            raise ValueError(f"{name}: saved MIRA and PSNR have different image counts")
        rows.append(dict(metric_row(name, calibration, quality), resolution=RESOLUTIONS[name]))
    save_metrics(out, rows)


def compare_image(i, glint, nsps, nsps_paths, out, shown):
    name = f"i{i:03d}"
    reference = observation(IMAGES, i)
    reference.update(mask=KEEP, config=json.dumps({"sigma": NOISE_STD}))
    samples = {"NSPS": samples_by_index(nsps_paths, name)}
    native = {"NSPS": load_truth(nsps, name)} if samples["NSPS"] else {}
    for method, folder in glint.items():
        path = folder / f"fiducial_{i:03d}.npz"
        draws = glint_draws(path, reference, shown, require_full=False)
        samples[method] = dict(enumerate(draws))
    plot_sample_comparison(samples, RESOLUTIONS, name, out, shown)
    plot_grid(name, reference, samples, out, shown, method_truths=native, resolutions=RESOLUTIONS)
    preview = {"Truth": reference["x_true"], "Observation": reference["y"]}
    for method, draws in samples.items():
        preview[method] = draws[0].copy() if 0 in draws else None
    return preview


def compare(folder, nsps, out, shown, only):
    glint = {"GLINT quadratic": folder / "glint_quadratic", "GLINT fitted": folder / "glint_fitted"}
    if only != "plots":
        try:
            compare_metrics(folder.parents[1] / "results", glint, out)
        except FileNotFoundError as error:
            if only == "metrics":
                raise
            print(f"Skipping metrics, missing {error.filename}", flush=True)
    if only == "metrics":
        return

    nsps_paths = posterior_paths("NSPS", None, nsps)
    previews = {}
    for i in range(COUNT):
        name = f"i{i:03d}"
        print(f"Rendering {name} ({i + 1}/{COUNT})", flush=True)
        previews[name] = compare_image(i, glint, nsps, nsps_paths, out, shown)
    plot_overview(previews, RESOLUTIONS, out)


def score(folder, out, name, runs, bootstrap):
    from hflt_metrics import mira, psnr

    calibration = mira.run(folder, out / "mira", data_range="unit", num_runs=runs, bootstrap=bootstrap)
    print(json.dumps(calibration, indent=2), flush=True)
    delta = (calibration["mira"] - calibration["calibrated"]) / calibration["calibrated_std"]
    print(f'MIRA {calibration["mira"]:.4f} vs calibrated 2/3 ({delta:+.2f} calibrated SDs)', flush=True)
    quality = psnr.run(folder, out / "psnr", data_range="unit")
    save_metrics(out, [metric_row(name, calibration, quality)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Plot NSPS and both GLINT runs using saved scores")
    parser.add_argument("--data", type=Path, help="Method directory, or GLINT/results for --compare")
    parser.add_argument("--nsps", type=Path, default=DATA, help="NSPS directory containing iNNN folders")
    parser.add_argument("--out", type=Path, help="Defaults to results/glint_vs_nsps for comparisons, results/<method> otherwise")
    parser.add_argument("--show-draws", type=int, default=10, help="Draws in plots only")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--only", choices=["plots", "metrics"])
    args = parser.parse_args()
    if not 1 <= args.show_draws <= DRAWS or args.runs < 2 or args.bootstrap < 0 or args.bootstrap == 1:
        parser.error(f"Use 1–{DRAWS} displayed draws, at least 2 runs and either 0 or at least 2 bootstraps")
    if args.compare:
        out = args.out or OUT / "glint_vs_nsps"
        compare((args.data or RESULTS).resolve(), args.nsps, out, args.show_draws, args.only)
        print(f"Results written to {out}")
        return
    args.data = args.data or RESULTS / "glint_quadratic"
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
