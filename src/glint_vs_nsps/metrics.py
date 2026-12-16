import csv
import json
from pathlib import Path

import numpy as np

from .data import DATA, OUT, find_methods, load_samples, load_truth, to_unit

COLUMNS = ["method", "fiducials", "samples", "psnr_obs", "posterior_mean", "mira", "mira_std", "mira_calibrated_std",
           "cmmd", "cmmd_std"]


def write_if_changed(path, arrays):
    if path.exists():
        with np.load(path) as saved:
            if all(key in saved.files and np.array_equal(saved[key], value) for key, value in arrays.items()):
                return
    np.savez(path, **arrays)


def export_fiducials(paths, fiducials, count, data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("i[0-9]*.npz"):
        if stale.stem not in fiducials:
            stale.unlink()
    for name in fiducials:
        truth = load_truth(data, name)
        samples, _ = load_samples(paths[name])
        write_if_changed(folder / f"{name}.npz", {"x_true": to_unit(truth["x_true"]),
                                                  "samples": to_unit(samples[:count]), "mask": truth["mask"]})


def evaluate(methods=("NSPS", "GLINT"), out=OUT, data=DATA, reference=None, clip=None, num_runs=100, bootstrap=200,
             device=None):
    from inverse_evaluation import cmmd, mira, psnr

    out = Path(out)
    found = find_methods(methods, data)
    fiducials = sorted(set.intersection(*(set(paths) for paths in found.values())))
    if not fiducials:
        raise SystemExit(f"the methods {list(found)} have no fiducial in common")
    counts = {name: min(len(load_samples(paths[fiducial])[0]) for fiducial in fiducials)
              for name, paths in found.items()}
    count = min(counts.values())
    for name, paths in found.items():
        if len(paths) > len(fiducials):
            print(f"WARNING: {name} has {len(paths)} fiducials, only the {len(fiducials)} shared ones are scored")
        if counts[name] > count:
            print(f"WARNING: {name} has {counts[name]} samples, only the first {count} are scored")

    rows = []
    for name, paths in found.items():
        print(f"\n=== {name}: {len(fiducials)} fiducials x {count} samples ===", flush=True)
        folder = out / name / "fiducials"
        export_fiducials(paths, fiducials, count, data, folder)
        row = dict.fromkeys(COLUMNS)
        row.update(method=name, fiducials=len(fiducials), samples=count)
        result = psnr.run(folder, out / name / "psnr", data_range="unit")
        row.update(psnr_obs=result["psnr_obs"], posterior_mean=result["posterior_mean"])
        if len(fiducials) > 1:
            result = mira.run(folder, out / name / "mira", data_range="unit", num_runs=num_runs, bootstrap=bootstrap)
            row.update(mira=result["mira"], mira_std=result["std_over_fiducials" if bootstrap else "std_over_runs"],
                       mira_calibrated_std=result["calibrated_std"])
        else:
            print("MIRA skipped: it needs at least two fiducials")
        if reference and clip and len(fiducials) > 1:
            result = cmmd.run(folder, reference, clip, out / name / "cmmd", data_range="unit", device=device)
            row.update(cmmd=result["cmmd"], cmmd_std=result["cmmd_std"])
        else:
            print("CMMD skipped: it needs reference, clip and at least two fiducials")
        rows.append(row)

    with open(out / "metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows
