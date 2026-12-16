import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .data import DATA, OUT, find_methods, load_samples, load_truth, to_unit

COLORS = {"NSPS": "#257de0", "GLINT": "#f47230"}
OTHER_COLORS = ["#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def to_image(array):
    return to_unit(array).transpose(1, 2, 0)


def residual_z(reference, image, sigma, mask=None):
    z = (reference - image).sum(axis=0) / (sigma * np.sqrt(len(reference)))
    return z if mask is None else np.ma.masked_where(mask == 0, z)


def samples_by_index(paths, fiducial):
    if fiducial not in paths:
        return {}
    samples, index = load_samples(paths[fiducial])
    return dict(zip(index.tolist(), samples))


def finish(figure, path, show):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)
    return path


def plot_grids(methods=("NSPS", "GLINT"), out=OUT, data=DATA, fiducials=None, n_samples=10, show=False):
    found = find_methods(methods, data)
    names = fiducials or sorted(set().union(*found.values()))
    scale = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-3, 3),
                                         plt.get_cmap("RdBu_r").with_extremes(bad="0.5"))
    labels = ["truth - sample", "observation - sample"]
    columns = ["Ground Truth", "Observation", *found]
    saved = []
    for name in names:
        truth = load_truth(data, name)
        sigma = float(json.loads(str(truth["config"]))["sigma"])
        samples = {method: samples_by_index(paths, name) for method, paths in found.items()}
        block = 1 + len(labels)
        height = 2.2 * block * n_samples + 1.0
        figure, axes = plt.subplots(block * n_samples, len(columns), figsize=(2.2 * len(columns), height), squeeze=False)
        for axis in axes.flat:
            axis.set_xticks([])
            axis.set_yticks([])
        for row in range(n_samples):
            for column, title in enumerate(columns):
                image_axis, *residual_axes = axes[block * row : block * (row + 1), column]
                residuals = [None, None]
                if title == "Ground Truth":
                    image_axis.imshow(to_image(truth["x_true"]))
                    residual_axes[0].axis("off")
                    residuals[1] = residual_z(truth["y"], truth["x_true"], sigma, truth["mask"])
                elif title == "Observation":
                    image_axis.imshow(to_image(truth["y"]))
                    for axis, label in zip(residual_axes, labels):
                        axis.axis("off")
                        axis.text(0.5, 0.5, f"Residual:\n{label}", ha="center", va="center", transform=axis.transAxes)
                elif row in samples[title]:
                    sample = samples[title][row]
                    image_axis.imshow(to_image(sample))
                    residuals = [residual_z(truth["x_true"], sample, sigma),
                                 residual_z(truth["y"], sample, sigma, truth["mask"])]
                else:
                    for axis in (image_axis, *residual_axes):
                        axis.axis("off")
                    image_axis.text(0.5, 0.5, "no sample", ha="center", va="center", transform=image_axis.transAxes)
                for axis, residual in zip(residual_axes, residuals):
                    if residual is not None:
                        axis.imshow(residual, cmap=scale.cmap, norm=scale.norm, interpolation="nearest")
                if row == 0:
                    image_axis.set_title(title)
            axes[block * row, 0].set_ylabel(f"Sample {row + 1}")
        figure.suptitle(f"Fiducial {name}", y=1 - 0.1 / height)
        figure.tight_layout(rect=(0, 0.7 / height, 1, 1 - 0.4 / height), h_pad=0.3, w_pad=0.3)
        colorbar_axis = figure.add_axes((0.2, 0.45 / height, 0.6, 0.15 / height))
        figure.colorbar(scale, cax=colorbar_axis, orientation="horizontal", extend="both",
                        label="residual / sigma, RGB combined")
        saved.append(finish(figure, Path(out) / "plots/grids" / f"{name}.png", show))
    return saved


def plot_samples(methods=("NSPS", "GLINT"), out=OUT, data=DATA, fiducials=None, n_samples=10, n_columns=5,
                 show=False):
    found = find_methods(methods, data)
    saved = []
    for method, paths in found.items():
        for name in fiducials or paths:
            if name not in paths:
                continue
            samples = load_samples(paths[name])[0][:n_samples]
            n_rows = int(np.ceil(len(samples) / n_columns))
            height = 3.3 * n_rows + 0.5
            figure, axes = plt.subplots(n_rows, n_columns, figsize=(3 * n_columns, height), squeeze=False)
            for axis in axes.flat:
                axis.axis("off")
            for index, (axis, sample) in enumerate(zip(axes.flat, samples)):
                axis.imshow(to_image(sample))
                axis.set_title(f"Sample {index + 1}")
            figure.suptitle(f"{method}, fiducial {name}", y=1 - 0.1 / height)
            figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / height))
            saved.append(finish(figure, Path(out) / "plots/samples" / method / f"{name}.png", show))
    return saved


def plot_metrics(out=OUT, show=False):
    rows = json.loads((Path(out) / "summary.json").read_text())
    others = iter(OTHER_COLORS * len(rows))
    names = [row["method"] for row in rows]
    colors = [COLORS.get(name) or next(others) for name in names]
    panels = [("psnr_obs", None, "PSNR_obs (dB), higher is better"),
              ("mira", "mira_std", "MIRA, calibrated = 2/3"),
              ("cmmd", "cmmd_std", "CMMD, lower is better")]
    panels = [panel for panel in panels if any(row[panel[0]] is not None for row in rows)]
    figure, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4), squeeze=False)
    for axis, (key, spread, title) in zip(axes[0], panels):
        values = [np.nan if row[key] is None else row[key] for row in rows]
        errors = [row[spread] or 0 for row in rows] if spread else None
        for position, (value, color) in enumerate(zip(values, colors)):
            if np.isnan(value):
                continue
            axis.errorbar(position, value, yerr=errors[position] if errors else None, fmt="o", markersize=9,
                          color=color, capsize=4)
            axis.annotate(f"{value:.4g}", (position, value), xytext=(10, 9), textcoords="offset points", va="center")
        axis.set_xticks(range(len(names)), names)
        axis.set_title(title)
        axis.set_xlim(-1, len(names))
        axis.spines[["top", "right"]].set_visible(False)
        if key == "mira":
            band = rows[0]["mira_calibrated_std"]
            axis.axhspan(2 / 3 - band, 2 / 3 + band, color="0.85", zorder=0)
            axis.axhline(2 / 3, color="black", linestyle="--", linewidth=1, label="Calibrated: 2/3")
            axis.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="No information: 1/2")
            axis.legend(frameon=False, loc="best")
    figure.suptitle(f"{rows[0]['fiducials']} fiducials x {rows[0]['samples']} samples")
    figure.tight_layout()
    return finish(figure, Path(out) / "plots/metrics.png", show)
