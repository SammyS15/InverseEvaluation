import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .data import DATA, OUT, find_methods, load_samples, load_truth, to_unit

COLORS = {"NSPS": "#2468b4", "GLINT": "#f47230", "GLINT quadratic": "#bf5717", "GLINT fitted": "#087966"}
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
    saved = []
    for name in names:
        samples = {method: samples_by_index(paths, name) for method, paths in found.items()}
        saved.append(plot_grid(name, load_truth(data, name), samples, out, n_samples, show))
    return saved


def plot_grid(name, reference, samples, out, n_samples, show=False, method_truths=None, resolutions=None,
              *, first_draw=1, filename=None):
    """Render residuals against each method's own observation before any display scaling."""
    scale = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-3, 3),
                                         plt.get_cmap("RdBu_r").with_extremes(bad="0.5"))
    labels = ["truth - sample", "observation - sample"]
    columns = ["Ground Truth", "Observation", *samples]
    truths = dict.fromkeys(columns, reference)
    truths.update(method_truths or {})
    sigmas = {key: float(json.loads(str(value["config"]))["sigma"]) for key, value in truths.items()}
    block = 1 + len(labels)
    height = 2.2 * block * n_samples + (1.3 if resolutions else 1.0)
    figure, axes = plt.subplots(block * n_samples, len(columns), figsize=(2.2 * len(columns), height), squeeze=False)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    for row in range(n_samples):
        for column, title in enumerate(columns):
            truth, sigma = truths[title], sigmas[title]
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
                if not resolutions:
                    image_axis.text(0.5, 0.5, "no sample", ha="center", va="center", transform=image_axis.transAxes)
            for axis, residual in zip(residual_axes, residuals):
                if residual is not None:
                    axis.imshow(residual, cmap=scale.cmap, norm=scale.norm, interpolation="nearest")
            if row == 0:
                if resolutions:
                    side = resolutions.get(title, reference["x_true"].shape[-1])
                    image_axis.set_title(f"{title}\n{side} px", fontsize=11)
                else:
                    image_axis.set_title(title)
        axes[block * row, 0].set_ylabel(f"Sample {row + first_draw}")
    caption = f"Fiducial {name}"
    if resolutions:
        caption += "   ·   Residuals use each method’s own truth and observation"
    figure.suptitle(caption, y=1 - 0.1 / height, fontsize=13)
    figure.tight_layout(rect=(0, 0.7 / height, 1, 1 - 0.4 / height), h_pad=0.3, w_pad=0.3)
    colorbar_axis = figure.add_axes((0.2, 0.45 / height, 0.6, 0.15 / height))
    figure.colorbar(scale, cax=colorbar_axis, orientation="horizontal", extend="both",
                    label="residual / sigma, RGB combined")
    return finish(figure, Path(out) / "plots/grids" / (filename or f"{name}.png"), show)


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


def plot_overview(previews, resolutions, out, show=False, *, title="Posterior comparison   /   Draw 1",
                  filename="overview.png"):
    """Compare draws with the reference and observation in the first two columns."""
    labels = ["Truth", "Observation", *resolutions]
    blocks = 2 if len(previews) > 8 else 1
    per_block = (len(previews) + blocks - 1) // blocks
    overview, panels = plt.subplots(per_block, blocks * len(labels) + blocks - 1, squeeze=False,
                                    figsize=(blocks * (len(labels) * 1.6 + 0.65), per_block * 1.6 + 1.3),
                                    gridspec_kw={"width_ratios": ([1] * len(labels) + [0.45]) * (blocks - 1)
                                                 + [1] * len(labels)})
    for ax in panels.flat:
        ax.set_axis_off()
    overview.suptitle(title, y=1 - 0.12 / overview.get_figheight(),
                      fontsize=17, weight="bold")
    overview.subplots_adjust(left=0.65 / overview.get_figwidth(), right=0.99, top=1 - 1.05 / overview.get_figheight(),
                             bottom=0.13 / overview.get_figheight(), wspace=0.025, hspace=0.04)
    for i, (name, images) in enumerate(previews.items()):
        row, start = i % per_block, (i // per_block) * (len(labels) + 1)
        for j, label in enumerate(labels):
            image = images[label]
            ax = panels[row, start + j]
            if image is not None:
                ax.imshow(to_image(image))
            if row == 0:
                side = resolutions[label] if label in resolutions else image.shape[-1]
                ax.set_title(f"{label}\n{side} × {side}", fontsize=9 if len(label) > 18 else 10,
                             color=COLORS.get(label, "#26364a"))
            if j == 0:
                ax.text(-0.06, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=10)

    return finish(overview, Path(out) / "plots" / filename, show)


def plot_sample_comparison(samples, resolutions, name, out, n_samples=10, show=False, *,
                           first_draw=1, filename=None):
    """Keep the method rows and exact draw positions, even if an entire row is absent."""
    methods = list(resolutions)
    columns = min(n_samples, 5)
    rows = len(methods) * ((n_samples + columns - 1) // columns)
    margin = max(1.53, 0.35 + 0.09 * max(map(len, methods)))
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(columns * 2.7 + margin + 0.12, rows * 2.8 + 0.8))
    fig.subplots_adjust(left=margin / fig.get_figwidth(), right=0.992, top=1 - 0.83 / fig.get_figheight(),
                        bottom=0.012, wspace=0.025, hspace=0.15)
    fig.suptitle(f"Posterior samples   /   {name}", y=1 - 0.12 / fig.get_figheight(), fontsize=16, weight="bold")
    for r, axes_row in enumerate(axes):
        group, method_index = divmod(r, len(methods))
        method = methods[method_index]
        side = resolutions[method]
        axes_row[0].text(-0.07, 0.5, f"{method}\n{side} × {side}", ha="right", va="center",
                         transform=axes_row[0].transAxes, color=COLORS.get(method, "black"), fontsize=11)
        for col, ax in enumerate(axes_row):
            ax.set_axis_off()
            index = group * columns + col
            if index >= n_samples:
                continue
            if method_index == 0:
                ax.set_title(f"Draw {index + first_draw}", fontsize=11)
            if index in samples[method]:
                ax.imshow(to_image(samples[method][index]))
    return finish(fig, Path(out) / "plots/samples" / (filename or f"{name}.png"), show)


def plot_metrics(out=OUT, show=False):
    rows = json.loads((Path(out) / "summary.json").read_text())
    others = iter(OTHER_COLORS * len(rows))
    names = [row["method"] for row in rows]
    colors = [COLORS.get(name) or next(others) for name in names]
    native = all("resolution" in row for row in rows)
    if native:
        names = [f"{row['method']}\n{row['resolution']} px · {row['fiducials']} images" for row in rows]
    panels = [("psnr_obs", None, "PSNR_obs (dB), higher is better"),
              ("mira", "mira_std", "MIRA, calibrated = 2/3"),
              ("cmmd", "cmmd_std", "CMMD, lower is better")]
    available = all if native else any
    panels = [panel for panel in panels if available(row[panel[0]] is not None for row in rows)]
    width, height = (5.8, 4.9) if native else (4.2, 4)
    figure, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), height), squeeze=False)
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
        if native:
            axis.set_xlim(-0.6, len(names) - 0.28)
            axis.margins(y=0.16)
        else:
            axis.set_xlim(-1, len(names))
        axis.spines[["top", "right"]].set_visible(False)
        if key == "mira":
            if native:
                for i, row in enumerate(rows):
                    band = row["mira_calibrated_std"]
                    axis.fill_between([i - 0.44, i + 0.44], 2 / 3 - band, 2 / 3 + band, color="0.91", zorder=0)
            else:
                band = rows[0]["mira_calibrated_std"]
                axis.axhspan(2 / 3 - band, 2 / 3 + band, color="0.85", zorder=0)
            axis.axhline(2 / 3, color="black", linestyle="--", linewidth=1, label="Calibrated: 2/3")
            axis.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="No information: 1/2")
            axis.legend(frameon=False, loc="best")
    if native:
        figure.suptitle("Inpainting results at each method’s native resolution", fontsize=15, weight="bold")
        figure.text(0.5, 0.035, "Image sets differ. MIRA bars show bootstrap SD. Grey bands show ±1 calibrated SD.",
                    ha="center", fontsize=10)
    else:
        figure.suptitle(f"{rows[0]['fiducials']} fiducials x {rows[0]['samples']} samples")
    figure.tight_layout(rect=(0, 0.08 if native else 0, 1, 1))
    return finish(figure, Path(out) / "plots/metrics.png", show)
