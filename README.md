# InverseEvaluation: GLINT vs NSPS

Head-to-head comparison of two posterior samplers for image inverse problems, run on the same images, the same masks and the same noise.

| Method | Generator |
| --- | --- |
| GLINT | Stable Diffusion 1.5 autoencoder + Stable Diffusion 1.5 latent diffusion model |
| NSPS | Stable Diffusion 1.5 autoencoder + BiFlow <variant> |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/glint_vs_nsps/` | Shared metrics and plots |
| `scripts/make_results.sh` | Rebuilds every metric and figure from `data/` |
| `data/` | Shared truths, observations and posterior samples |
| `GLINT/` | GLINT notes and code |
| `NSPS/` | NSPS notes; `optimizers/` holds gradient descent, Adam and prox on NSPS samples |
| `results/` | Generated output; git keeps only `metrics.csv` and `plots/metrics.png` |

## Problem setup

The inpainting setup follows LATINO.

- **Images:** real SA-1B images. Will need to be cut down to 256x256.
- **Mask:** centred box hiding 25% of the image (Paper: https://arxiv.org/abs/2503.12615 | Repo: https://github.com/LATINO-PRO/LATINO-PRO)
- **Noise:** additive Gaussian, σ_y = 0.1
- **Samples per image:** 64

## Metrics

| Metric | Computed on | Reference |
| --- | --- | --- |
| PSNR_obs | Observed (unmasked) pixels only | none |
| CMMD | Full image | Jayasumana et al., 2024 |
| MIRA | Full image | Sharief et al., 2026 |

## Reproducing

Install once, with `Inverse_Evaluation` from its local folder until it is on PyPI:

```bash
pip install -e ../Inverse_Evaluation
pip install -e .
```

Each method puts one file per image in the data folder, `data/sa1b16_256x256_sigma0.1/iNNN/<method>_posterior.npz` (`nsps_posterior.npz`, `glint_posterior.npz`), with `x` of shape (samples, 3, 256, 256) on [-1, 1].

```python
from glint_vs_nsps import evaluate, plot_grids, plot_metrics, plot_samples

methods = ["NSPS", "GLINT"]
evaluate(methods, reference="prior_reference.npz", clip="clip-vit-large-patch14-336")
plot_metrics()
plot_grids(methods)
plot_samples(methods)
```

To rebuild everything, for NSPS and for NSPS against NSPS + gradient descent:

```bash
REFERENCE=prior_reference.npz CLIP=clip-vit-large-patch14-336 scripts/make_results.sh
```

`results/` holds NSPS (and GLINT once its files exist) on all their shared images. `results/nsps_vs_gd/` compares NSPS with NSPS + GD on the images and samples that gradient descent has finished. Without `REFERENCE` and `CLIP`, CMMD is skipped.

A method with no files is skipped with a warning. Methods in one comparison are scored on the images they share and on the same number of samples. A method named `NSPS+GD` reads `nsps_gd_posterior.npz`.

New gradient descent results from `NSPS/optimizers/run_local.py` are copied into `data/` by the same script. It looks in `results/optimizers/gd`; set `GD=folder` to read another place.

## Compare NSPS with both GLINT runs

From the project root, run

```bash
python scripts/evaluate_glint.py --compare
```

This reads NSPS from `data/sa1b16_256x256_sigma0.1/` and the two GLINT runs from
`GLINT/results/glint_quadratic/` and `GLINT/results/glint_fitted/`. The GLINT
references come from `data/ground_truth_512x512/`. The script verifies them
against the truths and masks in the archives.

Open `results/glint_vs_nsps/plots/overview.png` for the first draw of all 16 images.
The `samples/` and `grids/` folders next to it show ten draws per image by default.
Use `--show-draws N` to change that count. Missing NSPS images and individual missing
draws stay white. Each residual uses the truth, observation and mask at the method's
own resolution.

The comparison reuses `results/metrics.csv` for NSPS and the saved
`results/<method>/mira/mira.json` and `results/<method>/psnr/psnr.json` for GLINT.
The chart labels the image counts and resolutions because the scores cover different
experiments. Use `--only plots` to skip the scores or `--only metrics` to regenerate
just the summary and metric chart.

## Status

TBD

## RESULTS 
