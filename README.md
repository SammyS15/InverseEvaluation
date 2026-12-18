# InverseEvaluation: GLINT vs NSPS

Head-to-head comparison of two posterior samplers for image inverse problems, run on the same images, the same masks and the same noise.

| Method | Generator |
| --- | --- |
| GLINT | Stable Diffusion 1.5 (default) or FLUX.2 Klein Base 4B, each with its own autoencoder |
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

## Sample with SD 1.5 or FLUX.2

Run these commands from the project root in an environment with PyTorch.
For FLUX, the tested libraries are `diffusers==0.38.0`, `transformers==4.57.6`
and `accelerate==1.12.0`. The SD path does not import the FLUX pipeline.

On an internet-connected node, download the public
[FLUX.2 Klein Base 4B checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
once. The download uses about 16 GB and skips the duplicate single-file weights.

```bash
python -m GLINT.src.models --model flux
```

The cache defaults to `models/huggingface` in this checkout. If you set
`HF_HUB_CACHE`, use the same shared directory on the download and compute nodes.
Use `--model sd` to download SD 1.5 instead.

On one GPU, check that the cached model can load, encode the empty prompt
and run the sampler. Two steps are only for testing the setup.

```bash
python GLINT/scripts/sample_inpainting.py --model flux --offline --batch-size 1 --steps 2 --output flux_smoke
```

### Preview one fitted FLUX draw per observation

The preview uses cached FLUX.2 weights and the existing plotting code with
Matplotlib. On the cluster, submit from the project root with

```bash
sbatch GLINT/scripts/sample_flux_fitted.sh
```

Each of the four GPUs handles four different observations, for 16 draws total.
Use `BATCH_SIZE=2 sbatch GLINT/scripts/sample_flux_fitted.sh` to split the work
into two batches per GPU. Set `VJP_STEPS` to change the default of 210 out of
300 steps. With a Python environment active, check the assignments without
submitting a job with `bash GLINT/scripts/sample_flux_fitted.sh --dry-run`.

The default output folder is `GLINT/results/flux_fitted_preview/vjp_210/`.
After each batch, the worker saves one archive per observation, a comparison
in `plots/batches/` and residual grids in `plots/grids/`. The combined
`plots/overview.png` appears after all workers finish. Rerunning reuses
compatible archives and rebuilds the plots. Pass `--output DIR` after the
script name for a separate run.

### Generate 64 draws per observation

For the 16-image experiment, use a node with four visible GPUs. Add
`--dry-run` to check the images and output paths without loading weights.

```bash
python GLINT/scripts/sample_sa1b.py --model flux --method glint_fitted --offline --batch-size 1
python GLINT/scripts/sample_sa1b.py --model sd --method glint_fitted --offline
```

Both backends support `glint_local`, `glint_quadratic` and `glint_fitted`.
Omitting `--model` preserves SD 1.5 and the original paths. FLUX appends
`_flux` to default run names, including VJP sweeps. For example, evaluate
the fitted run with `python scripts/evaluate_glint.py --data GLINT/results/glint_fitted_flux`.

GLINT keeps the same 300-step DDPM grid for both priors. The FLUX adapter
converts flow velocities into noise predictions and uses an empty prompt
without classifier-free guidance. It uses BF16 for the transformer on
supported CUDA devices and FP32 for the VAE and sampler. The FLUX pipeline
has no built-in safety checker. Its sample flags are always false.
Posterior quality with this adapter still needs validation on the full dataset.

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
