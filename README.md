# InverseEvaluation: GLINT vs NSPS

Head-to-head comparison of two posterior samplers for image inverse problems, run on the same images, the same masks and the same noise.

| Method | Generator |
| --- | --- |
| GLINT | Stable Diffusion 1.5 autoencoder + Stable Diffusion 1.5 latent diffusion model |
| NSPS | Stable Diffusion 1.5 autoencoder + BiFlow <variant> |

## Repository layout

| Folder | Contents |
| --- | --- |
| `GLINT_Results/` | <samples, metrics, logs from GLINT> |
| `NSPS_Results/` | <samples, metrics, logs from NSPS> |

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

TBD

## Status

TBD

## RESULTS 