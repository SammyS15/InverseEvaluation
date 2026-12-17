from dataclasses import dataclass
import math
import os
from pathlib import Path

import torch
from torch import Tensor

if __package__:
    from .likelihood import fixed_nodes, glint, glint_local, glint_vjp
else:
    from likelihood import fixed_nodes, glint, glint_local, glint_vjp

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
MODEL_CACHE = Path(__file__).resolve().parents[2] / "models" / "huggingface"


@dataclass
class Model:
    pipe: object
    context: Tensor  # [1, 77, 768] empty SD conditioning

    def epsilon(self, x_t, t):
        """Differentiable epsilon prediction, including the path needed by glint_vjp."""
        unet = self.pipe.unet
        context = self.context.expand(len(x_t), -1, -1)
        return unet(x_t.to(unet.dtype), t, encoder_hidden_states=context,
                    return_dict=False)[0].float()

    def decode(self, x_0):
        """Decode scaled latents to continuous RGB in nominal [-1, 1]."""
        vae = self.pipe.vae
        return vae.decode(x_0 / vae.config.scaling_factor, return_dict=False)[0]


@dataclass
class Samples:
    images: Tensor   # [B, S, 3, 512, 512] in [-1, 1]
    latents: Tensor  # [B, S, 4, 64, 64]
    seeds: Tensor    # [B, S]
    flagged: Tensor  # [B, S] withheld rows are zeroed


def _model_options(model):
    options = {
        "cache_dir": os.environ.get("HF_HUB_CACHE") or str(MODEL_CACHE),
        "use_safetensors": True,
    }
    if model == MODEL:
        options["revision"] = REVISION
    return options


def download_model():
    """Cache the standard float32 SD 1.5 weights without loading them."""
    from diffusers import StableDiffusionPipeline

    return StableDiffusionPipeline.download(MODEL, **_model_options(MODEL))


@torch.no_grad()
def load_model(model=MODEL, *, device=None, offline=False):
    """Load SD 1.5 in float32 on both CPU and CUDA."""
    from diffusers import StableDiffusionPipeline

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pipe = StableDiffusionPipeline.from_pretrained(
        model, torch_dtype=torch.float32, local_files_only=offline, **_model_options(model),
    ).to(device)
    for module in (pipe.vae, pipe.unet, pipe.text_encoder):
        module.eval().requires_grad_(False)
    context, _ = pipe.encode_prompt([""], device, num_images_per_prompt=1,
                                    do_classifier_free_guidance=False)
    return Model(pipe, context)


def _norm(x):
    return x.flatten(1).norm(dim=1).reshape(-1, *([1] * (x.ndim - 1)))


@torch.no_grad()
def posterior_epsilon(x_t, forward, observation, noise_std, offsets, *, weights=None,
                      chunksize=2, likelihood=glint_local, s_theta, t, alpha_t, sigma_t,
                      score_cap=.85):
    """Return the guided DDPM epsilon and the unmodified likelihood result.

    s_theta predicts epsilon. For glint and glint_local use the Gaussian
    moment rule with C_t = sigma_t^2 I. glint_vjp already returns g_t.
    The optional cap only shortens a score, independently for each row.
    """
    eps = None

    def predict(x, t):
        nonlocal eps
        value = s_theta(x, t)
        eps = value.detach()
        return value

    ll = likelihood(x_t, forward, observation, noise_std, offsets,
                    weights=weights, chunksize=chunksize, s_theta=predict, t=t,
                    alpha_t=alpha_t, sigma_t=sigma_t, prediction="epsilon")
    g_t = ll.g_t if ll.g_t is not None else alpha_t * ll.b_t
    if score_cap is not None:
        if not math.isfinite(score_cap) or score_cap <= 0:
            raise ValueError("Use a positive score_cap or None.")
        limit = score_cap * _norm(eps / sigma_t)
        g_t = g_t * (limit / _norm(g_t).clamp_min(1e-12)).clamp_max(1.)
    return eps - sigma_t * g_t, ll


@torch.no_grad()
def sample_posterior(model, forward, observation, noise_std, *, likelihood=glint_local,
                     draws=1, batch_size=None, steps=300, seed=7, K=16, node_seed=9251,
                     weights=None, chunksize=2, score_cap=.85, on_step=None):
    """Draw S=draws samples for each of B observations. Return CPU tensors.

    forward maps a batch of clean latents to measurements, as in likelihood.py.
    Use a differentiable, row-independent operator valid for any batch length.
    noise_std is scalar or broadcastable to observation [B, *measurement].
    batch_size limits parallel chains. chunksize limits GLINT nodes per row.
    Each chain has its own DDPM generator, seeded by seed + b*S + s.
    Alternatively pass one starting seed per observation for independent batches.
    If provided, on_step(completed, total) runs after each successful DDPM step.
    """
    from diffusers import DDPMScheduler
    from diffusers.utils.torch_utils import randn_tensor

    if torch.is_inference_mode_enabled():
        raise RuntimeError("GLINT needs autograd. Leave torch.inference_mode().")
    if likelihood not in (glint, glint_local, glint_vjp):
        raise ValueError("Pass glint, glint_local or glint_vjp from likelihood.py.")
    if not isinstance(draws, int) or draws < 1 or not isinstance(steps, int) or not 2 <= steps <= 1000:
        raise ValueError("Use positive draws and 2 to 1000 DDPM steps.")
    device = model.context.device
    y = torch.as_tensor(observation, device=device).detach()
    if y.ndim < 2 or not y.numel() or y.is_complex() or not torch.isfinite(y).all():
        raise ValueError("Expected finite real observations [B, *measurement].")
    std = torch.as_tensor(noise_std, device=device, dtype=torch.float64)
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("noise_std must be positive and finite.")
    if std.numel() != 1:
        std = torch.broadcast_to(std, y.shape)
    else:
        std = std.reshape(())
    B, S = len(y), draws
    n = B * S
    batch_size = n if batch_size is None else batch_size
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if isinstance(seed, int):
        seeds = torch.arange(seed, seed + n, dtype=torch.long)
    else:
        starts = torch.as_tensor(seed, device="cpu", dtype=torch.long)
        if starts.shape != (B,):
            raise ValueError("Supply a scalar seed or one starting seed per observation.")
        seeds = (starts[:, None] + torch.arange(S)).flatten()

    scheduler = DDPMScheduler.from_config(
        model.pipe.scheduler.config, prediction_type="epsilon", variance_type="fixed_small",
        timestep_spacing="linspace", steps_offset=0, clip_sample=False, thresholding=False,
    )
    scheduler.set_timesteps(steps)
    alpha_bar = scheduler.alphas_cumprod.to(device)
    rng = [torch.Generator(device=device).manual_seed(i) for i in seeds.tolist()]
    x_t = randn_tensor((n, 4, 64, 64), generator=rng, device=device, dtype=torch.float32)
    z_j = fixed_nodes(x_t, K, node_seed, gaussian=likelihood is not glint_local)
    rows = torch.arange(B, device=device).repeat_interleave(S)

    for step, tc in enumerate(scheduler.timesteps, start=1):
        t = tc.to(device)
        alpha_t, sigma_t = alpha_bar[t].sqrt(), (1 - alpha_bar[t]).sqrt()
        offsets = sigma_t * z_j
        guided = torch.empty_like(x_t)
        for start in range(0, n, batch_size):
            part = slice(start, start + batch_size)
            i = rows[part]
            guided[part], _ = posterior_epsilon(
                x_t[part], forward, y[i], std[i] if std.ndim else std, offsets,
                weights=weights, chunksize=chunksize, likelihood=likelihood,
                s_theta=model.epsilon, t=t, alpha_t=alpha_t, sigma_t=sigma_t,
                score_cap=score_cap,
            )
        x_t = scheduler.step(guided, tc, x_t, generator=rng, return_dict=False)[0]
        if not torch.isfinite(x_t).all():
            raise FloatingPointError(f"Nonfinite DDPM state at t={int(tc)}.")
        if on_step is not None:
            on_step(step, steps)

    images, flags = [], []
    for x_0 in x_t.split(batch_size):
        rgb = model.decode(x_0)
        if not torch.isfinite(rgb).all():
            raise FloatingPointError("Nonfinite VAE output.")
        rgb, flagged = model.pipe.run_safety_checker(rgb, device, model.context.dtype)
        images.append(rgb.clamp(-1, 1).cpu())
        flags.extend([False] * len(rgb) if flagged is None else flagged)
    flagged = torch.tensor(flags, dtype=torch.bool)
    images, latents = torch.cat(images), x_t.cpu()
    images[flagged] = 0
    latents[flagged] = 0
    return Samples(images.unflatten(0, (B, S)), latents.unflatten(0, (B, S)),
                   seeds.reshape(B, S), flagged.reshape(B, S))


def sample_batches(model, forward, observations, noise_std, **kwargs):
    """Run several batches jointly, with one shared operator and measurement shape.

    Each input is [B_i, *measurement]. Batch lengths may differ. Return a
    list of Samples in input order. All chains follow the same DDPM grid.
    """
    batches = [torch.as_tensor(y) for y in observations]
    if not batches or any(y.ndim < 2 or not len(y) or y.shape[1:] != batches[0].shape[1:]
                          for y in batches):
        raise ValueError("Supply nonempty batches with matching measurement shapes.")
    sizes = [len(y) for y in batches]
    result = sample_posterior(model, forward, torch.cat(batches), noise_std, **kwargs)
    return [Samples(*parts) for parts in zip(*(x.split(sizes) for x in
                                               (result.images, result.latents, result.seeds, result.flagged)))]
