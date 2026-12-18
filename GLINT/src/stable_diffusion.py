"""Stable Diffusion 1.5 prior with empty text conditioning."""
from dataclasses import dataclass

import torch
from torch import Tensor


MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"


@dataclass
class StableDiffusion:
    pipe: object
    context: Tensor
    latent_shape = (4, 64, 64)

    @property
    def device(self):
        return self.context.device

    @property
    def ddpm_config(self):
        return self.pipe.scheduler.config

    def epsilon(self, x_t, t, *, alpha_t=None, sigma_t=None):
        """The U-Net uses the discrete DDPM timestep directly."""
        unet = self.pipe.unet
        context = self.context.expand(len(x_t), -1, -1)
        return unet(x_t.to(unet.dtype), t, encoder_hidden_states=context,
                    return_dict=False)[0].float()

    def encode(self, rgb):
        vae = self.pipe.vae
        return vae.encode(rgb).latent_dist.mode() * vae.config.scaling_factor

    def decode(self, x_0):
        vae = self.pipe.vae
        return vae.decode(x_0 / vae.config.scaling_factor, return_dict=False)[0]

    def check_images(self, rgb):
        return self.pipe.run_safety_checker(rgb, self.device, self.context.dtype)


def _options(model, cache_dir):
    options = dict(cache_dir=cache_dir, use_safetensors=True)
    if model == MODEL:
        options["revision"] = REVISION
    return options


def download(model, *, cache_dir):
    from diffusers import StableDiffusionPipeline

    return StableDiffusionPipeline.download(model, **_options(model, cache_dir))


@torch.no_grad()
def load(model, *, cache_dir, device, offline):
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        model, torch_dtype=torch.float32, local_files_only=offline, **_options(model, cache_dir),
    ).to(device)
    for module in (pipe.vae, pipe.unet, pipe.text_encoder):
        module.eval().requires_grad_(False)
    context, _ = pipe.encode_prompt([""], device, num_images_per_prompt=1,
                                    do_classifier_free_guidance=False)
    return StableDiffusion(pipe, context)
