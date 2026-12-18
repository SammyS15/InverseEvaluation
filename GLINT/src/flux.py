"""FLUX.2 [klein] Base 4B as a differentiable prior on GLINT's DDPM grid."""
import torch
from torch.nn import functional as F


MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"


class Flux:
    # Match the SD 1.5 noise grid without loading any SD weights or configuration.
    # The pipeline's native Euler scheduler does not define a DDPM alpha_bar.
    ddpm_config = dict(num_train_timesteps=1000, beta_schedule="scaled_linear",
                       beta_start=0.00085, beta_end=0.012)

    def __init__(self, pipe, context, text_ids):
        self.transformer = pipe.transformer
        self.vae = pipe.vae
        self.context = context
        self.text_ids = text_ids
        self.device = context.device
        # Keep GLINT's spatial operations on the unpatched VAE grid. FLUX.2
        # normalizes each position within a 2x2 patch separately (128 channels).
        side = 512 // pipe.vae_scale_factor
        self.latent_shape = (self.vae.config.latent_channels, side, side)
        self.mean = self.vae.bn.running_mean.view(1, -1, 1, 1)
        self.std = (self.vae.bn.running_var + self.vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
        grid = self.mean.expand(1, -1, side // 2, side // 2)
        self.image_ids = pipe._prepare_latent_ids(grid).to(self.device)

    def encode(self, rgb):
        z = self.vae.encode(rgb).latent_dist.mode()
        patches = (F.pixel_unshuffle(z, 2) - self.mean) / self.std
        return F.pixel_shuffle(patches, 2)

    def decode(self, x_0):
        patches = F.pixel_unshuffle(x_0, 2) * self.std + self.mean
        return self.vae.decode(F.pixel_shuffle(patches, 2), return_dict=False)[0]

    def epsilon(self, x_t, t, *, alpha_t, sigma_t):
        """Convert the flow velocity to DDPM noise, including the input VJP.

        For x_t = alpha*x_0 + sigma*eps, feed z = x_t/(alpha+sigma)
        at u = sigma/(alpha+sigma). Then z = (1-u)*x_0 + u*eps
        and eps = z + (1-u)*v, where v predicts eps - x_0.
        """
        scale = alpha_t + sigma_t
        z = x_t / scale
        u = sigma_t / scale
        patches = F.pixel_unshuffle(z, 2)
        tokens = patches.flatten(2).transpose(1, 2)
        batch = len(x_t)
        velocity = self.transformer(
            hidden_states=tokens.to(self.transformer.dtype),
            timestep=u.expand(batch),
            guidance=None,
            encoder_hidden_states=self.context.expand(batch, -1, -1),
            txt_ids=self.text_ids.expand(batch, -1, -1),
            img_ids=self.image_ids.expand(batch, -1, -1),
            return_dict=False,
        )[0]
        v = F.pixel_shuffle(velocity.float().transpose(1, 2).reshape_as(patches), 2)
        return z + (alpha_t / scale) * v

    def check_images(self, rgb):
        # Flux2KleinPipeline has no built-in safety checker.
        return rgb, None


def download(model, *, cache_dir, offline=False):
    """Fetch the Diffusers components and skip the duplicate single-file weights."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model, revision=REVISION, cache_dir=cache_dir, local_files_only=offline,
        allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*",
                        "tokenizer/*", "transformer/*", "vae/*"],
    )


@torch.no_grad()
def load(model, *, cache_dir, device, offline):
    from diffusers import Flux2KleinPipeline

    path = download(model, cache_dir=cache_dir, offline=offline)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    pipe = Flux2KleinPipeline.from_pretrained(
        path, torch_dtype=dtype, local_files_only=True, use_safetensors=True,
    )
    # Cache the empty prompt once, then free Qwen before moving the prior to GPU.
    pipe.text_encoder.eval().requires_grad_(False).to(device)
    context, text_ids = pipe.encode_prompt(prompt="", device=device)
    pipe.text_encoder = None
    pipe.transformer.eval().requires_grad_(False).to(device)
    pipe.transformer.enable_gradient_checkpointing()
    # The decoder participates in finite differences and L-BFGS line searches.
    pipe.vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    return Flux(pipe, context, text_ids)
