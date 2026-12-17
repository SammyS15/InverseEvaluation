from typing import Callable

import torch
from torch import Tensor


class Inpainting(torch.nn.Module):
    """Use one Boolean [H, W] visibility mask for all observations and draws.

    True selects a measured pixel. False excludes it from the likelihood.
    The decoder supplies continuous RGB in the same units as the observations.

        forward = Inpainting(model.decode, keep).to(model.context.device)
        prediction = forward(x_0)            # [B, 3, N_visible]
        observation = forward.measure(rgb)   # already decoded [B, 3, H, W]
    """

    def __init__(self, decode: Callable[[Tensor], Tensor], keep: Tensor):
        super().__init__()
        keep = torch.as_tensor(keep)
        if keep.dtype != torch.bool or keep.ndim != 2 or not keep.any():
            raise ValueError("Expected a Boolean [H, W] mask with at least one visible pixel.")
        self.decode = decode
        self.shape = keep.shape
        self.register_buffer("visible", keep.flatten().nonzero().flatten())

    def measure(self, rgb: Tensor) -> Tensor:
        """Select visible RGB in row-major order, preserving all leading axes."""
        if rgb.ndim < 3 or rgb.shape[-3] != 3 or rgb.shape[-2:] != self.shape:
            raise ValueError("Expected RGB [..., 3, H, W] matching the mask.")
        return rgb.flatten(-2).index_select(-1, self.visible.to(rgb.device))

    def forward(self, x_0: Tensor) -> Tensor:
        """Decode clean latents and return only the measured entries."""
        return self.measure(self.decode(x_0))


def quadratic_inpainting(model, keep):
    """SD 1.5 unit-RGB measurements and mask-weighted starts for quadratic fits."""
    from torch.nn.functional import avg_pool2d

    forward = Inpainting(lambda z: 0.5 * model.decode(z) + 0.5, keep)
    coverage = avg_pool2d(keep.float()[None, None], 8, stride=8)
    interior = avg_pool2d(coverage, 5, stride=1, padding=2, count_include_pad=False)
    blend = 0.95 * interior.pow(5)

    @torch.no_grad()
    def initializer(m_t, y):
        # Encode only the measured pixels, with zero in the missing region in signed RGB.
        rgb = y.new_zeros((*y.shape[:2], keep.numel()))
        rgb.index_copy_(2, forward.visible, 2 * y - 1)
        vae = model.pipe.vae
        z = vae.encode(rgb.unflatten(2, keep.shape)).latent_dist.mode() * vae.config.scaling_factor
        return m_t + blend * (z - m_t)

    return forward, initializer, coverage


def fitted_inpainting(model, keep):
    """Fitted-mode GLINT uses signed RGB for both the likelihood and encoder proposal."""
    from .fitted_likelihood import encoder_proposal

    forward = Inpainting(model.decode, keep)
    coverage = torch.nn.functional.avg_pool2d(keep.float()[None, None], 8, stride=8)

    def encode(rgb):
        vae = model.pipe.vae
        return vae.encode(rgb).latent_dist.mode() * vae.config.scaling_factor

    def initializer(m_t, y):
        return encoder_proposal(m_t, encode, y, keep)

    return forward, initializer, coverage
