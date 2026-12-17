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
