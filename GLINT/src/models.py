"""Select a GLINT prior without importing PyTorch during a dataset dry run."""
import os
from pathlib import Path


MODEL_NAMES = {"sd": "sd", "sd15": "sd", "flux": "flux", "flux2": "flux"}
MODEL_CACHE = Path(__file__).resolve().parents[2] / "models" / "huggingface"


def add_model_argument(parser):
    parser.add_argument("--model", choices=MODEL_NAMES, default="sd",
                        help="SD 1.5 (sd, default) or FLUX.2 Klein Base 4B (flux).")


def _backend(model):
    if MODEL_NAMES.get(model) == "flux":
        if __package__:
            from . import flux
        else:
            import flux
        return flux, flux.MODEL

    if __package__:
        from . import stable_diffusion
    else:
        import stable_diffusion
    # Preserve the original Python API for local SD directories and Hub IDs.
    return stable_diffusion, stable_diffusion.MODEL if model in MODEL_NAMES else model


def _cache_dir():
    return os.environ.get("HF_HUB_CACHE") or str(MODEL_CACHE)


def download_model(model="sd"):
    """Populate the same Hub cache used by offline sampling."""
    backend, name = _backend(model)
    return backend.download(name, cache_dir=_cache_dir())


def load_model(model="sd", *, device=None, offline=False):
    import torch

    backend, name = _backend(model)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return backend.load(name, cache_dir=_cache_dir(), device=device, offline=offline)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download a GLINT prior for offline use.")
    add_model_argument(parser)
    print(download_model(parser.parse_args().model))
