from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data/sa1b16_256x256_sigma0.1"
OUT = REPO / "results"


def method_folders(methods):
    if isinstance(methods, str):
        methods = [methods]
    if isinstance(methods, dict):
        return dict(methods)
    return {name: None for name in methods}


def posterior_paths(name, folder, data):
    if folder is None:
        paths = Path(data).glob(f"i[0-9]*/{name.lower().replace('+', '_')}_posterior.npz")
    else:
        paths = Path(folder).glob("i[0-9]*/posterior.npz")
    return {path.parent.name: path for path in sorted(paths)}


def find_methods(methods, data):
    found = {}
    for name, folder in method_folders(methods).items():
        paths = posterior_paths(name, folder, data)
        if paths:
            found[name] = paths
        else:
            print(f"WARNING: no posterior files for {name}, skipping it", flush=True)
    if not found:
        raise SystemExit(f"no posterior files for any of {list(method_folders(methods))}")
    return found


def load_samples(path):
    with np.load(path) as saved:
        samples = saved["x"]
        index = saved["sample_index"] if "sample_index" in saved.files else np.arange(len(samples))
    order = np.argsort(index)
    return samples[order], index[order]


def load_truth(data, fiducial):
    with np.load(Path(data) / fiducial / "truth.npz") as saved:
        return {key: saved[key] for key in saved.files}


def to_unit(images):
    return np.clip((images + 1) / 2, 0, 1).astype(np.float32)
