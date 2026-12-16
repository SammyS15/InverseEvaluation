import argparse
import glob
import json
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL = os.path.expanduser("~/nsps_local")
METHODS = ["gd", "adam", "prox"]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Gradient descent, Adam and the image prox on top of the NSPS posterior samples. Runs samples "
                    "0-3 of every fiducial, then samples 4-7 of every fiducial, and so on. Stop with Ctrl-C at any "
                    "time and rerun the same command to resume.")
    parser.add_argument("--images", nargs="+", default=None,
                        help="fiducials such as i000 i001 (default: every one with an nsps_posterior.npz)")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS, help="methods to run, in order")
    parser.add_argument("--block", type=int, default=4, help="samples per fiducial in each round")
    parser.add_argument("--rounds", type=int, default=0, help="number of rounds to run (0: all samples)")
    parser.add_argument("--steps", type=int, default=500, help="gd and adam: optimiser steps per sample")
    parser.add_argument("--adam_lr", type=float, default=0.003, help="adam learning rate (the cluster runs used 0.1)")
    parser.add_argument("--gd_lr", type=float, default=1.9, help="gd step in units of 1 / largest curvature")
    parser.add_argument("--report_every", type=int, default=10, help="steps between log lines and checkpoints")
    parser.add_argument("--power_iterations", type=int, default=20, help="gd: iterations to estimate the curvature")
    parser.add_argument("--seed", type=int, default=12, help="seed of the curvature estimate")
    parser.add_argument("--data", default=os.path.join(REPO, "data", "sa1b16_256x256_sigma0.1"), help="data folder")
    parser.add_argument("--out", default=os.path.join(REPO, "results", "optimizers"), help="output folder")
    parser.add_argument("--nsps_code", default=os.path.join(LOCAL, "NSPS_Optimized"), help="folder with model.py")
    parser.add_argument("--biflow_repo", default=os.path.join(LOCAL, "BiFlow"), help="BiFlow code")
    parser.add_argument("--biflow_checkpoint", default=os.path.join(LOCAL, "models", "BiFlow-B-2"),
                        help="BiFlow-B-2 checkpoint folder")
    parser.add_argument("--vae", default=os.path.expanduser("~/Downloads/Noise_Quantization/models/sd-vae-ft-mse-flax"),
                        help="Flax sd-vae-ft-mse folder")
    return parser.parse_args()


def unit(images):
    return np.clip((images + 1) / 2, 0, 1)


def psnr_observed(images, clean, mask):
    error = (np.round(unit(images) * 255) / 255 - unit(clean)) ** 2 * mask
    return -10 * np.log10(error.sum(axis=(1, 2, 3)) / (mask.sum() * images.shape[1]))


def save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path[:-len(".npz")] + ".tmp.npz"
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def load_npz(path):
    if not os.path.exists(path):
        return None
    with np.load(path) as saved:
        return {key: np.array(saved[key]) for key in saved.files}


class Fiducial:
    def __init__(self, data, name):
        self.name = name
        truth = load_npz(os.path.join(data, name, "truth.npz"))
        self.cloud = load_npz(os.path.join(data, name, "nsps_posterior.npz"))
        if self.cloud is None:
            raise SystemExit(f"{name} has no nsps_posterior.npz")
        self.config = json.loads(str(truth["config"]))
        self.sigma = float(self.config["sigma"])
        self.x_true = np.asarray(truth["x_true"], np.float64)
        self.y = np.asarray(truth["y"], np.float64)
        self.mask = np.asarray(truth["mask"], np.float64)
        self.res_sq_truth = float(np.sum((self.y - self.mask * self.x_true) ** 2))
        self.total = len(self.cloud["eps"])

    def res_sq(self, images):
        return np.sum((self.y - self.mask * images) ** 2, axis=(1, 2, 3))


def store(out, method, fiducial, indices, images, eps, settings):
    path = os.path.join(out, method, fiducial.name, "posterior.npz")
    new = {"sample_index": np.asarray(indices), "x": images.astype(np.float32), "res_sq": fiducial.res_sq(images),
           "psnr_obs": psnr_observed(images, fiducial.x_true, fiducial.mask)}
    if eps is not None:
        new["eps"] = np.asarray(eps, np.float32)
    old = load_npz(path)
    if old is not None:
        new = {key: np.concatenate([old[key], value]) for key, value in new.items()}
    save_npz(path, settings=json.dumps(settings), **new)
    save_npz(os.path.join(out, method, "fiducials_unit", f"{fiducial.name}.npz"),
             x_true=unit(fiducial.x_true).astype(np.float32), samples=unit(new["x"]).astype(np.float32),
             mask=fiducial.mask.astype(np.float32))


def stored_count(out, method, name, settings):
    saved = load_npz(os.path.join(out, method, name, "posterior.npz"))
    if saved is None:
        return 0
    if json.loads(str(saved["settings"])) != settings:
        raise SystemExit(f"{out}/{method}/{name} was made with different settings "
                         f"({saved['settings']}); use another --out")
    return len(saved["sample_index"])


def main():
    args = parse_arguments()
    started = time.time()
    names = args.images or sorted(os.path.basename(os.path.dirname(path))
                                  for path in glob.glob(os.path.join(args.data, "i*", "nsps_posterior.npz")))
    fiducials = [Fiducial(args.data, name) for name in names]
    if not fiducials:
        raise SystemExit(f"no nsps_posterior.npz under {args.data}")
    model_settings = {(f.config["class_label"], f.config["guidance"]) for f in fiducials}
    if len(model_settings) != 1:
        raise SystemExit("fiducials use different class labels or guidance; run them separately with --images")

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import jax
    import jax.numpy as jnp
    import optax
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, args.nsps_code)
    from model import BiFlowSD

    class_label, guidance = model_settings.pop()
    model = BiFlowSD(args.biflow_repo, args.biflow_checkpoint, args.vae, class_label, guidance)
    params = model.params

    def log(text):
        print(f"{(time.time() - started) / 3600:7.2f}h {text}", flush=True)

    def res_sq_one(eps, y, mask):
        x = model.render(params, eps[None])[0]
        return jnp.sum((y - mask * x.astype(jnp.float64)) ** 2)

    value_and_gradient = jax.jit(jax.vmap(jax.value_and_grad(res_sq_one), in_axes=(0, None, None)))
    render_batch = jax.jit(lambda eps: model.render(params, eps))

    @jax.jit
    def hessian_vector(point, vector, y, mask):
        return jax.jvp(lambda e: jax.grad(res_sq_one)(e, y, mask), (point,), (vector,))[1]

    def evaluate(eps, fiducial):
        values, gradients = value_and_gradient(jnp.asarray(eps), jnp.asarray(fiducial.y), jnp.asarray(fiducial.mask))
        return np.asarray(values), np.asarray(gradients)

    def gd_step_size(fiducial):
        path = os.path.join(args.out, "gd", fiducial.name, "curvature.json")
        if os.path.exists(path):
            with open(path) as handle:
                return args.gd_lr / json.load(handle)["curvature"]
        res_sq = fiducial.cloud["res_sq"]
        median = int(np.argsort(res_sq)[len(res_sq) // 2])
        point = jnp.asarray(fiducial.cloud["eps"][median], jnp.float32)
        vector = np.random.default_rng(args.seed).normal(size=point.shape).astype(np.float32)
        vector /= np.linalg.norm(vector)
        for _ in range(args.power_iterations):
            product = vector + np.asarray(hessian_vector(point, jnp.asarray(vector), jnp.asarray(fiducial.y),
                                                         jnp.asarray(fiducial.mask))) / (2 * fiducial.sigma ** 2)
            curvature = float(np.linalg.norm(product))
            vector = (product / curvature).astype(np.float32)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            json.dump({"curvature": curvature, "median_sample": median}, handle)
        log(f"{fiducial.name} largest curvature {curvature:.4g}")
        return args.gd_lr / curvature

    def descend(method, fiducial, indices):
        label = f"{method:4s} {fiducial.name} samples {indices[0]}-{indices[-1]}"
        checkpoint = os.path.join(args.out, method, fiducial.name, "checkpoint.npz")
        eps = np.asarray(fiducial.cloud["eps"][indices], np.float32)
        optimizer = optax.adam(args.adam_lr) if method == "adam" else None
        optimizer_state = optimizer.init(jnp.asarray(eps)) if optimizer else None
        step_size = gd_step_size(fiducial) if method == "gd" else None
        step, alive = 0, np.ones(len(indices), bool)
        saved = load_npz(checkpoint)
        if saved is not None and np.array_equal(saved["sample_index"], indices):
            eps, step, alive = saved["eps"], int(saved["step"]), saved["alive"]
            if optimizer:
                structure = jax.tree_util.tree_structure(optimizer_state)
                optimizer_state = jax.tree_util.tree_unflatten(
                    structure, [jnp.asarray(saved[f"leaf_{i}"]) for i in range(structure.num_leaves)])
            log(f"{label} resuming at step {step}")
        res_sq, gradient = evaluate(eps, fiducial)
        while step < args.steps and alive.any():
            direction = eps + gradient / (2 * fiducial.sigma ** 2)
            if optimizer:
                update, optimizer_state = optimizer.update(jnp.asarray(direction, jnp.float32), optimizer_state)
                update = np.asarray(update)
            else:
                update = -step_size * direction
            trial = (eps + update * alive[:, None, None]).astype(np.float32)
            trial_res_sq, trial_gradient = evaluate(trial, fiducial)
            finite = np.isfinite(trial_res_sq) & np.all(np.isfinite(trial_gradient), axis=(1, 2))
            if not np.all(finite | ~alive):
                log(f"{label} step {step + 1}: non-finite sample frozen at its last good point")
            alive &= finite
            eps = np.where(alive[:, None, None], trial, eps)
            res_sq = np.where(alive, trial_res_sq, res_sq)
            gradient = np.where(alive[:, None, None], trial_gradient, gradient)
            step += 1
            if step % args.report_every == 0 or step == args.steps:
                log(f"{label} step {step:4d}/{args.steps} excess mean {res_sq.mean() - fiducial.res_sq_truth:+10.2f}")
                leaves = jax.tree_util.tree_leaves(optimizer_state) if optimizer else []
                save_npz(checkpoint, sample_index=np.asarray(indices), eps=eps, step=step, alive=alive,
                         **{f"leaf_{i}": np.asarray(leaf) for i, leaf in enumerate(leaves)})
        return eps, np.asarray(render_batch(jnp.asarray(eps))), checkpoint

    def image_prox(fiducial, indices):
        x = np.asarray(fiducial.cloud["x"], np.float64)
        noise_level = fiducial.sigma ** 2 * fiducial.mask.sum() * x.shape[1]
        gamma = max(float(np.sqrt(fiducial.res_sq(x).mean() / noise_level) - 1), 0.0)
        chosen = x[indices]
        return chosen + gamma / (1 + gamma) * fiducial.mask * (fiducial.y - chosen)

    all_rounds = max(int(np.ceil(f.total / args.block)) for f in fiducials)
    rounds = min(args.rounds or all_rounds, all_rounds)
    log(f"{len(fiducials)} fiducials ({' '.join(names)}), {rounds} rounds of {args.block} samples, "
        f"methods {' '.join(args.methods)}, {args.steps} steps")
    settings = {"nsps": {}, "prox": {}, "gd": {"steps": args.steps, "lr": args.gd_lr},
                "adam": {"steps": args.steps, "lr": args.adam_lr}}

    for round_number in range(rounds):
        for fiducial in fiducials:
            first = round_number * args.block
            last = min(first + args.block, fiducial.total)
            if first >= last:
                continue
            indices = list(range(first, last))
            for method in ["nsps"] + args.methods:
                done = stored_count(args.out, method, fiducial.name, settings[method])
                if done >= last:
                    continue
                if done != first:
                    raise SystemExit(f"{args.out}/{method}/{fiducial.name} holds {done} samples but round "
                                     f"{round_number + 1} starts at {first}; use the same --block as before")
                eps, checkpoint = None, None
                if method == "nsps":
                    images, eps = fiducial.cloud["x"][indices], fiducial.cloud["eps"][indices]
                elif method == "prox":
                    images = image_prox(fiducial, indices)
                else:
                    eps, images, checkpoint = descend(method, fiducial, indices)
                store(args.out, method, fiducial, indices, images, eps, settings[method])
                if checkpoint and os.path.exists(checkpoint):
                    os.remove(checkpoint)
                log(f"{method:4s} {fiducial.name} samples {first}-{last - 1} saved | excess mean "
                    f"{fiducial.res_sq(images).mean() - fiducial.res_sq_truth:+10.2f} | PSNR_obs "
                    f"{psnr_observed(images, fiducial.x_true, fiducial.mask).mean():6.3f}")
        log(f"round {round_number + 1}/{rounds} complete")


if __name__ == "__main__":
    main()
