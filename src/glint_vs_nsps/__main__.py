import argparse
from pathlib import Path

import matplotlib

from .data import DATA, OUT
from .metrics import evaluate
from .plots import plot_grids, plot_metrics, plot_samples


def main():
    parser = argparse.ArgumentParser(prog="python -m glint_vs_nsps", description="Score and plot posterior samples.")
    parser.add_argument("--methods", nargs="+", default=["NSPS", "GLINT"],
                        help="NAME reads data/iNNN/name_posterior.npz; NAME=folder reads folder/iNNN/posterior.npz")
    parser.add_argument("--data", type=Path, default=DATA, help="folder with one iNNN directory per fiducial")
    parser.add_argument("--out", type=Path, default=OUT, help="output folder for metrics and figures")
    parser.add_argument("--reference", default=None, help="CMMD reference images; CMMD is skipped without it")
    parser.add_argument("--clip", default=None, help="CLIP ViT-L/14@336 folder; CMMD is skipped without it")
    parser.add_argument("--n_samples", type=int, default=10, help="posterior samples shown in the figures")
    parser.add_argument("--only", choices=["metrics", "plots"], default=None, help="run just one of the two steps")
    args = parser.parse_args()
    matplotlib.use("Agg")
    methods = {name: folder or None for name, _, folder in (item.partition("=") for item in args.methods)}
    if args.only != "plots":
        for row in evaluate(methods, args.out, args.data, args.reference, args.clip):
            print(row)
        plot_metrics(args.out)
    if args.only != "metrics":
        plot_grids(methods, args.out, args.data, n_samples=args.n_samples)
        plot_samples(methods, args.out, args.data, n_samples=args.n_samples)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
