#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GD=${GD:-results/optimizers/gd}
for posterior in "$GD"/i*/posterior.npz; do
    [ -e "$posterior" ] || continue
    cp "$posterior" "data/sa1b16_256x256_sigma0.1/$(basename "$(dirname "$posterior")")/nsps_gd_posterior.npz"
done

options=()
if [ -n "${REFERENCE:-}" ] && [ -n "${CLIP:-}" ]; then
    options=(--reference "$REFERENCE" --clip "$CLIP")
fi

python -m glint_vs_nsps --methods NSPS GLINT --out results ${options[@]+"${options[@]}"}
python -m glint_vs_nsps --methods NSPS NSPS+GD --out results/nsps_vs_gd ${options[@]+"${options[@]}"}
