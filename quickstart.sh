#!/usr/bin/env bash
# Train five small CAPE policies and evaluate them on the complete synthetic test split.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

python -m cape.synthetic
python -m cape.curve --quick --alphas 0.006
