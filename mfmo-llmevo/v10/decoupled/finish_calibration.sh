#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=mfmo-llmevo OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin=/home/txw/miniconda3/envs/Conda3_10/bin/python
for n in 10 15 20 25 30; do
  path="mfmo-llmevo/results/v10_calibration_k5_${n}sources_20261212"
  while [ "$(find "$path" -name result.json -type f | wc -l)" -lt 36 ]; do sleep 30; done
done
"$python_bin" -m v10.decoupled.cross_summary
"$python_bin" -m v10.decoupled.observed_reference
"$python_bin" -m v10.decoupled.compare_observed_reference
