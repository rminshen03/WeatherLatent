#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.venv/bin/python scripts/run_synthetic_weather.py --dataset caiso --config configs/revision/spatial_weather_v1/expanded_equal/weather.json
for region in dataset_a dataset_b; do
  .venv/bin/python scripts/run_synthetic_weather.py --dataset "$region" --config configs/revision/synthetic_weather_v2.json
done
.venv/bin/python scripts/run_external_world.py --suite-config configs/revision/spatial_weather_v1/expanded_equal/suite.json --dataset caiso --gpu 0
.venv/bin/python scripts/run_caiso32_baselines.py
for region in dataset_a dataset_b; do
  .venv/bin/python scripts/run_external_baselines.py --dataset "$region" --gpu 0
  .venv/bin/python scripts/run_external_world.py --dataset "$region" --gpu 0
done
.venv/bin/python scripts/report_main_panel_v2.py --from-local
.venv/bin/python scripts/audit_synthetic_weather_repro.py --from-local
