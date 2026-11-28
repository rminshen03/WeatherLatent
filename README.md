# WeatherLatent

Code for rolling weather-conditioned electricity demand forecasting, combining a response RSSM with task-guided state revision and response-complementary distribution revision.

## Experimental settings

| Item | Setting |
|---|---|
| Datasets | CAISO, Dataset A, Dataset B |
| History / forecast horizon |168h /24h |
| Update interval |6h |
| Forecast scenarios |100 |
| Random seed |42 |
| RSSM hidden / latent dimensions |76 /4, plus a load-response state |
| Backbone training budget |40 epochs |
| Evaluation metrics |MAE, MSE, MAPE, CRPS |
| Baselines |XGBoost, LSTM, Transformer, DeepAR, adapted TimeXer, zero-shot Chronos-2 |
| Ablations |RSSM, state revision only, distribution revision only, both |

CAISO uses32 equal-weight weather stations. Synthetic weather models are frozen before downstream load training and issue leads0–30 every6h. Current leads0–24 align with previous-issue leads6–30; load evaluation uses leads1–24. The weather predictor uses120 XGBoost trees, depth4, learning rate0.05. Full hyperparameters are in `configs/`.

## Setup and execution

Use Python3.11+ and a CUDA-compatible PyTorch installation:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-main.txt
python3 -m venv .venv-reference
.venv-reference/bin/pip install -r requirements-reference.txt
python3 -m venv .venv-chronos
.venv-chronos/bin/pip install -r requirements-chronos.txt
```

Prepare data following [data setup](data/README.md) and obtain the [third-party dependencies](THIRD_PARTY.md). Then run:

```bash
bash scripts/run_core_experiments.sh
```

Model code is in `weatherlatent/`; training and evaluation entry points are in `scripts/`. Evaluation outputs remain local and are excluded from Git.

## Utility data availability

Dataset A and Dataset B contain city-level aggregate electricity demand provided by utilities. Access requires authorization from the respective data owners. Private paths, identity mappings, split dates and calendar parameters are supplied through `.local/datasets.json` or `WEATHERLATENT_LOCAL_CONFIG`; see `configs/local_data.example.json`.

This code-only repository contains no experimental results, raw records, predictions or checkpoints. The [disclosure policy](DISCLOSURE.md) defines the paper's utility-metric convention: each dataset's RSSM baseline=100, with no absolute values or conversion factors disclosed. Utility identities and detailed evaluation metadata remain private.
