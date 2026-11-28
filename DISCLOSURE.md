# Utility dataset disclosure policy

Dataset A and Dataset B are two city-level aggregate electricity-demand datasets provided by utilities. Identifiers are consistent across the paper, code, tables and supplementary materials. Their identity mapping is held separately by authorized personnel and is never committed.

| Item | Public release rule |
|---|---|
| Identity | Do not publish utility-city names, transliterations, administrative codes, utility names, site identifiers, coordinates or dataset-specific weather query parameters. This restriction concerns the two confidential utility datasets; public CAISO data retain their public provenance. |
| Records and predictions | Raw load, hourly truth, per-origin predictions, residual trajectories and statistics that reveal demand scale remain within authorized storage. Any public illustration must use clearly labelled schematic data. |
| Metrics | For each utility dataset and each metric, publish only `100*M/M_RSSM`. RSSM is100 independently for MAE, MSE, MAPE and CRPS. Do not publish the original baseline, absolute errors or conversion factors. An indexed MAPE is dimensionless and must not be labelled as MAPE(%). Public datasets retain their original units. |
| Reproducibility | Publish algorithms, hyperparameters, forecast-vintage alignment, prediction horizons, metric definitions and evaluation procedure. Utility dates, origin counts, timezones and missingness patterns require data-owner approval, considering combinations of fields. No such approval is currently recorded, so these utility fields are withheld. |
| Configuration | Use only `dataset_a` and `dataset_b` in public filenames, keys and examples. Provide private paths, input-column mappings, calendar parameters, filters and splits through an authorized local configuration. |
| Release checks | Check README, RESULTS, configurations, CSV/JSON, plots, logs, model artifacts, file metadata and the reachable Git history, tags and Release assets. Private generated artifacts are not release inputs. |

This is a code-only release: no experimental result files are committed. Authorized local evaluation may use absolute units internally; the evaluation exporter normalizes only after aggregation using the same dataset's RSSM reference, and writes outputs under `.local/`, which is excluded from Git. The paper follows the disclosure rules above.

Earlier versions were public. Updating files and replacing the reachable release history reduces continued disclosure but cannot revoke copies, clones, forks, cached pages or content addressed by previously published commit links. Contact the hosting provider if cached historical content must also be removed. Do not describe this release as guaranteeing that all prior disclosure has been withdrawn.
