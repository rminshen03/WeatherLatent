# Data setup

CAISO is a public-data experiment. Supply `data/external/powerpredict/processed/ca_load_2019_2023.csv` with `datetime` and `load_mw`, and the32 single-station hourly weather files listed in `configs/revision/spatial_weather_v1/expanded_equal/stations.csv`. Preserve original fixedPST load labels. Source station weather is mapped from UTC to fixedPST by subtracting8h.

Dataset A and Dataset B are city-level aggregate demand datasets provided by utilities. Raw load, hourly truth, per-origin predictions, residual trajectories, scale statistics and identifying metadata are not distributed. Arrange authorized access with the data owners.

Copy `configs/local_data.example.json` to `.local/datasets.json` and fill it privately. `WEATHERLATENT_LOCAL_CONFIG` can point to another authorized local configuration. Each dataset entry supplies its local CSV path, input-column mapping, calendar handling and chronological split boundaries. The standardized frame contains `datetime`, `load`, `temperature`, `humidity`, `cloud`, and `wind`; optional precipitation is supported. A private `row_filter` may select a record group from an authorized multi-series source. No identity mapping belongs in this repository.

Utility training and prediction artifacts stay under `.local/`, which is ignored by Git. Public exports contain only metrics normalized independently to the corresponding RSSM baseline=100. No absolute baseline values or conversion factors are exported. No exact utility split dates, origin counts, timezones or missing-data patterns are currently approved for public disclosure.

Chronos-2 weights must be obtained separately at the configured pretrained-model path. Generated prediction archives and checkpoints are not part of the public release.
