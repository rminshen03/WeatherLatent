# Third-party dependencies

Third-party source trees and model weights are not redistributed in this package.

- TimeXer: https://github.com/thuml/TimeXer ; development source commit `76011909357972bd55a27adba2e1be994d81b327`. Clone to `upstream/TimeXer` and check out that commit before using the adapted baseline. Follow the upstream licensing terms.
- LatentTSF: https://github.com/Muyiiiii/LatentTSF ; earlier reproduction only, not the selected WeatherLatent backbone. Historical scripts require its separate source checkout under `upstream/LatentTSF`.
- Chronos-2: pretrained model referenced by the load config at `data/pretrained/chronos-2`; install `chronos-forecasting` in the isolated Chronos environment and obtain the weights subject to their original terms.
- DeepAR: GluonTS library implementation; TimeXer is adapted to the future-weather feature interface. Any retained historical TFT scripts use PyTorch Forecasting.

Dependency versions do not grant redistribution rights to data or weights.
