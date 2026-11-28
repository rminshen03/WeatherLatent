"""Audit authorized local origins without disclosing utility provenance."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from weatherlatent.local_data import calendar_timezone

ROOT=Path(json.loads(Path('configs/revision/main_panel_v2.json').read_text())['output'])
MODELS={'xgboost':'XGBoost','lstm':'LSTM','transformer':'Transformer','deepar':'DeepAR','timexer':'TimeXer adapted','chronos2':'Chronos-2 zero-shot'}
VARIANTS={'Base':'RSSM','StateOnly':'I1 only','FutureOnlyComplement':'I2 only','StateComplement':'WeatherLatent'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--from-local',action='store_true');args=parser.parse_args()
    if not args.from_local:
        print('Use --from-local to audit authorized local artifacts. Audit outputs stay local.');return
    ROOT.mkdir(parents=True,exist_ok=True)
    panel=json.loads(Path('configs/revision/main_panel_v2.json').read_text());splits=[];checks=[]
    for dataset,entry in panel['datasets'].items():
        dc=json.loads(Path(entry['load_config']).read_text());parent=Path(dc['output']);suite=Path(entry['suite_output'])/dataset
        with np.load(dc['windows']) as w:
            for split in ['train','validation','test']:
                ids=np.flatnonzero(w['splits']==split);dates=pd.to_datetime(w['seconds'][ids],unit='s',utc=True)
                dates=dates.tz_localize(None) if dataset=='caiso' else dates.tz_convert(calendar_timezone(dataset))
                splits.append(dict(dataset=dataset,split=split,n_origins=len(ids),first_origin=str(dates.min()),last_origin=str(dates.max()),first_scored_target=str(dates.min()+pd.Timedelta(hours=1)),last_scored_target=str(dates.max()+pd.Timedelta(hours=24))))
            mask=w['splits']=='test';expected=w['seconds'][mask];truth=w['actual'][mask,1:]
        files={label:parent/f'pilot/{key}/ordinary_calibration/rolling_Ridge_copula_forecasts.npz' for key,label in MODELS.items()}
        files.update({label:suite/f'mechanisms/pilot/full/{key}_forecasts.npz' for key,label in VARIANTS.items()})
        for method,path in files.items():
            with np.load(path) as a:
                np.testing.assert_array_equal(a['seconds'],expected);np.testing.assert_allclose(a['actual'],truth,atol=1e-6)
                checks.append(dict(dataset=dataset,method=method,n_evaluated_origins=len(expected),matches_test_windows=True,predictions=str(path)))
    private=Path('.local/evaluation');private.mkdir(parents=True,exist_ok=True)
    split_frame=pd.DataFrame(splits);check_frame=pd.DataFrame(checks)
    split_frame.to_csv(private/'all_split_dates.csv',index=False);check_frame.to_csv(private/'all_evaluation_origins.csv',index=False)
    # Exact metadata for public data can retain its original convention.
    split_frame[split_frame.dataset=='caiso'].to_csv(ROOT/'synthetic_weather_split_dates.csv',index=False)
    check_frame[check_frame.dataset=='caiso'].to_csv(ROOT/'synthetic_weather_evaluation_origins.csv',index=False)
    print('Local origins verified; only public-dataset dates and counts were exported.')


if __name__=='__main__':main()
