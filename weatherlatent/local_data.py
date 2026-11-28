"""Authorized local utility configuration; no identity mapping is distributed."""
import copy
import json
import os
from pathlib import Path
import pandas as pd

UTILITY_DATASETS=('dataset_a','dataset_b')


def local_entry(dataset):
    if dataset not in UTILITY_DATASETS:raise ValueError('Unknown utility dataset identifier')
    path=Path(os.environ.get('WEATHERLATENT_LOCAL_CONFIG','.local/datasets.json'))
    if not path.is_file():
        raise FileNotFoundError('Provide an authorized local configuration via WEATHERLATENT_LOCAL_CONFIG; see configs/local_data.example.json')
    entry=json.loads(path.read_text()).get('datasets',{}).get(dataset)
    if not isinstance(entry,dict):raise ValueError('Local configuration lacks the requested dataset identifier')
    return entry


def calendar_timezone(dataset):
    return None if dataset=='caiso' else local_entry(dataset)['calendar_timezone']


def resolve_weather_config(config,dataset):
    config=copy.deepcopy(config)
    if dataset in UTILITY_DATASETS:
        entry=local_entry(dataset)
        required=['csv_path','calendar_timezone','weather_fit_end','load_train_start','validation_start','test_start']
        if any(k not in entry or str(entry[k]).startswith('<') for k in required):
            raise ValueError('Complete the authorized local dataset configuration before generating weather')
        config['datasets'][dataset].update(entry)
    return config


def read_utility_frame(dataset,spec=None):
    spec=local_entry(dataset) if spec is None else spec
    frame=pd.read_csv(spec['csv_path'])
    for key,value in spec.get('row_filter',{}).items():frame=frame[frame[key]==value].copy()
    index=pd.to_datetime(frame[spec.get('time_column','datetime')])
    if index.dt.tz is None:
        index=index.dt.tz_localize(spec.get('input_timezone',spec['calendar_timezone']))
    index=index.dt.tz_convert(spec['calendar_timezone']).dt.tz_localize(None)
    frame=frame.rename(columns=spec.get('column_map',{}));frame.index=pd.DatetimeIndex(index)
    columns=['load','temperature','humidity','cloud','wind']
    if 'precipitation' in frame:columns.append('precipitation')
    return frame[columns]
