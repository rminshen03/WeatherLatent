"""Evaluate authorized local runs and write local-only tables."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.report_external_suite import score
from weatherlatent.disclosure import public_metrics,public_table,UTILITY_DATASETS

ROOT=Path(json.loads(Path('configs/revision/main_panel_v2.json').read_text())['output'])
MODELS={'xgboost':'XGBoost','lstm':'LSTM','transformer':'Transformer','deepar':'DeepAR','timexer':'TimeXer adapted','chronos2':'Chronos-2 zero-shot'}
VARIANTS={'Base':'World base','StateOnly':'I1 only','FutureOnlyComplement':'I2 only','StateComplement':'WeatherLatent'}
LABELS={'caiso':'CAISO','dataset_a':'Dataset A','dataset_b':'Dataset B'}


def export_from_local():
    config=json.loads(Path('configs/revision/main_panel_v2.json').read_text())
    main=[];ablation=[];states={};private=[]
    for dataset,entry in config['datasets'].items():
        dc=json.loads(Path(entry['load_config']).read_text());parent=Path(dc['output']);suite=Path(entry['suite_output'])/dataset
        with np.load(dc['windows']) as w:expected=w['seconds'][w['splits']=='test'];truth=w['actual'][w['splits']=='test',1:]
        files={label:parent/f'pilot/{key}/ordinary_calibration/rolling_Ridge_copula_forecasts.npz' for key,label in MODELS.items()}
        files.update({label:suite/f'mechanisms/pilot/full/{key}_forecasts.npz' for key,label in VARIANTS.items()})
        rows=[]
        for label,path in files.items():
            if not path.is_file():raise FileNotFoundError('Run all configured models and ablations before publishing aggregate metrics')
            per,t,y=score(path,label,dataset);np.testing.assert_array_equal(t,expected);np.testing.assert_allclose(y,truth,atol=1e-6)
            per['dataset']=dataset;private.append(per)
            avg=per.groupby('month')[['MAE','MSE','MAPE','CRPS']].mean().mean()
            rows.append(dict(method=label,**avg.to_dict()))
        values=public_metrics(pd.DataFrame(rows).set_index('method'),dataset)
        order=list(MODELS.values())+['RSSM','WeatherLatent'];v=values.loc[order].reset_index();v.insert(0,'dataset',dataset);main.append(v)
        order=['RSSM','I1 only','I2 only','WeatherLatent'];v=values.loc[order].reset_index();v.insert(0,'dataset',dataset);ablation.append(v)
        states[dataset]={'status':'completed','missing':[]}
        if dataset=='caiso':states[dataset]['origins']=len(expected)
        else:states[dataset]['evaluation_metadata']='withheld pending data-owner approval'
    # Raw per-origin errors and dates never enter the public results directory.
    private_dir=Path('.local/evaluation');private_dir.mkdir(parents=True,exist_ok=True)
    pd.concat(private,ignore_index=True).to_csv(private_dir/'per_origin.csv',index=False)
    pd.concat(main,ignore_index=True).to_csv(ROOT/'main_table.csv',index=False)
    pd.concat(ablation,ignore_index=True).to_csv(ROOT/'ablation.csv',index=False)
    (ROOT/'status.json').write_text(json.dumps(dict(status='completed',regions=states),indent=2)+'\n')


def render():
    main=pd.read_csv(ROOT/'main_table.csv');ablation=pd.read_csv(ROOT/'ablation.csv')
    text='# Core experimental results\n\nSeed42;168h history;24h forecast;6h updates;100 scenarios. Lower is better. Scores are averaged within months, then equally across months.\n\n'
    text+='CAISO uses original MW/MW² units and conventional MAPE(%). Dataset A/B use dimensionless indices:100*M/M_RSSM, separately for every metric and dataset. RSSM is100; values below100 improve over that baseline. Utility absolute errors, baseline values and conversion factors are withheld.\n\n'
    for dataset,label in LABELS.items():
        frame=main[main.dataset==dataset].set_index('method');relative=dataset in UTILITY_DATASETS
        if relative:
            assert (frame.loc['RSSM',['MAE','MSE','MAPE','CRPS']].to_numpy(float)==100).all()
            assert set(frame.scale)=={'RSSM-relative index (100)'}
        text+=f'## {label}\n\n'+public_table(frame,relative)+'\n### Component ablation\n\n'
        text+=public_table(ablation[ablation.dataset==dataset].set_index('method'),relative)+'\n'
    text+='These are single-seed simulated-weather experiments. The32-station CAISO input was followed up after earlier spatial tests.\n'
    (ROOT/'summary.md').write_text(text)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--from-local',action='store_true',help='Recompute from authorized local data; publish utility ratios only');args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    export_from_local()
    render();print('Evaluation outputs saved locally; no result files are tracked for publication.')


if __name__=='__main__':main()
