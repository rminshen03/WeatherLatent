"""Public utility metrics are dimensionless RSSM-relative indices only."""
import numpy as np

METRICS=('MAE','MSE','MAPE','CRPS')
UTILITY_DATASETS=('dataset_a','dataset_b')


def public_metrics(frame,dataset):
    out=frame.copy()
    if dataset in UTILITY_DATASETS:
        reference='World base' if 'World base' in out.index else 'RSSM'
        if reference not in out.index:raise ValueError('RSSM baseline required before any utility metric can be exported')
        baseline=out.loc[reference,list(METRICS)].to_numpy(float)
        if not np.all(np.isfinite(baseline)&(baseline>0)):raise ValueError('Invalid RSSM baseline')
        out.loc[:,list(METRICS)]=100*out.loc[:,list(METRICS)].to_numpy(float)/baseline
        out['scale']='RSSM-relative index (100)'
    elif dataset=='caiso':out['scale']='original units'
    else:raise ValueError('Unrecognized dataset identifier; refuse public export')
    out=out.rename(index={'World base':'RSSM'})
    out.loc[:,list(METRICS)]=out.loc[:,list(METRICS)].round(4)
    return out


def public_table(frame,relative=False):
    headers=['MAE index','MSE index','MAPE index','CRPS index'] if relative else ['MAE','MSE','MAPE (%)','CRPS']
    text='| Model | '+' | '.join(headers)+' |\n|---|---:|---:|---:|---:|\n'
    for name,row in frame.iterrows():
        text+='| '+str(name)+' | '+' | '.join(f'{float(row[k]):,.2f}' for k in METRICS)+' |\n'
    return text
