"""Same mature Ridge and empirical copula protocol as existing strong references."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from weatherlatent.factor_diagnostics import mixture_scores


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--config',default='configs/revision/spatial_weather_v1/expanded_equal/load.json');args=parser.parse_args()
    c=json.loads(Path(args.config).read_text())
    source=Path(c['output'])/('smoke' if args.smoke else 'pilot')/args.model
    root=source/'ordinary_calibration';root.mkdir(parents=True,exist_ok=True)
    with np.load(source/'point_forecasts.npz') as f:a={k:f[k] for k in f.files}
    with np.load(c['windows']) as f:w={k:f[k] for k in f.files}
    lookup={int(t):i for i,t in enumerate(w['seconds'])};ids=np.array([lookup[int(t)] for t in a['seconds']])
    point=a['mean'];actual=a['actual'];times=a['seconds'];error=actual-point
    known=w['features'][ids,-24:];history=np.nan_to_num(w['target'][ids,:168],nan=0.)
    features=np.column_stack([point.mean(1),np.ptp(point,axis=1),np.abs(np.diff(point,axis=1)).max(1),
        np.abs(np.diff(point,axis=1)).mean(1),point[:,-1]-point[:,0],known[:,:,:12].mean(1),known[:,0,20:26],
        history[:,-1],history[:,-6:].mean(1),history[:,-24:].mean(1),np.abs(np.diff(history[:,-6:],axis=1)).mean(1)])
    delta=np.zeros_like(point);day=None;head=None;audit=[]
    for i,t in enumerate(times):
        if t//86400!=day:
            pool=np.flatnonzero((times+86400<=t-c['maturity_delay_hours']*3600)&(times>=t-c['calibration_window_days']*86400))
            head=None
            if len(pool)>=c['minimum_mature']:
                center=features[pool].mean(0);scale=np.maximum(features[pool].std(0),.05)
                head=Ridge(alpha=c['calibration_ridge_alpha']).fit((features[pool]-center)/scale/np.sqrt(features.shape[1]),error[pool])
            audit.append(dict(refit_seconds=int(t),n_mature=len(pool),last_target_seconds=int((times[pool]+86400).max()) if len(pool) else None,cutoff_seconds=int(t-c['maturity_delay_hours']*3600)))
            day=t//86400
        if head is not None:delta[i]=head.predict((features[i:i+1]-center)/scale/np.sqrt(features.shape[1]))[0]
    test=np.flatnonzero(a['splits']=='test');rows=[]
    for method in ['rolling_residual_copula','rolling_Ridge_copula']:
        rng=np.random.default_rng(c['sampling_seed']);paths=[]
        for i in test:
            pool=np.flatnonzero((times+86400<=times[i]-c['maturity_delay_hours']*3600)&(times>=times[i]-c['calibration_window_days']*86400))
            if len(pool)<c['minimum_mature']:
                pool=np.flatnonzero((a['splits']=='validation')&(times+86400<=times[i]-c['maturity_delay_hours']*3600))
            if not len(pool):raise ValueError('No mature residual history')
            assert (times[pool]+86400<=times[i]-c['maturity_delay_hours']*3600).all()
            if method=='rolling_Ridge_copula':
                library=error[pool]-delta[pool];library=library-library.mean(0);shift=delta[i]
            else:library=error[pool];shift=np.zeros(24)
            values=np.empty((c['samples'],24));u=(np.arange(c['samples'])[:,None]+rng.random((c['samples'],24)))/c['samples']
            prob=(np.arange(len(pool))+.5)/len(pool)
            for h in range(24):values[:,h]=np.interp(u[:,h],prob,np.sort(library[:,h]))
            template=library[rng.integers(len(pool),size=c['samples'])]
            ranks=np.argsort(np.argsort(template,axis=0,kind='stable'),axis=0,kind='stable')
            paths.append(np.take_along_axis(values,ranks,axis=0)+point[i]+shift)
        draws=np.stack(paths);sc=mixture_scores(draws,draws,actual[test],np.zeros(len(test)))
        np.savez_compressed(root/f'{method}_forecasts.npz',samples=draws,actual=actual[test],seconds=times[test])
        for k,i in enumerate(test):
            date=pd.Timestamp(int(times[i]),unit='s',tz='UTC')
            rows.append(dict(method=method,model=args.model,origin=str(date),month=date.month,**{key:float(v[k]) for key,v in sc.items()}))
    per=pd.DataFrame(rows);per.to_csv(root/'per_origin.csv',index=False)
    metrics=[key for key in per if key not in ['method','model','origin','month']]
    monthly=per.groupby(['method','month'])[metrics].mean();monthly.to_csv(root/'monthly.csv')
    average=monthly.groupby('method').mean();average.to_csv(root/'average.csv')
    pd.DataFrame(audit).to_csv(root/'maturity_ledger.csv',index=False)
    raw=pd.DataFrame(dict(month=pd.to_datetime(times[test],unit='s',utc=True).month,raw_point_mae=np.abs(error[test]).mean(1)))
    (root/'result.json').write_text(json.dumps(dict(status='completed',model=args.model,common_origins=len(test),samples=c['samples'],
        primary='rolling_Ridge_copula',native_point_mae_equal_month=float(raw.groupby('month').raw_point_mae.mean().mean()),
        scope='Same ordinary calibration and residual-copula recipe as existing references; native Chronos quantiles saved separately.'),indent=2)+'\n')
    print(average[['point_mae','marginal_crps','peak_interval_score','ramp_interval_score']].round(3).to_string())


if __name__=='__main__':main()
