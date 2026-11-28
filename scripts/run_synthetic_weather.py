"""Train past-only weather surrogates, archive vintages, build load-ready windows."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from weatherlatent.local_data import resolve_weather_config,read_utility_frame


FIELDS=['temperature','humidity','cloud','wind']


def read_data(name,spec=None):
    root=Path('data/external/powerpredict')
    if name=='caiso':
        # Reconstruct fixed equal weights, excluding empty stations per variable.
        stations=pd.read_csv(spec.get('station_manifest',root/'weatherdata/ca_stations.csv') if spec else root/'weatherdata/ca_stations.csv');tables=[]
        for code in stations.code.astype(str):
            p=root/'weatherdata'/f'{code.lower()}_hourly.csv'
            a=pd.read_csv(p,usecols=['datetime','temp','rhum','wspd'])
            if a.datetime.duplicated().any():raise ValueError(f'{p}: repeated timestamps; expected one station, not a multi-city aggregate')
            if len(a):
                a['fusion_weight']=float(stations.loc[stations.code.astype(str)==code,'weight'].iloc[0]);tables.append(a)
        if spec and spec.get('spatial_fusion')=='population_distance':
            joined=pd.concat(tables)
            numer=joined[['temp','rhum','wspd']].mul(joined.fusion_weight,axis=0).groupby(joined.datetime).sum(min_count=1)
            denom=joined[['temp','rhum','wspd']].notna().mul(joined.fusion_weight,axis=0).groupby(joined.datetime).sum()
            weather=numer/denom.replace(0,np.nan)
        else:
            weather=pd.concat(tables).groupby('datetime')[['temp','rhum','wspd']].mean()
        load_frame=pd.read_csv(root/'processed/ca_load_2019_2023.csv')
        if spec and spec.get('preserve_source_hour_labels',False):
            # Authoritative CAISO load labels remain untouched, including
            # repeated labels and source row order. Shift WEATHER labels only.
            weather.index=pd.to_datetime(weather.index)-pd.Timedelta(hours=8)
            a=load_frame.rename(columns={'load_mw':'load'}).copy()
            a['datetime']=pd.to_datetime(a['datetime'])
            a=a.merge(weather,left_on='datetime',right_index=True,how='left',sort=False,validate='many_to_one').set_index('datetime')
        else:
            load=load_frame.groupby('datetime').load_mw.mean()
            a=pd.DataFrame({'load':load}).join(weather)
            a.index=pd.to_datetime(a.index)
        a=a.rename(columns={'temp':'temperature','rhum':'humidity','wspd':'wind'});a['cloud']=np.nan
        note='Equal mean over available values from fixed15-station list;14 nonempty. Naive load/weather clocks retained from source; actual UTC/local alignment not yet verified. Duplicate source load timestamps averaged as provisional local-clock preprocessing.'
        if spec and spec.get('preserve_source_hour_labels',False):
            note='Original CAISO naive PST standard-time labels and row order preserved, including duplicates; no load timezone conversion, averaging, resampling or inserted hours. Meteostat weather assumed default UTC, mapped to fixed PST labels by subtracting8h before many-to-one join. Windows crossing irregular source-hour steps excluded; original rows retained.'
        if spec and spec.get('station_manifest'):
            note+=' Spatial experiment: '+spec.get('spatial_fusion','equal')+'; manifest='+spec['station_manifest']+'. Weights renormalized over available stations per variable/hour. Statewide population proxy, not exact CAISO service-area demand weights.'
    else:
        a=read_utility_frame(name,spec)
        note='Authorized utility input; dataset-specific paths, schema, calendar and boundaries are supplied in a private local configuration.'
    if not (name=='caiso' and spec and spec.get('preserve_source_hour_labels',False)):
        a=a.sort_index();a=a.reindex(pd.date_range(a.index.min(),a.index.max(),freq='h'))
    return a,note


def calendar(index):
    return np.column_stack([np.sin(index.hour*2*np.pi/24),np.cos(index.hour*2*np.pi/24),
        np.sin(index.dayofweek*2*np.pi/7),np.cos(index.dayofweek*2*np.pi/7),
        np.sin(index.dayofyear*2*np.pi/365.25),np.cos(index.dayofyear*2*np.pi/365.25)])


def weather_design(available,origins,dates,anomalies=False):
    lag=np.array([1,2,3,6,12,24,48,72]);history=available[origins[:,None]-lag[None]]
    recent_mean=available[origins[:,None]-np.arange(1,25)].mean(1)
    leads=np.arange(31);targets=origins[:,None]+leads
    seasonal=available[targets-24*((leads+1+23)//24)[None]]
    if anomalies:
        current=available[origins-1]
        history=history-current[:,None];recent_mean=recent_mean-current
        exogenous=seasonal-current[:,None]
    else:exogenous=seasonal
    summary=np.concatenate([history.reshape(len(origins),-1),recent_mean],axis=1)
    # All seasonal references and lag features precede issuance.
    assert np.all(targets-24*((leads+24)//24)[None]<origins[:,None])
    cal=calendar(pd.DatetimeIndex(dates[targets.reshape(-1)]))
    if anomalies:cal=cal[:,:4]
    design=np.column_stack([np.repeat(summary,31,axis=0),exogenous.reshape(-1,available.shape[1]),np.tile(leads/30,len(origins)),cal])
    return design.astype('float32'),seasonal,targets


def bounded(pred,fields):
    pred=pred.copy()
    for k,field in enumerate(fields):
        if field in ['humidity','cloud']:pred[:,:,k]=np.clip(pred[:,:,k],0,100)
        if field in ['wind','precipitation']:pred[:,:,k]=np.maximum(pred[:,:,k],0)
    return pred


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['caiso','dataset_a','dataset_b'],required=True);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--config',default='configs/revision/synthetic_weather_v2.json');args=parser.parse_args()
    c=resolve_weather_config(json.loads(Path(args.config).read_text()),args.dataset);spec=c['datasets'][args.dataset]
    root=Path(c['output'])/('smoke' if args.smoke else 'pilot')/args.dataset;root.mkdir(parents=True,exist_ok=True)
    out=Path(c['data_output'])/('smoke' if args.smoke else 'pilot')/args.dataset;out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();a,note=read_data(args.dataset,spec);dates=a.index
    fields=[f for f in FIELDS+['precipitation'] if f in a and a[f].notna().any()]
    raw=a[fields].to_numpy(float)
    # Offline interpolation is an explicit oracle/inspection product only.
    offline=a[fields].interpolate(method='time',limit_area='inside')
    offline.to_csv(out/'weather_interpolated_offline_ORACLE.csv',index_label='source_time')
    # A newly observed hour can close a past gap. At each issue all inputs below
    # use only t-1 or earlier; forward fill is causal when a gap is still open.
    available=a[fields].ffill().to_numpy(float)
    cut=pd.Timestamp(spec['weather_fit_end']);train_start=pd.Timestamp(spec['load_train_start']);vstart=pd.Timestamp(spec['validation_start']);tstart=pd.Timestamp(spec['test_start'])
    origins=np.flatnonzero((np.arange(len(a))>=168)&(np.arange(len(a))+30<len(a))&(dates.hour%c['issue_step_hours']==0))
    irregular_skipped=0
    if spec.get('preserve_source_hour_labels',False):
        # All row-offset history/lag references must mean actual elapsed hours.
        # Need168h history plus168h load lag, and31 forecast targets.
        bad=np.r_[False,np.diff(dates.asi8)!=3600*10**9]
        cumulative=np.r_[0,np.cumsum(bad)]
        regular=(origins>=336)&((cumulative[origins+31]-cumulative[np.maximum(origins-336+1,0)])==0)
        irregular_skipped=int((~regular).sum());origins=origins[regular]
        pd.DataFrame({'source_row':np.arange(len(a)),'source_label':dates.astype(str),'load':a.load.to_numpy(),'irregular_step':bad}).to_csv(out/'preserved_source_labels.csv',index=False)
    origins=origins[np.isfinite(available[origins-72]).all(1)]
    x,seasonal,targets=weather_design(available,origins,dates,c.get('anomaly_features',False))
    fit=(dates[targets[:,-1]]<cut)
    labels=raw[targets];row_fit=np.repeat(fit,31)
    if args.smoke:
        fit_ids=np.flatnonzero(fit)[:16];row_fit=np.isin(np.repeat(np.arange(len(origins)),31),fit_ids)
    assert dates[targets[fit,-1]].max()<train_start
    predictions=[];models=[]
    for k,field in enumerate(fields):
        model=XGBRegressor(**dict(c['model'],n_estimators=3 if args.smoke else c['model']['n_estimators']),random_state=c['seed'],objective='reg:squarederror')
        ok=row_fit&np.isfinite(labels[:,:,k].reshape(-1))
        y=(labels[:,:,k]-seasonal[:,:,k]).reshape(-1)
        model.fit(x[ok],y[ok]);predictions.append(model.predict(x).reshape(len(origins),31)+seasonal[:,:,k]);model.save_model(root/f'weather_{field}.ubj')
        models.append(dict(field=field,training_targets=int(ok.sum())))
    prediction=bounded(np.stack(predictions,-1),fields)
    timestamps=dates.astype('int64').to_numpy()//10**9
    if args.dataset!='caiso':timestamps=pd.DatetimeIndex(dates).tz_localize(spec['calendar_timezone']).tz_convert('UTC').asi8//10**9
    split=np.where(dates[origins]<vstart,'train',np.where(dates[origins]<tstart,'validation','test'))
    issued=dates[origins]>=train_start
    np.savez_compressed(out/'forecast_vintages.npz',issue_seconds=timestamps[origins][issued],valid_seconds=timestamps[targets][issued],
        predictions=prediction[issued],fields=np.array(fields),splits=split[issued],observation_cutoff_seconds=timestamps[origins-1][issued])
    records=[]
    for subset in ['validation','test']:
        for method,pred in [('XGBoost_weather',prediction),('DailyPersistence',seasonal),('Persistence',np.repeat(available[origins-1,None,:],31,axis=1))]:
            for k,field in enumerate(fields):
                select=(split==subset)&issued;err=pred[select,:,k]-labels[select,:,k]
                for group,s in [('h1_8',slice(1,9)),('h9_16',slice(9,17)),('h17_24',slice(17,25)),('all24',slice(1,25))]:
                    e=err[:,s];records.append(dict(dataset=args.dataset,split=subset,method=method,field=field,lead_group=group,n_observed=int(np.isfinite(e).sum()),MAE=float(np.nanmean(np.abs(e))),RMSE=float(np.sqrt(np.nanmean(e**2)))))
    pd.DataFrame(records).to_csv(root/'weather_metrics.csv',index=False)
    # Load-ready windows: preserve target gaps, never score interpolated load.
    load=a.load.to_numpy();fit_load=(dates>=train_start)&(dates<vstart);center=float(np.nanmean(load[fit_load]));scale=max(float(np.nanstd(load[fit_load])),1.)
    wcenter=np.nanmean(raw[fit_load],axis=0);wscale=np.maximum(np.nanstd(raw[fit_load],axis=0),1.)
    oi={int(t):i for i,t in enumerate(origins)};windows=[];features=[];truths=[];seconds=[];splits=[];audit=[]
    for j,i in enumerate(origins):
        old=oi.get(int(i-6))
        if not issued[j] or old is None:continue
        end=dates[i+24]
        label=split[j]
        if label=='train' and end>=vstart:continue
        if label=='validation' and end>=tstart:continue
        truth=load[i:i+25]
        if not np.isfinite(truth).all():continue
        history_indices=np.arange(i-168,i);future_indices=np.arange(i,i+25)
        if not np.isfinite(load[future_indices-48]).all() or not np.isfinite(load[future_indices-168]).all():continue
        def pack(new,old_weather,idx,mask_new,mask_old,flag):
            result=np.zeros((len(idx),29),dtype='float32')
            for column,field in enumerate(FIELDS):
                if field not in fields:continue
                k=fields.index(field);result[:,column]=(new[:,k]-wcenter[k])/wscale[k];result[:,column+4]=(old_weather[:,k]-wcenter[k])/wscale[k]
                result[:,column+8]=result[:,column]-result[:,column+4];result[:,column+12]=mask_new[:,k];result[:,column+16]=mask_old[:,k]
            result[:,20:26]=calendar(dates[idx])
            for column,lag in [(26,48),(27,168)]:
                usable=idx>=lag
                result[usable,column]=(load[idx[usable]-lag]-center)/scale
            result[:,28]=flag
            return np.nan_to_num(result,nan=0.)
        hweather=available[history_indices];hmask=np.isfinite(raw[history_indices])
        hf=pack(hweather,hweather,history_indices,hmask,hmask,0.)
        current=prediction[j,:25];previous=prediction[old,6:31]
        ff=pack(current,previous,future_indices,np.ones_like(current),np.ones_like(previous),1.)
        assert dates[origins[old]-1]<dates[i]
        windows.append(np.r_[(load[history_indices]-center)/scale,(truth-center)/scale]);features.append(np.concatenate([hf,ff]));truths.append(truth);seconds.append(timestamps[i]);splits.append(label)
        audit.append(dict(origin=str(dates[i]),split=label,latest_weather_issue=str(dates[i]),previous_weather_issue=str(dates[i-6]),latest_observation=str(dates[i-1]),last_training_weather_target=str(dates[targets[fit,-1]].max()),load_target_interpolated=False))
    np.savez_compressed(out/'windows.npz',target=np.asarray(windows,dtype='float32'),features=np.asarray(features,dtype='float32'),actual=np.asarray(truths),seconds=np.array(seconds),splits=np.array(splits),load_center=center,load_scale=scale)
    pd.DataFrame(audit).to_csv(root/'availability_ledger.csv',index=False)
    archive={'status':'completed_smoke' if args.smoke else 'completed','dataset':args.dataset,'config':c,'spec':spec,'fields':fields,'fit_models':models,
        'windows':pd.Series(splits).value_counts().to_dict(),'weather_fit_last_target':str(dates[targets[fit,-1]].max()),'load_first_issue':str(train_start),
        'data_note':note,'source_kind':'locally simulated weather forecasts from past-only observations/reanalysis','utc_issue_seconds_verified':args.dataset!='caiso',
        'elapsed_seconds':time.perf_counter()-start,'load_model_trained':False,'irregular_source_window_candidates_skipped':irregular_skipped,
        'issue_seconds_semantics':'numeric encoding of unchanged source PST labels, NOT UTC instants' if args.dataset=='caiso' else 'UTC Unix seconds',
        'interpolation':'Offline value interpolation saved separately without adding CAISO timestamps; causal ffill for issue-time weather history; no filled load targets scored.'}
    (root/'result.json').write_text(json.dumps(archive,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:archive[k] for k in ['status','dataset','windows','elapsed_seconds','data_note']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
