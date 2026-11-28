"""Independent matched output fitting and explicit-weather-revision adapter ablation."""
import argparse
import gzip
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from weatherlatent.strong_forecast_replay import replay
from weatherlatent.task_state_revision import fit_state_revision,predict_state_revision
from weatherlatent.strong_rssm_adapter import mean_rollout
from weatherlatent.response_world_model import ResponseWorldModel
from weatherlatent.predictive_transport import basis,fit_transport,apply_transport
from weatherlatent.factor_diagnostics import mixture_scores


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--weather-mode',choices=['full','no_explicit_revision'],default='full');parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--config',default='configs/revision/world_model/discriminating_controls_v1.json');args=parser.parse_args()
    protocol=json.loads(Path(args.config).read_text())
    c=json.loads(Path(protocol['mechanism_config']).read_text());source=json.loads(Path(c['source_config']).read_text())
    root=Path(protocol['output'])/('smoke' if args.smoke else 'pilot')/args.weather_mode;root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(source['seed']);start=time.perf_counter()
    d=replay(source,True,c['posterior_variance_fraction_cap']);times=d['times'];target=d['target'][:8] if args.smoke else d['target']
    with np.load(Path(source['output'])/'geometry.npz') as f:g={k:f[k] for k in f.files}
    # Validate the feature schema before masking: preserve all five load innovations.
    np.testing.assert_allclose(d['observable'][:,38:42],g['future'][:,-24:,8:12].mean(1),atol=1e-6)
    cosine=basis(24,4).astype(float);cosine=cosine/np.linalg.norm(cosine,axis=0)
    expected=g['future'][:,-24:,8]@cosine;expected[d['observable'][:,33]==0]=0
    np.testing.assert_allclose(d['observable'][:,29:33],expected,atol=2e-6)
    observed=d['observable'].copy()
    if args.weather_mode=='no_explicit_revision':observed[:,protocol['revision_feature_indices']]=0
    x=np.column_stack([observed,g['hidden'],g['state_mean'],np.diagonal(g['state_covariance'],axis1=1,axis2=2)])
    c['observable_dimensions']=observed.shape[1];assert x.shape[1]==181
    saved=torch.load(source.get('checkpoint','reports/revision/capacity_probe/h76/world_model/pilot/late_F1_s42/best.pt'),map_location='cpu',weights_only=False)
    model=ResponseWorldModel(29,76,4,carry_belief=True,weather_memory=False);model.load_state_dict(saved['state_dict']);model.eval()
    # Same per-hour sum of squared sensitivities, with a different fixed output
    # basis. Both heads have five bounded coordinates and identical parameter count.
    std=np.sqrt(np.maximum(np.diagonal(g['state_covariance'],axis1=1,axis2=2),1e-8))
    amplitude=np.linalg.norm(g['jacobian']*std[:,None],axis=-1)
    b=basis(24,protocol['output_control_modes']).astype(float);b=b/np.linalg.norm(b,axis=1,keepdims=True)
    output_design=amplitude[:,:,None]*b[None]
    identity=np.broadcast_to(np.eye(5),(len(times),5,5))
    np.testing.assert_allclose(np.sum(output_design**2,axis=2),np.sum((g['jacobian']*std[:,None])**2,axis=2),rtol=1e-6,atol=1e-5)
    shifts={'none':np.zeros_like(d['actual']),'state':np.zeros_like(d['actual']),'output':np.zeros_like(d['actual'])}
    deltas=np.zeros_like(g['state_mean']);saved_heads=[];audit=[];day=None;heads={}
    for i,t in enumerate(times):
        if i>target[-1]:break
        # State heads depend on base errors, not previous state-head outputs.
        # Only forecasts in the later future-head28day pools can matter, so
        # skip older validation issues without changing any evaluated forecast.
        if t<times[target[0]]-source['window_days']*86400:continue
        pool=d['pools'][i];pool=pool[d['valid'][pool]]
        if t//86400!=day:
            heads={}
            if len(pool)>=source['minimum_mature']:
                assert (times[pool]+86400<=t-source['maturity_delay_hours']*3600).all()
                for kind,jac,cov in [('state',g['jacobian'],g['state_covariance']),('output',output_design,identity)]:
                    heads[kind]=fit_state_revision(x[pool],d['history'][pool],d['actual'][pool],jac[pool],cov[pool],c,d['load_scale'])
                    saved_heads.append(dict(stage=kind,refit_seconds=int(t),**{key:value.tolist() for key,value in heads[kind].items()}))
                assert heads['state']['coefficient'].shape==heads['output']['coefficient'].shape==(182,5)
                audit.append(dict(stage='independent_location_heads',origin_seconds=int(t),n_mature=len(pool),last_target_seconds=int((times[pool]+86400).max()),cutoff_seconds=int(t-source['maturity_delay_hours']*3600)))
            day=t//86400
        if not heads:continue
        deltas[i]=predict_state_revision(heads['state'],x[i],g['state_covariance'][i],c)
        point=mean_rollout(model,torch.tensor(g['hidden'][i:i+1]),torch.tensor(g['state_mean'][i:i+1]+deltas[i:i+1],dtype=torch.float32),
            torch.tensor(g['future'][i:i+1]),torch.tensor(g['baseline'][i:i+1])).numpy()[0]
        shifts['state'][i]=(point-g['nominal'][i])*d['load_scale']
        coordinate=predict_state_revision(heads['output'],x[i],identity[i],c)
        shifts['output'][i]=output_design[i]@coordinate
    print('Independent state/output heads ready',args.weather_mode,flush=True)
    methods={'Base':('none','none'),'StateOnly':('state','none'),'OutputOnly':('output','none'),
        'FutureOnlyFree':('none','free'),'FutureOnlyComplement':('none','complement'),'StateComplement':('state','complement'),'StateFree':('state','free'),
        'OutputComplement':('output','complement'),'OutputFree':('output','free')}
    if protocol.get('methods'):
        methods={name:methods[name] for name in protocol['methods']}
    banks={name:[] for name in methods};future_heads=[]
    for first in ['none','state','output']:
        if not any(stage==first for stage,_ in methods.values()):continue
        history=d['history']+shifts[first][:,None]
        obs=observed.copy();mean=obs[:,-47:-23]+shifts[first];obs[:,-47:-23]=mean;obs[:,-23:]=np.diff(mean,axis=1)
        posterior=np.column_stack([g['state_mean']+(deltas if first=='state' else 0),np.diagonal(g['state_covariance'],axis1=1,axis2=2)])
        xx=np.column_stack([obs,g['hidden'],posterior]);cc=dict(c,observable_dimensions=obs.shape[1]);day=None;future={}
        kinds=sorted({kind for a,kind in methods.values() if a==first and kind!='none'})
        for i in target:
            t=times[i];pool=d['pools'][i];pool=pool[d['valid'][pool]]
            assert (times[pool]+86400<=t-source['maturity_delay_hours']*3600).all()
            if t//86400!=day:
                for kind in kinds:
                    direction=g['jacobian'][pool,:,-1] if kind=='complement' else None
                    future[kind]=fit_transport(xx[pool],history[pool],d['actual'][pool],np.ones((len(pool),24)),cc,d['load_scale'],direction)
                    future_heads.append(dict(first_stage=first,kind=kind,refit_seconds=int(t),**{key:value.tolist() for key,value in future[kind].items()}))
                audit.append(dict(stage='future_'+first,origin_seconds=int(t),n_mature=len(pool),last_target_seconds=int((times[pool]+86400).max()),cutoff_seconds=int(t-source['maturity_delay_hours']*3600)))
                day=t//86400
            for name,(stage,kind) in methods.items():
                if stage!=first:continue
                if kind=='none':draws=history[i]
                else:
                    direction=g['jacobian'][i,:,-1] if kind=='complement' else None
                    draws,offset,_=apply_transport(future[kind],xx[i],history[i],np.ones(24),cc,direction)
                    np.testing.assert_allclose(draws.mean(0),history[i].mean(0)+offset,atol=1e-7)
                banks[name].append(draws)
            if len(banks[{'none':'Base','state':'StateOnly','output':'OutputOnly'}[first]])%160==0:print('future replay',args.weather_mode,first,len(banks[{'none':'Base','state':'StateOnly','output':'OutputOnly'}[first]]),flush=True)
    rows=[]
    for name,bank in banks.items():
        bank=np.stack(bank);truth=d['actual'][target];sc=mixture_scores(bank,bank,truth,np.zeros(len(target)))
        sc['point_mse']=np.square(bank.mean(1)-truth).mean(1);sc['point_mape']=100*np.mean(np.abs(bank.mean(1)-truth)/np.abs(truth),axis=1)
        np.savez_compressed(root/f'{name}_forecasts.npz',samples=bank,actual=truth,seconds=times[target])
        for k,i in enumerate(target):
            date=pd.Timestamp(int(times[i]),unit='s',tz='UTC')
            if protocol.get('evaluation_timezone'):
                date=date.tz_convert(protocol['evaluation_timezone'])
            rows.append(dict(method=name,weather_mode=args.weather_mode,origin=str(date),month=date.month,**{key:float(value[k]) for key,value in sc.items()}))
    per=pd.DataFrame(rows);per.to_csv(root/'per_origin.csv',index=False);metrics=[key for key in per if key not in ['method','weather_mode','origin','month']]
    monthly=per.groupby(['method','month'])[metrics].mean();monthly.to_csv(root/'monthly.csv');avg=monthly.groupby('method').mean();avg.to_csv(root/'average.csv')
    pd.DataFrame(audit).to_csv(root/'maturity_ledger.csv',index=False)
    with gzip.open(root/'trained_heads.json.gz','wt') as f:json.dump(dict(location=saved_heads,future=future_heads),f)
    np.savez_compressed(root/'first_stage_cache.npz',seconds=times,state_shift=shifts['state'],output_shift=shifts['output'],state_delta=deltas)
    (root/'result.json').write_text(json.dumps(dict(status='completed',protocol=protocol,config=c,weather_mode=args.weather_mode,common_origins=len(target),
        first_stage_parameters_per_head=910,independently_trained_output=True,elapsed_seconds=time.perf_counter()-start,independent_confirmation=False),indent=2)+'\n')
    print(avg[['point_mae','point_mse','point_mape','marginal_crps']].round(4).to_string())


if __name__=='__main__':main()
