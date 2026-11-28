"""Export region-specific calibrated world geometry for unchanged mechanisms."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from weatherlatent.predictive_transport import basis
from weatherlatent.local_data import calendar_timezone


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite-config',default='configs/revision/external_suite_v1.json');p.add_argument('--dataset',required=True);args=p.parse_args()
    suite=json.loads(Path(args.suite_config).read_text());dc=json.loads(Path(suite['datasets'][args.dataset]).read_text())
    parent=Path(suite['output'])/args.dataset;root=parent/'strong_cache';(root/'pilot').mkdir(parents=True,exist_ok=True)
    with np.load(dc['windows']) as f:w={k:f[k] for k in f.files}
    with np.load(Path(dc['output'])/'pilot/world/point_forecasts.npz') as f:a={k:f[k] for k in f.files}
    lookup={int(t):i for i,t in enumerate(w['seconds'])};ids=np.array([lookup[int(t)] for t in a['seconds']]);times=a['seconds'];point=a['mean'];actual=a['actual']
    cov=w['features'][ids,-24:];hist=np.nan_to_num(w['target'][ids,:168],nan=0.)
    features=np.column_stack([point.mean(1),np.ptp(point,axis=1),np.abs(np.diff(point,axis=1)).max(1),np.abs(np.diff(point,axis=1)).mean(1),point[:,-1]-point[:,0],
        cov[:,:,:12].mean(1),cov[:,0,20:26],hist[:,-1],hist[:,-6:].mean(1),hist[:,-24:].mean(1),np.abs(np.diff(hist[:,-6:],axis=1)).mean(1)])
    error=actual-point;delta=np.zeros_like(point);head=None;day=None;ledger=[]
    for i,t in enumerate(times):
        pool=np.flatnonzero((times+86400<=t-7*3600)&(times>=t-28*86400))
        if t//86400!=day:
            head=None
            if len(pool)>=20:
                center=features[pool].mean(0);scale=np.maximum(features[pool].std(0),.05);head=Ridge(alpha=10.).fit((features[pool]-center)/scale/np.sqrt(features.shape[1]),error[pool])
            ledger.append(dict(origin_seconds=int(t),n_mature=len(pool),last_target_seconds=int((times[pool]+86400).max()) if len(pool) else None,cutoff_seconds=int(t-7*3600)));day=t//86400
        if head is not None:delta[i]=head.predict((features[i:i+1]-center)/scale/np.sqrt(features.shape[1]))[0]
    point=point+delta;error=actual-point;index={int(t):i for i,t in enumerate(times)}
    innovation=np.zeros((len(times),9));valid=np.zeros(len(times));cosine=basis(24,4).astype(float);cosine=cosine/np.linalg.norm(cosine,axis=0)
    for i,t in enumerate(times):
        old=index.get(int(t-6*3600))
        if old is not None:
            assert times[old]+5*3600<=t-3600
            innovation[i]=np.r_[error[old,:5],cov[i,:,8]@cosine];valid[i]=1
    observed=np.column_stack([point,innovation,valid,cov[:,:,:4].mean(1),cov[:,:,8:12].mean(1),cov[:,0,20:26]])
    assert observed.shape[1]==48
    with np.load(parent/'world/geometry.npz') as f:g={k:f[k] for k in f.files}
    np.testing.assert_array_equal(g['seconds'],times)
    shutil.copy2(parent/'world/geometry.npz',root/'geometry.npz')
    np.savez_compressed(root/'pilot/adapter_cache.npz',seconds=times,point=point,actual=actual,shift=np.zeros_like(point),delta=np.zeros_like(g['state_mean']),gate=np.zeros(len(times),dtype=bool),observable=observed)
    shutil.copy2(Path(dc['output'])/'pilot/world/ordinary_calibration/rolling_Ridge_copula_forecasts.npz',root/'pilot/WM0_forecasts.npz')
    pd.DataFrame(ledger).to_csv(root/'ordinary_calibration_ledger.csv',index=False)
    configs=Path(suite.get('generated_config_dir',str(Path(args.suite_config).with_suffix(''))));configs.mkdir(parents=True,exist_ok=True)
    source=json.loads(Path('configs/revision/world_model/strong_rssm_adapter_v1.json').read_text());source.update(output=str(root),checkpoint=str(parent/'world/best.pt'))
    src=configs/f'{args.dataset}_source.json';src.write_text(json.dumps(source,indent=2)+'\n')
    mechanism=json.loads(Path('configs/revision/world_model/complementary_revision_v1.json').read_text());mechanism['source_config']=str(src)
    mech=configs/f'{args.dataset}_mechanism.json';mech.write_text(json.dumps(mechanism,indent=2)+'\n')
    protocol=json.loads(Path('configs/revision/world_model/discriminating_controls_v1.json').read_text());protocol.update(output=str(parent/'mechanisms'),mechanism_config=str(mech),evaluation_timezone=calendar_timezone(args.dataset),scope='Region-specific scratch world and unchanged task-state/response-complement adapters; local simulated weather, not originalISNE or true agency forecasts.')
    if suite.get('mechanism_methods'):protocol['methods']=suite['mechanism_methods']
    (configs/f'{args.dataset}_controls.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (root/'result.json').write_text(json.dumps(dict(status='completed',dataset=args.dataset,n_origins=len(times),scope=suite['scope']),indent=2)+'\n');print(root,flush=True)


if __name__=='__main__':main()
