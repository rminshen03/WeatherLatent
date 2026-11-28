"""Issue-time distribution replay shared by frozen-backbone adapter experiments."""
from pathlib import Path
import numpy as np


def replay(source,without_state_revision=False,posterior_cap=.8):
    parent=Path(source['output'])
    with np.load(parent/'geometry.npz') as f:g={k:f[k] for k in f.files}
    with np.load(parent/'pilot/adapter_cache.npz') as f:a={k:f[k] for k in f.files}
    with np.load(parent/f'pilot/{"WM0" if without_state_revision else "WM1"}_forecasts.npz') as f:base={k:f[k] for k in f.files}
    times=a['seconds'];lookup={int(t):i for i,t in enumerate(times)};target=np.array([lookup[int(t)] for t in base['seconds']])
    active=a['gate']*(not without_state_revision)
    mean=a['point']+a['shift']*active[:,None];error=a['actual']-mean;n=len(times)
    history=np.full((n,100,24),np.nan);valid=np.zeros(n,dtype=bool);pools=[]
    rng=np.random.default_rng(source['sampling_seed'])
    for i,t in enumerate(times):
        pool=np.flatnonzero((times+86400<=t-source['maturity_delay_hours']*3600)&(times>=t-source['window_days']*86400));pools.append(pool)
        if len(pool)<source['minimum_mature']:continue
        library=error[pool]-error[pool].mean(0)
        prob=(np.arange(len(pool))+.5)/len(pool);u=(np.arange(100)[:,None]+rng.random((100,24)))/100
        values=np.column_stack([np.interp(u[:,h],prob,np.sort(library[:,h])) for h in range(24)])
        template=library[rng.integers(len(pool),size=100)]
        ranks=np.argsort(np.argsort(template,axis=0,kind='stable'),axis=0,kind='stable')
        history[i]=np.take_along_axis(values,ranks,axis=0)+mean[i];valid[i]=True
    history[target]=base['samples'];valid[target]=True
    jac=g['jacobian'];state=(jac@g['state_covariance']@jac.transpose(0,2,1)).diagonal(axis1=1,axis2=2)
    variance=np.ones((n,24));variance[valid]=np.var(history[valid],axis=1)
    fraction=1-np.clip(state/np.maximum(variance,1.),0,posterior_cap)
    posterior=np.column_stack([g['state_mean']+a['delta']*active[:,None],np.diagonal(g['state_covariance'],axis1=1,axis2=2)])
    observable=np.column_stack([a['observable'],mean,np.diff(mean,axis=1)])
    belief=np.column_stack([observable,g['hidden'],posterior])
    np.testing.assert_array_equal(a['actual'][target],base['actual'])
    return dict(times=times,target=target,actual=a['actual'],history=history,valid=valid,pools=pools,
        fraction=fraction,observable=observable,belief=belief,load_scale=float(g['load_scale']))
