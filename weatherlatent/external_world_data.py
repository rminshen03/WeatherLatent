"""Observed-only continuous replay assembled from exported issue-time histories."""
import numpy as np
import torch


def tensors(a,device):
    return dict(history=torch.tensor(np.nan_to_num(a['target'][:,:168],nan=0.),device=device),
        mask=torch.tensor(np.isfinite(a['target'][:,:168]),device=device),
        covariates=torch.tensor(a['features'][:,:168],device=device),
        baseline=torch.tensor(a['features'][:,:168,26:28].mean(-1),device=device),
        future=torch.tensor(a['features'][:,168:],device=device),
        future_baseline=torch.tensor(a['features'][:,168:,26:28].mean(-1),device=device))


@torch.no_grad()
def filter_windows(model,v,indices):
    return model.filter_history(v['covariates'][indices],v['history'][indices],v['baseline'][indices],v['mask'][indices],120)[:3]


@torch.no_grad()
def persistent_states(model,a,device):
    # Each record is historical observation at absolute issue-label time, never
    # future-target weather. Repeated histories must agree on their observations.
    rows={}
    for i,issue in enumerate(a['seconds']):
        for j in range(168):
            t=int(issue-(168-j)*3600)
            if t not in rows:rows[t]=(a['features'][i,j],a['target'][i,j])
    cuts={int(t-3600):i for i,t in enumerate(a['seconds'])};n=len(a['seconds'])
    hh=np.empty((n,model.core.hidden_dim),dtype='float32');mm=np.empty((n,5),dtype='float32');pp=np.empty((n,5,5),dtype='float32')
    previous=None;resets=0
    for t in sorted(rows):
        if previous is None or t-previous!=3600:
            hidden,z,dm,dv=model.initial(1,device);resets+=1
        cov,y=rows[t];mask=bool(np.isfinite(y))
        baseline=float(cov[26:28].mean())
        cov=torch.tensor(cov[None],device=device)
        hidden,m,p,_=model.observe(hidden,z,dm,dv,cov,torch.tensor([float(y)-baseline if mask else 0.],device=device),torch.tensor([mask],device=device))
        z=m[:,:4];dm=m[:,-1];dv=p[:,-1,-1]
        if t in cuts:
            i=cuts[t];hh[i]=hidden.cpu().numpy()[0];mm[i]=m.cpu().numpy()[0];pp[i]=p.cpu().numpy()[0]
        previous=t
    assert all(int(t-3600) in rows for t in a['seconds'])
    return hh,mm,pp,resets
