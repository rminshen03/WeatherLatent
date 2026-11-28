"""Proper-score fitting of future risk while preserving the issued point forecast."""
import numpy as np
import torch


def total_scale(raw,future_fraction,maximum_scale):
    process=torch.exp(np.log(maximum_scale)*torch.tanh(raw))
    return torch.sqrt(1+future_fraction*(process.square()-1))


def fit_scale_head(features,draws,truth,future_fraction,config,load_scale):
    center=features.mean(0);std=np.maximum(features.std(0),.05)
    x=(features-center)/std/np.sqrt(max(features.shape[1],1))
    x=torch.tensor(np.column_stack([np.ones(len(x)),x]),dtype=torch.float32)
    residual=draws-draws.mean(1,keepdims=True)
    n=residual.shape[1];weights=(2*np.arange(1,n+1)-n-1)[None,:,None]
    dispersion=(np.sort(residual,axis=1)*weights).sum(1)/n**2/load_scale
    residual=torch.tensor(residual/load_scale,dtype=torch.float32)
    error=torch.tensor((draws.mean(1)-truth)/load_scale,dtype=torch.float32)
    dispersion=torch.tensor(dispersion,dtype=torch.float32)
    fraction=torch.tensor(future_fraction,dtype=torch.float32)
    group=torch.arange(draws.shape[-1])*config['lead_groups']//draws.shape[-1]
    coefficient=torch.zeros((x.shape[1],config['lead_groups']),requires_grad=True)
    optimizer=torch.optim.Adam([coefficient],lr=config['learning_rate'])
    for _ in range(config['steps']):
        optimizer.zero_grad(set_to_none=True)
        raw=(x@coefficient)[:,group]
        scale=total_scale(raw,fraction,config['maximum_scale'])
        crps=((error[:,None]+scale[:,None]*residual).abs().mean(1)-scale*dispersion).mean()
        loss=crps+config['regularization']*coefficient.square().sum()/config['lead_groups']
        if not torch.isfinite(loss):raise ValueError('Nonfinite scale objective')
        loss.backward();optimizer.step()
    return dict(center=center,std=std,coefficient=coefficient.detach().numpy())


def predict_scale(head,feature,fraction,config):
    x=(feature-head['center'])/head['std']/np.sqrt(max(len(feature),1))
    raw=np.r_[1.,x]@head['coefficient']
    raw=np.repeat(raw,len(fraction)//config['lead_groups'])
    process=np.exp(np.log(config['maximum_scale'])*np.tanh(raw))
    return np.sqrt(1+fraction*(process**2-1))


def rescale_paths(draws,scale):
    mean=draws.mean(0,keepdims=True)
    return mean+(draws-mean)*scale[None]
