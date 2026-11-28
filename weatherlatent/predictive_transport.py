"""Smooth location and risk transport of a world model's residual distribution."""
import numpy as np
import torch
from weatherlatent.revised_risk_scale import total_scale


def basis(horizon,modes):
    t=(np.arange(horizon)+.5)/horizon
    return np.stack([np.cos(k*np.pi*t) for k in range(modes)],axis=1).astype('float32')


def remove_response_component(offset,direction):
    direction=direction/torch.linalg.vector_norm(direction,dim=-1,keepdim=True).clamp_min(1e-8)
    return offset-direction*(offset*direction).sum(-1,keepdim=True)


def fit_transport(features,draws,truth,fraction,config,load_scale,response_direction=None):
    center=features.mean(0);std=np.maximum(features.std(0),.05)
    dimension=features.shape[1]
    divisor=np.full(dimension,np.sqrt(max(dimension,1)))
    observable=config.get('observable_dimensions',dimension)
    if config.get('block_normalization',False) and dimension>observable:
        divisor[:observable]=np.sqrt(observable)
        divisor[observable:]=np.sqrt(dimension-observable)/config['latent_branch_weight']
    x=torch.tensor(np.column_stack([np.ones(len(features)),(features-center)/std/divisor]),dtype=torch.float32)
    residual=draws-draws.mean(1,keepdims=True);n=draws.shape[1]
    dispersion=(np.sort(residual,axis=1)*(2*np.arange(1,n+1)-n-1)[None,:,None]).sum(1)/n**2/load_scale
    residual=torch.tensor(residual/load_scale,dtype=torch.float32)
    error=torch.tensor((draws.mean(1)-truth)/load_scale,dtype=torch.float32)
    spread=torch.tensor(draws.std(1)/load_scale,dtype=torch.float32)
    fraction=torch.tensor(fraction,dtype=torch.float32);dispersion=torch.tensor(dispersion,dtype=torch.float32)
    temporal=torch.tensor(basis(draws.shape[-1],config['location_modes']))
    direction=torch.tensor(response_direction,dtype=torch.float32) if response_direction is not None else None
    group=torch.arange(draws.shape[-1])*config['lead_groups']//draws.shape[-1]
    location=torch.zeros((x.shape[1],config['location_modes']),requires_grad=True)
    risk=torch.zeros((x.shape[1],config['lead_groups']),requires_grad=True)
    optimizer=torch.optim.Adam([location,risk],lr=config['learning_rate'])
    for _ in range(config['steps']):
        optimizer.zero_grad(set_to_none=True)
        offset=config['maximum_location_std']*spread*fraction.sqrt()*torch.tanh(x@location@temporal.T)
        if direction is not None:offset=remove_response_component(offset,direction)
        scale=total_scale((x@risk)[:,group],fraction,config['maximum_scale'])
        crps=((error[:,None]+offset[:,None]+scale[:,None]*residual).abs().mean(1)-scale*dispersion).mean()
        loss=crps+config['regularization']*(location.square().sum()/config['location_modes']+risk.square().sum()/config['lead_groups'])
        if not torch.isfinite(loss):raise ValueError('Nonfinite predictive transport objective')
        loss.backward();optimizer.step()
    return dict(center=center,std=std,divisor=divisor,location=location.detach().numpy(),risk=risk.detach().numpy())


def apply_transport(head,feature,draws,fraction,config,response_direction=None):
    divisor=head.get('divisor',np.sqrt(max(len(feature),1)))
    x=np.r_[1.,(feature-head['center'])/head['std']/divisor]
    offset=config['maximum_location_std']*draws.std(0)*np.sqrt(fraction)*np.tanh(x@head['location']@basis(draws.shape[-1],config['location_modes']).T)
    if response_direction is not None:
        direction=np.asarray(response_direction,dtype=np.float64)
        direction=direction/max(np.linalg.norm(direction),1e-8)
        offset=offset-direction*np.dot(offset,direction)
    raw=np.repeat(x@head['risk'],draws.shape[-1]//config['lead_groups'])
    scale=np.sqrt(1+fraction*(np.exp(2*np.log(config['maximum_scale'])*np.tanh(raw))-1))
    mean=draws.mean(0)
    return mean+offset+(draws-mean)*scale,offset,scale
