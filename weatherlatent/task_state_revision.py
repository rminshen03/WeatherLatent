"""Direct proper-score training in posterior-scaled world-state coordinates."""
import numpy as np
import torch


def fit_state_revision(features,draws,truth,jacobian,covariance,config,load_scale):
    center=features.mean(0);std=np.maximum(features.std(0),.05)
    d=features.shape[1];obs=config['observable_dimensions']
    divisor=np.full(d,np.sqrt(max(d,1)))
    if d>obs:
        divisor[:obs]=np.sqrt(obs);divisor[obs:]=np.sqrt(d-obs)/config['latent_branch_weight']
    x=torch.tensor(np.column_stack([np.ones(len(features)),(features-center)/std/divisor]),dtype=torch.float32)
    posterior_std=np.sqrt(np.maximum(np.diagonal(covariance,axis1=1,axis2=2),1e-8))
    response=torch.tensor(jacobian*posterior_std[:,None]/load_scale,dtype=torch.float32)
    error=torch.tensor((draws-truth[:,None])/load_scale,dtype=torch.float32)
    coefficient=torch.zeros((x.shape[1],covariance.shape[-1]),requires_grad=True)
    optimizer=torch.optim.Adam([coefficient],lr=config['learning_rate'])
    for _ in range(config['steps']):
        optimizer.zero_grad(set_to_none=True)
        natural=config['state_trust_std']*torch.tanh(x@coefficient)
        offset=torch.einsum('nhd,nd->nh',response,natural)
        # Empirical CRPS dispersion does not depend on a pure location shift.
        loss=(error+offset[:,None]).abs().mean()+config['regularization']*coefficient.square().sum()/covariance.shape[-1]
        if not torch.isfinite(loss):raise ValueError('Nonfinite task-state objective')
        loss.backward();optimizer.step()
    return dict(center=center,std=std,divisor=divisor,coefficient=coefficient.detach().numpy())


def predict_state_revision(head,feature,covariance,config):
    x=np.r_[1.,(feature-head['center'])/head['std']/head['divisor']]
    std=np.sqrt(np.maximum(np.diag(covariance),1e-8))
    return config['state_trust_std']*std*np.tanh(x@head['coefficient'])
