"""Local geometry for frozen nonlinear response RSSM adaptations."""
import torch
import numpy as np


@torch.no_grad()
def mean_rollout(model,hidden,mean,future,baseline):
    """Posterior-mean path; no observations from the target horizon are used."""
    hidden=hidden.clone();latent=mean[:,:model.latent_dim].clone()
    response=mean[:,-1].clone();out=[]
    for t in range(future.shape[1]):
        hidden=model.core.transition(torch.cat([future[:,t],latent],-1),hidden)
        latent,_=model.core.prior(hidden,future[:,t])
        mu,_,_,rho,_=model.noise_parameters(hidden,latent)
        response=rho*response
        out.append(baseline[:,t]+mu+response)
    return torch.stack(out,1)[:,-24:]


def state_target(jacobian,covariance,error,regularization):
    """Regularized trajectory-error projection into posterior-scaled coordinates."""
    scale=np.sqrt(np.maximum(np.diag(covariance),1e-8))
    design=jacobian*scale[None]
    natural=np.linalg.solve(design.T@design+regularization*np.eye(len(scale)),design.T@error)
    return np.clip(natural,-1.,1.)*scale
