"""Small continuous-Gaussian RSSM adaptation, not PlaNet/Dreamer reproduction.

R1 is a candidate zero-revision-invariant prior correction; R2 allocates the
same conditional output variance to a persistent response state and iid noise.
Neither standard RSSM inference nor correlated noise is claimed novel.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class WeatherRSSM(nn.Module):
    def __init__(self,covariate_dim=29,hidden_dim=16,latent_dim=4,revision=False,coupled_noise=False):
        super().__init__()
        self.hidden_dim=hidden_dim;self.latent_dim=latent_dim
        self.revision=revision;self.coupled_noise=coupled_noise
        self.transition=nn.GRUCell(covariate_dim+latent_dim,hidden_dim)
        self.prior_head=nn.Linear(hidden_dim,latent_dim*2)
        self.posterior_head=nn.Sequential(nn.Linear(hidden_dim+2,24),nn.Tanh(),nn.Linear(24,latent_dim*2))
        self.decoder=nn.Linear(hidden_dim+latent_dim,2)
        if revision:
            self.revision_response=nn.Linear(4,latent_dim*2,bias=False)
            self.revision_gate=nn.Linear(hidden_dim,latent_dim*2)
            nn.init.zeros_(self.revision_response.weight)
        if coupled_noise:
            self.allocation_head=nn.Linear(hidden_dim+latent_dim,1)
            self.persistence_logit=nn.Parameter(torch.tensor(2.))
        nn.init.normal_(self.decoder.weight,std=.01)
        with torch.no_grad():self.decoder.bias[:]=torch.tensor([0.,-1.5])

    def initial(self,batch,device):
        return torch.zeros(batch,self.hidden_dim,device=device),torch.zeros(batch,self.latent_dim,device=device)

    @staticmethod
    def distribution(raw):
        mu,raw_scale=raw.chunk(2,-1)
        return mu,.05+F.softplus(raw_scale).clamp(max=3.)

    def prior(self,hidden,covariate):
        raw=self.prior_head(hidden)
        if self.revision:
            # Zero weather revision gives exactly zero correction, no new inputs.
            delta=covariate[...,8:12]
            raw=raw+.25*torch.tanh(self.revision_response(delta))*torch.sigmoid(self.revision_gate(hidden))
        return self.distribution(raw)

    def decode(self,hidden,latent):
        parameters=self.decoder(torch.cat([hidden,latent],-1))
        return parameters[...,0],.02+F.softplus(parameters[...,1]).clamp(max=3.)

    @staticmethod
    def kl(qm,qs,pm,ps):
        return (ps.log()-qs.log()+(qs.square()+(qm-pm).square())/(2*ps.square())-.5).sum(-1)

    def observe(self,hidden,latent,covariate,residual,mask,sample=True):
        h=self.transition(torch.cat([covariate,latent],-1),hidden)
        pm,ps=self.prior(h,covariate)
        qm,qs=self.distribution(self.posterior_head(torch.cat([h,residual[:,None],mask[:,None].float()],-1)))
        qm=torch.where(mask[:,None],qm,pm);qs=torch.where(mask[:,None],qs,ps)
        z=qm+qs*torch.randn_like(qm) if sample else qm
        mean,std=self.decode(h,z)
        nll=(.5*math.log(2*math.pi)+std.log()+.5*((residual-mean)/std).square())*mask
        dynamic=self.kl(qm.detach(),qs.detach(),pm,ps)
        representation=self.kl(qm,qs,pm.detach(),ps.detach())
        balanced=.8*dynamic+.2*representation
        return h,z,qm,qs,nll,balanced

    def filter_history(self,covariates,target,baseline,mask,burn_in=120):
        hidden,latent=self.initial(len(covariates),covariates.device)
        nll=[];kl=[]
        for t in range(covariates.shape[1]):
            if self.training and t<burn_in:
                with torch.no_grad():
                    hidden,latent,qm,qs,_,_=self.observe(hidden,latent,covariates[:,t],target[:,t]-baseline[:,t],mask[:,t],sample=True)
            else:
                hidden,latent,qm,qs,l,k=self.observe(hidden,latent,covariates[:,t],target[:,t]-baseline[:,t],mask[:,t],sample=True)
                nll.append(l);kl.append(k)
        return hidden,qm,qs,torch.stack(nll,1),torch.stack(kl,1)

    def rollout(self,hidden,posterior_mean,posterior_std,future,baseline,samples=8,allocation_override=None):
        batch,horizon,_=future.shape
        hidden=hidden[:,None,:].expand(-1,samples,-1).reshape(-1,self.hidden_dim)
        latent=(posterior_mean[:,None,:]+posterior_std[:,None,:]*torch.randn(batch,samples,self.latent_dim,device=hidden.device)).reshape(-1,self.latent_dim)
        # Response state is independent of the RSSM path conditional inputs.
        response=torch.randn(batch,samples,device=hidden.device)
        rho=.98*torch.sigmoid(self.persistence_logit) if self.coupled_noise else None
        draws=[]
        for t in range(horizon):
            cov=future[:,t,None,:].expand(-1,samples,-1).reshape(batch*samples,-1)
            hidden=self.transition(torch.cat([cov,latent],-1),hidden)
            pm,ps=self.prior(hidden,cov);latent=pm+ps*torch.randn_like(pm)
            mean,std=self.decode(hidden,latent);mean=mean.reshape(batch,samples);std=std.reshape(batch,samples)
            if self.coupled_noise:
                response=rho*response+torch.sqrt(1-rho.square())*torch.randn_like(response)
                allocation=torch.sigmoid(self.allocation_head(torch.cat([hidden,latent],-1))).reshape(batch,samples)
                if allocation_override is not None:
                    allocation=allocation*0+allocation_override
                eps=torch.sqrt(allocation)*response+torch.sqrt(1-allocation)*torch.randn_like(response)
            else:eps=torch.randn_like(response)
            draws.append(baseline[:,t,None]+mean+std*eps)
        return torch.stack(draws,-1)


def variogram_loss(actual,samples):
    h=actual.shape[-1]
    lag=torch.abs(torch.arange(h,device=actual.device)[:,None]-torch.arange(h,device=actual.device)[None,:])
    weights=torch.where(lag>0,1/lag.clamp_min(1),0.)
    real=(actual[:,:,None]-actual[:,None,:]).abs().clamp_min(1e-8).sqrt()
    predicted=(samples[:,:,:,None]-samples[:,:,None,:]).abs().clamp_min(1e-8).sqrt().mean(1)
    return (((real-predicted).square())*weights).sum((1,2)).mean()/weights.sum()
