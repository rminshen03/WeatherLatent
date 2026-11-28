"""Task-aligned load-unit response belief and conditional latent rollout.

Local-Gaussian observation updates replace the neural posterior. This is an
experimental hybrid RSSM/filter, not an exact nonlinear Bayesian filter.
"""
import math
import torch
from torch import nn
from weatherlatent.weather_rssm import WeatherRSSM


class ResponseWorldModel(nn.Module):
    def __init__(self,covariate_dim=29,hidden_dim=16,latent_dim=4,carry_belief=False,weather_memory=False,global_memory=False):
        super().__init__()
        self.core=WeatherRSSM(covariate_dim,hidden_dim,latent_dim,revision=False,coupled_noise=True)
        self.carry_belief=carry_belief;self.weather_memory=weather_memory;self.learn_memory=weather_memory or global_memory;self.latent_dim=latent_dim
        # These old RSSM components are not used by the local-Gaussian filter.
        for p in self.core.posterior_head.parameters():p.requires_grad_(False)
        self.core.persistence_logit.requires_grad_(False)
        self.memory_logit=nn.Parameter(torch.tensor(math.log((.95-.5)/(.999-.95))),requires_grad=self.learn_memory)
        if weather_memory:
            self.memory_adjustment=nn.Linear(hidden_dim,1)
            nn.init.zeros_(self.memory_adjustment.weight);nn.init.zeros_(self.memory_adjustment.bias)
        self.register_buffer('eye',torch.eye(latent_dim+1))

    def rho(self,hidden):
        if not self.learn_memory:return torch.full((len(hidden),),.95,device=hidden.device)
        adjustment=.25*torch.tanh(self.memory_adjustment(hidden).squeeze(-1)) if self.weather_memory else torch.zeros(len(hidden),device=hidden.device)
        return .5+.499*torch.sigmoid(self.memory_logit+adjustment)

    def noise_parameters(self,hidden,latent):
        mean,total_std=self.core.decode(hidden,latent)
        allocation=torch.sigmoid(self.core.allocation_head(torch.cat([hidden,latent],-1))).squeeze(-1).clamp(.02,.98)
        rho=self.rho(hidden)
        response_q=(1-rho.square())*allocation*total_std.square()+1e-6
        observation_r=(1-allocation)*total_std.square()+1e-6
        stationary=allocation*total_std.square()+1e-6
        return mean,response_q,observation_r,rho,stationary

    def initial(self,batch,device):
        hidden,latent=self.core.initial(batch,device)
        response_mean=torch.zeros(batch,device=device);response_variance=torch.full((batch,),.25,device=device)
        return hidden,latent,response_mean,response_variance

    def observe(self,hidden,latent,response_mean,response_variance,covariate,residual,mask):
        hidden=self.core.transition(torch.cat([covariate,latent],-1),hidden)
        pm,ps=self.core.prior(hidden,covariate)
        base_mean,q,r,rho,_=self.noise_parameters(hidden,pm)
        response_mean=rho*response_mean;response_variance=rho.square()*response_variance+q
        prior_mean=torch.cat([pm,response_mean[:,None]],-1)
        prior_cov=torch.diag_embed(torch.cat([ps.square(),response_variance[:,None]],-1))
        sensitivity=self.core.decoder.weight[0,self.core.hidden_dim:][None].expand(len(hidden),-1)
        vector=torch.cat([sensitivity,torch.ones(len(hidden),1,device=hidden.device)],-1)
        ph=(prior_cov@vector[:,:,None]).squeeze(-1)
        variance=(vector*ph).sum(-1)+r
        error=residual-(base_mean+response_mean)
        gain=ph/variance[:,None]
        mean=prior_mean+gain*error[:,None]
        correction=self.eye[None]-gain[:,:,None]*vector[:,None,:]
        covariance=correction@prior_cov@correction.transpose(-1,-2)+r[:,None,None]*gain[:,:,None]*gain[:,None,:]
        covariance=(covariance+covariance.transpose(-1,-2))/2+1e-7*self.eye
        mean=torch.where(mask[:,None],mean,prior_mean)
        covariance=torch.where(mask[:,None,None],covariance,prior_cov)
        nll=.5*(math.log(2*math.pi)+variance.log()+error.square()/variance)*mask
        return hidden,mean,covariance,nll

    def filter_history(self,covariates,target,baseline,mask,burn_in=120):
        hidden,z,dm,dv=self.initial(len(covariates),covariates.device);losses=[]
        for t in range(covariates.shape[1]):
            if self.training and t<burn_in:
                with torch.no_grad():h,m,p,_=self.observe(hidden,z,dm,dv,covariates[:,t],target[:,t]-baseline[:,t],mask[:,t])
            else:
                h,m,p,loss=self.observe(hidden,z,dm,dv,covariates[:,t],target[:,t]-baseline[:,t],mask[:,t]);losses.append(loss)
            hidden=h;z=m[:,:self.latent_dim];dm=m[:,-1];dv=p[:,-1,-1]
        return hidden,m,p,torch.stack(losses,1)

    def rollout(self,hidden,mean,covariance,future,baseline,samples=8):
        batch,horizon,_=future.shape;d=self.latent_dim
        covariance=covariance.clone();mean=mean.clone()
        if not self.carry_belief:
            # Reset only response belief; retain updated load latent marginal.
            _,_,_,_,stationary=self.noise_parameters(hidden,mean[:,:d])
            mean=torch.cat([mean[:,:d],torch.zeros(batch,1,device=hidden.device)],-1)
            top=torch.cat([covariance[:,:d,:d],torch.zeros(batch,d,1,device=hidden.device)],-1)
            bottom=torch.cat([torch.zeros(batch,1,d,device=hidden.device),stationary[:,None,None]],-1)
            covariance=torch.cat([top,bottom],-2)
        chol=torch.linalg.cholesky(covariance+1e-7*self.eye)
        initial=mean[:,None,:]+torch.einsum('bij,bmj->bmi',chol,torch.randn(batch,samples,d+1,device=hidden.device))
        latent=initial[:,:,:d].reshape(batch*samples,d);response=initial[:,:,-1].reshape(-1)
        hidden=hidden[:,None,:].expand(-1,samples,-1).reshape(batch*samples,self.core.hidden_dim)
        output=[]
        for t in range(horizon):
            cov=future[:,t,None,:].expand(-1,samples,-1).reshape(batch*samples,-1)
            hidden=self.core.transition(torch.cat([cov,latent],-1),hidden)
            pm,ps=self.core.prior(hidden,cov);latent=pm+ps*torch.randn_like(pm)
            mu,q,r,rho,_=self.noise_parameters(hidden,latent)
            response=rho*response+q.sqrt()*torch.randn_like(response)
            draw=mu+response+r.sqrt()*torch.randn_like(response)
            output.append(baseline[:,t,None]+draw.reshape(batch,samples))
        return torch.stack(output,-1)
