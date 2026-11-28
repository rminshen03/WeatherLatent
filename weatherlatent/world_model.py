"""Minimal conditional latent world-model candidates, not validated innovations."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class WeatherWorldModel(nn.Module):
    def __init__(self, history_dim, future_dim, revision_dim, state_dim=16, assimilation=False, stochastic=False):
        super().__init__()
        self.state_dim = state_dim
        self.assimilation = assimilation
        self.stochastic = stochastic
        self.encoder = nn.GRU(history_dim, state_dim, batch_first=True)
        self.history_head = nn.Linear(state_dim, 1)
        context = state_dim + 1 + revision_dim
        if assimilation:
            self.observation_update = nn.Linear(state_dim + 1, state_dim)
            self.weather_update = nn.Linear(revision_dim, state_dim)
            self.weather_gate = nn.Linear(state_dim + revision_dim, state_dim)
        else:
            self.unified_update = nn.Sequential(nn.Linear(context, 20), nn.Tanh(), nn.Linear(20, state_dim))
        self.transition = nn.GRUCell(future_dim, state_dim)
        self.decoder = nn.Linear(state_dim, 2)
        if stochastic:
            self.transition_scale = nn.Linear(state_dim, state_dim)
            nn.init.constant_(self.transition_scale.bias, -2.)
        nn.init.normal_(self.decoder.weight, std=.01)
        with torch.no_grad():
            self.decoder.bias[:] = torch.tensor([0., -1.])

    def encode(self, history):
        states, _ = self.encoder(history)
        return states[:, -1], self.history_head(states[:, -2]).squeeze(-1), states

    def revise(self, state, observation_innovation, revision_context):
        if not self.assimilation:
            return state + .2*self.unified_update(torch.cat([state, observation_innovation[:,None], revision_context], -1))
        observation = torch.tanh(self.observation_update(torch.cat([state, observation_innovation[:,None]], -1)))
        weather = torch.tanh(self.weather_update(revision_context))
        gate = torch.sigmoid(self.weather_gate(torch.cat([state, revision_context], -1)))
        return state + .2*(observation + gate*weather)

    def rollout(self, state, innovation, revision, future, baseline, samples=8, stochastic_draws=True, latent_noise=True, decoder_noise=True, return_parts=False):
        # Temporary rollout state never mutates the persistent observation state.
        batch, horizon, _ = future.shape
        belief = self.revise(state, innovation, revision)
        latent = belief[:,None,:].expand(-1,samples,-1).reshape(-1,self.state_dim)
        draws, means, decoder_scales = [], [], []
        for step in range(horizon):
            condition = future[:,step,None,:].expand(-1,samples,-1).reshape(batch*samples,-1)
            latent = self.transition(condition, latent)
            if self.stochastic and stochastic_draws:
                scale = .3*torch.sigmoid(self.transition_scale(latent))
                latent_epsilon = torch.randn_like(latent)
                if latent_noise:
                    latent = latent + scale*latent_epsilon
            parameters = self.decoder(latent).reshape(batch,samples,2)
            mean = baseline[:,step,None] + parameters[...,0]
            scale = F.softplus(parameters[...,1]).clamp(.02,3.)
            if stochastic_draws:
                decoder_epsilon = torch.randn_like(mean)
                draw = mean + scale*decoder_epsilon if decoder_noise else mean
            else:
                draw = mean
            draws.append(draw)
            if return_parts:
                means.append(mean)
                decoder_scales.append(scale)
        result = torch.stack(draws,dim=-1)
        if return_parts:
            return result, torch.stack(means,dim=-1), torch.stack(decoder_scales,dim=-1)
        return result

    def forward(self, history, revision, future, baseline, samples=8):
        state, prior, states = self.encode(history)
        innovation = history[:,-1,0] - prior
        draws = self.rollout(state, innovation, revision, future, baseline, samples)
        history_prediction = self.history_head(states[:,:-1]).squeeze(-1)
        return draws, history_prediction


def proper_sample_loss(actual, samples):
    """Fair finite-ensemble CRPS + .2 normalized energy, same for all variants."""
    m = samples.shape[1]
    if m < 2:
        raise ValueError('At least two independent samples required')
    ordered = samples.sort(dim=1).values
    weights = (2*torch.arange(1,m+1,device=samples.device)-m-1)[None,:,None]
    crps = (samples-actual[:,None,:]).abs().mean() - (ordered*weights).sum(1).mean()/(m*(m-1))
    first = torch.linalg.vector_norm(samples-actual[:,None,:],dim=-1).mean()
    second = torch.linalg.vector_norm(samples[:,:,None,:]-samples[:,None,:,:],dim=-1).sum((1,2)).mean()/(2*m*(m-1))
    energy = (first-second)/np.sqrt(actual.shape[-1])
    return crps + .2*energy
