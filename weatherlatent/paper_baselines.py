"""Small weather-conditioned reference adaptations, not proposed innovations."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn


class LSTMReference(nn.Module):
    def __init__(self,c):
        super().__init__();d=c['hidden_dim'];layers=c['layers']
        self.encoder=nn.LSTM(31,d,layers,batch_first=True,dropout=c['dropout'])
        self.decoder=nn.LSTM(29,d,layers,batch_first=True,dropout=c['dropout'])
        self.head=nn.Linear(d,1)

    def forward(self,history,future,full_covariates):
        _,state=self.encoder(history)
        decoded,_=self.decoder(future,state)
        return self.head(decoded).squeeze(-1)+future[:,:,26:28].mean(-1)


class TransformerReference(nn.Module):
    def __init__(self,c):
        super().__init__();d=c['hidden_dim']
        self.history=nn.Linear(31,d);self.future=nn.Linear(29,d)
        self.model=nn.Transformer(d_model=d,nhead=c['heads'],num_encoder_layers=c['layers'],num_decoder_layers=c['layers'],dim_feedforward=c['feedforward_dim'],dropout=c['dropout'],batch_first=True)
        position=torch.arange(193)[:,None]
        rate=torch.exp(torch.arange(0,d,2)*(-math.log(10000.)/d))
        pe=torch.zeros(193,d);pe[:,0::2]=torch.sin(position*rate);pe[:,1::2]=torch.cos(position*rate)
        self.register_buffer('position',pe);self.head=nn.Linear(d,1)

    def forward(self,history,future,full_covariates):
        src=self.history(history)+self.position[:168]
        tgt=self.future(future)+self.position[168:]
        return self.head(self.model(src,tgt)).squeeze(-1)+future[:,:,26:28].mean(-1)


class TimeXerReference(nn.Module):
    def __init__(self,c):
        super().__init__()
        sys.path.insert(0,str(Path('upstream/TimeXer').resolve()))
        from models.TimeXer import Model
        spec=SimpleNamespace(task_name='long_term_forecast',features='MS',seq_len=168,pred_len=25,use_norm=False,
            patch_len=c['patch_len'],enc_in=1,d_model=c['hidden_dim'],dropout=c['dropout'],embed='timeF',freq='h',factor=3,
            n_heads=c['heads'],d_ff=c['feedforward_dim'],activation='gelu',e_layers=c['layers'])
        self.core=Model(spec)
        # Official endogenous patches/attention/head retained. Only external
        # token projection length extends to include already-known future inputs.
        self.core.ex_embedding.value_embedding=nn.Linear(193,c['hidden_dim'])

    def forward(self,history,future,full_covariates):
        endogenous,nvars=self.core.en_embedding(history[:,:,0][:,None,:])
        observed=torch.cat([history[:,:,-1],torch.zeros_like(future[:,:,0])],1)
        external=self.core.ex_embedding(torch.cat([full_covariates,observed[:,:,None]],-1),None)
        encoded=self.core.encoder(endogenous,external)
        encoded=encoded.reshape(-1,nvars,encoded.shape[-2],encoded.shape[-1]).permute(0,1,3,2)
        return self.core.head(encoded).squeeze(1)+future[:,:,26:28].mean(-1)


def build_model(name,c):
    return {'lstm':LSTMReference,'transformer':TransformerReference,'timexer':TimeXerReference}[name](c)
