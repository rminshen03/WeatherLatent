"""Exact proper-score coefficients for a mixture of saved scenario ensembles."""
import numpy as np


def scalar_crps_coefficients(off,on,truth):
    a0=np.abs(off-truth[:,None]).mean(1);a1=np.abs(on-truth[:,None]).mean(1);b00=np.abs(off[:,:,None]-off[:,None,:]).mean((1,2));b11=np.abs(on[:,:,None]-on[:,None,:]).mean((1,2));b01=np.abs(off[:,:,None]-on[:,None,:]).mean((1,2))
    return np.maximum(b01-.5*(b00+b11),0.),a1-a0+b00-b01,a0-.5*b00


def weighted_quantile_pair(off,on,probability,quantile):
    m=off.shape[1];values=np.concatenate([off,on],axis=1);weights=np.column_stack([np.broadcast_to((1-probability[:,None])/m,off.shape),np.broadcast_to(probability[:,None]/m,on.shape)]);order=np.argsort(values,axis=1,kind='stable');values=np.take_along_axis(values,order,axis=1);weights=np.take_along_axis(weights,order,axis=1);cdf=np.cumsum(weights,axis=1);index=np.argmax(cdf+1e-12>=quantile,axis=1);return values[np.arange(len(values)),index]


def functional_scores(off,on,truth,probability):
    a,b,c=scalar_crps_coefficients(off,on,truth);lo=weighted_quantile_pair(off,on,probability,.05);hi=weighted_quantile_pair(off,on,probability,.95);return {'crps':a*probability**2+b*probability+c,'interval_score':hi-lo+20*np.maximum(lo-truth,0)+20*np.maximum(truth-hi,0),'coverage':((truth>=lo)&(truth<=hi)).astype(float),'width':hi-lo}
