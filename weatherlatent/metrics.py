"""Empirical marginal CRPS used for validation checkpoint selection."""
import numpy as np


def fast_crps(actual, samples):
    m=samples.shape[1]
    ordered=np.sort(samples,axis=1)
    return float((np.abs(samples-actual[:,None,:]).mean(1)-(ordered*(2*np.arange(1,m+1)-m-1)[None,:,None]).sum(1)/m**2).mean())
