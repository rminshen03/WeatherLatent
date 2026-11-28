"""Common empirical-CDF scores and exact weighted path-mixture scores."""
import numpy as np
from scipy.spatial.distance import cdist


def marginal_scores(draws, truth):
    ordered = np.sort(draws, axis=1)
    n = draws.shape[1]
    crps = (np.abs(draws - truth[:, None]).mean(1)
            - (ordered * (2 * np.arange(1, n + 1) - n - 1)[None, :, None]).sum(1) / n**2).mean(1)
    # Same inverse empirical CDF convention as the weighted functional scores.
    lo, hi = ordered[:, int(np.ceil(.05*n))-1], ordered[:, int(np.ceil(.95*n))-1]
    return {'marginal_crps': crps, 'point_mae': np.abs(draws.mean(1)-truth).mean(1),
            'hourly_coverage': ((truth >= lo) & (truth <= hi)).mean(1),
            'hourly_width': (hi-lo).mean(1),
            'hourly_interval_score': (hi-lo+20*np.maximum(lo-truth, 0)+20*np.maximum(truth-hi, 0)).mean(1)}


def path_coefficients(off, on, truth):
    """a,b,c for exact Energy and variogram scores of a weighted mixture."""
    h = truth.shape[1]
    d00 = np.array([cdist(x, x).mean() for x in off])
    d11 = np.array([cdist(x, x).mean() for x in on])
    d01 = np.array([cdist(x, y).mean() for x, y in zip(off, on)])
    first0 = np.linalg.norm(off-truth[:, None], axis=2).mean(1)
    first1 = np.linalg.norm(on-truth[:, None], axis=2).mean(1)
    energy = np.stack([d01-.5*(d00+d11), first1-first0+d00-d01, first0-.5*d00]) / np.sqrt(h)
    distance = np.abs(np.arange(h)[:, None]-np.arange(h)[None])
    weights = np.divide(1., distance, out=np.zeros((h, h)), where=distance != 0)
    expectation0 = np.sqrt(np.abs(off[:, :, :, None]-off[:, :, None, :])).mean(1)
    expectation1 = np.sqrt(np.abs(on[:, :, :, None]-on[:, :, None, :])).mean(1)
    residual = np.sqrt(np.abs(truth[:, :, None]-truth[:, None, :])) - expectation0
    change = expectation1-expectation0
    variogram = np.stack([(change**2*weights).sum((1, 2)),
                          (-2*residual*change*weights).sum((1, 2)),
                          (residual**2*weights).sum((1, 2))]) / weights.sum()
    return {'energy_score': energy, 'variogram_p05': variogram}
