"""Exact empirical marginal/coupling surgery and four-factor attribution."""
import math
import numpy as np
from weatherlatent.joint_scores import marginal_scores
from weatherlatent.functional_mixture import functional_scores


FACTORS = ['center', 'scale', 'marginal_shape', 'copula']


def swap_factors(world_off, world_on, reference, mask):
    a = np.sort(world_off, axis=1)
    b = np.sort(reference, axis=1)
    mu_a, mu_b = a.mean(1), b.mean(1)
    sd_a = np.maximum(a.std(1), 1e-8)
    sd_b = np.maximum(b.std(1), 1e-8)
    center = mu_b if mask & 1 else mu_a
    scale = sd_b if mask & 2 else sd_a
    shape = (b-mu_b[:, None])/sd_b[:, None] if mask & 4 else (a-mu_a[:, None])/sd_a[:, None]
    ordered = center[:, None]+scale[:, None]*shape
    templates = [reference, reference] if mask & 8 else [world_off, world_on]
    result = []
    for template in templates:
        rank = np.argsort(np.argsort(template, axis=1, kind='stable'), axis=1, kind='stable')
        result.append(np.take_along_axis(ordered, rank, axis=1))
    return result


def mixture_scores(off, on, truth, probability):
    # Each component has the same marginal sample sets, so these are exact
    # marginal scores of the weighted mixture, not unweighted approximations.
    result = marginal_scores(off, truth)
    for name, x0, x1, y in [('peak', off.max(2), on.max(2), truth.max(1)),
                           ('ramp', np.abs(np.diff(off, axis=2)).max(2),
                            np.abs(np.diff(on, axis=2)).max(2), np.abs(np.diff(truth, axis=1)).max(1))]:
        result.update({name+'_'+key: value for key, value in functional_scores(x0, x1, y, probability).items()})
    return result


def shapley_reductions(losses):
    """Positive contributions mean reference components reduce candidate loss.

    losses has shape (16, ...). Attribution is order-averaged mathematical
    bookkeeping for forecast surgery, not physical causal identification.
    """
    n = len(FACTORS)
    result = []
    for factor in range(n):
        value = np.zeros_like(losses[0])
        for mask in range(2**n):
            if mask & (1 << factor):
                continue
            k = mask.bit_count()
            weight = math.factorial(k)*math.factorial(n-k-1)/math.factorial(n)
            value += weight*(losses[mask]-losses[mask | (1 << factor)])
        result.append(value)
    return np.stack(result)
