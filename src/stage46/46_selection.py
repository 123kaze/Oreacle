"""Locked Q14 screening. Only (slot, q), total byte errors and pre-exp fields enter selection."""
import numpy as np
import math

SLOTS = (0, *range(3, 16))
ARMS = [('Global-Nearest',14,(0,)), ('Spatial-Nearest',14,SLOTS),
        ('Global-Diverse',14,(0,)), ('Spatial-Diverse',14,SLOTS)]


def rank(key, errors):
    slot, q = key
    return abs(errors[key]), slot, abs(q), q


def ordering(errors):
    assert len(errors) == 210
    return sorted(errors, key=lambda key: rank(key,errors))


def nearest(errors):
    return ordering(errors)[:14]


def distances(slots, offsets):
    """Squared RMS in the pre-exp log2 field, not a byte or decoded-image distance.

    Use each actual FP32 offset array (before the scalar q shift), promoted to
    float64. The decomposition makes same-slot distances exactly dyadic.
    """
    slots = tuple(slots)
    if slots == (0,):
        assert offsets is None
        return lambda a,b: ((a[1]-b[1])/16384.0)**2
    assert slots == SLOTS and offsets.dtype == np.float32
    assert offsets.ndim == 3 and offsets.shape[0] == len(slots)
    assert np.isfinite(offsets).all() and not np.any(offsets[0])
    x = offsets.reshape(len(slots), -1).astype(np.float64)
    mean = x.mean(axis=1)
    x -= mean[:, None]
    delta = {}
    for i, a in enumerate(slots):
        for j, b in enumerate(slots):
            delta[a,b] = (float(np.mean((x[i]-x[j])**2)), float(mean[i]-mean[j]))
    def squared(a,b):
        var, shift = delta[a[0],b[0]]
        return var + (shift + (a[1]-b[1])/16384.0)**2
    return squared


def diverse(errors, squared):
    ordered = ordering(errors)
    feasible = [k for k in ordered if abs(errors[k]) <= 8]
    assert feasible, 'no rate-feasible probes'
    if len(feasible) <= 14:
        return ordered[:14]
    selected = [feasible[0]]
    gap = {k:float('inf') for k in feasible[1:]}
    while len(selected) < 14:
        for k in gap:
            gap[k] = min(gap[k], squared(k, selected[-1]))
        pick = min(gap, key=lambda k:(-gap[k], rank(k,errors)))
        selected.append(pick)
        del gap[pick]
    return selected


def coverage(errors, selected, squared):
    valid = [k for k in errors if abs(errors[k]) <= 8]
    keep = [k for k in selected if abs(errors[k]) <= 8]
    assert len(set(keep)) == len(keep) == min(14,len(valid)) and keep
    near = [math.sqrt(min(squared(k,v) for v in keep)) for k in valid]
    span = max(math.sqrt(squared(a,b)) for a in keep for b in keep)
    return dict(cover_radius=max(near), mean_gap=math.fsum(near)/len(near),
                field_span=span, selected_slots=len({k[0] for k in keep}),
                q_span=max(k[1] for k in keep)-min(k[1] for k in keep),
                feasible_pool=len(valid))
