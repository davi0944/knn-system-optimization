"""Exact squared-L2 top-k for finite, bounded float64 feature vectors."""
import numpy as np


def validate(q, x, k, block):
    q, x = np.asarray(q, dtype=np.float64), np.asarray(x, dtype=np.float64)
    if q.ndim != 2 or x.ndim != 2 or q.shape[1] != x.shape[1] or x.shape[0] == 0:
        raise ValueError('incompatible feature matrices')
    if not 1 <= k <= len(x) or block < 1:
        raise ValueError('invalid k or block')
    if not np.isfinite(q).all() or not np.isfinite(x).all():
        raise ValueError('features must be finite')
    # Explicit domain keeps Gram cancellation small; unbounded data needs centering.
    if max(np.max(np.abs(q), initial=0), np.max(np.abs(x), initial=0)) > 16:
        raise ValueError('feature magnitude must be <= 16; center/scale first')
    return q, x


def select(d, k, partial):
    if partial:
        ids = np.argpartition(d, k-1, axis=1)[:, :k]
        # Resolve boundary ties by ascending database index, exactly as stable sort.
        for row in range(len(d)):
            threshold = d[row, ids[row]].max()
            smaller = np.flatnonzero(d[row] < threshold)
            equal = np.flatnonzero(d[row] == threshold)
            ids[row] = np.concatenate((smaller, equal[:k-len(smaller)]))
        vals = np.take_along_axis(d, ids, axis=1)
        order = np.lexsort((ids, vals), axis=1)
        ids = np.take_along_axis(ids, order, axis=1)
    else:
        ids = np.argsort(d, axis=1, kind='stable')[:, :k]
    return ids, np.take_along_axis(d, ids, axis=1)


def search(q, x, k=10, method='blocked', block=64):
    """Includes validation, norm preparation, distance and sorted top-k output.

    Does not approximate neighbors. Floating point near-ties can differ between
    direct and Gram formulations; see verification and report limitations.
    """
    q, x = validate(q, x, k, block)
    if method not in ('direct', 'gram', 'partial', 'blocked'):
        raise ValueError('unknown method')
    ids = np.empty((len(q), k), dtype=np.int64)
    vals = np.empty((len(q), k), dtype=np.float64)
    xn = np.einsum('ij,ij->i', x, x) if method != 'direct' else None
    step = block if method in ('direct', 'blocked') else max(1, len(q))
    for start in range(0, len(q), step):
        a = q[start:start+step]
        if method == 'direct':
            delta = a[:, None, :] - x[None, :, :]
            np.square(delta, out=delta)
            d = delta.sum(axis=2)
        else:
            d = a @ x.T
            d *= -2
            d += np.einsum('ij,ij->i', a, a)[:, None]
            d += xn[None, :]
            np.maximum(d, 0, out=d)
        i, v = select(d, k, method in ('partial', 'blocked'))
        ids[start:start+len(a)] = i
        vals[start:start+len(a)] = v
    return ids, vals
