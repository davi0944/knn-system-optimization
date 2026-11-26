"""Independent direct-distance oracle, edge cases and metamorphic tests."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from knn import search


def verify():
    rng = np.random.default_rng(20261126)
    cases = [(rng.uniform(-1, 1, (n, d)), rng.uniform(-1, 1, (m, d)), k)
             for n, m, d, k in [(1, 1, 1, 1), (7, 31, 13, 1), (19, 53, 32, 10), (3, 9, 5, 9)]]
    cases += [(np.zeros((3, 4)), np.zeros((17, 4)), 5),
              (np.array([[0., 0.], [1., 1.]]), np.array([[0., 0.], [1., 1.], [-1., -1.], [1., 1.]]), 3),
              (np.empty((0, 4)), np.ones((4, 4)), 2)]
    count, error = 0, 0.
    with threadpool_limits(limits=1, user_api='blas'):
        for q, x, k in cases:
            d = np.array([[sum((float(a)-float(b))**2 for a, b in zip(qi, xi)) for xi in x] for qi in q]).reshape(len(q), len(x))
            oi = np.argsort(d, kind='stable', axis=1)[:, :k]
            ov = np.take_along_axis(d, oi, axis=1)
            for method in ['direct', 'gram', 'partial', 'blocked']:
                for block in [1, 7, 64]:
                    i, v = search(q, x, k, method, block)
                    np.testing.assert_array_equal(i, oi)
                    np.testing.assert_allclose(v, ov, rtol=1e-11, atol=1e-11)
                    error = max(error, float(np.max(np.abs(v-ov), initial=0)))
                    count += 1
        q, x, k = cases[2]
        i, v = search(q, x, k)
        for a, b, factor in [(q*2, x*2, 4), (q+2, x+2, 1)]:
            j, w = search(a, b, k)
            np.testing.assert_array_equal(i, j)
            np.testing.assert_allclose(w, v*factor, rtol=1e-11, atol=1e-11)
            count += 1
        for kwargs in [dict(k=0), dict(k=100), dict(block=0), dict(method='bad')]:
            try:
                search(q, x, **kwargs)
            except ValueError:
                count += 1
            else:
                raise AssertionError('invalid input accepted')
        for bad in [np.nan, np.inf, 17.]:
            try:
                search(np.array([[bad]*x.shape[1]]), x)
            except ValueError:
                count += 1
            else:
                raise AssertionError('invalid domain accepted')
    return dict(passed=True, checks=count, max_abs_error=error,
                formal_verification=False, oracle='Python scalar direct squared distance')


if __name__ == '__main__':
    result = verify()
    Path('results').mkdir(exist_ok=True)
    Path('results/verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result)
