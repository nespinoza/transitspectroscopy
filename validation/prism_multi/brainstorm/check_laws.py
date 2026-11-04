"""Static-map transfer laws: are they a difference of one function, A(a, b) = h(a) - h(b) (a
discrete Laplacian of h(Q), the integrated brighter-fatter form)? How smooth are they along rays?"""

import numpy as np, json
from math import comb

N = 7
PAIRS = [(i, j) for i in range(N + 1) for j in range(i + 1, N + 1)]
names = ['h', 'v', 'd', 'v2', 'h2']


def B(u):
    return np.stack([comb(N, i) * u**i * (1 - u) ** (N - i) for i in range(N + 1)])


U = 6e4
g = np.linspace(0, 1, 61)
bg = B(g)
for fit in ('nonsat', 'sat_all'):
    d = np.load(f'runs/prism_multi/static/{fit}.npz')
    w = d['w']
    print(
        '===',
        fit,
        'nl',
        np.round(d['nl'], 2).tolist(),
        {k: np.round(d[k], 3).tolist() for k in ('full_z', 'alpha', 'bloom_logit') if k in d.files},
    )
    for o in range(w.shape[0]):
        W = np.zeros((N + 1, N + 1))
        W[tuple(np.array(PAIRS).T)] = w[o]
        W = 0.01 * U * (W - W.T)
        A = bg.T @ W @ bg  # A(a, b) DN, a -> b
        # domain the data sample: charges below 45k; a >= b
        aa, bb = np.meshgrid(g * U, g * U, indexing='ij')
        dom = (aa < 45e3) & (bb < 45e3)
        # separable fit h(a) - h(b)
        n = len(g)
        idx = np.argwhere(dom)
        M = np.zeros((len(idx), n))
        M[np.arange(len(idx)), idx[:, 0]] += 1
        M[np.arange(len(idx)), idx[:, 1]] -= 1
        h = np.linalg.lstsq(M, A[dom], rcond=None)[0]
        res = A[dom] - M @ h
        # along rays: b = r a, ratio typical of rows 15->14 (0.4), 15->16 (0.15), faint (0.05)
        s = {}
        for r in (0.4, 0.15, 0.6):
            a = np.linspace(0, 45e3, 10) / U
            ba, bb_ = B(a), B(r * a)
            s[r] = np.round(np.einsum('ik,ij,jk->k', ba, W, bb_)).astype(int).tolist()
        print(
            f' {names[o]:3s}: rms A {A[dom].std():7.1f} DN; residual from h(a)-h(b) '
                f'{res.std():6.1f} DN ({res.std() / A[dom].std():.2f}); A along rays '
                    f'a=0..45k, b=r a: {s}'
        )
