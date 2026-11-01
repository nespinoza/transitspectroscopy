"""Does the response of a pixel depend on its accumulated count only, or also on the rate? One
response curve shared by all datasets, fitted with a free rate and bias per pixel (no CRDS
linearity), with and without a rate term:

  x_pg = b_p + f_i(Q) (1 + ln(lambda_p/L0) h(Q)),   Q = lambda_p (g + tau)
  f_i(Q) = Q (1 + sum_k a_ik (Q/U)^k), k = 1..NA;   h(Q) = sum_k c_k (Q/U)^(k+1), k = 1..NC

p: a pixel in one dataset (rate lambda_p, bias b_p); i: the detector pixel, whose response f_i is
shared by every dataset that illuminates it (non-linearity differs between pixels), so the rate
term is measured by the same pixel seen at different rates. h starts at (Q/U)^2: a change of
curvature with rate, not of scale (a scale change is a rate, degenerate with lambda). Pixels: per column the row with the
largest first group (the brightest in light, not the one that ends highest: a neighbour of a
full core ends high by spill), groups while the pixel is below Q_MAX DN and its vertical
neighbours are below Q_MAX too (no spill in). Likelihood on increments, sigma^2 = photon + 2 read,
divided by the integrations in the median (x 1.25^2 for a median). Hot pixels in BAD skipped.
Median ramps of the first BLOCKS blocks of segment 1.
  python prism_count_only_test.py <out prefix> <label> [<label> ...]
Run from validation/.
"""
import sys, os, glob, json
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, diags
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

U, L0, NA, NC = 6e4, 5000., 4, 3
Q_MAX, MIN_FIRST, BLOCKS, GAIN, READ = float(os.environ.get('Q_MAX', 50000.)), 1000., 60, 1.40, 7.07
BAD = {(14, 125)}                                       # (row, column): hot since 2023


def load(label):
    files = sorted(glob.glob(f'runs/prism_multi/ramps_{label}*-seg001.npz'))
    d = np.load(files[0], allow_pickle=True)
    x = np.median(d['ramps'][:BLOCKS], 0).astype(float)          # groups, rows, cols
    n_int = BLOCKS*int(d['block'])
    rows, cols = np.asarray(d['rows']), np.asarray(d['cols'])
    pixels = []
    for j in range(x.shape[2]):
        r = int(np.argmax(x[0, :, j]))
        if x[0, r, j] < MIN_FIRST or (rows[r], cols[j]) in BAD or r in (0, x.shape[1] - 1):
            continue
        ok = (x[:, r, j] < Q_MAX) & (x[:, r - 1, j] < Q_MAX) & (x[:, r + 1, j] < Q_MAX)
        n = int(np.argmin(ok)) if not ok.all() else len(ok)            # leading good groups
        if n >= 2:
            pixels.append(dict(label=label, row=int(rows[r]), col=int(cols[j]), x=x[:n, r, j],
                               n_int=n_int))
    return pixels


def main():
    prefix, labels = sys.argv[1], sys.argv[2:]
    pix = [p for label in labels for p in load(label)]
    n_p = len(pix)
    obs = np.concatenate([np.diff(np.r_[0., p['x']]) for p in pix])
    sig = np.concatenate([1.25*np.sqrt(np.maximum(np.diff(np.r_[0., p['x']]), 0)/GAIN
                                       + 2*READ**2)/np.sqrt(p['n_int']) for p in pix])
    owner = np.concatenate([np.full(len(p['x']), i) for i, p in enumerate(pix)])
    group = np.concatenate([np.arange(1, len(p['x']) + 1) for p in pix]).astype(float)
    first = np.r_[True, owner[1:] != owner[:-1]]
    print(f'{n_p} pixels, {len(obs)} increments from {len(labels)} datasets', flush=True)
    lam0 = np.array([p['x'][0] for p in pix])
    keys = sorted({(p['row'], p['col']) for p in pix})
    upix = np.array([keys.index((p['row'], p['col'])) for p in pix])
    n_u = len(keys)
    n_rates = np.bincount(upix, minlength=n_u)
    print(f'{n_u} detector pixels, {int((n_rates > 1).sum())} seen by more than one dataset',
          flush=True)
    oa, oc = 2*n_p, 2*n_p + n_u*NA                       # offsets of a (n_u, NA) and c

    def model(theta, rate_term):
        lam = np.exp(theta[:n_p])[owner]
        b = theta[n_p:2*n_p][owner]
        a = theta[oa:oc].reshape(n_u, NA)[upix[owner]]
        c = theta[oc:oc + NC] if rate_term else np.zeros(NC)
        tau = theta[-1]

        def x_at(g):
            q = lam*(g + tau)
            u = q/U
            f = q*(1 + sum(a[:, k]*u**(k + 1) for k in range(NA)))
            h = sum(c[k]*u**(k + 2) for k in range(NC))
            return b + f*(1 + np.log(lam/L0)*h)
        return x_at(group) - np.where(first, 0., x_at(group - 1))   # increments (x_0 = 0)

    def fit(rate_term, start):
        def resid(theta):
            return (obs - model(theta, rate_term))/sig
        n_par = oc + NC + 1
        sparsity = lil_matrix((len(obs), n_par), dtype=int)
        for k, i in enumerate(owner):
            sparsity[k, i] = sparsity[k, n_p + i] = 1
            sparsity[k, oa + upix[i]*NA:oa + (upix[i] + 1)*NA] = 1
        sparsity[:, oc:] = 1
        res = least_squares(resid, start, jac_sparsity=sparsity, x_scale='jac', method='trf',
                            max_nfev=200)
        return res

    start = np.r_[np.log(lam0), np.zeros(n_p), np.zeros(n_u*NA), np.zeros(NC), 0.]
    r0 = fit(False, start)
    r1 = fit(True, r0.x)
    chi0, chi1 = 2*r0.cost, 2*r1.cost
    dof = len(obs) - (oc + NC + 1)
    J = r1.jac.tocsc()
    A = (J.T @ J).tocsc()
    A = A + diags(1e-9*A.diagonal().max()*np.ones(A.shape[0]))
    cs = slice(oc, oc + NC)
    E = np.zeros((A.shape[0], NC))
    E[np.arange(oc, oc + NC), np.arange(NC)] = 1
    c, c_cov = r1.x[cs], spsolve(A, E)[cs]*chi1/dof         # marginal covariance of c
    q = np.linspace(0, Q_MAX, 11)
    hq = np.array([[(qq/U)**(k + 2) for k in range(NC)] for qq in q])
    h, h_err = hq @ c, np.sqrt(np.einsum('ik,kl,il->i', hq, c_cov, hq))
    span = np.log(20000./1000.)                         # rate range of the datasets
    print(f'chi2 count-only {chi0:.1f}, with rate term {chi1:.1f} (dof {dof}); delta chi2 '
          f'{chi0 - chi1:.1f} for {NC} parameters; chi2/dof {chi1/dof:.2f}', flush=True)
    print('rate term: fractional change of x between rates 1k and 20k DN/group at Q = '
          + ', '.join(f'{qq/1e3:.0f}k: {1e3*span*hh:+.2f} +- {1e3*span*ee:.2f} x1e-3'
                      for qq, hh, ee in zip(q[2::2], h[2::2], h_err[2::2])), flush=True)
    # residuals per dataset against Q (count-only fit)
    resid0 = (obs - model(r0.x, False))
    lam = np.exp(r0.x[:n_p])[owner]
    qmid = lam*(group - 0.5 + r0.x[-1])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    summary = {}
    for k, label in enumerate(labels):
        m = np.array([pix[i]['label'] == label for i in owner])
        frac = resid0[m]/np.maximum(model(r0.x, False)[m], 1)
        edges = np.arange(0, Q_MAX + 1, 5000.)
        idx = np.digitize(qmid[m], edges)
        med = [np.median(frac[idx == i]) if (idx == i).sum() > 5 else np.nan
               for i in range(1, len(edges))]
        rate = np.median(np.exp(r0.x[:n_p])[[i for i, p in enumerate(pix) if p['label'] == label]])
        axes[0].plot(edges[:-1] + 2500, 1e3*np.asarray(med), 'o-', ms=3, color=f'C{k % 10}',
                     label=f'{label} ({rate:.0f} DN/group)')
        summary[label] = dict(rate=float(rate), resid_frac_per_5k=[float(v) for v in med])
    axes[0].axhline(0, color='k', lw=0.5)
    axes[0].set_xlabel('accumulated count Q at mid-group (DN)')
    axes[0].set_ylabel('data - count-only model, per increment (x1e-3)')
    axes[0].set_title('residuals of one count-only curve for all datasets')
    axes[0].legend(fontsize=6, ncol=2)
    axes[0].set_ylim(-15, 15)
    axes[1].fill_between(q, 1e3*span*(h - h_err), 1e3*span*(h + h_err), alpha=0.3)
    axes[1].plot(q, 1e3*span*h)
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].set_xlabel('accumulated count Q (DN)')
    axes[1].set_ylabel('x(20k DN/group) / x(1k DN/group) - 1 (x1e-3)')
    axes[1].set_title(f'fitted rate term (delta chi2 {chi0 - chi1:.0f}, chi2/dof {chi1/dof:.1f})')
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=120)
    json.dump(dict(chi2_count_only=chi0, chi2_rate=chi1, dof=dof, c=c.tolist(),
                   c_cov=c_cov.tolist(), tau=r0.x[-1],
                   h=h.tolist(), h_err=h_err.tolist(), q=q.tolist(), datasets=summary,
                   n_pixels=n_p), open(f'{prefix}.json', 'w'), indent=1)
    print('saved', prefix)


if __name__ == '__main__':
    main()
