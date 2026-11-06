"""Recover groups past the limit with an empirical response. For each group k and column j, R_kj = dimming at
group k / dimming of the current estimator in that column: the planet's spectrum cancels. R is learned as a
function of the column's charge at group 1, from other columns only (at least 4 columns away), so no
column calibrates itself, and SOSS isn't used. Each bin's groups are then combined with weights from their
out-of-transit covariance. Compared with the current estimator: error, and scatter against SOSS.
Run from validation/. Output: runs/wasp39/juliet/above_limit2.txt, figure, lc_above*.npz.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_colsum_lc as C  # noqa: E402

OUT = Path('runs/wasp39/juliet')
r = C.run('wasp39', None, directory='runs/prism_multi/means', quiet=True)
orb = json.loads(str(r['orbit']))
per = C.ORBITS['wasp39']['per']
wide = np.load(C.WIDE_LD)
ok = np.isfinite(wide['centres']) & np.isfinite(wide['q1'])
ramps, times, first, rows, cols, block = C.load_blocks(C.VISITS['wasp39'], 'runs/prism_multi/means')
k_ = first >= 1000
ramps, times = ramps[k_], times[k_]
T0 = json.load(open(OUT/'white_prism.json'))['t0'] - 2400000.5
wl = C.wavelengths(cols)
L = C.own_curve('lamp')
rs = np.abs(rows - 15) <= 5
top = ramps[:, 0][:, rs].max(1)
q = np.median(top, axis=0)                # charge of the brightest pixel at group 1
S = np.concatenate([L(c)[:, :, rs].sum(2) for c in np.array_split(ramps, 8)])
del ramps
in_t = np.abs(times - T0) < 0.035
oot = np.abs(times - T0) > 0.09
x = times - times.mean()
A_o, A_i = np.c_[np.ones(oot.sum()), x[oot]], np.c_[np.ones(in_t.sum()), x[in_t]]


def dim(F):
    """Fractional dimming at mid-transit, linear baseline; F: (blocks, columns or 1)."""
    co = np.linalg.lstsq(A_o, F[oot], rcond=None)[0]
    return 1 - np.mean(F[in_t]/(A_i @ co), axis=0)


Fcur = r['flux'].astype(float)
kap = r['resp_a']/r['resp_b']
yref = dim(Fcur)/kap
y = np.stack([dim(S[:, g]) for g in range(5)])
Rraw = y/yref
reads = r['reads']
use = (cols >= 30) & (cols < 200) & np.isfinite(yref) & (yref > 0)


def learn(g, j, width=0.08, gap=4):
    """Median R of other columns with similar charge at group 1."""
    m = use & (np.abs(cols - cols[j]) > gap) & (np.abs(np.log(np.maximum(q, 1.)) - np.log(max(q[j], 1.))) < width)
    if m.sum() < 5:
        m = use & (np.abs(cols - cols[j]) > gap) & (np.abs(np.log(np.maximum(q, 1.)) - np.log(max(q[j], 1.))) < 3*width)
    return np.median(Rraw[g, m]) if m.sum() else np.nan


R = np.array([[learn(g, j) for j in range(len(cols))] for g in range(5)])
lines = []
for lo, hi in ((64, 89), (89, 105), (105, 121), (121, 133), (133, 150)):
    m = (cols >= lo) & (cols < hi)
    lines.append(f'cols {lo}-{hi}: groups in use {np.median(reads[m]):.0f}, charge at group 1 {np.median(q[m])/1e3:.1f} kDN; R learned ' + ' '.join(f'{np.nanmedian(R[g, m]):.3f}' for g in range(5)) +
                 '; scatter of the column values about it ' + ' '.join(f'{np.nanstd((Rraw - R)[g, m]):.3f}' for g in range(5)))
print('\n'.join(lines), flush=True)
fig, ax = plt.subplots(1, 3, figsize=(12.5, 4), sharey=True)
for a, g in zip(ax, (2, 3, 4)):
    sel = (cols >= 45) & (cols < 200)
    a.scatter(q[sel]/1e3, Rraw[g, sel], c=reads[sel], s=16, cmap='viridis')
    so = np.argsort(q[sel])
    a.plot(q[sel][so]/1e3, R[g, sel][so], color='#d9711c', lw=1.5)
    a.set_title(f'group {g + 1}')
    a.set_xlabel('brightest pixel at group 1 (kDN)')
    a.grid(True, color='#e4e3df')
    a.set_ylim(0.4, 1.15)
ax[0].set_ylabel('dimming relative to the current estimator')
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_above_response.png', dpi=130)
plt.close(fig)
sp = np.load(OUT/'spectra_lit.npz')['soss']
q1i = lambda c: np.interp(c, wide['centres'][ok], wide['q1'][ok])
q2i = lambda c: np.interp(c, wide['centres'][ok], wide['q2'][ok])
ref = np.load(OUT/'lc_prism.npz')
LO, HI = ref['lo'], ref['hi']
good = np.isfinite(wl) & np.isfinite(yref)
res = {}
T = times + 2400000.5
for K in ('current', 3, 4, 5, 'g5only'):
    rows_ = []
    F_out, E_out, Cen = [], [], []
    for lo, hi in zip(LO, HI):
        if hi > 2.08:
            continue
        m = good & (wl >= lo) & (wl < hi)
        if not m.any():
            continue
        c = 0.5*(lo + hi)
        if K == 'current':
            f = Fcur[:, m].sum(1)
            kb = r['resp_a'][m].sum()/r['resp_b'][m].sum()
            f = 1 + (f/np.median(f[oot]) - 1)/kb
        else:
            comp = []
            gs = [4] if K == 'g5only' else list(range(K))
            for g in gs:
                s_ = S[:, g][:, m]
                wg = np.median(s_[oot], axis=0)
                Rb = (wg*R[g, m]).sum()/wg.sum()
                sb = s_.sum(1)
                comp.append(1 + (sb/np.median(sb[oot]) - 1)/Rb)
            comp = np.array(comp)
            co = np.linalg.lstsq(A_o, comp[:, oot].T, rcond=None)[0]
            res_o = comp[:, oot].T - A_o @ co
            cov = np.cov(res_o.T) if len(gs) > 1 else np.array([[1.]])
            w = np.linalg.solve(cov, np.ones(len(gs))) if len(gs) > 1 else np.ones(1)
            w = w/w.sum()
            f = w @ comp
        d, e, s = C.fit_bin(f, T - 2400000.5 if False else times, orb, per, q1i(c), q2i(c), 1)
        rows_.append((c, 1e6*d, 1e6*e))
        F_out.append(f/np.median(f[oot])), E_out.append(np.nan), Cen.append(c)
    rows_ = np.array(rows_)
    res[K] = rows_
    if K in (5,):
        d_ = np.diff(np.array(F_out), axis=1)
        np.savez(OUT/'lc_above.npz', t=T, flux=np.array(F_out), err=1.4826*np.median(np.abs(d_ - np.median(d_, axis=1, keepdims=True)), axis=1)/np.sqrt(2),
                 centres=Cen, kappa=np.ones(len(Cen)), lo=np.array(Cen) - 0.02, hi=np.array(Cen) + 0.02, white=np.mean(F_out, axis=0), white_err=1e-4)
    com, ia, ib = np.intersect1d(rows_[:, 0].round(2), sp[:, 0].round(2), return_indices=True)
    out = [f'groups {K}:']
    for lo, hi in ((0.86, 2.06), (0.94, 1.5), (1.5, 2.06)):
        mm = (com > lo) & (com < hi)
        dd, ee = rows_[ia, 1][mm] - sp[ib, 1][mm], np.hypot(rows_[ia, 2][mm], sp[ib, 2][mm])
        w_ = 1/ee**2
        mu = (dd*w_).sum()/w_.sum()
        cu = dd - np.polyval(np.polyfit(com[mm], dd, 3), com[mm])
        out.append(f'{lo}-{hi}: mean {mu:+5.0f}, scatter {dd.std():4.0f} (cubic {cu.std():4.0f}), PRISM err {np.median(rows_[ia, 2][mm]):3.0f}, chi2 {((dd - mu)**2*w_).sum():6.1f}/{mm.sum() - 1}')
    lines.append(' | '.join(out))
    print(lines[-1], flush=True)
(OUT/'above_limit2.txt').write_text('\n'.join(lines) + '\n')
