"""Kipping q1, q2 against u1, u2 (Coulombe, Roy & Benneke) for the WASP-39 b juliet fits: depth change
per band, PRISM minus SOSS, published spectra and other modes, physical checks, figure. Run from
validation/ with the folder of published spectra as argument. Output: runs/wasp39/juliet/ld_compare.txt.
"""
import csv
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from scipy.stats import chi2 as chi2_dist

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path('runs/wasp39/juliet')
base = Path(sys.argv[1])
J = 'JW'


def load(inst):
    z = np.load(OUT/f'lc_{inst}.npz')
    rows = []
    for i, c in enumerate(z['centres']):
        a, b = OUT/f'post_{inst}_{i}.npz', OUT/f'post_{inst}_{i}_u.npz'
        if not (a.exists() and b.exists()):
            continue
        p, q = np.load(a), np.load(b)
        dp, dq = 1e6*p['p_p1']**2, 1e6*q['p_p1']**2
        u1, u2 = q[f'u1_{J}'], q[f'u2_{J}']
        sg = lambda x: np.diff(np.percentile(x, [16, 84]))[0]/2
        # Kipping's triangle: u1 + u2 < 1, u1 > 0, u1 + 2 u2 > 0
        phys = np.mean((u1 + u2 < 1) & (u1 > 0) & (u1 + 2*u2 > 0))
        rows.append((c, np.median(dp), sg(dp), np.median(dq), sg(dq), np.median(u1), sg(u1), np.median(u2), sg(u2),
                     phys, float(p['lnZ']), float(q['lnZ']), np.median(q[f'sigma_w_{J}']), np.median(q[f'GP_sigma_{J}'])*1e6))
    return np.array(rows)


P, S = load('prism'), load('soss')
np.savez(OUT/'spectra_u.npz', prism=P, soss=S,
         columns=('wl', 'd_q', 'e_q', 'd_u', 'e_u', 'u1', 'e1', 'u2', 'e2', 'physical', 'lnZ_q', 'lnZ_u', 'jitter', 'gp'))
lines = [f'bins: PRISM {len(P)}, SOSS {len(S)}']
BANDS = ((0.62, 0.86), (0.86, 1.32), (1.32, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.36))
lines.append('\nchange in depth, u1,u2 minus q1,q2: median, min, max (ppm); median change in the error; median error u; '
             'fraction of the posterior physical; Delta lnZ (q minus u)')
for name, A in (('PRISM', P), ('SOSS', S)):
    for lo, hi in BANDS:
        m = (A[:, 0] >= lo) & (A[:, 0] < hi)
        if m.sum() < 2:
            continue
        d = A[m, 3] - A[m, 1]
        lines.append(f'  {name:5s} {lo:.2f}-{hi:.2f} ({m.sum():2d}): {np.median(d):+5.0f} [{d.min():+5.0f} {d.max():+5.0f}]; '
                     f'error {np.median(A[m, 4] - A[m, 2]):+4.0f}, {np.median(A[m, 4]):4.0f}; physical {np.median(A[m, 9]):.2f} '
                     f'(lowest {A[m, 9].min():.2f}); u1 {np.median(A[m, 5]):+.3f} +- {np.median(A[m, 6]):.3f}, '
                     f'u2 {np.median(A[m, 7]):+.3f} +- {np.median(A[m, 8]):.3f}; dlnZ {np.median(A[m, 10] - A[m, 11]):+.1f}')
wp, ws = P[:, 0].round(2), S[:, 0].round(2)
com, ip, iss = np.intersect1d(wp, ws, return_indices=True)
lines.append('\nPRISM minus SOSS, 0.04 um bins: weighted mean, scatter (expected), chi2 about a constant, p; for q1,q2 then u1,u2')
for lo, hi in ((0.62, 0.86), (0.86, 2.06), (1.0, 1.32), (0.94, 1.5), (2.06, 2.8), (0.62, 2.8)):
    m = (com > lo) & (com < hi)
    row = []
    for di, ei in ((1, 2), (3, 4)):
        d = P[ip, di][m] - S[iss, di][m]
        e = np.hypot(P[ip, ei][m], S[iss, ei][m])
        w = 1/e**2
        mu = (d*w).sum()/w.sum()
        ch = ((d - mu)**2*w).sum()
        row.append(f'{mu:+5.0f} +- {w.sum()**-0.5:2.0f}, {d.std():3.0f} ({np.median(e):3.0f}), {ch:5.1f}/{m.sum() - 1} p {chi2_dist.sf(ch, m.sum() - 1):.2f}')
    lines.append(f'  {lo:.2f}-{hi:.2f}: ' + '   |   '.join(row))
m = (com > 0.86) & (com < 2.06)
for di, ei, tag in ((1, 2, 'q1,q2'), (3, 4, 'u1,u2')):
    d, e = P[ip, di][m] - S[iss, di][m], np.hypot(P[ip, ei][m], S[iss, ei][m])
    k = len(d)//5
    lines.append(f'  0.2 um bins 0.86-2.06, {tag}: scatter {d[:k*5].reshape(k, 5).mean(1).std():.0f}, expected {np.median(np.sqrt((e[:k*5]**2).reshape(k, 5).sum(1))/5):.0f}')


def wm(sp, lo, hi):
    g = (sp[0] >= lo) & (sp[0] < hi) & np.isfinite(sp[1])
    if g.sum() < 2:
        return np.nan
    return (sp[1][g]/sp[2][g]**2).sum()/(1/sp[2][g]**2).sum()


def read_b(ld, mode):
    f = base/'bm'/f'{ld}__{mode}__R100.csv'
    r = list(csv.DictReader(open(f)))
    pp = np.array([float(x['rp/rs']) for x in r])
    return (np.array([float(x['wave']) for x in r]), 1e6*pp**2,
            1e6*pp*np.array([float(x['rp/rs_err_low']) + float(x['rp/rs_err_hih']) for x in r]))


REF = {}
for n in ('Eureka', 'FIREFLy', 'Tiberius', 'Tshirt'):
    with h5py.File(base/f'x/transit_spectra/{n}_transit_spec.h5', 'r') as f:
        REF[f'Rustamkulov {n}'] = (f['wavelength'][()], 1e6*f['transit_depth'][()], 1e6*f['transit_depth_uncertainty'][()])
for ld, t in (('Fit_LimbDarkening', 'fit'), ('Fixed_LimbDarkening', 'fixed')):
    for mode, lab in (('NIRSpec_G395H_NRS1', 'G395H NRS1'), ('NIRSpec_G395H_NRS2', 'G395H NRS2'), ('NIRCam_F322W2', 'NIRCam')):
        REF[f'Carter {lab} {t} LD'] = read_b(ld, mode)
RB = ((1.64, 2.06), (2.06, 2.5), (2.5, 2.8), (2.8, 3.2), (3.2, 3.6), (3.6, 4.0), (4.0, 4.3))
Oq, Ou = (P[:, 0], P[:, 1], P[:, 2]), (P[:, 0], P[:, 3], P[:, 4])
lines.append('\npublished minus this work with u1,u2 (with q1,q2 in brackets), ppm')
lines.append(f'{"":26s}' + ' '.join(f'{a:.2f}-{b:.2f}      ' for a, b in RB))
for k, sp in REF.items():
    lines.append(f'{k:26s}' + ' '.join(('      .         ' if not np.isfinite(wm(sp, *b)) else f'{wm(sp, *b) - wm(Ou, *b):+6.0f} ({wm(sp, *b) - wm(Oq, *b):+5.0f})  ') for b in RB))
txt = '\n'.join(lines)
print(txt)
(OUT/'ld_compare.txt').write_text(txt + '\n')
BLUE, ORANGE, INK2, GRID, SURFACE = '#2a78d6', '#d9711c', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.size': 11,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})
fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 9.4), sharex=True, gridspec_kw=dict(height_ratios=[2.1, 1, 1]))
a1.errorbar(S[:, 0], S[:, 3], S[:, 4], ls='none', marker='s', ms=5, color=ORANGE, label='SOSS, u1, u2')
a1.errorbar(P[:, 0], P[:, 3], P[:, 4], ls='none', marker='o', ms=5, color=BLUE, label='PRISM, u1, u2')
a1.set_ylim(20400, 22900)
a1.set_ylabel('transit depth (ppm)')
a1.set_title('WASP-39 b with juliet, free u1 and u2; 0.04 micron bins')
a1.legend(loc='upper center', ncol=2)
a2.plot(S[:, 0], S[:, 3] - S[:, 1], 's-', ms=4, lw=1, color=ORANGE, label='SOSS')
a2.plot(P[:, 0], P[:, 3] - P[:, 1], 'o-', ms=4, lw=1, color=BLUE, label='PRISM')
a2.axhline(0, color=INK2, lw=1)
a2.set_ylabel('u1, u2 minus q1, q2 (ppm)')
a2.legend(ncol=2, loc='lower left')
a2.set_ylim(-200, 300)
a3.errorbar(com, P[ip, 3] - S[iss, 3], np.hypot(P[ip, 4], S[iss, 4]), ls='none', marker='o', ms=5, color=BLUE)
a3.axhline(0, color=INK2, lw=1)
a3.set_ylim(-600, 600)
a3.set_ylabel('PRISM minus SOSS (ppm)')
a3.set_xlabel('wavelength (micron)')
fig.tight_layout()
fig.savefig('prism_multi/doc/brainstorm/fig_w39_juliet_u.png', dpi=130)
