"""Is the leftover in the bright core a property of the detector pixel, or of where the light sits in it?

For every visit, the residual of our current best model (residual_maps.theta: drift model, pixel screen, 10 sigma
clip) is projected per pixel onto one per-pixel response deviation, d_p x (-d(X u)) (u = X/60 kDN: the pixel's
response departs from the common curve by d_p u, the shape that worked best in pixel_shape.py). d_p is estimated
from that visit alone (GLS-whitened group differences, light profiled), in % at u = 1.
Then d maps are compared between visits, over pixels bright in both (light > 3000 DN per group):
  detector frame   same detector pixel
  trace frame      the second visit shifted by the difference of trace centres (rounded to whole rows)
A pixel property repeats in the detector frame whatever the trace position; an effect of where the light sits
repeats only in the trace frame (and only if the sub-pixel position is similar).
Also: lag-1 autocorrelation of d along columns in the peak +-1 rows (a smooth trace drift gives > 0; pixel-to-pixel
differences give ~0), and correlation of d(peak + 1) - d(peak - 1) with the light asymmetry of the two rows.
  PRISM_ARCHIVE=1 python prism_multi/pixel_signature.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_signature.{txt,npz}, prism_multi/doc/archive/pixel_signature.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

import residual_maps as RM                                            # noqa: E402
import robust_fit as RF                                               # noqa: E402

TAG = 'screen'
NY, NX = 24, 512
OUT = Path('runs/prism_multi/diff')
BRIGHT = 3000


def dmap(v, th):
    y, A, pid, FL_ = RF.load(TAG, v)
    r = y - A @ th
    g = A[:, 0]                                                       # -d(X u): per-pixel deviation d u of the curve
    num = np.bincount(pid, g*r, NY*NX)
    den = np.bincount(pid, g*g, NY*NX)
    d = np.where(den > 0, num/np.maximum(den, 1e-30), np.nan)*100     # % at u = 1 (sign: + = pixel more linear)
    F = FL_[0].reshape(NY, NX)
    return d.reshape(NY, NX), F


def centre(F):
    colsum = F.sum(0)
    b = colsum > 0.3*colsum.max()
    prof = F[:, b].sum(1)
    pk = int(np.argmax(prof))
    sl = slice(max(pk - 3, 0), pk + 4)
    return (np.arange(NY)[sl]*prof[sl]).sum()/prof[sl].sum()


def corr(a, b, m):
    m = m & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, int(m.sum())
    return np.corrcoef(a[m], b[m])[0, 1], int(m.sum())


def shift(a, s):
    out = np.full_like(a, np.nan)
    if s > 0:
        out[s:] = a[:-s]
    elif s < 0:
        out[:s] = a[-s:]
    else:
        out = a.copy()
    return out


def main():
    th = RM.theta()
    files = sorted(p.stem for p in (Path('runs/prism_multi/diff/robust')/TAG).glob('*.npz'))
    T1 = [v for v in files if v.startswith('trappist1')]
    others = ['toi4010', 'toi4010b', 'toi4010c', 'wasp19b', 'wasp103', 'wasp103_05022o001e04103',
              'wasp103_05022o001e04104', 'wasp39', 'wasp19a', 'wasp6', 'hats72', 'teegarden']
    D, F, C = {}, {}, {}
    for v in T1 + others:
        D[v], F[v] = dmap(v, th)
        C[v] = centre(F[v]) + 4                                       # detector row (rows 4-27)
    lines = ['d_p: per-pixel deviation of the response, % at u = 1, from each visit alone (current best model residual)',
             'trace centres (detector row): ' + ', '.join(f'{v} {C[v]:.2f}' for v in T1[:3] + others)]
    ref = 'trappist1_1331o001'
    # 1) TRAPPIST-1 visits against 1331 o001
    lines.append(f'\n== TRAPPIST-1 visits vs {ref}, detector frame (pixels > {BRIGHT} DN/group in both)')
    rT = []
    for v in T1:
        if v == ref:
            continue
        c, n = corr(D[ref], D[v], (F[ref] > BRIGHT) & (F[v] > BRIGHT))
        rT.append(c)
        lines.append(f'  {v:30s} centre {C[v]:6.2f}  r = {c:+.3f} ({n} px)')
    lines.append(f'  median r over {len(rT)} visits: {np.nanmedian(rT):+.3f}')
    # TRAPPIST-1 mean map (without the reference), robust
    stack = np.stack([np.where(F[v] > BRIGHT, D[v], np.nan) for v in T1 if v != ref])
    with np.errstate(all='ignore'):
        Dm = np.nanmedian(stack, 0)
        nm = np.isfinite(stack).sum(0)
        Fm = np.nanmedian(np.stack([F[v] for v in T1]), 0)
    c, n = corr(D[ref], Dm, (F[ref] > BRIGHT) & (nm >= 5))
    lines.append(f'  {ref} vs median of the other {len(T1) - 1}: r = {c:+.3f} ({n} px)')
    # 2) other targets against the TRAPPIST-1 median map, detector and trace frame
    lines.append('\n== other visits vs the TRAPPIST-1 median d map: detector frame / trace frame (shift = trace offset)')
    for v in others:
        m0 = (F[v] > BRIGHT) & (nm >= 5)
        cd, nd = corr(D[v], Dm, m0)
        s = int(np.round(C[v] - np.median([C[t] for t in T1])))
        Ds = shift(D[v], -s)                                          # bring v's trace onto TRAPPIST-1's rows
        Fs = shift(F[v], -s)
        ct, nt = corr(Ds, Dm, (Fs > BRIGHT) & (nm >= 5)) if s != 0 else (cd, nd)
        lines.append(f'  {v:30s} centre {C[v]:6.2f} (shift {s:+d})  detector r = {cd:+.3f} ({nd:4d} px)   '
                     f'trace r = {ct:+.3f} ({nt:4d} px)')
    # 3) structure along the columns, TRAPPIST-1 median map and o001
    pk = int(np.round(np.median([C[t] for t in T1]))) - 4
    lines.append(f'\n== along the columns (rows {pk + 3}..{pk + 5} detector, peak +-1), lag-1 autocorrelation of d')
    for name, M, FF in (('1331 o001', D[ref], F[ref]), ('TRAPPIST-1 median', Dm, Fm)):
        for r in (pk - 1, pk, pk + 1):
            x = np.where(FF[r] > BRIGHT, M[r], np.nan)
            m = np.isfinite(x[1:]) & np.isfinite(x[:-1])
            lines.append(f'  {name:18s} row {r + 4}: lag-1 r = {np.corrcoef(x[1:][m], x[:-1][m])[0, 1]:+.3f} '
                         f'({m.sum()} pairs); rms d = {np.nanstd(x):.3f} %')
    # 4) light asymmetry of the two neighbours of the peak row vs d(peak+1) - d(peak-1), per column
    a = (F[ref][pk + 1] - F[ref][pk - 1])/np.maximum(F[ref][pk + 1] + F[ref][pk - 1], 1)
    dd = D[ref][pk + 1] - D[ref][pk - 1]
    m = (F[ref][pk] > BRIGHT) & np.isfinite(dd)
    lines.append(f'\n== 1331 o001: corr(d(peak+1) - d(peak-1), light asymmetry (F+1 - F-1)/(F+1 + F-1)) over '
                 f'{m.sum()} columns: r = {np.corrcoef(dd[m], a[m])[0, 1]:+.3f}; asymmetry lag-1 r = '
                 f'{np.corrcoef(a[m][1:], a[m][:-1])[0, 1]:+.3f}')
    txt = '\n'.join(lines)
    print(txt)
    (OUT/'pixel_signature.txt').write_text(txt + '\n')
    np.savez(OUT/'pixel_signature.npz', **{f'd|{v}': D[v] for v in D}, **{f'F|{v}': F[v] for v in F},
             Dmed=Dm, nmed=nm)
    plot(D, F, Dm, nm, ref)


def plot(D, F, Dm, nm, ref):
    show = [(f'{ref} (held out)', D[ref], F[ref]), ('1331 o002', D['trappist1_1331o002'], F['trappist1_1331o002']),
            ('median of the other TRAPPIST-1 visits', Dm, np.where(nm >= 5, 1e4, 0)),
            ('TOI-4010 (trace ~1 row lower)', D['toi4010'], F['toi4010']),
            ('WASP-103 e04103 (trace 2 rows higher)', D['wasp103_05022o001e04103'], F['wasp103_05022o001e04103']),
            ('WASP-39', D['wasp39'], F['wasp39'])]
    fig, axs = plt.subplots(len(show), 1, figsize=(14, 1.6*len(show) + 1), sharex=True)
    cm = plt.get_cmap('RdBu_r').copy()
    cm.set_bad('0.85')
    for ax, (t, M, FF) in zip(axs, show):
        im = ax.imshow(np.where(FF > BRIGHT, M, np.nan)[7:20, 60:300], origin='lower', aspect='auto', cmap=cm,
                       vmin=-5, vmax=5, extent=(59.5, 299.5, 10.5, 23.5), interpolation='nearest')
        ax.set_title(t, fontsize=9, loc='left')
        ax.set_ylabel('det. row')
    axs[-1].set_xlabel('column')
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
    cb.set_label('per-pixel response deviation d, % at u = 1 (from each visit alone)')
    fig.suptitle('Per-pixel response deviation left by the current model, detector frame (light > 3000 DN/group)',
                 fontsize=10)
    fig.savefig('prism_multi/doc/archive/pixel_signature.png', dpi=110, bbox_inches='tight')


if __name__ == '__main__':
    main()
