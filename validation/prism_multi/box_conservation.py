"""How large must an area be before charge is conserved in it? A growing-box test on star ramps, no lamps.

Idea. Migration moves collected charge between pixels; it does not create or destroy it (before a pixel fills).
Linearise each pixel at its own level, Q(X) = X (1 + h(X)), h = sum_n c_n u^(n+1), u = X/SC, and sum Q over a
box. If no net charge crosses the box edge, the box's linearised gains are constant through the ramp:
    sum_p dQ_pk = F_b   (every gain k of box b)
which is linear in the c_n once F_b is removed (each box's gains minus their mean). Fit one curve per box size,
with all boxes of that size from six visits, and compare the curves:
  - pixel: every pixel is its own box (all migration enters);
  - w = 1, 3, 9, 27, 63 columns x rows 4-27 (horizontal exchange crosses the edges, less as w grows);
  - seg: the three segments between the hot columns 124-131 and 256-258 (only light leaving the lit area).
If leakage is negligible from some width on, the curves stop changing there. Fitting a curve at one width and
applying it at another shows how much the edge flux biases the ramp shape.
Data: block means of raw - superbias - background rows (prism_fetch_full.py), median over all blocks of each
segment, then over segments: one ramp per pixel per visit. Levels X_k = R_k - R_1 + (R_2 - R_1) (the reset level
cancels; X needs only ~20 DN accuracy as the curve's argument). Gains are used while every pixel of the box is
below LFILL at the end of the gain (no full pixels). Isolated bad pixels are replaced along the row.
Variants: no time term, and with a per-gain factor (1 + g_k) common to all boxes (gain 5 is the reference).
Error: leave-one-visit-out spread.
  python prism_multi/box_conservation.py   (from validation/)
Output: runs/prism_multi/diff/box_conservation.txt, .npz; prism_multi/doc/box_conservation/*.png
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/box_conservation')
OUT.mkdir(parents=True, exist_ok=True)
DOC.mkdir(parents=True, exist_ok=True)
SC, NC, LFILL = 6e4, 3, 38e3
RW = np.arange(4, 28)
HOT = [124, 125, 126, 129, 130, 131, 256, 257, 258]
VISITS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104',
          'trappist1_9256o013', 'wasp39']
WIDTHS = ['pixel', 1, 3, 9, 27, 63, 'seg']
GRID = np.array([2, 5, 10, 20, 30, 38])*1e3
lines = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def median_ramp(v):
    meds = []
    for f in sorted(glob.glob(f'runs/prism_multi/full/full_{v}_*-seg*.npz')):
        z = np.load(f)
        meds.append(np.median(z['blk'] - z['bgblk'][:, :, None], axis=0))
    return np.median(meds, axis=0)                                         # (5, 32, 512)


def fix_bad(X):
    """Replace pixels whose first gain is far from the median of their row neighbours (+-1, +-2 columns)."""
    g = X[0]
    nb = np.stack([np.roll(g, s, axis=1) for s in (-2, -1, 1, 2)])
    m = np.median(nb, axis=0)
    s = 1.4826*np.median(np.abs(nb - m), axis=0)
    bad = np.abs(g - m) > 8*np.maximum(s, 0.15*np.abs(m)) + 30
    bad[:, HOT] = False
    Xn = np.stack([np.stack([np.roll(X[k], s_, axis=1) for s_ in (-2, -1, 1, 2)]) for k in range(5)])
    X = np.where(bad[None], np.median(Xn, axis=1), X)
    return X, bad.sum()


def boxes(lit_cols, w):
    lo, hi = lit_cols
    segs = [(lo, 123), (132, 255), (259, hi)]
    out = []
    for a, b in segs:
        if w == 'seg':
            out.append(np.arange(a, b + 1))
        else:
            for c0 in range(a, b + 1 - w + 1, w):
                out.append(np.arange(c0, c0 + w))
    return out


def box_terms(X, w, lit_cols):
    """Per box: gains of sum X and of sum X u^(n+1) (4 gains), valid mask, max level."""
    Xr = X[:, RW]                                                          # (5, nr, 512)
    T = np.stack([Xr] + [Xr*(Xr/SC)**(n + 1) for n in range(NC)])           # (1+NC, 5, nr, 512)
    if w == 'pixel':
        lo, hi = lit_cols
        sel = np.zeros(Xr.shape[1:], bool)
        sel[:, lo:hi + 1] = True
        sel[:, HOT] = False
        sel &= Xr[1] - Xr[0] > 20                                          # lit pixels
        S = T[..., sel]                                                    # (1+NC, 5, P)
        mx = Xr[:, sel]
    else:
        bl = boxes(lit_cols, w)
        S = np.stack([T[..., b].sum((-1, -2)) for b in bl], -1)
        mx = np.stack([Xr[..., b].max((-1, -2)) for b in bl], -1)
    dS = np.diff(S, axis=1)                                                # (1+NC, 4, B)
    ok = mx[1:] < LFILL                                                    # gain k valid if read k+1 below LFILL
    ok = np.cumprod(ok, axis=0).astype(bool)
    keep = (ok.sum(0) >= 2) & (dS[0, 0] > 20)
    return dS[..., keep], ok[:, keep], mx[-1, keep]


def design(dS, ok, use_g):
    """Rows: gains minus their box mean (valid gains); unknowns c_1..c_NC (and g_2..g_4)."""
    nk = ok.sum(0)
    F = (dS[0]*ok).sum(0)/nk
    def dm(a):
        return np.where(ok, a - (a*ok).sum(0)/nk, 0)
    y = -dm(dS[0])
    cols = [dm(dS[1 + n]) for n in range(NC)]
    if use_g:
        for j in range(3):                                                 # g for gains 2,3,4 (gain 5 = ref)
            e = np.zeros_like(dS[0])
            e[j] = 1
            cols.append(-dm(e*F[None]))
    wgt = np.sqrt(ok/np.maximum(F, 1)[None])
    A = np.stack(cols, -1)*wgt[..., None]
    return (A.reshape(-1, A.shape[-1]), (y*wgt).ravel(), F)


def solve(parts, use_g):
    AtA = sum(p[0].T @ p[0] for p in parts)
    Atb = sum(p[0].T @ p[1] for p in parts)
    return np.linalg.solve(AtA, Atb)


def Qrel(c, x):
    return sum(cn*(x/SC)**(n + 1) for n, cn in enumerate(c))


def resid(dS, ok, c, g=None):
    """Linearised gains of each box relative to their mean; returns (gain 5 - gain 2)/F where both are valid,
    else (last valid - first)/F scaled per gain step x3."""
    dQ = dS[0] + sum(c[n]*dS[1 + n] for n in range(NC))
    if g is not None:
        dQ = dQ/(1 + np.r_[g, 0][:, None])
    nk = ok.sum(0)
    F = (dQ*ok).sum(0)/nk
    k = np.arange(4)[:, None]
    kk = (k*ok).sum(0)/nk
    slope = (np.where(ok, (k - kk)*(dQ - F), 0)).sum(0)/(np.where(ok, (k - kk)**2, 0)).sum(0)
    return slope/F                                                          # fractional change per group


# ---------------------------------------------------------------------------------------------- data
data = {}
for v in VISITS:
    R = median_ramp(v)
    X = R - R[:1] + (R[1] - R[0])
    X, nbad = fix_bad(X)
    colsum = (X[1] - X[0])[RW].sum(0)
    lit = np.where(colsum > 300)[0]
    lit_cols = (max(lit.min(), 16), min(lit.max(), 500))
    data[v] = (X, lit_cols)
    log(f'{v}: lit columns {lit_cols}, {nbad} bad pixels replaced, peak level at read 5 {X[4, RW].max():.0f} DN, '
        f'pixels above LFILL at read 5: {(X[4, RW] > LFILL).sum()}')

terms = {w: {v: box_terms(data[v][0], w, data[v][1]) for v in VISITS} for w in WIDTHS}
for w in WIDTHS:
    log(f'width {w}: boxes per visit ' + ', '.join(f'{terms[w][v][0].shape[-1]}' for v in VISITS) +
        '; valid gains ' + ', '.join(f'{terms[w][v][1].sum()}' for v in VISITS))

res = {}
for use_g in (False, True):
    tag = 'with g' if use_g else 'no g'
    log(f'\n=== curve per box size ({tag}): Q(X)/X - 1 (%) at {GRID/1e3} kDN; leave-one-visit-out spread')
    for w in WIDTHS:
        parts = {v: design(*terms[w][v][:2], use_g)[:2] for v in VISITS}
        p = solve(list(parts.values()), use_g)
        jk = np.array([solve([parts[u] for u in VISITS if u != v], use_g) for v in VISITS])
        q = Qrel(p[:NC], GRID)*100
        qj = np.array([Qrel(j[:NC], GRID)*100 for j in jk])
        sp = np.sqrt((len(VISITS) - 1)/len(VISITS)*((qj - qj.mean(0))**2).sum(0))
        res[(w, use_g)] = p
        s = f'  {str(w):>5}: ' + ' '.join(f'{a:+6.2f}+-{b:4.2f}' for a, b in zip(q, sp))
        if use_g:
            s += '   g (1e-4) gains 2,3,4: ' + ' '.join(f'{x*1e4:+.0f}' for x in p[NC:])
        log(s)

# cross-application: curve from width w applied to width w'
log('\n=== linearised box gains: mean fractional slope per group (1e-4), curve from row width applied to column width;'
    ' boxes binned by their peak level at read 5: <5k / 5-15k / 15-38k / >38k (partially used)')
bins = [0, 5e3, 15e3, 38e3, 1e6]
cross = {}
for use_g in (False, True):
    log(f'--- {"with g" if use_g else "no g"}')
    log('  fit \\ apply ' + ''.join(f'{str(w):>26}' for w in WIDTHS))
    for wf in WIDTHS:
        p = res[(wf, use_g)]
        row = []
        for wa in WIDTHS:
            sl_all, mx_all, F_all = [], [], []
            for v in VISITS:
                dS, ok, mx = terms[wa][v]
                sl_all.append(resid(dS, ok, p[:NC], p[NC:] if use_g else None))
                mx_all.append(mx)
                F_all.append(dS[0].mean(0))
            sl, mx, Fw = np.concatenate(sl_all), np.concatenate(mx_all), np.concatenate(F_all)
            vals = []
            for a, b in zip(bins[:-1], bins[1:]):
                m = (mx >= a) & (mx < b) & np.isfinite(sl)
                vals.append(np.average(sl[m], weights=Fw[m]) if m.sum() > 2 else np.nan)
            cross[(wf, wa, use_g)] = vals
            row.append('/'.join(f'{x*1e4:+.0f}' if np.isfinite(x) else '  .' for x in vals))
        log(f'  {str(wf):>11} ' + ''.join(f'{r:>26}' for r in row))
# raw (no linearisation) for reference
log('--- no linearisation')
row = []
for wa in WIDTHS:
    sl_all, mx_all, F_all = [], [], []
    for v in VISITS:
        dS, ok, mx = terms[wa][v]
        sl_all.append(resid(dS, ok, np.zeros(NC)))
        mx_all.append(mx)
        F_all.append(dS[0].mean(0))
    sl, mx, Fw = np.concatenate(sl_all), np.concatenate(mx_all), np.concatenate(F_all)
    vals = [np.average(sl[(mx >= a) & (mx < b)], weights=Fw[(mx >= a) & (mx < b)]) if ((mx >= a) & (mx < b)).sum() > 2
            else np.nan for a, b in zip(bins[:-1], bins[1:])]
    row.append('/'.join(f'{x*1e4:+.0f}' if np.isfinite(x) else '  .' for x in vals))
log('  raw         ' + ''.join(f'{r:>26}' for r in row))

np.savez(OUT/'box_conservation.npz', **{f'{w}_{"g" if g else "nog"}': p for (w, g), p in res.items()}, nc=NC, sc=SC)
(OUT/'box_conservation.txt').write_text('\n'.join(lines) + '\n')

# figure: the curves by box size
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
xg = np.linspace(0, 40e3, 200)
cm = plt.cm.viridis(np.linspace(0, 0.9, len(WIDTHS)))
for a, use_g in zip(ax, (False, True)):
    for c, w in zip(cm, WIDTHS):
        a.plot(xg/1e3, Qrel(res[(w, use_g)][:NC], xg)*100, color=c, lw=1.6 if w in ('pixel', 'seg') else 1.1,
               label=f'{w}' + (' columns' if isinstance(w, int) else ''))
    a.set_xlabel('recorded level X (kDN)')
    a.set_title(f'linearisation fitted on box sums ({"with" if use_g else "no"} time term)', loc='left')
    a.axhline(0, color='0.7', lw=0.6)
ax[0].set_ylabel('Q(X)/X - 1 (%)')
ax[0].legend(frameon=False, title='box')
fig.tight_layout()
fig.savefig(DOC/'curves_by_box.png', dpi=150)
