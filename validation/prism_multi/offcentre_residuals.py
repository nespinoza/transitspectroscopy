"""Do the off-centre visits misfit by position relative to the light, or by detector row?
Model: fill_onset_filled_arch '50|+ onset rows + cols|train' (109 visits, includes TOI-4010 x3, WASP-19 b, WASP-103
e04102). For every selected pixel: r_k = dX_k - (model columns . theta), minus its mean over the valid group
differences (the pixel's own light), as % of that light; binned by the level in the middle of the group interval.
Groups of visits: typical (trace at 14.7-14.9), TOI-4010 x3 (13.2-14.1), WASP-19 b (16.2), WASP-103 x3 (16.8).
Rows are indexed two ways: offset from the visit's peak row (light position) and detector row (pixel).
  PRISM_ARCHIVE=1 python prism_multi/offcentre_residuals.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/offcentre_residuals.{npz,txt}, prism_multi/doc/archive/offcentre_residuals.png
"""
import numpy as np

import fill_onset as FO
import flow_law as FL
import joint_depletion as JD

FL.ARCH_EXCLUDE = ('vhs1256b_03375',)                     # keep the WASP-103 archive exposures for this diagnostic
FL.validity = FO.validity_filled
FL.LFILL = 50e3
TH = np.load('runs/prism_multi/diff/fill_onset_filled_arch.npz')['50000|+ onset rows + cols|train']
GROUPS = {
    'typical': ['trappist1_01201o111e04101', 'trappist1_02589o006e04101', 'trappist1_06456o001e04101',
                'trappist1_09256o007e04101', 'trappist1_09256o009e04101', 'trappist1_12492o001e04101',
                'wasp19a', 'wasp6'],
    'TOI-4010 x3': ['toi4010', 'toi4010b', 'toi4010c'],
    'WASP-19 b': ['wasp19b'],
    'WASP-103 x3': ['wasp103', 'wasp103_05022o001e04103', 'wasp103_05022o001e04104'],
}
LB = np.array([10, 20, 30, 38, 45, 50])*1e3
OFFS = np.arange(-3, 4)
DROWS = np.arange(11, 21)


def visit(v, vf):
    P = JD.prepare(v, vf)
    dX, cols = FO.raw_columns(P)
    r = dX - sum(t*c for t, c in zip(TH, cols))
    ok = P['ok']
    Fp = (r*ok).sum(0)/np.maximum(ok.sum(0), 1)
    frac = np.where(ok, (r - Fp)/np.maximum(Fp, 1), np.nan)
    Xm = 0.5*(P['X'][1:] + P['X'][:-1])
    g1 = P['X'][1] - P['X'][0]
    lit = g1[4:24].sum(0) > 0.3*g1[4:24].sum(0).max()
    prof = g1[:, lit].sum(1)
    pk = int(np.argmax(prof))
    sl = slice(pk - 3, pk + 4)
    cen = (np.arange(len(prof))[sl]*prof[sl]).sum()/prof[sl].sum() + 4          # detector row (levels start at row 4)
    det = (np.arange(frac.shape[1]) + 4)[None, :, None]*np.ones_like(frac)
    off = det - (pk + 4)
    m = np.isfinite(frac)
    return dict(frac=frac[m], X=Xm[m], det=det[m], off=off[m], F=np.broadcast_to(Fp, frac.shape)[m]), cen


def table(D, key, vals):
    out = np.full((len(vals), len(LB) - 1, 3), np.nan)
    for i, o in enumerate(vals):
        for j in range(len(LB) - 1):
            m = (D[key] == o) & (D['X'] >= LB[j]) & (D['X'] < LB[j + 1]) & (D['F'] > 300)
            if m.sum() >= 20:
                f = D['frac'][m]*100
                med = np.median(f)
                out[i, j] = med, 1.2533*1.4826*np.median(np.abs(f - med))/np.sqrt(m.sum()), m.sum()
    return out


def main():
    vf = FL.visit_files()
    res, lines = {}, []
    for g, vs in GROUPS.items():
        Ds, cens = [], []
        for v in vs:
            d, c = visit(v, vf)
            Ds.append(d)
            cens.append(c)
        D = {k: np.concatenate([d[k] for d in Ds]) for k in Ds[0]}
        res[g] = dict(off=table(D, 'off', OFFS), det=table(D, 'det', DROWS), cen=np.array(cens))
        lines.append(f'\n== {g}: trace centres {np.round(cens, 2).tolist()}')
        hdr = '  '.join(f'{LB[j]/1e3:.0f}-{LB[j + 1]/1e3:.0f}k' .rjust(12) for j in range(len(LB) - 1))
        for key, vals in (('off', OFFS), ('det', DROWS)):
            lines.append(f'  residual % of own light, by {"offset from peak row" if key == "off" else "detector row"}'
                         f'\n  {"":6s}{hdr}')
            for i, o in enumerate(vals):
                t = res[g][key][i]
                if np.isfinite(t[:, 0]).any():
                    lines.append(f'  {o:+4d}  ' + '  '.join(f'{a:+6.2f}±{b:4.2f}' if np.isfinite(a) else ' ' * 11
                                                           for a, b, _ in t))
        print('\n'.join(lines[-30:]), flush=True)
    np.savez('runs/prism_multi/diff/offcentre_residuals.npz',
             **{f'{g}|{k}': res[g][k] for g in res for k in ('off', 'det', 'cen')})
    open('runs/prism_multi/diff/offcentre_residuals.txt', 'w').write('\n'.join(lines) + '\n')
    plot(res)


def plot(res):
    import matplotlib.pyplot as plt
    xc = 0.5*(LB[1:] + LB[:-1])/1e3
    cols = {'typical': 'k', 'TOI-4010 x3': 'C0', 'WASP-19 b': 'C2', 'WASP-103 x3': 'C3'}
    fig, axs = plt.subplots(2, 7, figsize=(17, 6.5), sharey=True, sharex=True)
    for row, (key, vals, name) in enumerate((('off', OFFS, 'offset from peak row'),
                                             ('det', np.arange(13, 20), 'detector row'))):
        for i, o in enumerate(vals):
            ax = axs[row, i]
            for g, R in res.items():
                ii = list(OFFS if key == 'off' else DROWS).index(o)
                t = R[key][ii]
                ax.errorbar(xc, t[:, 0], t[:, 1], fmt='o-', ms=3, color=cols[g], label=g, lw=1)
            ax.axhline(0, color='0.6', lw=0.6)
            ax.set_title(f'{name} {o:+d}' if key == 'off' else f'{name} {o}', fontsize=9)
            if i == 0:
                ax.set_ylabel('data - model, % of own light')
            if row == 1:
                ax.set_xlabel('level (kDN)')
    axs[0, 0].legend(fontsize=7)
    axs[0, 0].set_ylim(-3, 3)
    fig.suptitle('Off-centre visits: residuals by position relative to the light (top) and by detector pixel row '
                 '(bottom); 50 kDN model', fontsize=10)
    fig.tight_layout()
    fig.savefig('prism_multi/doc/archive/offcentre_residuals.png', dpi=120)


if __name__ == '__main__':
    main()
