"""WASP-39 b light curves and depths from the model-corrected ramps (prism_share_correct.py), with
the standard steps of a reduction: TSO jump detection (core.detector.tso_jump_flags) and ramp
fitting (core.ramps.fit_ramps). Also, as a baseline, the uncorrected ramps with the groups at or
above the CRDS saturation flagged (no other correction).

Light curve per column: sum of the rates of rows 10-20 (likelihood pixels only). Depth per bin:
1 - mean(flat bottom)/mean(out of transit) over the windows of prism_share_model.py (OOT,
IN_TRANSIT), the definition of the model and group-cut depths. Compared with the group cut over
the same pixels and with SOSS scaled to a flat-bottom depth (limb darkening, b = 0.45).

  python prism_share_lightcurves.py <corrected dir> <out prefix> [jump window (51)]
"""
import sys, json, glob
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prism_share_model as M                                        # noqa: E402
from transitspectroscopy.core.detector import tso_jump_flags         # noqa: E402
from transitspectroscopy.core.ramps import fit_ramps                 # noqa: E402
from prism_reduce_ramps import references                           # noqa: E402

UNCAL = 'data/wasp39_prism/jw01366004001_04101_00001-seg001_nrs1_uncal.fits'

SIGMA_READ, GAIN = 7.07, 1.40
IMPACT = 0.45


def clipped_mean(x, axis=0, n=5.):
    med = np.median(x, axis=axis, keepdims=True)
    mad = 1.4826*np.median(np.abs(x - med), axis=axis, keepdims=True)
    good = np.abs(x - med) < n*np.maximum(mad, 1e-9)
    return np.where(good, x, 0).sum(axis)/good.sum(axis), good.sum(axis)


def main():
    directory, prefix = sys.argv[1:3]
    window = int(sys.argv[3]) if len(sys.argv) > 3 else 51
    files = sorted(glob.glob(f'{directory}/wasp39_seg00?.npz'))
    segs = [np.load(f) for f in files]
    use, r0, c0 = segs[0]['use'], int(segs[0]['r0']), int(segs[0]['c0'])
    tgroup = float(segs[0]['tgroup'])
    integration = np.concatenate([s['integration'] for s in segs])
    time_ = np.concatenate([s['mid_time'] for s in segs])
    # CRDS saturation of the window (the reference may be a cutout: place it by SUBSTRT)
    header = fits.getheader(UNCAL)
    with fits.open(references(header)['saturation']) as ref:
        ref_r = header['SUBSTRT2'] - ref[0].header.get('SUBSTRT2', 1) + r0
        ref_c = header['SUBSTRT1'] - ref[0].header.get('SUBSTRT1', 1) + c0
        saturation = ref['SCI'].data[ref_r:ref_r + use.shape[0], ref_c:ref_c + use.shape[1]]
    rows_lc = slice(10 - r0, 21 - r0)
    rates = {}
    for kind in ('corrected', 'raw'):
        data = [s[kind].astype(float) for s in segs]
        jumps = tso_jump_flags(data, window)
        out = []
        for d, j in zip(data, jumps):
            dq = np.where(j, 4, 0).astype(np.uint32)
            if kind == 'raw':
                sat = np.maximum.accumulate(d >= saturation[None, None], axis=1)
                dq |= np.where(sat, 2, 0).astype(np.uint32)
            fit = fit_ramps(d, group_time=tgroup, gain=GAIN, read_noise=SIGMA_READ*GAIN,
                            groupdq=dq)
            out.append(fit['data'])
        rates[kind] = np.concatenate(out)
        n_jump = sum(int(j.sum()) for j in jumps)
        print(f'{kind}: {n_jump} jump flags; ramps fitted', flush=True)
    P = M.prepare('runs/prism_multi', (c0 + 1, c0 + use.shape[1] - 1))
    oot = np.any([(integration >= lo) & (integration < hi) for lo, hi in M.OOT['wasp39'][1]], 0)
    flat = np.any([(integration >= lo) & (integration < hi) for lo, hi in M.IN_TRANSIT[1]], 0)
    w_use = use[rows_lc]
    curves, depth_col = {}, {}
    for kind, rate in rates.items():
        r = np.where(w_use[None], np.nan_to_num(rate[:, rows_lc]), 0).sum(1)   # (ints, cols)
        curves[kind] = r
        m_out, n_out = clipped_mean(r[oot])
        m_in, n_in = clipped_mean(r[flat])
        depth_col[kind] = (m_in, m_out, n_in, n_out)
    li, lo = P['lam_cut']['wasp39_in'][rows_lc], P['lam_cut']['wasp39_out'][rows_lc]
    cut_in, cut_out = np.where(w_use, li, 0).sum(0), np.where(w_use, lo, 0).sum(0)
    soss_flat = {}
    mu = np.sqrt(1 - IMPACT**2)
    for q in (2, 1):
        s = np.load(M.RUNS/f'soss/spectrum_self_ld_order{q}.npz')
        u1, u2 = 2*np.sqrt(s['q1'])*s['q2'], np.sqrt(s['q1'])*(1 - 2*s['q2'])
        ratio = (1 - u1*(1 - mu) - u2*(1 - mu)**2)/(1 - u1/3 - u2/6)
        for e, d, f in zip(s['edges'][:-1], s['depth'], ratio):
            soss_flat[round(float(e), 2)] = 1e6*float(d*f)
    table = []
    for i, e in enumerate(P['edges']):
        cols = P['column_bin'][1:-1] == i
        if not cols.any():
            continue
        m = np.r_[False, cols, False]
        row = dict(bin=float(e), columns=int(cols.sum()),
                   cut=1e6*float(1 - cut_in[m].sum()/cut_out[m].sum()),
                   soss_flat=soss_flat.get(float(e), np.nan))
        for kind in rates:
            r = curves[kind][:, m].sum(1)
            m_out, _ = clipped_mean(r[oot])
            m_in, _ = clipped_mean(r[flat])
            err = np.sqrt(np.var(r[flat])/flat.sum() + np.var(r[oot])/oot.sum()*(m_in/m_out)**2)
            row[kind] = 1e6*float(1 - m_in/m_out)
            row[f'{kind}_err'] = 1e6*float(err/m_out)
        table.append(row)
        print('   ', {k: round(x) if k != 'bin' and np.isfinite(x) else x
                     for k, x in row.items()}, flush=True)
    summary = {}
    for kind in ('corrected', 'raw'):
        for ref in ('cut', 'soss_flat'):
            d = np.array([row[kind] - row[ref] for row in table])
            summary[f'{kind}_minus_{ref}'] = dict(mean=float(d.mean()),
                                                  rms=float(np.sqrt((d**2).mean())))
    print(json.dumps(summary, indent=1), flush=True)
    json.dump(dict(table=table, summary=summary, window=window), open(f'{prefix}.json', 'w'),
              indent=1)
    np.savez_compressed(f'{prefix}_curves.npz', time=time_, integration=integration,
                        corrected=curves['corrected'], raw=curves['raw'])
    # figure: white light curves and depths
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    ax = axes[0]
    for kind, col in (('raw', 'C1'), ('corrected', 'C0')):
        w = curves[kind].sum(1)
        w = w/clipped_mean(w[oot])[0]
        nb = 50
        k = len(w)//nb*nb
        ax.plot((time_[:k].reshape(-1, nb).mean(1) - time_[0])*24, w[:k].reshape(-1, nb).mean(1),
                '.', color=col, ms=3, label=f'{kind} ramps (50-integration bins)')
    ax.set_xlabel('hours since start')
    ax.set_ylabel('relative flux, columns ' f'{c0 + 1}-{c0 + use.shape[1] - 2}')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    x = np.array([row['bin'] for row in table]) + 0.02
    ax.plot(x, [row['soss_flat'] for row in table], 'k-', label='SOSS (flat-bottom equivalent)')
    ax.plot(x, [row['cut'] for row in table], 'ks', mfc='none', label='group cut (median ramps)')
    ax.errorbar(x - 0.004, [row['raw'] for row in table], [row['raw_err'] for row in table],
                fmt='o', color='C1', label='uncorrected, saturated groups flagged')
    ax.errorbar(x + 0.004, [row['corrected'] for row in table],
                [row['corrected_err'] for row in table], fmt='o', color='C0',
                label='model-corrected ramps')
    ax.set_xlabel('wavelength (micron)')
    ax.set_ylabel('flat-bottom depth (ppm)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=130)
    print('saved', prefix, flush=True)


if __name__ == '__main__':
    main()
