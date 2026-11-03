"""Visit-long trends as exponential settling plus a line (Alam et al. 2026 find a line fits less
well than an exponential), and whether they follow flux or wavelength. Per TSO: out-of-transit
blocks, flux per 0.1 um bin (CRDS-linearised last group below 40k DN, a group cut); the white
light fixes the settling time tau (grid); per bin, linear least squares for y/median =
c + A exp(-t/tau) + s t. A (amplitude at the start of the visit) and s (ppm/hr) are plotted
against the bin's flux (the brightest pixel's first-group increment, DN/group), coloured by
wavelength: different stars put different fluxes at the same wavelength, so a detector effect
lines up with flux, an optical one with wavelength.
  python prism_settling.py <out prefix>
SETTLE_FROM_START=0 starts at the fit's out-of-transit ranges (integration ~500) instead of 0.
Run from validation/.
"""
import sys, os, json
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('PRISM_DATASETS', 'bright')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
import prism_time_dependence as TD                                   # noqa: E402
import prism_slopes_vs_wavelength as SW                              # noqa: E402

TAUS = np.geomspace(0.02, 8., 50)                                    # hours
FROM_START = os.environ.get('SETTLE_FROM_START', '1') == '1'     # include the first integrations


def design(hours, tau):
    return np.stack([np.ones_like(hours), np.exp(-hours/tau), hours], 1)


def main():
    prefix = sys.argv[1]
    spec = np.load(M.RUNS/'prism/spec_trunccrds_seg001.npz')
    wlmap = dict(zip(spec['x'], spec['wavelengths']))
    lin = fits.getdata(M.CRDS/'jwst_nirspec_linearity_0024.fits', 'COEFFS').astype(float)
    rows_out = []
    summary = {}
    for t in M.OOT:
        if t in SW.SKIP:
            continue
        x, first, mid, rows, cols, mask = TD.load(t, from_start=FROM_START)
        hours = (mid - mid[0])*24.
        if hours[-1] < 3:
            continue
        c = lin[:, 64 + rows[0]:64 + rows[-1] + 1, 1024 + cols[0]:1024 + cols[-1] + 1]
        n = x.shape[1]
        q = sum(c[k][None, None]*x**k for k in range(1, len(c)))
        g = np.arange(1, n + 1)[None, :, None, None]
        last = np.where(x < 40e3, g, 0).max(1)
        idx = np.clip(last - 1, 0, n - 1)
        rate = np.take_along_axis(q, idx[:, None], 1)[:, 0]/np.maximum(last, 1)
        rate = np.where(last > 0, rate, np.nan)*~mask
        wl = np.array([wlmap.get(cc, np.nan) for cc in cols])
        core = np.median(x[:, 0], 0).max(0)                          # per column
        sat = np.median(x[:, -1], 0).max(0) > 45e3
        white = np.nansum(rate[:, :, np.isfinite(wl)], (1, 2))
        y = white/np.median(white)
        chi = []
        for tau in TAUS:
            D = design(hours, tau)
            co = np.linalg.lstsq(D, y, rcond=None)[0]
            chi.append(np.sum((y - D @ co)**2))
        tau = TAUS[int(np.argmin(chi))]
        D = design(hours, tau)
        Dl = D[:, [0, 2]]
        co_w = np.linalg.lstsq(D, y, rcond=None)[0]
        lin_chi = np.sum((y - Dl @ np.linalg.lstsq(Dl, y, rcond=None)[0])**2)
        summary[t] = dict(tau_hr=float(tau), white_A_ppm=1e6*float(co_w[1]),
                          white_s_ppm_hr=1e6*float(co_w[2]),
                          chi2_exp_over_lin=float(min(chi)/lin_chi), hours=float(hours[-1]))
        print(t, {k: round(v, 3) for k, v in summary[t].items()}, flush=True)
        for lo, hi in zip(SW.EDGES[:-1], SW.EDGES[1:]):
            j = (wl >= lo) & (wl < hi)
            if not j.any():
                continue
            f = np.nansum(rate[:, :, j], (1, 2))
            yb = f/np.median(f)
            co = np.linalg.lstsq(D, yb, rcond=None)[0]
            s_lin = np.linalg.lstsq(Dl, yb, rcond=None)[0][1]
            rows_out.append(dict(dataset=t, wl=float(0.5*(lo + hi)), core=float(np.median(core[j])),
                                 sat=bool(sat[j].any()), A=1e6*float(co[1]), s=1e6*float(co[2]),
                                 s_lin=1e6*float(s_lin), tau=float(tau)))
    json.dump(dict(summary=summary, bins=rows_out), open(f'{prefix}.json', 'w'), indent=1)
    core = np.array([r['core'] for r in rows_out])
    wlv = np.array([r['wl'] for r in rows_out])
    satv = np.array([r['sat'] for r in rows_out])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for k, (key, name) in enumerate((('s_lin', 'linear-only slope (ppm/hr)'),
                                     ('A', 'settling amplitude A at t = 0 (ppm)'),
                                     ('s', 'linear term with settling (ppm/hr)'))):
        ax = axes.flat[k]
        v = np.array([r[key] for r in rows_out])
        sc = ax.scatter(core[~satv], v[~satv], c=wlv[~satv], cmap='turbo', s=12, vmin=0.6,
                        vmax=4.4)
        ax.scatter(core[satv], v[satv], c=wlv[satv], cmap='turbo', s=30, marker='s',
                   edgecolor='k', lw=0.5, vmin=0.6, vmax=4.4)
        ax.set_xscale('log')
        lo, hi = np.nanpercentile(v, [2, 98])
        ax.set_ylim(lo - 0.2*(hi - lo), hi + 0.2*(hi - lo))
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xlabel('brightest pixel, first-group increment (DN)')
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=axes.flat[0], label='wavelength (um)')
    ax = axes.flat[3]
    names = list(summary)
    ax.bar(range(len(names)), [summary[t]['tau_hr'] for t in names])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=70, fontsize=7)
    ax.set_ylabel('white-light settling time tau (hr)')
    ax.grid(alpha=0.3)
    axes.flat[0].set_title('squares: bins where pixels saturate', fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=105)
    print('saved', prefix)


if __name__ == '__main__':
    main()
