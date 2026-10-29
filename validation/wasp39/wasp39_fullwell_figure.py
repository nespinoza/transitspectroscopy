"""Figure: self non-linearity fits of the PRISM ramps up to the actual full well, by degree.

(a) test chi2/dof (odd columns; the shared terms fitted on the even ones) against the degree of
the models of wasp39_fullwell_fit.py for rows 14-16; (b) the counts of the groups below full
well, with and without the groups after a pixel within the spill box filled, against the CRDS
saturation thresholds and the full well; (c...) mean ramps of example pixels: used groups,
groups after a pixel nearby filled (spill) and full groups, with the fitted ramp (hybrid 4:
per-pixel a2 and row-shared a3, a4; shared 4 for the pixels with 2 groups), extended to all
groups, and the residuals of the used groups (in % of the pixel's rate per group) under the
models a pixel can be fitted with, and those of the groups after a spill under the fit.
  python wasp39_fullwell_figure.py <fullwell_ramps.npz> <out.png> [spill rows] [spill columns]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wasp39_fullwell_fit import (usable_groups, chebyshev_terms, RowModel, models,
                                 MIN_COUNTS, TOP_FACTOR)

ramps = np.load(sys.argv[1])
out = sys.argv[2]
spill_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 6
spill_cols = int(sys.argv[4]) if len(sys.argv) > 4 else 10
READ_NOISE, GAIN = 7.0, 1.41
DEGREES = [2, 3, 4, 5, 6, 8]
EXAMPLES = [(15, 52), (15, 150), (15, 60), (15, 64), (15, 136), (15, 100), (14, 100), (16, 100)]
mean, n, threshold = ramps['mean'], ramps['counts'].astype(float), ramps['threshold']
below, used, full = usable_groups(ramps, spill_rows, spill_cols)
full_well = np.nanmedian(np.where(np.isfinite(ramps['plateau']), ramps['plateau'], np.nan))


def row_data(row):
    use_all = used[:, row].T
    x_all = np.where(use_all, mean[:, row].T, 0.)
    cols = np.nonzero((x_all.max(1) > MIN_COUNTS) & (use_all.sum(1) >= 2))[0]
    return cols, x_all[cols], use_all[cols], n[:, row, cols].T


fitted = {}
for row in (14, 15, 16):
    cols, x, use, nn = row_data(row)
    top = TOP_FACTOR*x.max()
    train = cols % 2 == 0
    fit3 = use.sum(1) >= 3
    for name, (pixel_terms, shared_terms) in models(DEGREES).items():
        model = RowModel(x[fit3], use[fit3], nn[fit3], top, pixel_terms, shared_terms,
                         READ_NOISE, GAIN)
        model.fit(train[fit3])
        c2 = model.chi2()
        test = ~train[fit3] & (model.dof > 0)
        fitted[row, name] = dict(a=model.a, top=top, terms=(pixel_terms, shared_terms),
                                 chi2=c2[test].sum()/model.dof[test].sum())


def pixel_model(row, col, name):
    """g of the pixel's ramp under a row model: local (z, b, a_P), the function g, top."""
    entry = fitted[row, name]
    pixel_terms, shared_terms = entry['terms']
    use = used[:, row, col][None]
    x = np.where(use, mean[:, row, col][None], 0.)
    model = RowModel(x, use, n[:, row, col][None], entry['top'], pixel_terms, shared_terms,
                     READ_NOISE, GAIN)
    model.a = entry['a']
    local, residual = model.local()
    local = local[0]
    a_pixel = local[2:]

    def polynomial(values):
        total = values.copy()
        if pixel_terms:
            total += chebyshev_terms(values, entry['top'], pixel_terms) @ a_pixel
        if shared_terms:
            total += chebyshev_terms(values, entry['top'], shared_terms) @ entry['a']
        return total

    def g(values):
        """The correction, continued as a straight line above top (as in the package)."""
        values = np.atleast_1d(np.asarray(values, float))
        top = entry['top']
        end = polynomial(np.array([top - 1., top]))
        return np.where(values > top, end[1] + (end[1] - end[0])*(values - top),
                        polynomial(np.minimum(values, top)))
    return local, g, entry['top'], residual[0]


fig = plt.figure(figsize=(17, 14))
outer = GridSpec(3, 4, figure=fig, height_ratios=[1, 1.15, 1.15], hspace=0.38, wspace=0.28)
ax = fig.add_subplot(outer[0, 0:2])
styles = {'shared': ('o-', 'shared by the row: a2..ad'),
          'hybrid': ('s-', 'per-pixel a2 + shared a3..ad'),
          'hybrid3': ('^-', 'per-pixel a2, a3 + shared a4..ad')}
colors = {14: 'C0', 15: 'C3', 16: 'C2'}
for row in (14, 15, 16):
    for kind, (marker, label) in styles.items():
        ds = [d for d in DEGREES if (row, f'{kind} {d}') in fitted]
        ax.plot(ds, [fitted[row, f'{kind} {d}']['chi2'] for d in ds], marker,
                color=colors[row], alpha=0.85, label=f'row {row}: {label}' if row == 15 else
                None, mfc='none' if kind == 'shared' else colors[row])
    ax.axhline(fitted[row, 'pixel 3']['chi2'], color=colors[row], ls=':', lw=1.5)
    ax.text(8.15, fitted[row, 'pixel 3']['chi2'], f'row {row}\nper-pixel cubic', fontsize=7,
            va='center', color=colors[row])
ax.set_yscale('log')
ax.set_xlabel('polynomial degree d')
ax.set_ylabel(r'$\chi^2$/dof, held-out columns')
ax.set_xlim(1.7, 9.2)
ax.set_title('(a) fit quality against degree (rows 14 blue, 15 red, 16 green)', fontsize=10)
ax.legend(fontsize=7, loc='upper right')

ax = fig.add_subplot(outer[0, 2:4])
rows = slice(12, 19)
bins = np.linspace(0, 60, 61)
counts_below = mean[:, rows][below[:, rows]]/1e3
counts_used = mean[:, rows][used[:, rows]]/1e3
ax.hist(counts_below, bins, color='0.6', label='groups below full well (rows 12-18)')
ax.hist(counts_used, bins, color='C0', alpha=0.8,
        label=f'... and before any pixel within {spill_rows} rows, {spill_cols} columns is full')
thresholds = threshold[rows][np.isfinite(ramps['plateau'][rows])]/1e3
ax.axvspan(thresholds.min(), thresholds.max(), color='C3', alpha=0.15,
           label='CRDS saturation thresholds of the pixels that fill')
ax.axvline(full_well/1e3, color='k', ls=':', label=f'actual full well ({full_well/1e3:.1f} kDN)')
ax.set_yscale('log')
ax.set_xlabel('mean counts above bias (kDN)')
ax.set_ylabel('groups')
above_crds = (mean[:, rows] > threshold[rows][None])
ax.set_title(f'(b) groups above the CRDS threshold: {int((below[:, rows] & above_crds).sum())} '
             f'below full well, {int((used[:, rows] & above_crds).sum())} of them before a '
             'spill', fontsize=10)
ax.legend(fontsize=7, loc='upper right')

t_fine = np.linspace(0, 4, 200)
for k, (row, col) in enumerate(EXAMPLES):
    cell = GridSpecFromSubplotSpec(2, 1, outer[1 + k//4, k % 4], height_ratios=[3, 1.2],
                                   hspace=0.05)
    ax, ax_r = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
    x = mean[:, row, col]
    use, ok, filled = used[:, row, col], below[:, row, col], full[:, row, col]
    t = np.arange(len(x))
    name = 'hybrid 4' if use.sum() >= 3 else 'shared 4'
    local, g, top, _ = pixel_model(row, col, name)
    z, b = local[:2]
    grid = np.linspace(0, 2*top, 8000)
    gg = g(grid)
    increasing = np.all(np.diff(gg) > 0)
    x_model = np.interp(z + b*t_fine, gg, grid, right=np.nan)
    inside = x_model <= top
    ax.plot(t_fine[inside], x_model[inside]/1e3, '-', color='C0', lw=1.5, label=f'{name} fit')
    ax.plot(t_fine[~inside], x_model[~inside]/1e3, ':', color='C0', lw=1.5,
            label='fit continued above the fitted range')
    slope0 = (g(1.) - g(0.))[0]
    ax.plot(t_fine, (z - g(0.)[0] + b*t_fine)/slope0/1e3, '--', color='0.5', lw=1,
            label='linearised ramp')
    ax.plot(t[use], x[use]/1e3, 'ko', ms=6, label='used')
    spill = ok & ~use
    ax.plot(t[spill], x[spill]/1e3, 'o', mfc='none', mec='C1', mew=1.5, ms=7,
            label='after a pixel nearby filled')
    ax.plot(t[filled], x[filled]/1e3, 'x', color='C3', ms=8, mew=2, label='full')
    ax.axhline(threshold[row, col]/1e3, color='C3', ls='--', lw=1, label='CRDS threshold')
    plateau = ramps['plateau'][row, col]
    ax.axhline((plateau if np.isfinite(plateau) else full_well)/1e3, color='k', ls=':', lw=1,
               label='full well')
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(0, 62)
    ax.set_xticklabels([])
    ax.set_title(f'({chr(99 + k)}) pixel ({row}, {col}): {use.sum()} groups used', fontsize=9)
    if k % 4 == 0:
        ax.set_ylabel('counts above bias (kDN)')
    if k == 0:
        ax.legend(fontsize=6.5, loc='upper left')
    if not increasing:
        ax.text(0.5, 0.05, 'g not monotonic', transform=ax.transAxes, fontsize=7)
    # Residuals of the used groups under the models a pixel can be fitted with:
    candidates = [('pixel 3', 'C2', -0.12), ('shared 4', 'C4', 0.), ('hybrid 4', 'C0', 0.12)]
    shown = []
    for model_name, color, dt in candidates:
        npar = 2 + len(fitted[row, model_name]['terms'][0])
        if use.sum() <= npar:
            continue
        loc, _, _, residual = pixel_model(row, col, model_name)
        ax_r.plot(t[use] + dt, 1e2*residual[use]/loc[1], 'o-', color=color, ms=4, lw=1,
                  label=model_name)
        shown.append(1e2*residual[use]/loc[1])
    # The groups after a spill, against the fit of the upper panel (g(x) - z - b t, % rate):
    limit = max(0.3, 1.3*np.max(np.abs(np.concatenate(shown)))) if shown else 1.
    off = 1e2*(g(x[spill]) - z - b*t[spill])/b
    for tk, value in zip(t[spill], off):
        ax_r.plot(tk, np.clip(value, -0.95*limit, 0.95*limit), 'o', mfc='none', mec='C1',
                  mew=1.5, ms=6)
        if abs(value) > limit:
            ax_r.annotate(f'{value:+.1f}%', (tk, np.sign(value)*0.6*limit), fontsize=6.5,
                          ha='center', color='C1')
    ax_r.set_ylim(-limit, limit)
    if not shown:
        ax_r.text(0.03, 0.08, 'used groups: no degree of freedom', transform=ax_r.transAxes,
                  fontsize=7)
    ax_r.axhline(0, color='k', lw=0.6)
    ax_r.set_xlim(-0.3, 4.3)
    ax_r.set_xlabel('group')
    if k % 4 == 0:
        ax_r.set_ylabel('resid. (% rate)')
    if shown:
        ax_r.legend(fontsize=6, loc='lower left', ncol=3)
fig.suptitle('WASP-39 b PRISM, segment 1 (5200 integrations): self non-linearity up to the '
             'actual full well, CRDS saturation ignored', fontsize=12, y=0.93)
fig.savefig(out, dpi=120, bbox_inches='tight')
print(out)
for row in (14, 15, 16):
    print(f'row {row}: ' + ', '.join(f'{k[1]} {v["chi2"]:.1f}' for k, v in fitted.items()
                                     if k[0] == row))
