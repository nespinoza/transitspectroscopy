"""Group truncation and self non-linearity coefficients for the unmasked PRISM saturated range.

Instead of masking the pixels that fill (and their neighbours), every pixel keeps the groups
read before any pixel within ``spill rows`` and ``spill columns`` of it is full, from the mean
ramps of wasp39_fullwell_ramps.py (wasp39_fullwell_fit.usable_groups; the same groups in all
integrations: in transit the pixels fill later, so the groups stay clean). No group used is
above the CRDS saturation thresholds, which are not applied (the saturation step is skipped).
The self correction of the truncated pixels is fitted on those groups only (the earlier one,
fitted on all unflagged groups, absorbed the spilled charge), with the models of
wasp39_fullwell_fit.py: per-pixel a2 and row-shared a3, a4 ('hybrid 4') for the pixels with
3-4 groups, the row-shared curve ('shared 4') for those with 2, written as degree-4
corrections (wasp39_quartic.py; top = that of the row's fit): the package's cubic cannot
follow them over the counts the pixels that fill read. The other pixels keep the coefficients
of the earlier self correction (a4 = 0).
  python wasp39_truncation.py <fullwell_ramps.npz> <self_linearity.npz> <out coefficients.npz>
      <out groups.npy> [spill rows] [spill columns]
<out groups.npy> holds the number of groups kept per pixel (5: all).
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]/'tests'))
import _support  # noqa: F401
from transitspectroscopy.core.linearity import SelfLinearity
from wasp39_quartic import QuarticLinearity
from wasp39_fullwell_fit import usable_groups, chebyshev_terms, RowModel, TOP_FACTOR

ramps_file, old_file, out_coefficients, out_groups = sys.argv[1:5]
spill_rows = int(sys.argv[5]) if len(sys.argv) > 5 else 6
spill_cols = int(sys.argv[6]) if len(sys.argv) > 6 else 10
READ_NOISE, GAIN, MIN_COUNTS, GRID = 7.0, 1.41, 500., 2000
ramps = np.load(ramps_file)
mean, n = ramps['mean'], ramps['counts'].astype(float)
ngroups, nrows, ncols = mean.shape
_, used, _ = usable_groups(ramps, spill_rows, spill_cols)
kept = used.sum(0)
old = SelfLinearity.load(old_file)
a2, a3, top = old.a2.copy(), old.a3.copy(), old.top.copy()
a4 = np.zeros_like(a2)
truncated = kept < ngroups
highest = np.where(used, mean, -np.inf).max(0)
refit = truncated & (highest > MIN_COUNTS) & (kept >= 2)
a2[truncated], a3[truncated], top[truncated] = np.nan, np.nan, np.nan
kinds = {'hybrid 4': 0, 'shared 4': 0}
for row in np.unique(np.nonzero(refit)[0]):
    use_row = used[:, row].T
    x_row = np.where(use_row, mean[:, row].T, 0.)
    fit_cols = np.nonzero((x_row.max(1) > MIN_COUNTS) & (use_row.sum(1) >= 3))[0]
    row_top = TOP_FACTOR*x_row[fit_cols].max()
    shared = {}
    for name, terms in (('hybrid 4', ([2], [3, 4])), ('shared 4', ([], [2, 3, 4]))):
        model = RowModel(x_row[fit_cols], use_row[fit_cols], n[:, row, fit_cols].T, row_top,
                         *terms, READ_NOISE, GAIN)
        shared[name] = (terms, model.fit(np.ones(len(fit_cols), bool)))
    for col in np.nonzero(refit[row])[0]:
        x, use = x_row[col][None], use_row[col][None]
        for name in (('hybrid 4', 'shared 4') if kept[row, col] >= 3 else ('shared 4',)):
            (pixel_terms, shared_terms), a = shared[name]
            model = RowModel(x, use, n[:, row, col][None], row_top, pixel_terms, shared_terms,
                             READ_NOISE, GAIN)
            model.a = a
            local = model.local()[0][0]
            pixel_top = TOP_FACTOR*x[use].max()
            grid = np.linspace(0., pixel_top, GRID)
            g = (grid + chebyshev_terms(grid, row_top, pixel_terms) @ local[2:]
                 + chebyshev_terms(grid, row_top, shared_terms) @ a)
            if np.all(np.diff(g) > 0):
                break
        else:
            continue  # no increasing correction: CRDS for this pixel
        coefficients = dict(zip(shared_terms, a))
        for j, value in zip(pixel_terms, local[2:]):
            coefficients[j] = coefficients.get(j, 0.) + value
        a2[row, col], a3[row, col], a4[row, col] = (coefficients.get(j, 0.) for j in (2, 3, 4))
        top[row, col] = row_top
        kinds[name] += 1
metadata = dict(old.metadata, truncation=f'spill box {spill_rows} rows {spill_cols} columns',
                source=Path(ramps_file).name)
QuarticLinearity(a2, a3, a4, top, metadata=metadata).save(out_coefficients)
np.save(out_groups, kept.astype(np.int8))
print(f'{truncated.sum()} pixels truncated (groups kept: '
      + ', '.join(f'{k}: {np.sum(kept[truncated] == k)}' for k in range(ngroups)) + '); '
      f'refitted {kinds}, {refit.sum() - sum(kinds.values())} left to CRDS; columns '
      f'{np.nonzero(truncated.any(0))[0].min()}-{np.nonzero(truncated.any(0))[0].max()}')
