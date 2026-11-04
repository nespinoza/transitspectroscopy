"""First look at an in-flight SUB512 PRISM lamp ramp: illumination pattern, does it saturate, and
the local slope of the ramp against counts in pixels with nearly uniform neighbours."""

import sys, numpy as np
from astropy.io import fits

path = sys.argv[1]
h = fits.open(path)
hd = h[0].header
print(
    {
        k: hd.get(k)
        for k in (
            'PROGRAM',
            'TARGNAME',
            'EXP_TYPE',
            'LAMP',
            'FILTER',
            'GRATING',
            'SUBARRAY',
            'READPATT',
            'NGROUPS',
            'NINTS',
            'TFRAME',
            'TGROUP',
            'DATE-OBS',
            'MSASTATE',
            'SUBSTRT1',
            'SUBSTRT2',
            'SUBSIZE1',
            'SUBSIZE2',
            'FXD_SLIT',
        )
    }
)
c = h['SCI'].data.astype(np.float32)
print('cube', c.shape, 'raw min/max', c.min(), c.max())
m = np.median(c, axis=0)  # (groups, rows, cols)
r = (m[10] - m[0]) / 10  # early rate DN/group
print('early rate per row at some columns (DN/group)')
for j in (60, 106, 150, 200, 260, 320, 400):
    print(f' col {j}: ' + ' '.join(f'{r[i, j]:7.0f}' for i in range(4, 28)))
print('early rate along row 15 every 20 columns')
print(' '.join(f'{r[15, j]:6.0f}' for j in range(0, 512, 20)))
print('max early rate', r.max(), np.unravel_index(np.argmax(r), r.shape))
inc = np.diff(m, axis=0)
last = m[-1] - m[0]
print('m[-1]-m[0] percentiles', np.percentile(last, [50, 90, 99, 99.9, 100]).round(0))
# plateau: last 10 increments near zero while early rate high
tail = np.median(inc[-10:], axis=0)
sat = (tail < 0.1 * np.maximum(r, 1)) & (r > 100)
print('pixels with flat tail', sat.sum(), 'of', (r > 100).sum(), 'lit')
ij = np.argwhere(sat)
if len(ij):
    print('rows', np.unique(ij[:, 0])[:40], 'cols range', ij[:, 1].min(), ij[:, 1].max())
    print(
        'plateau minus group 0: median',
        np.median(last[sat]),
        'sd',
        1.4826 * np.median(np.abs(last[sat] - np.median(last[sat]))),
    )
np.savez('runs/prism_multi/brainstorm/lamp_9275_med.npz', m=m, r=r)
