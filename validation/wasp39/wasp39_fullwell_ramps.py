"""Mean raw ramps of the PRISM pixels up to the actual full well, CRDS saturation ignored.

The CRDS saturation flag of a group is a threshold set where the CRDS linearity correction
stops fitting, not where the pixel stops collecting charge. Here the mean ramp of every pixel
is taken over the integrations of one segment without any data-quality flag (outliers, e.g.
cosmic rays, rejected by core.linearity.mean_ramp_sums), from the raw counts minus the
superbias. The actual full well of a pixel is where its raw counts stop growing: a pixel is
'full' if its last group increment is under 2% of its first (over 1000 DN) and it ends above
40000 raw DN; its plateau is then the raw mean of its last group. The fraction of the
integrations within 300 DN of the plateau is counted in every group. Writes the mean ramps,
their numbers of integrations, the fraction of full integrations per group, the plateaus and
the CRDS saturation thresholds:
  python wasp39_fullwell_ramps.py <uncal> <superbias> <saturation> <out.npz> [first] [last]
"""
import sys
import numpy as np
from astropy.io import fits
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'tests'))
import _support  # noqa: F401
from transitspectroscopy.core.linearity import mean_ramp_sums

uncal, superbias_file, saturation_file, out = sys.argv[1:5]
first = int(sys.argv[5]) if len(sys.argv) > 5 else 200
last = int(sys.argv[6]) if len(sys.argv) > 6 else None
MARGIN, FLAT, BRIGHT = 300., 0.02, 40000.


def subarray(path, header):
    """The science subarray of a reference file (full frame or a larger subarray)."""
    with fits.open(path) as h:
        data, ref = h['SCI'].data, h[0].header
    y = header['SUBSTRT2'] - ref.get('SUBSTRT2', 1)
    x = header['SUBSTRT1'] - ref.get('SUBSTRT1', 1)
    return data[y:y + header['SUBSIZE2'], x:x + header['SUBSIZE1']].astype(np.float64)


with fits.open(uncal) as h:
    header = h[0].header
    raw = np.asarray(h['SCI'].section[first:last])                     # uint16
superbias = subarray(superbias_file, header)
threshold = subarray(saturation_file, header)
sums, counts = mean_ramp_sums(raw)
mean = sums/np.maximum(counts, 1)
increments = np.diff(mean, axis=0)
full_pixel = ((increments[-1] < FLAT*increments[0]) & (increments[0] > 1000.)
              & (mean[-1] > BRIGHT))
plateau = np.where(full_pixel, mean[-1], np.inf)
full_fraction = np.zeros(mean.shape)
for r in range(raw.shape[2]):
    full_fraction[:, r] = (raw[:, :, r] >= plateau[r] - MARGIN).mean(0)
np.savez(out, mean=mean - superbias, counts=counts, full_fraction=full_fraction,
         plateau=plateau - superbias, threshold=threshold - superbias, superbias=superbias,
         raw_threshold=threshold, first=first, nints=raw.shape[0])
print(f'{out}: {raw.shape[0]} integrations; {full_pixel.sum()} pixels reach full well '
      f'(plateau {np.min(plateau[full_pixel]):.0f}-{np.max(plateau[full_pixel]):.0f} raw DN); '
      f'CRDS thresholds there {np.min(threshold[full_pixel]):.0f}-'
      f'{np.max(threshold[full_pixel]):.0f} raw DN')
