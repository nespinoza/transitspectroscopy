"""Fixed-profile optimal extraction of the PRISM rates of one segment (Horne 1986 weights).

The box extraction of the package (wasp39_stage2.py) sums 21 rows (aperture radius 10), most
of them with little flux in the red, so their read and residual 1/f noise dominates there. Here
every column is a weighted sum over the same aperture (radius 10 about the trace of the
reference stage 2 run), with weights w = P/V fixed for the whole exposure:

- P, the spatial profile: the median rate image of the reference segment, normalised per column
  over the aperture's valid pixels;
- V, the variance of each pixel: the robust (MAD) scatter over the integrations of its rate
  minus P times the column's box flux.

F_t = sum(w D_t)/sum(w P) over the pixels valid in integration t (a constant-weight estimator
of the column flux, unbiased if P is right). Invalid pixels are those masked as in stage 2: any
DQ flag but JUMP_DET and SATURATED (the latter cleared, see wasp39_stage2.py), non-finite
rates, the static mask, and > 5 sigma outliers from P F_t (one iteration). Writes the stage 2
npz format of wasp39_stage2.py (times, wavelengths, spectra) for wasp39_spectrum.py.
  python wasp39_optimal.py <segment folder> <variant> <out.npz> <reference stage 2 npz>
      <profile.npz> [mask.npy]
The profile file (P, V, rows, columns) is made from the first segment that runs and reused.
"""
import os, sys, glob
from pathlib import Path
import numpy as np
from astropy.io import fits

folder, variant, out, reference, profile_file = (Path(sys.argv[1]), sys.argv[2], sys.argv[3],
                                                 sys.argv[4], Path(sys.argv[5]))
mask = np.load(sys.argv[6]) if len(sys.argv) > 6 else None
RADIUS, NSIGMA = 10, 5.
DO_NOT_MASK = 4 | 2  # JUMP_DET, SATURATED
USABLE = 2**15 | 2**30 | 2**22 | 2**24  # TELEGRAPH, OTHER_BAD_PIXEL, UNRELIABLE_BIAS, _SLOPE
keep = (np.load(os.environ['WASP39_KEEP_BAD']) < 5 if os.environ.get('WASP39_KEEP_BAD')
        else None)
ref = np.load(reference)
columns, trace, wavelengths = ref['x'], ref['trace'], ref['wavelengths']
files = sorted(glob.glob(str(folder/f'{variant}_?????.fits')),
               key=lambda f: int(Path(f).stem.split('_')[-1]))


def read(f):
    with fits.open(f) as h:
        data = h['SCI'].data[:, :, columns].astype(np.float64)
        dq = h['DQ'].data[:, :, columns]
        times = h['INT_TIMES'].data['int_mid_BJD_TDB'] + 2400000.5
    if keep is not None:  # as in wasp39_stage2.py (WASP39_KEEP_BAD)
        usable = keep[None, :, columns] & ((dq & np.uint32(1)) == 0)
        dq = np.where(usable, dq & ~np.uint32(USABLE), dq)
    valid = np.isfinite(data) & ((dq & ~np.uint32(DO_NOT_MASK)) == 0)
    if mask is not None:
        valid &= ~mask[None, :, columns]
    return np.where(valid, data, 0.), valid, times


nrows = 32
rows = np.arange(nrows)[:, None]
aperture = np.abs(rows - trace[None, :]) <= RADIUS                   # (row, column)
if profile_file.exists():
    saved = np.load(profile_file)
    profile, variance = saved['P'], saved['V']
else:
    data, valid, _ = read(files[0])
    good = valid & aperture[None]
    median = np.nanmedian(np.where(good, data, np.nan), axis=0)
    median = np.where(np.isfinite(median) & aperture, np.maximum(median, 0.), 0.)
    profile = median/np.maximum(median.sum(0, keepdims=True), 1e-30)
    box = np.where(good, data, 0.).sum(1)/np.maximum(np.where(good[0], profile, 0).sum(0), 1e-30)
    residual = np.where(good, data - profile[None]*box[:, None, :], np.nan)
    variance = (1.4826*np.nanmedian(np.abs(residual - np.nanmedian(residual, 0)), 0))**2
    variance = np.where(np.isfinite(variance) & (variance > 0), variance, np.inf)
    np.savez(profile_file, P=profile, V=variance, columns=columns, trace=trace)
    print(f'profile and variance from {Path(files[0]).name} ({len(data)} integrations)')
weight = np.where(aperture, profile/variance, 0.)
spectra, times_all = [], []
for f in files:
    data, valid, times = read(f)
    use = valid & aperture[None]
    for _ in range(2):
        flux = (np.where(use, weight*data, 0.).sum(1)
                / np.maximum(np.where(use, weight*profile, 0.).sum(1), 1e-30))
        outlier = np.abs(data - profile[None]*flux[:, None, :]) > NSIGMA*np.sqrt(variance)[None]
        use = use & ~outlier
    covered = np.where(use, weight*profile, 0.).sum(1)/np.maximum((weight*profile).sum(0), 1e-30)
    flux = np.where(covered > 0.5, flux, np.nan)  # most of the weight lost: no flux
    spectra.append(flux)
    times_all.append(times)
    rejected = (valid & aperture[None] & ~use).sum()/(valid & aperture[None]).sum()
    print(f'{Path(f).name}: {len(data)} integrations; outliers {rejected:.2e} of the aperture '
          f'pixels', flush=True)
spectra, times = np.concatenate(spectra), np.concatenate(times_all)
np.savez(out, times=times, wavelengths=wavelengths, spectra=spectra, x=columns, trace=trace)
print(f'{out}: {len(times)} integrations, {len(columns)} columns')
