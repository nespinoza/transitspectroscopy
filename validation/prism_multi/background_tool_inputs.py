"""Inputs of background_vs_tool.py: the JWST background tool's sky for the blank-sky visits, and the PRISM
S1600A1 calibration (DN/s per MJy per pixel) on SUB512, from the CRDS flats (jwst_1584.pmap).
python prism_multi/background_tool_inputs.py <directory for the references>
Needs jwst_backgrounds and healpy on the path. The detector flat (0.7 GB) is streamed and only its SUB512 part
is kept. PRISM's photom table is 1 at every wavelength: the conversion to MJy is in the flats."""
import datetime
import os
import sys
from urllib.request import urlopen

import numpy as np
from astropy.io import fits
from jwst_backgrounds.jbt import background

OUT = 'runs/prism_multi/background'
CRDS = 'https://jwst-crds.stsci.edu/unchecked_get/references/jwst/jwst_nirspec_%s.fits'
VISITS = (('4464e', 9.344388, 1.430703, '2024-07-07'), ('6635e', 359.955708, .032917, '2024-11-25'),
          ('6635l', 270.036125, 66.555572, '2024-08-18'))
ROWS, COLUMNS = slice(958, 990), slice(1024, 1536)      # SUB512 on NRS1

out = {}
for name, ra, dec, date in VISITS:
    sky = background(ra, dec, 3.5).bkg_data
    day = (datetime.date.fromisoformat(date) - datetime.date(2024, 1, 1)).days
    k = int(np.argmin(abs(np.array(sky['calendar']) - day)))
    assert sky['calendar'][k] == day, 'not observable that day'
    out['wave'] = np.array(sky['wave_array'])
    for part in ('nonzodi_bg', 'thermal_bg'):
        out[f'{name}_{part}'] = np.array(sky[part])
    for part in ('zodi_bg', 'stray_light_bg', 'total_bg'):
        out[f'{name}_{part}'] = np.array(sky[part])[k]
np.savez(f'{OUT}/jwst_background_tool.npz', **out)

work = sys.argv[1]
os.makedirs(work, exist_ok=True)


def reference(name):
    path = f'{work}/jwst_nirspec_{name}.fits'
    if not os.path.exists(path):
        with open(path, 'wb') as f:
            f.write(urlopen(CRDS % name).read())
    return path


def detector_flat():
    """The SUB512 part of the D-flat's image planes, their wavelengths, and its table, from the stream."""
    stream = urlopen(CRDS % 'dflat_0001')

    def read(n):
        block = bytearray()
        while len(block) < n:
            piece = stream.read(min(n - len(block), 1 << 20))
            if not piece:
                raise EOFError
            block += piece
        return bytes(block)
    planes = waves = None
    while True:
        text = b''
        while not any(text[i:i + 8] == b'END     ' for i in range(0, len(text), 80)):
            text += read(2880)
        h = fits.Header.fromstring(text.decode('latin1'))
        shape = [h[f'NAXIS{k}'] for k in range(h['NAXIS'], 0, -1)]
        size = abs(h['BITPIX'])//8*int(np.prod(shape)) + h.get('PCOUNT', 0) if shape else 0
        name = h.get('EXTNAME')
        if name == 'SCI':
            planes = np.array([np.frombuffer(read(4*2048**2), '>f4').reshape(2048, 2048)[ROWS, COLUMNS]
                               for _ in range(shape[0])], float)
            read(-size % 2880)
            continue
        if size > 1.5e7:                                # DQ and ERR images
            for _ in range(size // (1 << 20)):
                read(1 << 20)
            read(size % (1 << 20) + -size % 2880)
            continue
        data = read(size + -size % 2880)
        if name == 'WAVELENGTH':
            waves = np.array(fits.BinTableHDU.fromstring(text + data).data['wavelength'], float).ravel()
        if name == 'FAST_VARIATION':
            return planes, waves, np.array(fits.BinTableHDU.fromstring(text + data).data)[0]


z = np.load(f'{OUT}/sky_sub512.npz')
o = np.argsort(z['x'])
W = np.interp(np.arange(512), z['x'][o], z['wave'][o], left=np.nan, right=np.nan)
inside = (np.arange(-10, 11)/20)[:, None]*np.gradient(W)          # points across a pixel


def table(row):
    n = int(row['nelem'])
    return np.interp(W + inside, row['wavelength'][:n].astype(float), row['data'][:n].astype(float),
                     left=np.nan, right=np.nan).mean(0)


planes, waves, row = detector_flat()
flat = np.full((32, 512), np.nan)
for c in np.where(np.isfinite(W))[0]:
    k = np.clip(np.searchsorted(waves, W[c]) - 1, 0, len(waves) - 2)
    f = np.clip((W[c] - waves[k])/(waves[k + 1] - waves[k]), 0, 1)
    flat[:, c] = (1 - f)*planes[k, :, c] + f*planes[k + 1, :, c]
flat *= table(row)
with fits.open(reference('sflat_0153')) as h:
    flat *= h['SCI'].data[ROWS, COLUMNS]*table(next(r for r in h['FAST_VARIATION'].data if r['slit_name'] == 'S1600A1'))
with fits.open(reference('fflat_0155')) as h:
    flat *= table(next(r for r in h['FAST_VARIATION'].data if r['slit_name'] == 'S1600A1'))
area = fits.getdata(reference('area_0058'), 1)
arcsec2 = float(next(r['PIXAREA'] for r in area if r['SLIT_ID'] == 'S1600A1'))
old = f'{OUT}/prism_calibration.npz'
if os.path.exists(old):
    print('largest change from the previous file', np.nanmax(abs(flat/np.load(old)['flat'] - 1)))
np.savez(old, flat=flat, wave=W, pixel_sr=arcsec2*(np.pi/180/3600)**2)
# check on a star: WASP-39 against 2MASS (these rates lack the gain factor, 1.429)
star = 1.429e9*np.nansum((z['star']/flat)[4:26], 0)
for band, a, b, mjy in (('J', 1.12, 1.36, 87), ('H', 1.51, 1.79, 77), ('K', 2., 2.32, 55)):
    print(f'WASP-39 {band}: {np.nanmedian(star[(W > a) & (W < b)]):.0f} mJy, 2MASS {mjy}')
