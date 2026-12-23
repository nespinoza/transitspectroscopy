"""Where the sky, Sun, Earth and Moon are for each blank visit of sky_archive_look.py: ecliptic and Galactic
coordinates, angle to the Sun (JPL Horizons, seen from JWST), Earth and Moon (angle to the pointing, illuminated
fraction, angular diameter), and the dust in the line of sight (IRSA: 100 um and E(B-V)).
python prism_multi/sky_archive_geometry.py  ->  runs/prism_multi/background/sky_archive_geometry.npz"""
import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time

DATA, OUT = 'data/prism_sky_archive', 'runs/prism_multi/background'
z = np.load(f'{OUT}/sky_archive.npz')
names = z['names']
gwa = []
ra, dec = z['ra'].astype(float), z['dec'].astype(float)     # the target; the slit is arcminutes away
for n in names:                                         # exposures of a visit share pointing and grating position closely
    with np.load(sorted(glob.glob(f'{DATA}/{n}_*.npz'))[0]) as q:
        gwa.append([float(q['GWA_XTIL']), float(q['GWA_YTIL'])])
sky = SkyCoord(ra, dec, unit='deg')
ecl, gal, day = sky.barycentrictrueecliptic, sky.galactic, Time(list(z['date'])).mjd + .5
out = dict(names=names, ra=ra, dec=dec, gwa=gwa, mjd=day, ecl_lon=ecl.lon.deg, ecl_lat=ecl.lat.deg, gal_lon=gal.l.deg,
           gal_lat=gal.b.deg)

for body, code in (('sun', 10), ('earth', 399), ('moon', 301)):
    path = f'{DATA}/horizons_{body}.txt'
    if not os.path.exists(path):
        q = dict(format='text', COMMAND=f"'{code}'", OBJ_DATA='NO', MAKE_EPHEM='YES', EPHEM_TYPE='OBSERVER',
                 CENTER="'500@-170'", START_TIME="'2022-06-01'", STOP_TIME="'2026-12-30'", STEP_SIZE="'12 h'",
                 QUANTITIES="'1,10,13,20'", ANG_FORMAT='DEG', CSV_FORMAT='YES', CAL_FORMAT='JD')
        with urlopen('https://ssd.jpl.nasa.gov/api/horizons.api?' + urlencode(q), timeout=300) as r, open(path, 'wb') as f:
            f.write(r.read())
    with open(path) as f:
        text = f.read()
    rows = [[v.strip() for v in line.split(',')] for line in text.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()]
    if body == 'sun':
        print(rows[0])
    number = lambda v: float(v) if re.match(r'^-?[\d.]+(E[+-]\d+)?$', v) else np.nan
    t = np.array([[number(r[0]) - 2400000.5] + [number(v) for v in r[3:9]] for r in rows])
    k = np.clip(np.searchsorted(t[:, 0], day - .25), 0, len(t) - 1)
    there = SkyCoord(t[k, 1], t[k, 2], unit='deg')
    out[f'{body}_angle'] = sky.separation(there).deg
    out[f'{body}_lit'], out[f'{body}_size'] = t[k, 3], t[k, 4]
    if body == 'sun':
        out['sun_lon'] = there.barycentrictrueecliptic.lon.deg
out['from_sun_lon'] = (out['ecl_lon'] - out['sun_lon'] + 180) % 360 - 180


def dust(p):
    with urlopen('https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust?' + urlencode(
            dict(locstr='%.5f %.5f equ j2000' % p, regSize=2)), timeout=120) as r:
        text = r.read().decode()
    grab = lambda tag: float(re.search(f'<{tag}>\\s*([\\d.eE+-]+)', text)[1])
    return [grab('refPixelValueSandF'), float(re.findall(r'<refPixelValue>\s*([\d.eE+-]+)', text)[0])]


path = f'{DATA}/dust.json'
known = json.load(open(path)) if os.path.exists(path) else {}
todo = [n for n in names if n not in known or not np.isfinite(known[n][0])]


def one(n):
    i = list(names).index(n)
    for _ in range(3):
        try:
            return n, dust((ra[i], dec[i]))
        except Exception as e:
            error = str(e)
    return n, [np.nan, np.nan, error]


with ThreadPoolExecutor(6) as pool:
    known.update(pool.map(one, todo))
json.dump(known, open(path, 'w'))
out['ebv'], out['i100'] = np.array([known[n][:2] for n in names]).T
np.savez(f'{OUT}/sky_archive_geometry.npz', **out)
for k, v in out.items():
    if k != 'names':
        print(f'{k:14s}', np.nanpercentile(np.array(v, float), [0, 5, 50, 95, 100], axis=0).round(4).tolist(), int(np.isnan(np.array(v, float)).sum()))
