"""E9, part 1: which public NIRSpec ramps pass full well slowly? SUB512 PRISM fixed-slit and
bright-object exposures with many groups, and lamp exposures in any subarray. Peak linear charge
at the end of the ramp = top rate x groups, from the pipeline rate files (small downloads). Run
from validation/ with -I.
"""

import os, urllib.request, collections

import numpy as np
from astropy.io import fits
from astroquery.mast import Mast

OUT = 'runs/prism_multi/brainstorm/rate2'
cols = (
    'fileSetName,program,exp_type,subarray,grating,filter,readpatt,nints,ngroups,nframes,tframe,'
    'tgroup,targname,lamp,detector,effinttm'
)


def query(filters):
    r = Mast.service_request_async(
        'Mast.Jwst.Filtered.Nirspec',
        {'columns': cols, 'filters': filters, 'pagesize': 20000, 'page': 1},
    )
    return r[0].json()['data']


seen = {}
for flt in (
    [
        {'paramName': 'exp_type', 'values': ['NRS_LAMP']},
        {'paramName': 'detector', 'values': ['NRS1']},
    ],
    [
        {'paramName': 'exp_type', 'values': ['NRS_FIXEDSLIT', 'NRS_BRIGHTOBJ']},
        {'paramName': 'subarray', 'values': ['SUB512', 'SUB512S']},
        {'paramName': 'detector', 'values': ['NRS1']},
    ],
):
    for x in query(flt):
        seen[x['fileSetName'].split('-')[0]] = x
print('exposures', len(seen))
c = collections.Counter(
    (x['exp_type'], x['subarray'], x['grating'], x.get('lamp')) for x in seen.values()
)
for k, v in c.most_common(30):
    print(' ', k, v)
# candidates: the charge can reach 55 kDN slowly only with many groups; one per configuration
cands = {}
for fs, x in seen.items():
    n = x['ngroups'] or 0
    key = (x['program'], x['targname'], x['subarray'], x['grating'], x.get('lamp'), n)
    if n >= 25 and key not in cands:
        cands[key] = fs
print('candidates with at least 25 groups', len(cands))
rows = []
for key, fs in sorted(cands.items(), key=lambda kv: -kv[0][5])[:90]:
    out = None
    for suffix in ('_nrs1_rate.fits', '-seg001_nrs1_rate.fits'):
        p = f'{OUT}/{fs}_rate.fits'
        if os.path.exists(p):
            out = p
            break
        try:
            urllib.request.urlretrieve(
                f'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{fs}{suffix}',
                p,
            )
            out = p
            break
        except Exception:
            continue
    if out is None:
        rows.append((key, None))
        continue
    try:
        h = fits.open(out)
        r = np.nan_to_num(h['SCI'].data)
        tg = h[0].header.get('TGROUP', 0.0)
        dq = h['DQ'].data
        good = (dq & 1) == 0
        v = np.sort((r * tg)[good])
        top = v[-20]
        rows.append((key, (top, top * key[5], int((r * tg * key[5] > 55e3).sum()), tg)))
    except Exception as e:
        rows.append((key, None))
print(
    'program, target, subarray, grating, lamp, groups: rate at the 20th brightest pixel '
        'DN/group, linear charge at the end, pixels above 55 kDN, tgroup'
)
for key, v in sorted(rows, key=lambda kv: -(kv[1][1] if kv[1] else 0)):
    if v and v[1] > 3e4:
        print(' ', key, f'{v[0]:8.0f} {v[1] / 1e3:7.0f} kDN {v[2]:6d} {v[3]:.2f}s')
print('no rate file for', sum(1 for _, v in rows if v is None), 'candidates')
