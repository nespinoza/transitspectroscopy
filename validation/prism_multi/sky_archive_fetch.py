"""PRISM sky through S1600A1 from other programs' exposures. The fixed slits are never closed, so every full-frame
PRISM exposure (MSA, IFU, other fixed slits) also records the sky in our slit, on the pixels of SUB512.
python prism_multi/sky_archive_fetch.py [exposures per visit, default 2]
Lists the public exposures on MAST, takes the longest ones of each visit, and range-reads only NRS1 rows 940-1009,
columns 1024-1535 of SCI and DQ.  ->  data/prism_sky_archive/list.json and one .npz per exposure"""
import collections
import datetime
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from astropy.io import fits

OUT = 'data/prism_sky_archive'
ROWS, COLUMNS = slice(940, 1010), slice(1024, 1536)
KEEP = ('program observtn targprop targ_ra targ_dec effexptm ngroups nints readpatt filter subarray exp_type fxd_slit '
        'title').split()
# the archive lists the MSA exposures under their calibrated products only
MODES = {'NRS_MSASPEC': ('2b', '_cal.fits', 30), 'NRS_IFU': ('2a', '_rate.fits', 90), 'NRS_FIXEDSLIT': ('2a', '_rate.fits', 90)}


def query(**filters):
    page, rows = 1, []
    while True:
        r = dict(service='Mast.Jwst.Filtered.Nirspec', format='json', pagesize=500, page=page, params=dict(
            columns='*', filters=[dict(paramName=k, values=v) for k, v in filters.items()]))
        body = urlencode({'request': json.dumps(r)}).encode()
        new = json.loads(urlopen(Request('https://mast.stsci.edu/api/v0/invoke', body), timeout=300).read())['data']
        rows += new
        if len(new) < 500:
            return rows
        page += 1


def exposures():
    found, zero = {}, datetime.date(1858, 11, 17)
    last = (datetime.date.today() - zero).days
    for mode, (level, end, step) in MODES.items():
        for day in range((datetime.date(2022, 6, 1) - zero).days, last, step):
            for row in query(grating=['PRISM'], exp_type=[mode], productLevel=[level],
                             date_obs_mjd=[dict(min=day, max=day + step)]):
                name = re.match(r'(jw\d{11}_\w{5}_\d{5})_nrs[12]' + re.escape(end), row['filename'])
                if name and not row['isRestricted'] and (mode == 'NRS_MSASPEC' or row['subarray'] == 'FULL'):
                    found.setdefault(name[1], {k: row.get(k) for k in KEEP})
        print(mode, len(found), flush=True)
    return found


def part(url, a, b):
    with urlopen(Request(url, headers={'Range': f'bytes={a}-{b - 1}'}), timeout=120) as r:
        if r.status != 206:
            raise OSError('the server ignored the range')
        return r.read()


def cutout(name):
    url = f'https://stpubdata.s3.amazonaws.com/jwst/public/{name[:7]}/{name[:13]}/{name}'
    out, at = {}, 0
    while 'DQ' not in out:
        text = b''
        while not any(text[i:i + 80] == b'END' + b' '*77 for i in range(0, len(text), 80)):
            text += part(url, at + len(text), at + len(text) + 2880*8)
        size = next(i for i in range(0, len(text), 80) if text[i:i + 80] == b'END' + b' '*77)//2880*2880 + 2880
        h = fits.Header.fromstring(text[:size].decode('latin1'))
        at += size
        key = h.get('EXTNAME', 'PRIMARY')
        if key == 'PRIMARY':
            out.update({k: h.get(k) for k in ('DATE-OBS', 'EFFEXPTM', 'GAINFACT', 'RA_V1', 'DEC_V1', 'TARG_RA', 'TARG_DEC',
                                              'GWA_XTIL', 'GWA_YTIL', 'CAL_VER', 'CRDS_CTX', 'EXP_TYPE')})
        if key in ('SCI', 'DQ'):
            row = 4*h['NAXIS1']
            v = np.frombuffer(part(url, at + row*ROWS.start, at + row*ROWS.stop), '>f4' if key == 'SCI' else '>u4')
            out[key] = v.reshape(-1, h['NAXIS1'])[:, COLUMNS].astype('f4' if key == 'SCI' else 'u4')
        n = abs(h['BITPIX'])//8*int(np.prod([h[f'NAXIS{k + 1}'] for k in range(h['NAXIS'])])) if h['NAXIS'] else 0
        at += n + -n % 2880
    return out


def fetch(name):
    path = f'{OUT}/{name}.npz'
    if os.path.exists(path):
        return 'had'
    for attempt in range(3):
        try:
            c = cutout(name + '_nrs1_rate.fits')
            break
        except HTTPError as e:
            if e.code in (403, 404):
                return 'absent'
        except Exception:
            pass
        time.sleep(3)
    else:
        return 'failed'
    np.savez_compressed(path, **{k: v if v is not None else np.nan for k, v in c.items()})
    return 'new'


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    listing = f'{OUT}/list.json'
    if not os.path.exists(listing):
        found = exposures()
        with open(listing, 'w') as f:
            json.dump(found, f)
    with open(listing) as f:
        found = json.load(f)
    visits = collections.defaultdict(list)
    for name, row in found.items():
        visits[name[:13]].append((-(row['effexptm'] or 0), name))
    names = [n for v in visits.values() for _, n in sorted(v)[:int(sys.argv[1]) if len(sys.argv) > 1 else 2]]
    print(len(found), 'exposures,', len(visits), 'visits,', len(names), 'to read', flush=True)
    with ThreadPoolExecutor(8) as pool:
        print(collections.Counter(pool.map(fetch, names)))
