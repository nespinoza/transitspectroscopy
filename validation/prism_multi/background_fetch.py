"""List (and with 'get', download) the rate images (stage 2a, all integrations together) of the NRS1
PRISM exposures of the "BOTS background characterization" programs, CAL 4464 and CAL 6635 (blank
sky, S1600A1). The query lists the PRISM exposures under their NRS2 names only; the NRS1 files, which
hold the spectrum, are asked for by name.    python prism_multi/background_fetch.py [get]"""
import json
import os
import sys
import urllib.parse
import urllib.request

API = 'https://mast.stsci.edu/api/v0/'
OUT = 'data/bots_background'
COLUMNS = 'filename,targprop,filter,grating,detector,exp_type,subarray,readpatt,ngroups,nints'

os.makedirs(OUT, exist_ok=True)
request = dict(service='Mast.Jwst.Filtered.Nirspec', format='json', pagesize=5000, page=1, params=dict(
    columns='*', filters=[dict(paramName='program', values=['4464', '6635']),
                          dict(paramName='productLevel', values=['2a'])]))
body = ('request=' + urllib.parse.quote(json.dumps(request))).encode()
with urllib.request.urlopen(urllib.request.Request(API + 'invoke', body), timeout=100) as r:
    answer = json.load(r)
if 'data' not in answer:
    sys.exit(str(answer)[:600])
rows = answer['data']
if rows and 'grating' not in rows[0]:
    sys.exit(str(sorted(rows[0])))
seen = set()
for row in sorted(rows, key=lambda v: v['filename']):
    if not row['filename'].endswith('_rate.fits') or row['filename'] in seen:
        continue
    seen.add(row['filename'])
    print(*(row[k] for k in COLUMNS.split(',')), flush=True)
    name = row['filename'].replace('_nrs2_', '_nrs1_')
    path = f'{OUT}/{name}'
    if 'get' in sys.argv and row['grating'] == 'PRISM' and not os.path.exists(path):
        urllib.request.urlretrieve(API.replace('v0/', 'v0.1/') + 'Download/file?uri=mast:JWST/product/' + name,
                                   path + '.part')
        os.rename(path + '.part', path)
        print('   ', os.path.getsize(path)//10**6, 'MB', flush=True)
