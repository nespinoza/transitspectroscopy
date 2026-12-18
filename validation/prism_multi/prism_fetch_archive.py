"""Every public NIRSpec PRISM time series in MAST, reduced to the compact block ramps the response model trains on.

catalogue  queries MAST (JWST mission table, EXP_TYPE = NRS_BRIGHTOBJ, PRISM, NRS1) for every exposure, adds the
           NRS1 uncal segment sizes, marks the exposures we already hold (runs/prism_multi/full, frame) and writes
           runs/prism_multi/archive/catalogue.ecsv. The fetch queue is the public, new exposures whose group
           differences the model can use as it is: NRSRAPID (one frame per group), >= 3 groups, SUB512, or SUB2048
           cut to the SUB512 columns (the same detector pixels). Brightest-first proxy: fewest groups first.
fetch      for each queued exposure and NRS1 segment: download the uncal file, reduce it, delete it (one at a time;
           the largest segment is 1.5 GB). The product is prism_fetch_frame.py's (raw - superbias block means with
           cosmic-ray rejection, background-row medians, references, header), but with NB blocks per segment instead
           of a fixed BIN (all integrations used; ~2 MB per segment for 5 groups), so all ~340 new segments fit in
           < 1 GB. Stops when free disk < segment size + MARGIN.
SUB512S (16 rows, no background rows), NRS readout (4 frames averaged per group) and 1-2 group exposures are
catalogued but not fetched: they need changes to the model or the reduction.
  python prism_multi/prism_fetch_archive.py catalogue
  python prism_multi/prism_fetch_archive.py fetch [max_exposures]          (from validation/)
Output: runs/prism_multi/archive/arch_<label>_<GGSAA>_<EEEEE>-segNNN.npz, label = <target>_<program>o<obs>[e<exp>]
"""
import collections
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

import prism_fetch_frame as PF

OUT = Path('runs/prism_multi/archive')
CAT = OUT/'catalogue.ecsv'
TMP = Path('data/prism_multi_tmp')
NB = 6
MARGIN = 0.6e9
CLIP = PF.CLIP
BG = PF.BG
C0 = 1024                                   # SUB512 starts at detector column 1025 (0-based 1024)


def catalogue():
    from astroquery.mast import MastMissions, Observations
    m = MastMissions(mission='jwst')
    t = m.query_criteria(exp_type='NRS_BRIGHTOBJ', nirspec_grating='PRISM', detector='NRS1', limit=5000,
                         select_cols=['fileSetName', 'program', 'observtn', 'targprop', 'targname', 'subarray',
                                      'readpatt', 'ngroups', 'nints', 'tgroup', 'date_obs', 'access',
                                      'publicReleaseDate', 'substrt1', 'substrt2'])
    t = t[[bool(re.match(r'jw\d{11}_\d{5}_\d{5}$', f)) for f in t['fileSetName']]]
    for k in ('targname', 'targprop'):
        t[k] = [str(x) if x is not np.ma.masked else '' for x in t[k]]
    held = set()
    for d in ('full', 'frame'):
        for f in Path('runs/prism_multi', d).glob('*-seg*.npz'):
            h = json.loads(str(np.load(f, allow_pickle=True)['header']))
            held.add((str(h['PROGRAM']), str(h['OBSERVTN'])))
    exps = set(re.findall(r'jw\d{11}_\d{5}_\d{5}', Path('prism_multi/prism_fetch_frame_all.sh').read_text()))
    exps |= {f'jw01331{o}001_04101_00001' for o in ('001', '002', '003', '104')}
    exps |= {'jw09256013001_04101_00001', 'jw01366004001_04101_00001'}
    t['held'] = [f in exps for f in t['fileSetName']]
    # NRS1 uncal segments and sizes from the observation products
    o = Observations.query_criteria(obs_collection='JWST', instrument_name='NIRSPEC*', filters='CLEAR;PRISM',
                                    dataproduct_type='timeseries', calib_level=3)
    size, nseg = collections.defaultdict(float), collections.Counter()
    ids = [str(x) for x in o['obsid']]
    for i in range(0, len(ids), 20):
        p = Observations.get_product_list(ids[i:i + 20])
        for f, s in zip(p['productFilename'], p['size']):
            if f.endswith('_nrs1_uncal.fits') and f not in size:
                size[f] = float(s)
    for f in size:
        nseg[f[:25]] += 1
    t['nseg'] = [nseg.get(f, 0) for f in t['fileSetName']]
    t['GB'] = [sum(s for g, s in size.items() if g.startswith(f))/1e9 for f in t['fileSetName']]
    t['queue'] = [(a == 'PUBLIC') and (not h) and (r == 'NRSRAPID') and (ng >= 3) and (s in ('SUB512', 'SUB2048'))
                  and (n > 0) for a, h, r, ng, s, n in zip(t['access'], t['held'], t['readpatt'], t['ngroups'],
                                                           t['subarray'], t['nseg'])]
    t.sort(['ngroups', 'fileSetName'])
    OUT.mkdir(parents=True, exist_ok=True)
    t.write(CAT, overwrite=True)
    pub = t['access'] == 'PUBLIC'
    print(f'{len(t)} exposures, {pub.sum()} public, {t["held"].sum()} held; queue {t["queue"].sum()} exposures, '
          f'{t["nseg"][t["queue"]].sum()} segments, {t["GB"][t["queue"]].sum():.0f} GB to stream')
    for k in ('subarray', 'readpatt'):
        print(k, dict(collections.Counter(t[k][pub & ~t['held']])))


def label(r):
    tg = re.sub(r'[^a-z0-9]', '', (r['targprop'] or r['targname']).lower())[:14] or 'target'
    fs = r['fileSetName']
    return f'{tg}_{fs[2:7]}o{fs[7:10]}e{fs[14:19]}'


def reduce(path, out):
    header = fits.getheader(path)
    assert header['DETECTOR'] == 'NRS1' and header['SUBARRAY'] in ('SUB512', 'SUB2048'), path
    hh = {k: v for k, v in dict(header).items() if isinstance(v, (str, int, float))}
    refs = PF.crds.getreferences(hh, reftypes=['superbias', 'mask', 'saturation'], observatory='jwst')
    cut = slice(None) if header['SUBARRAY'] == 'SUB512' else slice(C0 - header['SUBSTRT1'] + 1,
                                                                    C0 - header['SUBSTRT1'] + 1 + 512)
    SB = PF.subarray(fits.getdata(refs['superbias'], 'SCI'), header).astype(np.float32)[:, cut]
    ny, nx = SB.shape
    assert (ny, nx) == (32, 512), SB.shape
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n, ng = sci.shape[:2]
        first = header['INTSTART'] - 1
        times = hdul['INT_TIMES'].data
        nb = min(NB, n)
        edges = np.linspace(0, n, nb + 1).astype(int)
        blk = np.zeros((nb, ng, ny, nx), np.float32)
        nrej = np.zeros((nb, ny, nx), np.uint16)
        bgblk = np.zeros((nb, ng, nx), np.float32)
        for b in range(nb):
            a0, a1 = edges[b], edges[b + 1]
            S, NW, BGS = np.zeros((ng, ny, nx)), np.zeros((ny, nx)), np.zeros((ng, nx))
            step = max(1, int(4e8//(ng*ny*sci.shape[-1]*4)))  # ~400 MB of integrations at a time (8 GB machine)
            for s0 in range(a0, a1, step):
                X = np.asarray(sci.data[s0:min(s0 + step, a1)], dtype=np.float32)[..., cut] + bzero
                X -= SB
                bg = np.median(X[:, :, BG], axis=2)
                G = np.diff(X - bg[:, :, None], axis=1, prepend=0)
                med = np.median(G, axis=0, keepdims=True)
                G = np.abs(G - med)
                sg = np.maximum(1.4826*np.median(G, axis=0, keepdims=True), 3.0)
                bad = (G > CLIP*sg).any(axis=1)
                del G, med, sg
                w = (~bad).astype(np.float32)
                S += (X*w[:, None]).sum(0)
                NW += w.sum(0)
                BGS += bg.sum(0)
                del X, w, bad
            blk[b] = S/np.maximum(NW, 1)[None]
            nrej[b] = (a1 - a0 - NW).astype(np.uint16)
            bgblk[b] = BGS/(a1 - a0)
    num = np.asarray(times['integration_number'])
    mid = np.asarray(times['int_mid_BJD_TDB'], float)
    sel = (num > first) & (num <= first + n)
    o = np.argsort(num[sel])
    int_mid = mid[sel][o]
    assert len(int_mid) == n
    part = str(out).removesuffix('.npz') + '.part.npz'
    hd = {k: header.get(k) for k in PF.KEYS}
    np.savez_compressed(part, blk=blk, nrej=nrej, bgblk=bgblk,
                        mid_time=np.array([int_mid[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]),
                        first_int=first + edges[:-1], nint_block=np.diff(edges), block=int(np.diff(edges).min()),
                        clip=CLIP, superbias=SB,
                        mask_dq=PF.subarray(fits.getdata(refs['mask'], 'DQ'), header)[:, cut],
                        saturation=PF.subarray(fits.getdata(refs['saturation'], 'SCI'), header,
                                               fits.getheader(refs['saturation']))[:, cut],
                        references=json.dumps({k: Path(v).name for k, v in refs.items()}),
                        header=json.dumps(hd))
    os.replace(part, out)


def download(name, path):
    for attempt in range(4):
        try:
            urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri='
                                       f'mast:JWST/product/{name}', path)
            return
        except Exception as e:                                  # noqa: BLE001
            print(f'  download failed ({e}); retry {attempt + 1}', flush=True)
            path.unlink(missing_ok=True)
            time.sleep(30*(attempt + 1))
    raise RuntimeError(f'could not download {name}')


def fetch(nmax=None):
    from astroquery.mast import MastMissions
    t = Table.read(CAT)
    q = t[t['queue']]
    if nmax:
        q = q[:nmax]
    mission = MastMissions(mission='jwst')
    TMP.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(q):
        fs, lab = r['fileSetName'], label(r)
        names = sorted({p['filename'] for p in mission.get_product_list(fs)
                        if p['filename'].startswith(fs) and p['filename'].endswith('_nrs1_uncal.fits')})
        sizes = {p['filename']: float(p['size']) for p in mission.get_product_list(fs) if p['filename'] in names}
        print(f'[{i + 1}/{len(q)}] {fs} {lab} ng={r["ngroups"]} ni={r["nints"]} {len(names)} segments', flush=True)
        for name in names:
            seg = name.split('-')[1].split('_')[0]
            out = OUT/f'arch_{lab}_{fs[14:]}-{seg}.npz'
            if out.exists():
                continue
            need = sizes.get(name, 1.5e9) + MARGIN
            if shutil.disk_usage('.').free < need:
                sys.exit(f'less than {need/1e9:.1f} GB free; stopping before {name}')
            path = TMP/name
            t0 = time.time()
            download(name, path)
            t1 = time.time()
            try:
                reduce(path, out)
            except Exception as e:                              # noqa: BLE001
                print(f'  REDUCE FAILED {name}: {e!r}', flush=True)
            finally:
                path.unlink(missing_ok=True)
            print(f'  {seg}: {path.stat().st_size/1e9 if path.exists() else sizes.get(name, 0)/1e9:.2f} GB, '
                  f'download {t1 - t0:.0f} s, reduce {time.time() - t1:.0f} s, '
                  f'{out.stat().st_size/1e6 if out.exists() else 0:.1f} MB, free '
                  f'{shutil.disk_usage(".").free/1e9:.2f} GB', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'catalogue':
        catalogue()
    else:
        fetch(int(sys.argv[2]) if len(sys.argv) > 2 else None)
