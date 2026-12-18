"""Every public JWST time series of one instrument mode, downloaded and reduced to compact median ramps, pushed to git.

Intuition. The non-linearity work needs, for every bright pixel of every archival time series, how its recorded level
grows read by read. One median ramp per exposure (plus a few block-mean ramps over time, for held-out tests) holds
that for the pixels that matter, at a few MB per exposure instead of the GBs of the raw files, so it fits in git and
travels to any machine. This script finds the exposures in MAST, downloads the raw (uncal) segments, reduces each
exposure and detector, and commits and pushes the products to a data branch of the repository.

Modes (``--mode``): soss (NIRISS SOSS), g395h (NIRSpec BOTS G395H, NRS1 and NRS2), prism (NIRSpec BOTS PRISM, NRS1),
nircam (NIRCam grism time series, long wave; left for later). Adding a mode = one entry of MODES.

What is stored per exposure and detector (``ramps/<mode>/<target>_<fileset>_<detector>.npz``), in raw DN, nothing
subtracted, so any later convention (bias, reference pixels, background) can be applied:
  rows, cols      (npix,) subarray pixels kept: last-group level above ``--level`` DN (median over integrations,
                  superbias removed), grown by ``--grow`` pixels in rows and columns, reference pixels excluded
  median          (ng, npix) median ramp over all integrations (exact when they fit in ``--mem-gb``, else the
                  count-weighted median of the medians of the parts that did)
  blk, nblk       (NB, ng, npix) mean ramp of NB consecutive blocks of integrations, leaving out each pixel's
                  integrations with an outlying group difference (cosmic rays; > ``--clip`` x MAD over the chunk,
                  after the background below); nrej (NB, npix) how many were left out
  bgblk           (NB, ng, nx) per column and group, the median of the dark pixels (block mean): 1/f + bias drift
  block_mid_time  (NB,) BJD_TDB; block_first_int (NB,) 0-based
  superbias, saturation, mask_dq (npix,)  the CRDS references at the kept pixels; references: their names
  level_image     (ny, nx) float16, median last-group level - superbias, every pixel (where the trace is)
  header, params  json: the main header keywords; this reduction's settings and version

Layout on the machine that runs it (``--root``, default /astro/planet/nespinoza/nonlinearity):
  <root>/uncal/<mode>/        raw segments (kept unless --delete-uncal; re-used if present, so runs can resume)
  <root>/crds_cache/          CRDS references
  <root>/repo/                a clone of the repository on the data branch (``--branch``, default nonlinearity-ramps,
                              created as an orphan branch if the remote does not have it): ramps/<mode>/*.npz,
                              catalogue_<mode>.ecsv, README.md
  <root>/<mode>.log

Steps (``python fetch_median_ramps.py <step> --mode soss``):
  catalogue  query MAST for every exposure of the mode, count its uncal segments and size per detector, mark the
             queue (public, >= --min-groups groups, accepted readout pattern), write catalogue_<mode>.ecsv
  run        download (``--download-workers`` in parallel, ahead of the reduction) and reduce every queued exposure
             not yet reduced; commit after each, push every ``--push-every`` exposures and at the end
  push       commit and push whatever is in repo/ramps
Typical:  python fetch_median_ramps.py catalogue --mode soss && python fetch_median_ramps.py run --mode soss
Requires: numpy, astropy, astroquery, crds, git (with push access to --remote). bottleneck, if installed, speeds up
the background medians.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings('ignore', message='All-NaN slice')
VERSION = '1'
REMOTE = 'git@github.com:nespinoza/transitspectroscopy.git'
MAST_FILE = 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'
MODES = {
    'soss': dict(criteria=dict(exp_type='NIS_SOSS'), detectors=('nis',), readpatt=('NISRAPID',)),
    'g395h': dict(criteria=dict(exp_type='NRS_BRIGHTOBJ', nirspec_grating='G395H'), detectors=('nrs1', 'nrs2'),
                  readpatt=('NRSRAPID',)),
    'prism': dict(criteria=dict(exp_type='NRS_BRIGHTOBJ', nirspec_grating='PRISM'), detectors=('nrs1',),
                  readpatt=('NRSRAPID',)),
    'nircam': dict(criteria=dict(exp_type='NRC_TSGRISM'), detectors=('nrcalong',), readpatt=None),
}
KEYS = ('TELESCOP', 'INSTRUME', 'DETECTOR', 'EXP_TYPE', 'FILTER', 'PUPIL', 'GRATING', 'SUBARRAY', 'SUBSTRT1',
        'SUBSTRT2', 'SUBSIZE1', 'SUBSIZE2', 'FASTAXIS', 'SLOWAXIS', 'READPATT', 'NGROUPS', 'NINTS', 'NFRAMES',
        'GROUPGAP', 'TFRAME', 'TGROUP', 'EFFINTTM', 'TARGPROP', 'TARGNAME', 'TARG_RA', 'TARG_DEC', 'PROGRAM',
        'OBSERVTN', 'VISIT', 'EXPOSURE', 'DATE-OBS', 'TIME-OBS', 'EXPSTART', 'EXPEND', 'PATT_NUM', 'NRIMDTPT',
        'CAL_VER', 'CRDS_CTX', 'GS_MAG', 'NUMDTHPT')
MB = 95e6                                                    # largest file pushed (GitHub refuses > 100 MB)

try:
    import bottleneck as _bn
    nanmedian = _bn.nanmedian
except ImportError:                                          # pragma: no cover
    nanmedian = np.nanmedian


def log(msg, path=None):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    if path is not None:
        with open(path, 'a') as f:
            f.write(line + '\n')


# ---------------------------------------------------------------------------------------------------- catalogue

def query(mode):
    """MAST exposures of a mode: one row per exposure (fileSetName jwPPPPPOOOVVV_GGSAA_EEEEE)"""
    from astroquery.mast import MastMissions
    m = MastMissions(mission='jwst')
    cols = ['fileSetName', 'program', 'observtn', 'targprop', 'targname', 'subarray', 'readpatt', 'ngroups', 'nints',
            'tgroup', 'date_obs', 'access', 'publicReleaseDate', 'detector', 'exp_type']
    t = m.query_criteria(limit=10000, select_cols=cols, **MODES[mode]['criteria'])
    t = t[[bool(re.match(r'jw\d{11}_\d{5}_\d{5}$', str(f))) for f in t['fileSetName']]]
    for k in ('targname', 'targprop', 'subarray', 'readpatt', 'access', 'detector'):
        t[k] = [str(x) if x is not np.ma.masked else '' for x in t[k]]
    _, first = np.unique(np.asarray(t['fileSetName']), return_index=True)
    return t[np.sort(first)]


def uncal_products(fileset, detectors):
    """{detector: [(filename, bytes), ...]} of the exposure's uncal segments"""
    from astroquery.mast import MastMissions
    m = MastMissions(mission='jwst')
    out = collections.defaultdict(dict)
    for attempt in range(4):
        try:
            p = m.get_product_list(fileset)
            break
        except Exception as e:                               # noqa: BLE001
            time.sleep(10*(attempt + 1))
            if attempt == 3:
                raise RuntimeError(f'product list of {fileset}: {e!r}')
    for f, s in zip(p['filename'], p['size']):
        f = str(f)
        for d in detectors:
            if f.startswith(fileset) and f.endswith(f'_{d}_uncal.fits'):
                out[d][f] = float(s)
    return {d: sorted(v.items()) for d, v in out.items()}


def catalogue(a):
    t = query(a.mode)
    dets = MODES[a.mode]['detectors']
    rp = MODES[a.mode]['readpatt']
    nseg = {d: [] for d in dets}
    gb = []
    for i, fs in enumerate(t['fileSetName']):
        pr = uncal_products(str(fs), dets) if t['access'][i] == 'PUBLIC' else {}
        for d in dets:
            nseg[d].append(len(pr.get(d, [])))
        gb.append(sum(s for v in pr.values() for _, s in v)/1e9)
        if (i + 1) % 25 == 0:
            log(f'catalogue {a.mode}: products of {i + 1}/{len(t)} exposures', a.logfile)
    for d in dets:
        t[f'nseg_{d}'] = nseg[d]
    t['GB'] = gb
    t['queue'] = [(acc == 'PUBLIC') and (int(ng) >= a.min_groups) and (rp is None or r in rp)
                  and any(t[f'nseg_{d}'][i] > 0 for d in dets)
                  for i, (acc, ng, r) in enumerate(zip(t['access'], t['ngroups'], t['readpatt']))]
    t['label'] = [label(r) for r in t]
    t.sort(['fileSetName'])
    a.products.mkdir(parents=True, exist_ok=True)
    t.write(a.catalogue, overwrite=True)
    q = t['queue']
    log(f'{a.mode}: {len(t)} exposures, {(t["access"] == "PUBLIC").sum()} public, queue {q.sum()} exposures, '
        f'{sum(t[f"nseg_{d}"][q].sum() for d in dets)} segments, {t["GB"][q].sum():.0f} GB', a.logfile)
    for k in ('subarray', 'readpatt', 'ngroups'):
        log(f'  queue by {k}: {dict(sorted(collections.Counter(map(str, t[k][q])).items()))}', a.logfile)


def label(r):
    tg = re.sub(r'[^a-z0-9]', '', (r['targprop'] or r['targname']).lower())[:16] or 'target'
    return f'{tg}_{r["fileSetName"]}'


# ---------------------------------------------------------------------------------------------------- download

def download(name, size, folder, logfile, min_free):
    path = folder/name
    if path.exists() and (size <= 0 or abs(path.stat().st_size - size) < 1):
        return path
    while shutil.disk_usage(folder).free < size + min_free:
        log(f'  waiting for disk space before {name} ({shutil.disk_usage(folder).free/1e9:.1f} GB free)', logfile)
        time.sleep(300)
    part = folder/(name + '.part')
    for attempt in range(5):
        try:
            t0 = time.time()
            with urllib.request.urlopen(MAST_FILE + name, timeout=600) as r, open(part, 'wb') as f:
                shutil.copyfileobj(r, f, length=16 << 20)
            if size > 0 and abs(part.stat().st_size - size) >= 1:
                raise OSError(f'size {part.stat().st_size} != {size:.0f}')
            os.replace(part, path)
            log(f'  downloaded {name} ({size/1e9:.2f} GB, {time.time() - t0:.0f} s)', logfile)
            return path
        except Exception as e:                               # noqa: BLE001
            log(f'  download of {name} failed ({e!r}); retry {attempt + 1}', logfile)
            part.unlink(missing_ok=True)
            time.sleep(30*(attempt + 1))
    raise RuntimeError(f'could not download {name}')


# ---------------------------------------------------------------------------------------------------- reduction

def cut(image, header, ref_header):
    """the science subarray of a reference image (the reference may itself be a subarray: its SUBSTRT keys)"""
    ny, nx = header['SUBSIZE2'], header['SUBSIZE1']
    if image.shape[-2:] == (ny, nx) and ref_header.get('SUBSTRT1', 1) == header['SUBSTRT1'] \
            and ref_header.get('SUBSTRT2', 1) == header['SUBSTRT2']:
        return image
    r0 = header['SUBSTRT2'] - ref_header.get('SUBSTRT2', 1)
    c0 = header['SUBSTRT1'] - ref_header.get('SUBSTRT1', 1)
    if r0 < 0 or c0 < 0 or r0 + ny > image.shape[-2] or c0 + nx > image.shape[-1]:
        raise ValueError(f'reference {image.shape} does not cover the subarray')
    return image[..., r0:r0 + ny, c0:c0 + nx]


def references(header):
    import crds
    hh = {k: v for k, v in dict(header).items() if isinstance(v, (str, int, float))}
    refs = crds.getreferences(hh, reftypes=['superbias', 'mask', 'saturation'], observatory='jwst')
    from astropy.io import fits
    out = {}
    for name, ext in (('superbias', 'SCI'), ('mask', 'DQ'), ('saturation', 'SCI')):
        with fits.open(refs[name]) as hd:
            out[name] = cut(np.asarray(hd[ext].data), header, hd[0].header)
    return out, {k: Path(v).name for k, v in refs.items()}


def reference_pixels(header):
    """(ny, nx) True on the detector's reference pixels (4 outermost rows and columns of the 2048 x 2048 array)"""
    r = header['SUBSTRT2'] - 1 + np.arange(header['SUBSIZE2'])
    c = header['SUBSTRT1'] - 1 + np.arange(header['SUBSIZE1'])
    return ((r < 4) | (r >= 2044))[:, None] | ((c < 4) | (c >= 2044))[None]


def grow(mask, n):
    out = mask.copy()
    for s in range(1, n + 1):
        out[s:] |= mask[:-s]
        out[:-s] |= mask[s:]
    m2 = out.copy()
    for s in range(1, n + 1):
        out[:, s:] |= m2[:, :-s]
        out[:, :-s] |= m2[:, s:]
    return out


def read_ints(sci, i0, i1, bzero):
    return np.asarray(sci.data[i0:i1], dtype=np.float32) + np.float32(bzero)


def weighted_median(parts, counts):
    if len(parts) == 1:
        return parts[0]
    order = np.argsort(np.stack(parts), axis=0)
    w = np.asarray(counts, dtype=float)[order]
    cw = np.cumsum(w, axis=0)
    pick = (cw >= 0.5*cw[-1]).argmax(axis=0)
    srt = np.take_along_axis(np.stack(parts), order, axis=0)
    return np.take_along_axis(srt, pick[None], axis=0)[0]


def reduce(paths, out, a, logfile=None):
    """one exposure and detector (its uncal segments, in order) -> the npz described in the module docstring"""
    from astropy.io import fits
    t0 = time.time()
    header = fits.getheader(paths[0])
    ref, refnames = references(header)
    SB = ref['superbias'].astype(np.float32)
    ny, nx, ng, NINT = header['SUBSIZE2'], header['SUBSIZE1'], header['NGROUPS'], header['NINTS']
    refpix = reference_pixels(header)
    bytes_int = ng*ny*nx*4
    chunk = max(a.min_chunk, int(a.mem_gb*1e9/4//bytes_int))
    # 1) the pixels kept: median last-group level over up to 200 integrations of the first segment
    with fits.open(paths[0], memmap=True, do_not_scale_image_data=True) as hd:
        sci = hd['SCI']
        bz = sci.header.get('BZERO', 0)
        n0 = sci.shape[0]
        idx = np.unique(np.linspace(0, n0 - 1, min(n0, 200)).astype(int))
        last = np.stack([np.asarray(sci.data[i, -1], dtype=np.float32) for i in idx]) + np.float32(bz)
    level = np.median(last, axis=0) - SB
    del last
    bright = (level > a.level) & ~refpix
    keep = grow(bright, a.grow) & ~refpix
    dark = ~grow(bright | (level > 0.1*a.level), max(a.grow, 3)) & ~refpix & ((ref['mask'] & 1) == 0)
    rows, cols = np.nonzero(keep)
    npix = rows.size
    if npix == 0:
        log(f'  {out.name}: no pixel above {a.level:.0f} DN; product holds the level image only', logfile)
    # 2) every integration: background, the kept pixels' raw ramps (median parts), clipped block means
    nb = min(a.blocks, NINT)
    edges = np.linspace(0, NINT, nb + 1).astype(int)
    blk = np.zeros((nb, ng, npix))
    nblk = np.zeros((nb, npix))
    nall = np.zeros(nb, int)
    bgblk = np.zeros((nb, ng, nx))
    tsum = np.zeros(nb)
    tcnt = np.zeros(nb)
    parts, counts, cur = [], [], []
    cur_n = 0
    cap = max(1, int(a.mem_gb*1e9/2//max(1, ng*npix*2)))   # integrations per median part (uint16)
    dark_any = dark.any(0)
    for p in paths:
        with fits.open(p, memmap=True, do_not_scale_image_data=True) as hd:
            sci = hd['SCI']
            bz = sci.header.get('BZERO', 0)
            h = hd[0].header
            first = h.get('INTSTART', 1) - 1
            n = sci.shape[0]
            mid = {}
            if 'INT_TIMES' in hd:
                it = hd['INT_TIMES'].data
                mid = dict(zip(np.asarray(it['integration_number']).astype(int) - 1,
                               np.asarray(it['int_mid_BJD_TDB'], float)))
            for i0 in range(0, n, chunk):
                i1 = min(n, i0 + chunk)
                X = read_ints(sci, i0, i1, bz)                                  # (c, ng, ny, nx) raw DN
                D = np.where(dark[None, None], X, np.float32(np.nan))
                fb = nanmedian(D.reshape(len(X), ng, -1), axis=2)               # (c, ng) all dark pixels
                with np.errstate(all='ignore'):
                    bg = nanmedian(D[..., dark_any], axis=2) if dark_any.any() else fb[..., None]
                del D
                full = np.repeat(fb[..., None], nx, axis=-1)                    # columns without dark pixels
                full[..., dark_any] = bg
                bg = full                                                       # (c, ng, nx)
                V = X[:, :, rows, cols]                                         # (c, ng, npix)
                del X
                cur.append(np.round(V).astype(np.uint16) if V.size else V)
                cur_n += len(V)
                if cur_n >= cap:
                    parts.append(np.median(np.concatenate(cur), axis=0).astype(np.float32))
                    counts.append(cur_n)
                    cur, cur_n = [], 0
                G = np.diff(V - bg[:, :, cols], axis=1, prepend=0)              # group differences, 1/f removed
                med = np.median(G, axis=0, keepdims=True)
                R = np.abs(G - med)
                sg = np.maximum(1.4826*np.median(R, axis=0, keepdims=True), 3.0)
                bad = (R > a.clip*sg).any(axis=1) if len(V) > 4 else np.zeros((len(V), npix), bool)
                del G, R, med
                gi = first + np.arange(i0, i1)                                  # global integration numbers
                b = np.clip(np.searchsorted(edges, gi, side='right') - 1, 0, nb - 1)
                w = (~bad).astype(float)
                for k in np.unique(b):
                    s = b == k
                    blk[k] += (V[s]*w[s][:, None]).sum(0)
                    nblk[k] += w[s].sum(0)
                    nall[k] += s.sum()
                    bgblk[k] += bg[s].sum(0)
                    tt = np.array([mid.get(int(g), np.nan) for g in gi[s]])
                    tsum[k] += np.nansum(tt)
                    tcnt[k] += np.isfinite(tt).sum()
                del V, bg
    if cur_n:
        parts.append(np.median(np.concatenate(cur), axis=0).astype(np.float32))
        counts.append(cur_n)
    median = weighted_median(parts, counts) if parts else np.zeros((ng, 0), np.float32)
    nints_read = int(nall.sum())
    if nints_read != NINT:
        log(f'  WARNING {out.name}: read {nints_read} of NINTS={NINT} integrations', logfile)
    hdr = {k: header.get(k) for k in KEYS}
    params = dict(version=VERSION, level=a.level, grow=a.grow, clip=a.clip, blocks=nb, median_parts=len(parts),
                  segments=[Path(p).name for p in paths], nints_read=nints_read,
                  reduced=time.strftime('%Y-%m-%dT%H:%M:%S'), units='raw DN (nothing subtracted)')
    part = out.with_suffix('.part.npz')
    np.savez_compressed(part, rows=rows.astype(np.int16), cols=cols.astype(np.int16), median=median.astype(np.float32),
                        blk=(blk/np.maximum(nblk, 1)[:, None]).astype(np.float32), nblk=nblk.astype(np.uint32),
                        nrej=(nall[:, None] - nblk).astype(np.uint32), bgblk=(bgblk/np.maximum(nall, 1)[:, None, None]
                                                                              ).astype(np.float32),
                        block_first_int=edges[:-1], block_mid_time=np.where(tcnt > 0, tsum/np.maximum(tcnt, 1), np.nan),
                        superbias=SB[rows, cols], saturation=ref['saturation'][rows, cols].astype(np.float32),
                        mask_dq=ref['mask'][rows, cols].astype(np.uint32), level_image=level.astype(np.float16),
                        dark_pixels=np.packbits(dark), header=json.dumps(hdr, default=str),
                        references=json.dumps(refnames), params=json.dumps(params))
    os.replace(part, out)
    log(f'  reduced {out.name}: {npix} pixels, ng {ng}, {nints_read} ints, {len(parts)} median part(s), '
        f'{out.stat().st_size/1e6:.1f} MB, {time.time() - t0:.0f} s', logfile)
    return out


# ---------------------------------------------------------------------------------------------------- git

def git(a, *args, check=True):
    r = subprocess.run(['git', '-C', str(a.repo), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f'git {" ".join(args)}: {r.stderr.strip()}')
    return r.stdout.strip()


def setup_repo(a):
    """a clone of the repository at <root>/repo on the data branch (created as an orphan branch if new)"""
    if (a.repo/'.git').exists():
        if git(a, 'rev-parse', '--abbrev-ref', 'HEAD') != a.branch:
            raise SystemExit(f'{a.repo} is not on branch {a.branch}')
        return
    has = subprocess.run(['git', 'ls-remote', '--heads', a.remote, a.branch], capture_output=True, text=True)
    if has.returncode:
        raise SystemExit(f'cannot reach {a.remote}: {has.stderr.strip()}')
    if has.stdout.strip():
        subprocess.run(['git', 'clone', '--single-branch', '--branch', a.branch, a.remote, str(a.repo)], check=True)
        return
    a.repo.mkdir(parents=True, exist_ok=True)                   # new branch: no need to fetch the code history
    git(a, 'init', '-q')
    git(a, 'remote', 'add', 'origin', a.remote)
    git(a, 'checkout', '-q', '--orphan', a.branch)
    (a.repo/'README.md').write_text(
        '# Archival JWST time-series median ramps\n\nProducts of `validation/archive_ramps/fetch_median_ramps.py` '
        '(main code branch): per exposure and detector, median and block-mean raw ramps of the bright pixels, with '
        'background, CRDS reference values and a level image. See that script\'s docstring for the format.\n')
    git(a, 'add', 'README.md')
    git(a, 'commit', '-q', '-m', 'Archival median ramps: data branch')


def commit(a, message):
    big = [f for f in a.products.rglob('*.npz') if f.stat().st_size > MB and '.part' not in f.name]
    for f in big:
        dest = a.root/'too_big'/a.mode
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), dest/f.name)
        log(f'  {f.name} is over {MB/1e6:.0f} MB: moved to {dest}, not pushed', a.logfile)
    git(a, 'add', '-A', 'ramps')
    if git(a, 'status', '--porcelain', 'ramps'):
        git(a, 'commit', '-q', '-m', message)
        return True
    return False


def push(a):
    r = subprocess.run(['git', '-C', str(a.repo), 'push', '-u', 'origin', a.branch], capture_output=True, text=True)
    log(f'  push: {"ok" if r.returncode == 0 else "FAILED " + r.stderr.strip()}', a.logfile)


# ---------------------------------------------------------------------------------------------------- run

def run(a):
    from astropy.table import Table
    if not a.catalogue.exists():
        catalogue(a)
    t = Table.read(a.catalogue)
    q = t[t['queue']]
    if a.max_exposures:
        q = q[:a.max_exposures]
    dets = MODES[a.mode]['detectors']
    folder = a.root/'uncal'/a.mode
    folder.mkdir(parents=True, exist_ok=True)
    todo = []
    for r in q:
        for d in dets:
            out = a.products/f'{r["label"]}_{d}.npz'
            if r[f'nseg_{d}'] > 0 and not out.exists():
                todo.append((r, d, out))
    log(f'{a.mode}: {len(todo)} exposure-detectors to reduce', a.logfile)
    pool = cf.ThreadPoolExecutor(max_workers=a.download_workers)
    lists = {}

    def submit(k):
        r, d, _ = todo[k]
        fs = str(r['fileSetName'])
        if fs not in lists:
            lists[fs] = uncal_products(fs, dets)
        return [pool.submit(download, n, s, folder, a.logfile, a.min_free_gb*1e9) for n, s in lists[fs].get(d, [])]

    futures = {}
    done_since_push = 0
    for k in range(len(todo)):
        for j in range(k, min(len(todo), k + a.prefetch + 1)):        # keep downloads ahead of the reduction
            if j not in futures:
                futures[j] = submit(j)
        r, d, out = todo[k]
        log(f'[{k + 1}/{len(todo)}] {r["label"]} {d} ng={r["ngroups"]} nints={r["nints"]} {r["subarray"]}',
            a.logfile)
        try:
            paths = [f.result() for f in futures.pop(k)]
            reduce(paths, out, a, a.logfile)
            if commit(a, f'{a.mode}: {out.stem}'):
                done_since_push += 1
        except Exception as e:                                         # noqa: BLE001
            log(f'  FAILED {r["label"]} {d}: {e!r}', a.logfile)
            with open(a.root/f'{a.mode}_failed.txt', 'a') as f:
                f.write(f'{r["fileSetName"]} {d} {e!r}\n')
            continue
        if a.delete_uncal:
            for p in paths:
                Path(p).unlink(missing_ok=True)
        if done_since_push >= a.push_every:
            push(a)
            done_since_push = 0
    pool.shutdown()
    commit(a, f'{a.mode}: final')
    push(a)
    log(f'{a.mode}: ALL DONE', a.logfile)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('catalogue', 'run', 'push'))
    p.add_argument('--mode', required=True, choices=sorted(MODES))
    p.add_argument('--root', type=Path, default=Path('/astro/planet/nespinoza/nonlinearity'))
    p.add_argument('--remote', default=REMOTE)
    p.add_argument('--branch', default='nonlinearity-ramps')
    p.add_argument('--no-git', action='store_true', help='write products under <root>/products, no git')
    p.add_argument('--min-groups', type=int, default=3)
    p.add_argument('--level', type=float, default=5e3, help='last-group level (DN above bias) of a kept pixel')
    p.add_argument('--grow', type=int, default=3, help='kept pixels grown by this many rows and columns')
    p.add_argument('--clip', type=float, default=6.0)
    p.add_argument('--blocks', type=int, default=4, help='block-mean ramps per exposure')
    p.add_argument('--mem-gb', type=float, default=4.0, help='memory per chunk of integrations')
    p.add_argument('--min-chunk', type=int, default=16)
    p.add_argument('--download-workers', type=int, default=3)
    p.add_argument('--prefetch', type=int, default=2, help='exposures downloaded ahead of the reduction')
    p.add_argument('--min-free-gb', type=float, default=20.0)
    p.add_argument('--delete-uncal', action='store_true')
    p.add_argument('--push-every', type=int, default=5)
    p.add_argument('--max-exposures', type=int, default=0)
    a = p.parse_args(argv)
    a.root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CRDS_PATH', str(a.root/'crds_cache'))
    os.environ.setdefault('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
    a.logfile = a.root/f'{a.mode}.log'
    a.repo = a.root/'repo'
    if a.no_git:
        a.products = a.root/'products'/'ramps'/a.mode
        a.catalogue = a.root/'products'/f'catalogue_{a.mode}.ecsv'
    else:
        setup_repo(a)
        a.products = a.repo/'ramps'/a.mode
        a.catalogue = a.repo/f'catalogue_{a.mode}.ecsv'
    a.products.mkdir(parents=True, exist_ok=True)
    if a.no_git:
        global commit, push                                            # noqa: PLW0603
        commit, push = (lambda a, m: True), (lambda a: None)
    if a.step == 'catalogue':
        catalogue(a)
        if not a.no_git:
            git(a, 'add', a.catalogue.name)
            if git(a, 'status', '--porcelain', a.catalogue.name):
                git(a, 'commit', '-q', '-m', f'{a.mode}: catalogue')
            push(a)
    elif a.step == 'run':
        run(a)
    else:
        commit(a, f'{a.mode}: products')
        push(a)


if __name__ == '__main__':
    sys.exit(main())
