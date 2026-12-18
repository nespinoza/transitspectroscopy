"""Per-pixel flags + grow 5x3 as a pipeline step, against the current step (box flags), on real transit spectra.

Intuition. Above the calibration limit (50 kDN) a pixel can no longer be calibrated, so its later group differences
have to go. The current step drops them for the whole 3-column box: every pixel of the box stops where the box's first
pixel is flagged. That is safe (the charge a full pixel pushes into its neighbours stays inside the box), but it throws
away good charge in every other pixel of the box. The new step drops only the flagged pixel and the pixels within 2 rows
and 1 column of it (where its spill lands), from the group difference in which it is flagged; every other pixel keeps
all of its group differences. Flags are set once per exposure from the median ramp, so the mask cannot change with the
transit (flags set per block let it change, and failed the transit test).

Everything else is shared by the two pipelines, so a difference between their spectra comes from the flag step alone:
  - block ramps of 20 integrations (prism_fetch_full.py: superbias, background rows, outlier rejection);
  - bad pixels (TB.bad_mask on the median ramp, and pixel_screen.py) replaced by the median of their row neighbours;
    since 2026-12-16 including the hot pixels of the HOT columns (row 9 col 257, row 21 col 130, row 23 col 256:
    700-1250 DN/group of dark current, ~15x the neighbours' time noise), which used to be exempt while the whole
    columns 124-131 and 256-258 were skipped; the rest of those columns is normal, so they are binned like any other;
    and lit pixels whose zero group is not light (zero_guard; TRAPPIST-1 row 14 col 125)
  - recorded levels X (raw - superbias - background rows; flow_law.LEVELS); response curve and charge flows of the
    best star-trained model (M2, levels clipped at the limit), computed for every block from its own levels. Which
    group differences are valid for the flows' light is fixed once from the median ramp, like the flags (2026-12-13:
    set per block, WASP-39's pixels at the ceiling switched the light of a 13x3 region on and off; spill_law2.redistribution);
  - each pixel's rate is the mean of its unflagged corrected group differences; rows 4-27 summed per column;
  - spectral bins are the 3-column boxes of the transit tests (TB.box_cols), over every lit column (skip_hot=False).

Stages (from validation/, PYTHONPATH=prism_multi):
  python prism_multi/flag_pipeline.py extract <visit>     per-block column fluxes of both pipelines
Products: runs/prism_multi/pipeline/<visit>/
"""
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import flow_law as FL
import prism_colsum_lc as C
import spill_flag_test as SF
import spill_law2 as S2
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/pipeline')
RN, GAIN = 7.0, 1.0                     # read noise (DN) per read and e/DN, as in joint_depletion.py
SCHEMES = ('box', 'grow')
LABEL = {'box': 'current step: box flags', 'grow': 'new step: per-pixel flags + grow 5x3'}


def block_files(v):
    return SF.block_files(v)


def wavelengths(v, cols):
    """wavelength of each column: the WASP-39 b solution, shifted for TRAPPIST-1 visits (prism_trappist.py shifts)"""
    wl = C.wavelengths(np.arange(512))
    sh = 0.0
    f = Path('runs/prism_multi/trappist/shifts.json')
    if v.startswith('trappist1') and f.exists():
        prog, obs = re.search(r'_(\d+)o(\d{3})', v).groups()
        key = next((k for k in json.load(open(f)) if k.startswith(f'{int(prog):05d}{obs}001')), None)
        sh = json.load(open(f))[key] if key else 0.0
    ok = np.isfinite(wl)
    return np.where(ok, np.interp(np.arange(512) - sh, np.arange(512)[ok], wl[ok]), np.nan)[cols], sh


def masks(Xmed):
    """flagged group differences (K, 24, 512) of the two schemes, set once from the median ramp, and the boxes"""
    fl = SF.flags_b(Xmed[None])[0]
    K = fl.shape[0]
    lit = np.where((Xmed[1] - Xmed[0]).sum(0) > 300)[0]
    bc = TB.box_cols(max(lit.min(), 16), min(lit.max(), 500), skip_hot=False)
    nk = (~fl).sum(0)                                              # unflagged group differences per pixel
    nbox = nk[:, bc].min((0, 2))                                    # the box stops at its first flagged pixel
    flb = fl.copy()
    flb[:, :, bc.ravel()] = np.arange(K)[:, None, None] >= np.repeat(nbox, 3)[None, None, :]
    flg = SF.grow(fl, 2)                                            # +-2 rows x +-1 column, from the same group
    return dict(box=flb, grow=flg), fl, bc


def rates(dY, flag):
    """(nb, R, C) mean of the unflagged group differences; a pixel flagged from the first keeps the first"""
    keep = ~flag
    keep[0] |= ~keep.any(0)
    return (dY*keep[None]).sum(1)/keep.sum(0)[None]


def rate_var(Xm, flag):
    """variance (DN^2) of one integration's rate per pixel: a two-point slope over the n kept group differences"""
    keep = ~flag
    keep[0] |= ~keep.any(0)
    n = keep.sum(0)
    rate = np.diff(Xm, axis=0)[0].clip(0)
    return (2*RN**2 + rate*n/GAIN)/n**2


# interpixel capacitance (IPC): fraction of a pixel's charge seen in its neighbour above, below, left, right; measured
# 2026-12-16 around 8 isolated hot pixels in WASP-39's median ramp (excess over the local level, % of the hot pixel's
# rate): up 0.41-0.71, down 0.47-0.64, left 0.59-1.10, right 0.52-0.67, diagonal 0.01-0.06; medians below
IPC = {(-1, 0): 0.0051, (1, 0): 0.0053, (0, -1): 0.0064, (0, 1): 0.0056}
HOT_EXCESS = 100.0      # DN per group above the row-neighbour estimate: a hot pixel whose IPC is removed


def ipc_ramp(Xraw, Xfix, bad):
    """(ng, R, C) the charge hot pixels couple into their four neighbours, per read: IPC x the hot pixel's excess over
    its row-neighbour estimate, from the median ramp (dark current is static: 0.55 % of a hot pixel's ~15 DN block
    noise is 0.08 DN). Subtracted from the median ramp and from every block. Bad neighbours are left alone."""
    K = Xraw.shape[0] - 1
    E = Xraw - Xfix
    ex, lit = (E[K] - E[0])/K, (Xfix[K] - Xfix[0])/K
    hot = bad & (ex > HOT_EXCESS) & (ex > 2*np.abs(lit))          # dark-dominated; lit bad pixels' excess may not be charge
    D = np.zeros_like(Xraw)
    R, C = hot.shape
    for r, c in zip(*np.where(hot)):
        for (dr, dc), al in IPC.items():
            rr, cc = r + dr, c + dc
            if 0 <= rr < R and 0 <= cc < C and not bad[rr, cc]:
                D[:, rr, cc] += al*E[:, r, c]
    return D, hot


def extract(v, savedy=None):
    """savedy='lo:hi': also keep the corrected group differences of those columns (window studies)"""
    files = block_files(v)
    dsl = slice(*map(int, savedy.split(':'))) if savedy else None
    DY = []
    vf = {v: files}
    # bad pixels from the median ramp BEFORE any repair (2026-12-16: FL.levels already replaces them in the median
    # ramp, so TB.bad_mask on its output found none, and the blocks kept every hot pixel outside the DQ flags, e.g.
    # row 6 col 339 at 5900 DN/group, halving that column's transit); the same mask then repairs median and blocks
    Rmed, nint = FL.median_ramp(files)
    Xraw = FL.level_of(Rmed)
    bad = TB.bad_mask(Xraw, exempt_hot=False) | FL.dq_bad(files)
    Xmed = TB.fix(Xraw, bad[None])
    ipc, hot = ipc_ramp(Xraw, Xmed, bad)                            # hot pixels' charge in their neighbours (IPC)
    Xmed = Xmed - ipc
    del Rmed, Xraw
    # a lit pixel whose zero group is not light (read_weight_calib.zero_guard) has levels that are not its charge, so
    # the response curve cannot be read at them: a bad pixel (TRAPPIST-1 row 14 col 125: zero group ~20 kDN high,
    # column transit 15 % shallow, 2026-12-16)
    import read_weight_calib as RW
    import zero_group_model as ZG
    lit_guard = RW.zero_guard(Xmed, ZG.zero_ratio(Xmed)) & (Xmed[1] - Xmed[0] > 300)
    bad |= lit_guard
    Xmed = TB.fix(Xmed, lit_guard[None])
    M, fl, bc = masks(Xmed)
    okm = S2.valid_groups(Xmed.astype(float))                       # flow validity fixed once, like the flags
    K = fl.shape[0]
    out = OUT/v
    out.mkdir(parents=True, exist_ok=True)
    flux = {s: [] for s in SCHEMES}
    flux['curve only, box'] = []
    flux['grow 7x3'] = []                                            # diagnostic: +-3 rows
    m7 = SF.grow(fl, 3)
    T, ycen, xsh, nrej = [], [], [], []
    core = np.zeros(512, bool)
    core[150:400] = True
    prof_ref = np.diff(Xmed, axis=0)[0].sum(0)
    dprof = np.gradient(prof_ref)
    t0 = time.time()
    nb_done = 0
    for i, f in enumerate(files):
        z = np.load(f)
        R = (z['blk'] - z['bgblk'][:, :, None])[:, :, FL.RW]
        X = (TB.fix(FL.level_of(R, 1), bad[None, None]) - ipc[None]).astype(np.float32)
        del R
        T.append(z['mid_time'])
        nrej.append(z['nrej'][:, FL.RW].sum((1, 2)))
        dY0 = np.diff(SF.resp(SF.TH_M2, X), axis=1).astype(np.float32)
        g0 = dY0[:, 0]                                              # trace position per block from group difference 1
        rows = np.arange(len(FL.RW))[None, :, None]
        ycen.append(((g0*rows)[..., core].sum((1, 2)))/g0[..., core].sum((1, 2)))
        p = g0.sum(1)
        xsh.append(((p - prof_ref)[:, 140:480]*dprof[140:480]).sum(1)/(dprof[140:480]**2).sum())
        flux['curve only, box'].append(rates(dY0, M['box']).sum(1))
        for b in range(len(X)):                                    # charge flows of every block, from its own levels
            dY0[b] -= S2.redistribution(X[b].astype(float), okm).astype(np.float32)
        for s in SCHEMES:
            flux[s].append(rates(dY0, M[s]).sum(1))
        flux['grow 7x3'].append(rates(dY0, m7).sum(1))
        if dsl is not None:
            DY.append(dY0[..., dsl].copy())
        nb_done += len(X)
        print(f'  {v} segment {i + 1}/{len(files)}: {nb_done} blocks, {time.time() - t0:.0f} s', flush=True)
        del X, dY0
    t = np.concatenate(T)
    wl, sh = wavelengths(v, np.arange(512))
    var = {s: rate_var(Xmed, M[s]).sum(0)/int(z['block']) for s in SCHEMES}   # per column, one block
    h = json.loads(str(z['header']))
    np.savez(out/'extract.npz', t=t, ycen=np.concatenate(ycen), xshift=np.concatenate(xsh), nrej=np.concatenate(nrej),
             wl=wl, wl_shift=sh, bc=bc, Xmed=Xmed, fl=fl, mask_box=M['box'], mask_grow=M['grow'], bad=bad,
             ipc=ipc.astype(np.float32), hot=hot,
             header=json.dumps(h), **{f'flux|{s}': np.concatenate(x) for s, x in flux.items()},
             **{f'var|{s}': x for s, x in var.items()})
    if dsl is not None:
        np.savez(out/'extract_dy.npz', dY=np.concatenate(DY), cols=np.arange(512)[dsl], t=t, fl=fl, bc=bc, Xmed=Xmed)
    nfl = fl.any(0)
    aff = [j for j, c in enumerate(bc) if (M['box'][:, :, c] != M['grow'][:, :, c]).any()]
    print(f'{v}: {len(t)} blocks, {nfl.sum()} flagged pixels (median ramp), {len(bc)} boxes, {len(aff)} boxes whose '
          f'mask differs between the schemes: columns {bc[aff][:, 0].tolist() if aff else []}', flush=True)


if __name__ == '__main__':
    stage, visit = sys.argv[1], sys.argv[2]
    {'extract': extract}[stage](visit, *sys.argv[3:])
