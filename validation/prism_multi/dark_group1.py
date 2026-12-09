"""Group 1 in the SUB512 darks: is the superbias right, and does the bias level change with time?

The darks are treated exactly like the science ramps (prism_reduce_ramps.py): raw minus the CRDS superbias,
minus the median of the background rows (0-4, 27-31) per integration, group and column. The quantity that
enters the science transit estimator is then the trace column sum (rows 11-19) of group 1,
    S1(int, col) = sum_{rows 11-19} [X1 - SB] - 9 median_{bg rows} [X1 - SB],
and for comparison the same sum for group 2's gain, S2 = (X2 - X1) summed the same way (no bias in it).
For each dark:
- static: mean over integrations of S1, averaged over columns (the column-level offset b the science sees;
  science found +24..+31 DN on superbias 0299 visits, -1 on o104, -16 on o013 with 0546), per superbias file;
- time: the part of S1 common to all columns, integration by integration. Its scatter is split into a common
  signal and independent noise by the covariance of the even-column and odd-column averages;
- within an exposure, S1 against integration number, and the first integration apart.
Across darks: the static offset against date, and the change between darks taken hours apart.
  python prism_multi/dark_group1.py            (from validation/; reads runs/prism_multi/darks/ints_*.npz)
Output: runs/prism_multi/darks/dark_group1.txt, prism_multi/doc/pixel/dark_group1.png
"""

import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

D = Path('runs/prism_multi/darks')
DOC = Path('prism_multi/doc/pixel')
SBDIR = Path(os.environ.get('CRDS_PATH', str(Path.home()/'crds_cache')))/'references/jwst/nirspec'
SBS = ['0299', '0476', '0546']   # the SUB512 NRS1 ones (0476: 2024-05/06 darks, 0546: 2025-10/12 darks)
TR, BG = np.r_[11:20], np.r_[0:5, 27:32]
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def superbias(name, substrt):
    a = fits.getdata(SBDIR/f'jwst_nirspec_superbias_{name}.fits', 'SCI').astype(np.float32)
    if a.shape != (32, 512):
        c0, r0 = substrt[0] - 1, substrt[1] - 1
        a = a[r0:r0 + 32, c0:c0 + 512]
    return a


def colsum(A):
    """Trace column sum minus 9 x background-row median, per column; A (..., 32, 512)."""
    return A[..., TR, :].sum(-2) - len(TR)*np.median(A[..., BG, :], axis=-2)


SB = {}
rec = []
for f in sorted(glob.glob(str(D/'ints_*.npz'))):
    z = np.load(f)
    raw = z['raw'].astype(np.float32)                    # (nint, 6, 32, 512)
    nint = raw.shape[0]
    sub = tuple(int(v) for v in z['substrt'])
    if sub not in SB:
        SB[sub] = {n: superbias(n, sub) for n in SBS}
    used = str(z['superbias']).split('_')[-1].split('.')[0]
    X1 = raw[:, 0] - SB[sub][used]
    S1 = colsum(X1)                                      # (nint, 512)
    S2 = colsum(raw[:, 1] - raw[:, 0])
    # drop the first integration from statistics (no reset history) when there are more
    k = slice(1, None) if nint > 2 else slice(None)
    static = {n: float(np.median(colsum(raw[k, 0] - SB[sub][n]).mean(0))) for n in SBS}
    c1 = S1.mean(1) - np.median(S1[k].mean(1))           # common part per integration
    ce, co = S1[:, 0::2].mean(1), S1[:, 1::2].mean(1)
    sig_common = np.sqrt(max(np.cov(ce[k], co[k])[0, 1], 0)) if nint > 3 else np.nan
    ce2, co2 = S2[:, 0::2].mean(1), S2[:, 1::2].mean(1)
    sig_common2 = np.sqrt(max(np.cov(ce2[k], co2[k])[0, 1], 0)) if nint > 3 else np.nan
    # odd-even row difference of group 1 (pattern seen in science), per integration
    oe = np.median(X1[:, 1::2] - X1[:, 0::2], axis=(1, 2))
    rec.append(dict(fs=Path(f).stem[5:], date=str(z['date']), t=float(z['expstart']), nint=nint,
                    ng=int(z['ngroups']), used=used, static=static, S1m=S1[k].mean(0), first=float(c1[0]),
                    sc=sig_common, sc2=sig_common2, sdi=float(np.std(S1[k].mean(1))), c1=c1,
                    oe=oe, rowmed=z['rowmed']))

log('Group 1 of the SUB512 darks, reduced as the science (superbias, background-row median per column);')
log('S1 = trace column sum (rows 11-19) of group 1 minus 9 x background median, DN per column, mean over columns.')
log('static: by superbias file; [used] is CRDS\'s choice.  int-to-int: rms of the column-common part (all,'
    ' and the signal part from even/odd-column covariance), and the same signal part for group 2\'s gain.\n')
hdr = 'file-set                    date        nint ng  ' + ' '.join(f'  sb{n}' for n in SBS) + \
      '   used | rms_all common common(G2) first-int  odd-even'
log(hdr)
for r in rec:
    log(f"{r['fs']:27s} {r['date']}  {r['nint']:3d} {r['ng']:3d} " +
        ' '.join(f"{r['static'][n]:+6.1f}" + ('*' if n == r['used'] else ' ') for n in SBS) +
        f"  {r['used']} | {r['sdi']:6.1f} {r['sc']:6.1f} {r['sc2']:6.1f}    {r['first']:+6.1f}  "
        f"{np.median(r['oe']):+5.1f}")

# dark-to-dark changes of the static offset (CRDS superbias), as a function of the time between darks
t = np.array([r['t'] for r in rec])
s = np.array([r['static'][r['used']] for r in rec])
o = np.argsort(t)
t, s = t[o], s[o]
dt = np.abs(t[:, None] - t[None])*24
ds = np.abs(s[:, None] - s[None])
log('\nChange of the static S1 between two darks, by separation (median |difference|, DN per column; '
    'each dark has noise ~ rms_all/sqrt(nint)):')
for lo, hi in [(0, 3), (3, 12), (12, 72), (72, 24*30), (24*30, 24*400), (24*400, 1e6)]:
    m = (dt > lo) & (dt <= hi)
    m = np.triu(m, 1)
    if m.sum():
        log(f'  {lo:6.0f}-{hi:<6.0f} h: n {m.sum():4d}, median |dS1| {np.median(ds[m]):5.1f}, max {ds[m].max():5.1f}')

# figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
dates = np.array([np.datetime64(r['date']) for r in rec])
for n, c in zip(SBS, ['C0', 'C1', 'C2']):
    ax[0].plot(dates, [r['static'][n] for r in rec], 'o', ms=4, c=c, label=f'superbias {n}')
ax[0].plot(dates, [r['static'][r['used']] for r in rec], 'kx', ms=6, label='CRDS choice')
for y, lab in [(27.5, '1331/WASP-39 (0299)'), (-16, 'o013 (0546)')]:
    ax[0].axhline(y, c='0.6', ls=':', lw=0.8)
    ax[0].text(dates.min(), y + 1, f'science: {lab}', fontsize=7, color='0.4')
ax[0].set_ylabel('group-1 trace column offset S1 (DN per column)')
ax[0].set_title('static offset of group 1, by superbias', fontsize=10)
ax[0].legend(fontsize=7)
for r in rec:
    if r['nint'] > 50:
        ax[1].plot(np.arange(r['nint']), r['c1'], '.-', lw=0.6, ms=3, label=f"{r['fs'][:13]} ({r['date']})")
ax[1].set_xlabel('integration')
ax[1].set_ylabel('S1 common to all columns minus median (DN per column)')
ax[1].set_title('group 1 integration by integration', fontsize=10)
ax[1].legend(fontsize=7)
r0 = max(rec, key=lambda r: r['nint'])
rm = r0['rowmed'][1:] - r0['rowmed'][1:, :1]
prof = np.median(rm, 0)                                  # (groups, 32): X_g - X_1 per row
for g in [1, 2, 4, 9, 19, 29]:
    if g < prof.shape[0]:
        ax[2].plot(np.arange(32), prof[g], label=f'group {g + 1} - group 1')
ax[2].set_xlabel('row')
ax[2].set_ylabel('median over columns (DN)')
ax[2].set_title(f"after reset: X_g - X_1 per row ({r0['fs'][:13]})", fontsize=10)
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(DOC/'dark_group1.png', dpi=130)
(D/'dark_group1.txt').write_text('\n'.join(lines) + '\n')
