"""Is the column-to-column part of the leftover a detector-pixel property? (pixel_signature.py maps, high-passed)

pixel_signature.npz holds, per visit, d_p (the current best model's residual projected on a per-pixel response
deviation d u, from that visit alone) and its light F. Here every map is high-passed along its row:
d_hf = d - running median over the +-3 neighbouring columns (same row), which removes whatever changes smoothly with
column (the light profile, the trace position). The TRAPPIST-1 median high-pass map (all TRAPPIST-1 visits except
1331 o001) is then correlated with each other visit's, in the detector frame and in the trace frame (shifted by the
trace offset), over pixels with light > LO DN/group in both. Same for the smooth part (the running median itself).
  python prism_multi/pixel_signature_hf.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_signature_hf.txt
"""
from pathlib import Path

import numpy as np

z = np.load('runs/prism_multi/diff/pixel_signature.npz')
W = 3
VIS = [k[2:] for k in z.files if k.startswith('d|')]
CEN = {'toi4010': 13.76, 'toi4010b': 14.08, 'toi4010c': 13.23, 'wasp19b': 16.21, 'wasp103': 16.81,
       'wasp103_05022o001e04103': 16.81, 'wasp103_05022o001e04104': 16.81}


def split(d, F, lo):
    D = np.where(F > lo, d, np.nan)
    st = np.stack([np.roll(D, s, axis=1) for s in range(-W, W + 1) if s != 0])
    with np.errstate(all='ignore'):
        m = np.nanmedian(st, 0)
        n = np.isfinite(st).sum(0)
    m[n < 3] = np.nan
    return D - m, m


def corr(a, b):
    k = np.isfinite(a) & np.isfinite(b)
    return (np.corrcoef(a[k], b[k])[0, 1], int(k.sum())) if k.sum() >= 30 else (np.nan, int(k.sum()))


def shift(a, s):
    out = np.full_like(a, np.nan)
    if s > 0:
        out[s:] = a[:-s]
    elif s < 0:
        out[:s] = a[-s:]
    else:
        out[:] = a
    return out


lines = []
for lo in (3000, 1000):
    T1 = [v for v in VIS if v.startswith('trappist1') and v != 'trappist1_1331o001']
    hf = {v: split(z[f'd|{v}'], z[f'F|{v}'], lo) for v in VIS}
    with np.errstate(all='ignore'):
        Hm = np.nanmedian(np.stack([hf[v][0] for v in T1]), 0)
        Sm = np.nanmedian(np.stack([hf[v][1] for v in T1]), 0)
    lines.append(f'\n== light > {lo} DN/group in both; TRAPPIST-1 median of {len(T1)} visits (without 1331 o001)')
    lines.append(f'  {"visit":28s} {"pixel part: detector":>22s} {"trace":>16s}   {"smooth part: detector":>22s} {"trace":>16s}')
    for v in ['trappist1_1331o001', 'wasp39', 'wasp19a', 'wasp6', 'hats72', 'teegarden'] + list(CEN):
        s = int(np.round(CEN.get(v, 14.8) - 14.8))
        a, b = corr(hf[v][0], Hm)
        c, d = corr(shift(hf[v][0], -s), Hm)
        e, f = corr(hf[v][1], Sm)
        g, h = corr(shift(hf[v][1], -s), Sm)
        lines.append(f'  {v:28s} {a:+.3f} ({b:4d} px)     {c:+.3f} ({d:4d})   {e:+.3f} ({f:4d} px)       {g:+.3f} ({h:4d})'
                     + ('' if s else '   (same position)'))
txt = '\n'.join(lines)
print(txt)
Path('runs/prism_multi/diff/pixel_signature_hf.txt').write_text(txt + '\n')
