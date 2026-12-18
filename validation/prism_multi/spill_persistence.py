"""Does the charge a box loses once its pixels are full come back after the reset? A persistence test.

Picture. Once a pixel is full, the 3-column box keeps only about 80 % of the light that falls on it: the rest is
recorded nowhere. Two ways it could vanish:
  trapped   the full pixel's depletion region has collapsed, and traps in the volume it no longer depletes capture
            free charge (the mechanism of HgCdTe persistence). Trapped charge is released after the reset, so it
            reappears as extra charge in the next integration, in the full pixel and its neighbours.
  gone      the charge recombines (the full diode is at zero bias, its forward current balances the photocurrent),
            or it is stored in the pixel and flushed by the reset. Nothing comes back.
Trapping leaves two marks that we can look for:
  - The FIRST integration of an exposure follows no saturated one, so it lacks the released charge: its early group
    differences in the sources (and maybe their neighbours) are lower than in later integrations.
  - If the traps are slow (release over many integrations), they start empty. Early in the exposure, the clamped
    groups lose more, and the loss shrinks as the traps fill.
For scale: each full pixel loses 6-15 kDN per integration in TRAPPIST-1. If even 10 % came back, the next
integration's early groups would carry about 1 kDN extra, a few % of their light.
Data: single integrations of the first segment (prism_fetch_pix.py). Reference: the median of integrations REF.
Pixel classes come from the reference median ramp:
  sources        reach the limit
  row +-1        neighbours of a source
  lit controls   peak < 30 kDN, light > 2 kDN per group, more than 2 rows or 1 column from any source
  dark           < 200 DN per group, same distance
Boxes: 3-column tiles inside the fetched columns (11 rows). Loss per group difference = box light per group before the
box's first flag minus the box sum (curve-corrected), as a fraction of the box light.
  PRISM_ARCHIVE=1 python prism_multi/spill_persistence.py <visit> [...]   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/spill_persistence.txt
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

import flow_law as FL
import spill_flag_test as SF
import transit_test_bestmodel as TB

OUT = Path('runs/prism_multi/diff')
REF = (200, 1200)
BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 200), (201, 400),
        (401, 800), (801, 1200)]
lines = []
RET = []


def log(s=''):
    print(s, flush=True)
    lines.append(s)


def load_seg1(v):
    f = sorted(glob.glob(f'runs/prism_multi/pix/pix_{v}-seg*.npz'))[0]
    z = np.load(f)
    h = json.loads(str(z['header']))
    R = z['raw'].astype(np.float32) - z['superbias'][None, None] - z['bg'][:, :, None, :]
    return R, z['rows'], z['cols'], z['int_num'], h, z['bg']


def main():
    vf = FL.visit_files()
    for v in sys.argv[1:]:
        R, rows, cols, num, h, bg = load_seg1(v)
        Xm, _ = FL.levels(v, vf)
        bad = TB.bad_mask(Xm)[rows - FL.RW[0]][:, cols]
        Rn = np.median(np.stack([np.roll(R, s_, axis=-1) for s_ in (-2, -1, 1, 2)]), axis=0)
        R = np.where(bad[None, None], Rn, R)
        del Rn
        X = R - R[:, :1] + (R[:, 1:2] - R[:, :1])
        d = np.diff(R, axis=1)                                            # (n, K, nr, nc) group differences, DN
        n, K = d.shape[:2]
        ref = (num >= REF[0]) & (num <= REF[1])
        Xr = np.median(X[ref], 0)
        dr = np.diff(Xr, axis=0)
        fl = SF.flags_b(Xr[None])[0]                                      # (K, nr, nc)
        src = fl.any(0)
        kf = np.where(src, np.argmax(fl, 0), K)                           # first flagged group difference
        near = SF.grow(src[None, None], 2)[0, 0]
        edge = np.zeros_like(src)
        edge[:, :2] = edge[:, -2:] = True
        nbr = (SF.SM.sh(src, 1, 0) | SF.SM.sh(src, -1, 0)) & ~src & ~edge
        lit = ~near & ~edge & (Xr[-1] < 30e3) & (dr[0] > 2000)
        dark = ~near & ~edge & (dr[0] < 200)
        pre = np.arange(K)[:, None, None] < kf[None]                       # source groups before its flag
        log(f'{v}: {n} integrations in segment 1 ({h["NGROUPS"]} groups, {h["TGROUP"]:.3f} s), reference '
            f'{REF[0]}-{REF[1]}; sources {src.sum()}, row +-1 {nbr.sum()}, lit controls {lit.sum()}, dark {dark.sum()}')
        # per-integration sums (DN) of each class
        S = {'sources, before their flag': (d*(pre & src)).sum((2, 3)).sum(1),
             'sources, first group difference': (d[:, 0]*src).sum((1, 2)),
             'row +-1 neighbours, all groups': (d*nbr).sum((2, 3)).sum(1),
             'row +-1 neighbours, first group difference': (d[:, 0]*nbr).sum((1, 2)),
             'lit controls, all groups': (d*lit).sum((2, 3)).sum(1),
             'lit controls, first group difference': (d[:, 0]*lit).sum((1, 2)),
             'dark, all groups': (d*dark).sum((2, 3)).sum(1)}
        npx = {'sources': src.sum(), 'row': nbr.sum(), 'lit': lit.sum(), 'dark': dark.sum()}
        log('  change against the reference integrations: relative (and DN per pixel)')
        log('  ' + ' '*44 + ''.join(f'{f"{a}" if a == b else f"{a}-{b}":>17s}' for a, b in BINS))
        for name, y in S.items():
            yr = np.median(y[ref])
            npix = npx[name.split()[0].rstrip(',')]
            cells = []
            for a, b in BINS:
                m = (num >= a) & (num <= b)
                dy = y[m].mean() - yr
                cells.append(f'{dy/abs(yr)*100:+6.2f}% ({dy/npix:+5.0f})')
            log(f'  {name:44s}' + ''.join(f'{c:>17s}' for c in cells))
        # box loss over the exposure start
        dQ = np.diff(SF.resp(SF.TH_M2, X), axis=1)
        del X
        tiles = [np.arange(c0, c0 + 3) for c0 in range(2, len(cols) - 4, 3)]
        Ls, Lc = [], []
        Es, Ds, Ec = [], [], []                                           # early charge, lost charge (DN), control early
        for t_ in tiles:
            B = dQ[:, :, :, t_].sum((2, 3))                               # (n, K)
            f_ = fl[:, :, t_]
            if f_.any():
                k0 = int(np.argmax(f_.any((1, 2))))
                if k0 < 1 or k0 >= K:
                    continue
                Lp = B[:, :k0].mean(1)
                Ls.append(((Lp[:, None] - B[:, k0:]).mean(1)/Lp))
                Es.append(B[:, :k0].sum(1))
                Ds.append((Lp[:, None] - B[:, k0:]).sum(1))
            elif dr[0][:, t_].sum() > 5e3 and K > 2:
                Lp = B[:, :2].mean(1)
                Lc.append(((Lp[:, None] - B[:, 2:]).mean(1)/Lp))
                Ec.append(B[:, :2].sum(1))
        for lab, L in (('saturating boxes: loss per flagged group / box light', Ls),
                       ('unsaturated boxes: same for groups 3+ (control)', Lc)):
            if not L:
                continue
            L = np.array(L)                                               # (nbox, n)
            lr = np.median(L[:, ref], 1)
            cells = []
            for a, b in BINS:
                m = (num >= a) & (num <= b)
                cells.append(f'{np.mean(L[:, m].mean(1) - lr)*100:+6.2f}% pts')
            log(f'  {lab} ({len(L)} boxes, reference {np.mean(lr)*100:.1f}%)')
            log('  ' + ' '*44 + ''.join(f'{c:>17s}' for c in cells))
        # does the lost charge land in the background rows (0-4, 27-31), whose median is subtracted from every row of
        # the column? An excess eps per group there takes 24 eps per column out of the box.
        dbg = np.median(np.diff(bg[ref], axis=1), 0)                      # (K, nc) DN per group
        exc_s, exc_c, lost_g = [], [], []
        for t_ in tiles:
            f_ = fl[:, :, t_]
            if f_.any():
                k0 = int(np.argmax(f_.any((1, 2))))
                if 1 <= k0 < K:
                    exc_s.append(dbg[k0:, t_].mean() - dbg[:k0, t_].mean())
                    B = np.median(dQ[ref][:, :, :, t_].sum((2, 3)), 0)
                    lost_g.append(B[:k0].mean() - B[k0:].mean())
            elif dr[0][:, t_].sum() > 5e3 and K > 2:
                exc_c.append(dbg[2:, t_].mean() - dbg[:2, t_].mean())
        if exc_s:
            log(f'  background rows: group differences after the box flag minus before, saturating columns '
                f'{np.mean(exc_s):+.2f} DN (control columns, groups 3+ minus 1-2: {np.mean(exc_c):+.2f} DN); '
                f'removed from the box by the subtraction: {72*np.mean(exc_s)/np.mean(lost_g)*100:+.1f}% of the lost '
                f'charge per flagged group ({np.mean(lost_g)/1e3:.1f} kDN)')
        # how much of the lost charge comes back: the saturating boxes' charge before their first flag, in the first
        # integrations against the reference, minus the same relative change of unsaturated boxes (generic first-
        # integration effects), as a fraction of the charge the saturating boxes lose per integration
        if Es and Ec:
            Es, Ds, Ec = np.sum(Es, 0), np.sum(Ds, 0), np.sum(Ec, 0)
            esr, dsr, ecr = np.median(Es[ref]), np.median(Ds[ref]), np.median(Ec[ref])
            ses = 1.4826*np.median(np.abs(Es[ref] - esr))
            sec = 1.4826*np.median(np.abs(Ec[ref] - ecr))/ecr*esr
            out = []
            for a, b in ((1, 1), (2, 5), (6, 20), (21, 100)):
                m = (num >= a) & (num <= b)
                dl = (Es[m].mean() - esr) - (Ec[m].mean() - ecr)/ecr*esr
                err = np.hypot(ses, sec)/np.sqrt(m.sum())
                out.append(f'ints {a}-{b}: {dl/dsr*100:+5.1f} +- {err/dsr*100:4.1f}%')
                RET.append((v, a, dl/dsr, err/dsr))
            log(f'  lost charge per integration {dsr/1e3:.1f} kDN (saturating boxes); charge before their flag '
                f'{esr/1e3:.0f} kDN. Extra early charge against the reference (negative = less), as a fraction of the '
                f'lost charge: ' + '; '.join(out))
        log()
        del d, dQ, R
    if RET:
        r = np.array([x[1:] for x in RET], float)
        log('=== all visits: extra early charge in the first integrations, as a fraction of the charge lost per integration '
            '(trapping predicts a deficit in integration 1, about 10-30 % for release times 0.2 s - minutes)')
        for a in (1, 2, 6, 21):
            m = r[:, 0] == a
            w = 1/r[m, 2]**2
            log(f'  from integration {a}: {(r[m, 1]*w).sum()/w.sum()*100:+5.1f} +- {100/np.sqrt(w.sum()):4.1f}%')
    (OUT/'spill_persistence.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
