"""Do detector properties drift through a visit? Per pixel, in the out-of-transit blocks of a TSO,
linear trends (per hour) of: the first-group increment (rate), raw and relative to the white light
(sum over the region: what an astrophysical or throughput trend shares); the plateau level of
pixels saturated in the last group (full well: no astrophysical trend can move it); and the
ratio of the last to the first increment of bright unsaturated pixels (ramp curvature: the
non-linearity). Plotted against pixel brightness; the trace centre row marks above/below (a
pointing drift moves the two wings oppositely).
  python prism_time_dependence.py <out prefix> <dataset> [<dataset> ...]
Datasets by name (out-of-transit ranges from prism_share_model, PRISM_DATASETS=bright).
Run from validation/.
"""
import sys, os, glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('PRISM_DATASETS', 'bright')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402

HOT = {(14, 125), (21, 130), (9, 257)}


def trend(t, y):
    """Least-squares slope and intercept of y (blocks, ...) against t (blocks); slope sd."""
    tm = t.mean()
    tt = (t - tm).reshape((-1,) + (1,)*(y.ndim - 1))
    s = (tt*(y - y.mean(0))).sum(0)/((t - tm)**2).sum()
    a = y.mean(0) - s*tm
    res = y - (a + s*(tt + tm))
    sd = np.sqrt((res**2).sum(0)/(len(t) - 2)/((t - tm)**2).sum())
    return s, a, sd


def load(dataset, from_start=False):
    """Out-of-transit blocks of a dataset (from_start: the first range from integration 0)."""
    pattern, ranges = M.OOT[dataset]
    if from_start:
        ranges = [(0, ranges[0][1])] + list(ranges[1:])
    ramps, first, mid = [], [], []
    for f in sorted(glob.glob(f'runs/prism_multi/ramps_{pattern}_*-seg*.npz')):
        d = np.load(f, allow_pickle=True)
        block = int(d['block'])
        use = np.any([(d['first_int'] >= lo) & (d['first_int'] + block <= hi)
                      for lo, hi in ranges], axis=0)
        ramps.append(d['ramps'][use].astype(float))
        first.append(d['first_int'][use])
        mid.append(d['mid_time'][use])
        rows, cols, mask = d['rows'], d['cols'], d['mask_dq'] != 0
    return (np.concatenate(ramps), np.concatenate(first), np.concatenate(mid), np.asarray(rows),
            np.asarray(cols), mask)


def main():
    prefix, datasets = sys.argv[1], sys.argv[2:]
    summary = {}
    fig, axes = plt.subplots(len(datasets), 4, figsize=(19, 3.4*len(datasets)), squeeze=False)
    for ax_row, t in zip(axes, datasets):
        x, first, mid, rows, cols, mask = load(t)
        hours = (mid - mid[0])*24.
        for r, c in HOT:
            if rows[0] <= r <= rows[-1] and cols[0] <= c <= cols[-1]:
                mask[r - rows[0], c - cols[0]] = True
        inc = np.diff(np.concatenate([np.zeros((len(x), 1) + x.shape[2:]), x], 1), axis=1)
        f1 = inc[:, 0]
        level = np.median(f1, 0)
        good = ~mask & (level > 50)
        white = f1[:, good].sum(1)
        s_raw, a_raw, sd_raw = trend(hours, f1/np.median(f1, 0))
        s_rel, a_rel, sd_rel = trend(hours, f1/np.median(f1, 0)/(white/np.median(white))[:, None, None])
        s_white = trend(hours, (white/np.median(white))[:, None])[0][0]
        # trace centre per column (brightness-weighted row), above/below
        prof = np.clip(level, 0, None)
        centre = (prof*rows[:, None]).sum(0)/np.maximum(prof.sum(0), 1)
        above = rows[:, None] > centre[None]
        n = x.shape[1]
        plateau = (np.median(inc[:, -1], 0) < 0.2*level) & (np.median(x[:, -1], 0) > 45e3) & good
        s_pl, _, sd_pl = trend(hours, x[:, -1][:, plateau])
        unsat = (np.median(x[:, -1], 0) < 40e3) & (level > 3e3) & good
        ratio = inc[:, -1][:, unsat]/inc[:, 0][:, unsat]
        s_cv, a_cv, sd_cv = trend(hours, ratio)
        lv = level[good]
        for k, (s, sd, name) in enumerate(((s_raw, sd_raw, 'rate trend (ppm/hr)'),
                                           (s_rel, sd_rel, 'rate trend / white (ppm/hr)'))):
            ax = ax_row[k]
            for side, col in ((True, 'C0'), (False, 'C3')):
                m = good & (above == side)
                ax.scatter(level[m], 1e6*s[m], s=3, color=col, alpha=0.5,
                           label='below centre' if not side else 'above centre')
            edges = np.geomspace(50, lv.max(), 12)
            ib = np.digitize(lv, edges)
            med = [np.median(1e6*s[good][ib == i]) if (ib == i).sum() > 10 else np.nan
                   for i in range(1, len(edges))]
            ax.plot(np.sqrt(edges[1:]*edges[:-1]), med, 'k-', lw=2, label='median')
            ax.set_xscale('log')
            ax.set_ylim(np.nanpercentile(1e6*s[good], 1) - 50,
                        np.nanpercentile(1e6*s[good], 99) + 50)
            ax.axhline(0, color='k', lw=0.5)
            ax.set_xlabel('first-group increment (DN)')
            ax.set_ylabel(name)
            ax.set_title(f'{t}: white {1e6*s_white:.0f} ppm/hr' if k == 0 else f'{t}', fontsize=9)
            ax.grid(alpha=0.3)
        ax_row[0].legend(fontsize=6)
        ax = ax_row[2]
        if plateau.any():
            ax.errorbar(level[plateau], s_pl, sd_pl, fmt='o', ms=3)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xscale('log')
        ax.set_xlabel('first-group increment (DN)')
        ax.set_ylabel('plateau trend (DN/hr)')
        ax.set_title(f'{plateau.sum()} saturated pixels: median {np.median(s_pl):.2f} DN/hr'
                     if plateau.any() else 'no saturated pixels', fontsize=9)
        ax.grid(alpha=0.3)
        ax = ax_row[3]
        if unsat.any():
            ax.errorbar(level[unsat], 1e6*s_cv/a_cv, 1e6*sd_cv/a_cv, fmt='o', ms=3)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xscale('log')
        ax.set_xlabel('first-group increment (DN)')
        ax.set_ylabel('last/first increment trend (ppm/hr)')
        ax.set_title(f'{unsat.sum()} bright unsaturated pixels: median '
                     f'{np.median(1e6*s_cv/a_cv):.0f} ppm/hr' if unsat.any() else '', fontsize=9)
        ax.grid(alpha=0.3)
        bright = good & (level > 1e4)
        faint = good & (level > 200) & (level < 2e3)
        summary[t] = dict(
            hours=float(hours[-1]), blocks=len(x), groups=n,
            white_ppm_hr=1e6*float(s_white),
            rate_rel_bright_ppm_hr=1e6*float(np.median(s_rel[bright])) if bright.any() else None,
            rate_rel_faint_ppm_hr=1e6*float(np.median(s_rel[faint])),
            plateau_DN_hr=float(np.median(s_pl)) if plateau.any() else None,
            plateau_n=int(plateau.sum()),
            curvature_ppm_hr=float(np.median(1e6*s_cv/a_cv)) if unsat.any() else None)
        print(t, json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                             for k, v in summary[t].items()}), flush=True)
    fig.tight_layout()
    fig.savefig(f'{prefix}.png', dpi=90)
    json.dump(summary, open(f'{prefix}.json', 'w'), indent=1)
    print('saved', prefix)


if __name__ == '__main__':
    main()
