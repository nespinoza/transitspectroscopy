"""Figures that explain the zero-group scheme (zero_group_model.py) for the flag-step report, version 3.

Each figure shows one step of the argument with the data it rests on:
  response_weights  how well the response is known at each read's level, each read's uncertainty over the visit and the
                    weight it gets, for WASP-39's and TRAPPIST-1 e's brightest pixel and a faint pixel
  rows              which reads make each pixel's rate in version 2 (new step) and version 3 (+ zero group), row by row,
                    for three columns, and which pixel's weights each row uses
  migration         each row's share of its column's charge, read by read: the curve alone, curve + flows, and the
                    zero group (which nothing corrects for migration)
  reset             the rows' reset level through WASP-39's visit, and the zero group over all rows against the group
                    differences in clean boxes, with and without it
  kappa             WASP-39 PRISM - SOSS against November's per-column slope factor, version 2 and version 3
  t1                TRAPPIST-1 e and h: zero-group scheme minus new step per box, from ratio light curves (shared noise
                    cancels; errors from the ratio's own scatter)
  python prism_multi/zero_group_figures.py [figure ...]       (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/pipeline/zgm_report/*.png and numbers.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

import flag_pipeline as FPL
import flag_pipeline_fit as P
import flag_pipeline_plots as FP          # noqa: F401  (sets the report's matplotlib style)
import spill_flag_test as SF
import zero_group_model as ZG

import matplotlib.pyplot as plt  # noqa: E402

OUT = Path('runs/prism_multi/pipeline/zgm_report')
OUT.mkdir(parents=True, exist_ok=True)
W39, T1E, T1H = 'wasp39', 'trappist1_1331o001', 'trappist1_01981o053e04101'
NAME = {W39: 'WASP-39 b', T1E: 'TRAPPIST-1 e', T1H: 'TRAPPIST-1 h'}
ROW0 = 4                                   # detector row of index 0 in the 24 extraction rows
CZ = '#009E73'                             # zero group (Okabe-Ito bluish green)
CGD = ['#BFD3E6', '#8EB4D6', '#5B8FBF', '#2F5F8F']     # group differences 1-4, light to dark (time order)
CNEW = FP.COL['grow']                       # version 2, the new step
CFLAG = '#D9D9D9'
LINES = []


def say(s):
    print(s, flush=True)
    LINES.append(s)


def visit(v):
    z = np.load(P.OUT/v/'extract.npz')
    Xmed = z['Xmed'].astype(float)
    nint = int(json.loads(str(z['header']))['NINTS'])
    M, fl, _ = FPL.masks(Xmed)
    zs = np.load(P.OUT/v/'zero_scheme.npz')
    return dict(Xmed=Xmed, nint=nint, flag=M['grow'], src=fl.any(0), a=float(zs['a']), om=zs['om'].astype(float),
                bc=z['bc'], cols=zs['cols'])


def components(V, r, c):
    """per read of pixel (r, c): charge, top level, uncertainty terms over the visit (DN), flagged, weight (own)"""
    Xm = V['Xmed'][:, r, c]
    Y = SF.resp(SF.TH_M2, Xm)
    G = np.diff(Y)
    a, n = V['a'], V['nint']
    resp = [ZG.leftover(Xm[0])*Y[0]/a] + [ZG.leftover(Xm[k + 1])*G[k] for k in range(len(G))]
    bias = [ZG.SIGB/a] + [0.0]*len(G)
    noise = [np.sqrt((ZG.KTC**2 + max(Y[0], 0))/n)/a] + [np.sqrt((2*FPL.RN**2 + max(g, 0))/n) for g in G]
    flag = [False] + list(V['flag'][:, r, c])
    var = np.array([rr**2 + b**2 + q**2 for rr, b, q in zip(resp, bias, noise)])
    w = np.where(flag, 0, 1/var)
    w = w/w.sum()
    ref = ZG.read_weights(V['Xmed'][:, r:r + 1, c:c + 1], V['flag'][:, r:r + 1, c:c + 1], n, a)[:, 0, 0]
    assert np.allclose(w, ref, atol=1e-6), (w, ref)
    charge = np.concatenate([[Y[0]/a], G])
    return dict(X=Xm, charge=charge, resp=np.array(resp), bias=np.array(bias), noise=np.array(noise),
                sig=np.sqrt(var), flag=np.array(flag), w=w)


def v2_weights(V):
    keep = ~V['flag']
    keep[0] |= ~keep.any(0)
    return np.concatenate([np.zeros((1,) + keep.shape[1:]), keep/keep.sum(0)])


def source_of(V):
    """(rr, cc) of the pixel whose weights each pixel uses (zero_group_model.inherit with sources)"""
    R0, src = V['Xmed'][0], V['src']
    R, C = R0.shape
    off = [(dr, dc) for dr in range(-2, 3) for dc in range(-1, 2)]
    q = np.where(src, R0 + 1e9, R0)
    pad = np.pad(q, ((2, 2), (1, 1)), constant_values=-np.inf)
    j = np.argmax(np.stack([pad[2 + dr:2 + dr + R, 1 + dc:1 + dc + C] for dr, dc in off]), 0)
    rr = np.arange(R)[:, None] + np.array([o[0] for o in off])[j]
    cc = np.arange(C)[None] + np.array([o[1] for o in off])[j]
    own = ~src[rr, cc]
    return np.where(own, np.arange(R)[:, None], rr), np.where(own, np.arange(C)[None], cc)


# ---------------------------------------------------------------------------------------------------- figures
def fig_response_weights():
    Vw, Vt = visit(W39), visit(T1E)
    ex = [(Vw, 11, 110, 'WASP-39, column 110, row 15\n(brightest; flagged from gd2)'),
          (Vt, 11, 110, 'TRAPPIST-1 e, column 110, row 15\n(brightest; flagged from gd3)'),
          (Vw, 6, 110, 'WASP-39, column 110, row 10\n(faint: 0.25 kDN per read)')]
    P_ = [components(V, r, c) for V, r, c, _ in ex]
    say('response_weights: per read (Z, gd1..gd4): charge kDN, top level kDN, sigma response / bias / noise (DN), '
        'total sigma, weight')
    for (V, r, c, lab), q in zip(ex, P_):
        say(f'  {lab.splitlines()[0]}: levels {np.round(q["X"]/1e3, 2)} kDN, a {V["a"]:.4f}, nint {V["nint"]}')
        for k in range(5):
            say(f'    {"Z  " if k == 0 else f"gd{k}"} charge {q["charge"][k]/1e3:6.2f}  resp {q["resp"][k]:6.1f}  '
                f'bias {q["bias"][k]:5.1f}  noise {q["noise"][k]:5.2f}  sigma {q["sig"][k]:6.1f}  '
                f'{"flagged" if q["flag"][k] else f"w {q["w"][k]:.3f}"}')
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw=dict(width_ratios=(1.15, 1)))
    ax = axs[0]
    L = ZG.LEFT
    lv = np.linspace(0, 56e3, 400)
    ax.plot(lv/1e3, ZG.leftover(lv)*100, color='0.15', lw=1.8)
    ax.axvspan(50, 57, color=CFLAG, alpha=0.6, lw=0)
    ax.text(53.5, 0.03, 'past the\n50 kDN limit:\nflagged', ha='center', va='bottom', fontsize=8, color='0.3')
    ax.set_xlim(0, 57)
    ax.set_ylim(-0.34, 0.52)
    ax.set_xlabel('level the read ends at (kDN)')
    ax.set_ylabel('response known to (rms, % of the charge)')
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_title('How well the response is known, by level (112 other visits)', fontsize=10)
    for i, ((V, r, c, lab), q) in enumerate(zip(ex[:2], P_[:2])):
        y = -0.12 - 0.15*i
        lo = 0.0
        for k in range(5):
            hi = q['X'][k]/1e3
            if hi - lo > 0.05:
                col = CFLAG if q['flag'][k] else (CZ if k == 0 else CGD[k - 1])
                ax.add_patch(plt.Rectangle((lo, y - 0.03), hi - lo, 0.06, color=col, lw=0.6, ec='white'))
                if hi - lo > 4:
                    ax.text((lo + hi)/2, y, 'zero group' if k == 0 else f'gd{k}', ha='center', va='center',
                            fontsize=7.5, color='white' if (k == 0 or k > 2) and not q['flag'][k] else '0.15')
            lo = hi
        ax.text(0.3, y + 0.036, lab.splitlines()[0] + ': the span of each read', fontsize=7.5, va='bottom',
                color='0.25')
    ax.axhline(0, color='0.5', lw=0.6)
    ax = axs[1]
    xs = np.arange(5)
    wd = 0.26
    names = ['zero\ngroup', 'gd1', 'gd2', 'gd3', 'gd4']
    for i, ((V, r, c, lab), q) in enumerate(zip(ex, P_)):
        xo = xs + (i - 1)*wd
        for k in range(5):
            if q['flag'][k]:
                ax.text(xo[k], 0.13, 'flagged', rotation=90, ha='center', va='bottom', fontsize=6.5, color='0.45')
                continue
            col = CZ if k == 0 else CGD[k - 1]
            ax.bar(xo[k], q['sig'][k], width=wd*0.92, color=col, edgecolor=['#222', '#555', '#999'][i], lw=0.8,
                   hatch=['', '//', '..'][i])
            ax.text(xo[k], q['sig'][k]*1.12, f'{q["w"][k]:.2f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_yscale('log')
    ax.set_ylim(0.1, 600)
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    ax.set_ylabel('uncertainty of the read over the visit (DN)')
    ax.set_title('Each read\'s uncertainty; number on top = its weight', fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='white', edgecolor=['#222', '#555', '#999'][i], hatch=['', '//', '..'][i],
                             label=lab.replace('\n', ' ')) for i, (_, _, _, lab) in enumerate(ex)],
              fontsize=7, loc='upper right', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT/'response_weights.png', dpi=140)
    plt.close(fig)


def fig_rows():
    Vw, Vt = visit(W39), visit(T1E)
    panels = [(Vw, 108, 'WASP-39, column 108\nbrightest pixel flagged from gd1'),
              (Vw, 110, 'WASP-39, column 110\nbrightest pixel flagged from gd2'),
              (Vt, 110, 'TRAPPIST-1 e, column 110\nbrightest pixel flagged from gd3')]
    rows = np.arange(6, 17)                       # detector rows 10-20
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.6), sharey=True)
    say('rows: weights (Z, gd1..gd4) per row, version 2 | version 3, and the pixel whose weights version 3 uses')
    for ax, (V, c, title) in zip(axs, panels):
        w2 = v2_weights(V)[:, :, c]
        w3 = V['om'][:, :, c]
        rr, cc = source_of(V)
        say(f'  {title.splitlines()[0]}')
        for r in rows:
            y = r + ROW0
            for dy, w, lab in ((-0.2, w2[:, r], 'version 2'), (0.2, w3[:, r], 'version 3')):
                left = 0
                for k in range(5):
                    if w[k] > 0.004:
                        ax.barh(y + dy, w[k], left=left, height=0.36, color=CZ if k == 0 else CGD[k - 1],
                                edgecolor='white', lw=0.6)
                    left += w[k]
                if r == rows[0]:
                    ax.text(1.03, y + dy, lab, ha='left', va='center', fontsize=7, color='0.3')
            Z = V['Xmed'][0, r, c]/1e3
            ax.text(-0.03, y, f'{Z:.1f}' if Z >= 1 else f'{Z:.2f}', ha='right', va='center', fontsize=7.5)
            if (rr[r, c], cc[r, c]) != (r, c):
                s = f'row {rr[r, c] + ROW0}' + (f', col {cc[r, c]}' if cc[r, c] != c else '')
                ax.text(1.03, y + 0.2, f'= {s}', ha='left', va='center', fontsize=7, color='0.3')
            say(f'    row {y}: Z {Z:6.2f} kDN  v2 {np.round(w2[:, r], 2)}  v3 {np.round(w3[:, r], 2)}  '
                f'source row {rr[r, c] + ROW0} col {cc[r, c]}')
        ax.set_xlim(-0.2, 1.32)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel('weight of each read in the pixel\'s rate')
        ax.set_title(title, fontsize=9.5)
        ax.grid(False)
        ax.text(-0.03, rows[0] + ROW0 - 0.75, 'zero group\n(kDN)', ha='right', va='bottom', fontsize=7, color='0.3')
        ax.text(1.03, rows[0] + ROW0 - 0.75, 'version 3 uses\nthe weights of', ha='left', va='bottom', fontsize=7,
                color='0.3')
    axs[0].set_ylabel('detector row (upper bar: version 2, lower bar: version 3)')
    axs[0].set_yticks(rows + ROW0)
    axs[0].invert_yaxis()
    axs[0].set_ylim(rows[-1] + ROW0 + 0.7, rows[0] + ROW0 - 1.7)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=CZ, label='zero group')] +
               [Patch(color=CGD[k], label=f'group difference {k + 1}') for k in range(4)],
               loc='lower center', ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT/'rows.png', dpi=140)
    plt.close(fig)


def core_deficit(v):
    """per bright column (brightest pixel's zero group > 8 kDN, one of its group differences unflagged): the level of
    its first read, and its zero group's share of the column minus its share of the light (curve + flows, mean over its
    unflagged group differences), percentage points; pixels whose zero group is not light (zero group / (a gd1) > 1.5,
    e.g. TRAPPIST-1's hot pixel at row 14, column 125) are left out"""
    V = visit(v)
    q = np.load(P.OUT/v/'extract_dy.npz')
    out = []
    for j, c in enumerate(q['cols']):
        pk = int(np.argmax(V['Xmed'][0][:, c]))
        okc = ~V['flag'][:, pk, c]
        if V['Xmed'][0][pk, c] < 8e3 or not okc.any():
            continue
        Fm = np.median(q['dY'][:, :, :, j], axis=0).astype(float)
        Y = SF.resp(SF.TH_M2, V['Xmed'][:, :, c])
        Z = Y[0]/V['a']
        if Z[pk]/(Y[1, pk] - Y[0, pk]) > 1.5:
            continue
        light = (Fm/Fm.sum(-1, keepdims=True))[okc].mean(0)
        out.append((V['Xmed'][0][pk, c]/1e3, (Z[pk]/Z.sum() - light[pk])*100))
    return np.array(out)


def fig_migration():
    say('migration: share of the column per read (curve only / curve + flows / zero group), percentage points '
        'against the light (curve + flows, mean over the unflagged group differences of the brightest row)')
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw=dict(width_ratios=(1.45, 1)))
    ax = axs[0]
    v, c = T1E, 116
    V = visit(v)
    q = np.load(P.OUT/v/'extract_dy.npz')
    j = int(np.where(q['cols'] == c)[0][0])
    F = np.median(q['dY'][:, :, :, j], axis=0).astype(float)          # (K, 24) curve + flows
    Y = SF.resp(SF.TH_M2, V['Xmed'][:, :, c])
    Gc = np.diff(Y, axis=0)                                            # curve only
    Z = Y[0]/V['a']
    pk = int(np.argmax(V['Xmed'][0][:, c]))
    sh = lambda A: A/A.sum(-1, keepdims=True)
    sF, sC, sZ = sh(F), sh(Gc), Z/Z.sum()
    okc = ~V['flag'][:, pk, c]
    light = sF[okc].mean(0)                                            # each row's share of the light
    nk = int(okc.sum())
    x = np.arange(nk + 1)
    for i, (dr, col, lab) in enumerate(((0, '#222222', 'brightest row'), (-1, '#7a5195', 'row above'),
                                        (1, '#ef5675', 'row below'))):
        r = pk + dr
        yc = (sC[:nk, r] - light[r])*100
        yf = (sF[:nk, r] - light[r])*100
        yz = (sZ[r] - light[r])*100
        ax.plot(x[1:], yc, '--o', color=col, mfc='white', ms=5, lw=1.1, label=f'{lab} (row {r + ROW0}): curve only')
        ax.plot(x[1:], yf, '-o', color=col, ms=5, lw=1.4, label=f'{lab}: curve + flows')
        ax.plot([0.09*(i - 1)], [yz], 's', color=col, ms=8, mec=CZ, mew=2.2)
        say(f'  {NAME[v]} col {c} row {r + ROW0}: light share {light[r]:.4f}; zero group {yz:+.2f} pp; curve only '
            f'{np.round(yc, 2)}; curve + flows {np.round(yf, 2)}')
    ax.axhline(0, color='0.4', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(['zero\ngroup'] + [f'gd{k + 1}' for k in range(nk)])
    ax.set_xlim(-0.4, nk + 0.4)
    ax.text(0.5, 0.97, f'gd{nk + 1} flagged in the brightest row', transform=ax.transAxes, ha='center', va='top',
            fontsize=7.5, color='0.35')
    ax.set_ylabel('share of the column minus the share\nof its light (percentage points)')
    ax.set_title(f'{NAME[v]}, column {c}: brightest row {pk + ROW0}, first read {V["Xmed"][0, pk, c]/1e3:.1f} kDN',
                 fontsize=9.5)
    from matplotlib.lines import Line2D
    h, l_ = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker='s', ls='', color='0.6', ms=8, mec=CZ, mew=2.2))
    l_.append('zero group, each row (nothing corrects it for flows)')
    ax.legend(h, l_, fontsize=7, loc='lower left', ncol=1, framealpha=0.95)
    ax = axs[1]
    edges = np.array([8, 12, 16, 20, 24, 30])
    for v, mk, col in ((W39, 'o', CZ), (T1E, '^', '#555555'), (T1H, 'v', '#999999')):
        o = core_deficit(v)
        ax.plot(o[:, 0], o[:, 1], mk, color=col, ms=4, alpha=0.55, mec='none')
        med = [(np.median(o[(o[:, 0] >= lo) & (o[:, 0] < hi), 1]), (lo + hi)/2, ((o[:, 0] >= lo) & (o[:, 0] < hi)).sum())
               for lo, hi in zip(edges[:-1], edges[1:])]
        med = np.array([m for m in med if m[2] >= 3])
        ax.plot(med[:, 1], med[:, 0], '-' + mk, color=col, ms=7, lw=1.8, label=f'{NAME[v]} ({len(o)} columns)')
        say(f'  core deficit {NAME[v]}: ' + '; '.join(f'{x_:.0f} kDN {m:+.2f} pp (n {n:.0f})' for m, x_, n in med))
    ax.axhline(0, color='0.4', lw=0.8)
    ax.set_ylim(-2.2, 1.6)
    ax.set_xlabel('brightest pixel\'s first read (kDN)')
    ax.set_ylabel('its zero group\'s share of the column\nminus its share of the light (points)')
    ax.set_title('Every bright column: the brightest pixel\'s zero group', fontsize=9.5)
    ax.legend(fontsize=7.5, loc='lower left', title='lines: medians in 4-6 kDN bins', title_fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'migration.png', dpi=140)
    plt.close(fig)


def fig_reset():
    q = np.load('runs/prism_multi/full/reset_rows_wasp39.npz')
    T = (q['T'] - q['T'][0])*24
    ok = q['goodb']
    b = q['beta_faint'][:, 11:20].sum(1).astype(float)              # trace rows 11-19, DN per column
    b = np.where(ok, b, np.nan)
    sm = np.array([np.nanmean(b[max(i - 5, 0):i + 6]) for i in range(len(b))])
    med = np.nanmedian(sm)
    p = q['p']
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw=dict(width_ratios=(1.25, 1)))
    ax = axs[0]
    intr = p > 0.5
    t0, t1 = T[intr].min(), T[intr].max()
    ax.axvspan(t0, t1, color='#f6e3d3', lw=0, zorder=0)
    ax.text((t0 + t1)/2, 15.6, 'in transit', ha='center', fontsize=8, color='0.35')
    ax.plot(T, b - med, '.', color='0.6', ms=2.5, label='blocks of 20 integrations')
    ax.plot(T, sm - med, '-', color='0.1', lw=1.3, label='±5-block mean (what is subtracted)')
    ax.set_xlabel('time from the start of the visit (h)')
    ax.set_ylabel('reset level, rows 11-19 summed (DN per column)')
    ax.set_title('WASP-39: the rows\' reset level, from the frame\'s own faint columns', fontsize=10)
    ax.set_ylim(-9, 17)
    ax.legend(fontsize=8, loc='lower left')
    A = q['A_faint']
    say(f'reset: rows 11-19 summed: first-hour mean {np.nanmean((sm - med)[T < 1]):+.1f}, last-hour '
        f'{np.nanmean((sm - med)[T > T.max() - 1]):+.1f} DN per column; change in transit A = {A[0]:+.2f} +- {A[1]:.2f} '
        f'(white) +- {A[2]:.2f} (red) DN per column')
    ax = axs[1]
    d = np.load(P.OUT/W39/'zgm_diag.npz')
    clean, Zl = d['clean'], d['Zl']
    ref = d['dep|gd mean, all rows, curve']
    edges = np.array([0, 5e3, 10e3, 20e3, 40e3, 80e3])
    for k, (key, col, lab) in enumerate((('zero, all rows, curve', '0.45', 'reset level left in'),
                                         ('zero, all rows, curve, reset level out', CZ, 'reset level out'))):
        dd = d[f'dep|{key}'] - ref
        xs, ys, es = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = clean & (Zl >= lo) & (Zl < hi) & np.isfinite(dd)
            if m.sum() > 2:
                xs.append(np.exp(np.mean(np.log(Zl[m]))))
                ys.append(dd[m].mean())
                es.append(dd[m].std()/np.sqrt(m.sum() - 1))
        xs, ys, es = map(np.array, (xs, ys, es))
        ax.errorbar(xs/1e3*(1 + 0.05*(2*k - 1)), ys, yerr=es, fmt='o', color=col, ms=5, lw=1.1, capsize=2, label=lab)
        say(f'  clean boxes, {lab}: ' + '; '.join(f'{x/1e3:.1f} kDN {y:+.0f} +- {e:.0f}' for x, y, e in zip(xs, ys, es)))
    xx = np.logspace(np.log10(1.5), np.log10(90), 100)
    dm = np.nanmedian(ref[clean])
    for E, col in ((-269, '0.45'), (1, CZ)):
        ax.plot(xx, -dm*E/(xx*1e3), ':', color=col, lw=1.1)
    ax.axhline(0, color='0.4', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('zero group of the box, median ramp (kDN)')
    ax.set_ylabel('depth(zero group, all rows) - depth(group differences)\n(ppm, mean over clean boxes)')
    ax.set_title('Zero group over all rows vs the group differences', fontsize=10)
    ax.legend(fontsize=8, title='dotted: an additive term of -269 / +1 DN per box', title_fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT/'reset.png', dpi=140)
    plt.close(fig)


def fig_kappa():
    D = P.load(W39)
    c = np.load(P.OUT/W39/'zgm_compare.npz')
    wl, good, bc = D['wlb'], D['good'], D['bc']
    aff = good & D['aff']
    w_, d_, e_ = FP.soss_reference()
    so = np.interp(wl, w_, d_)
    K = np.load('runs/prism_multi/brainstorm/wasp39_kappa.npz')
    kap = np.full(512, np.nan)
    kap[K['wasp39_cols']] = K['wasp39_k']
    kb = np.array([np.nanmean(kap[cc]) for cc in bc])
    u = good & (wl > 2.0) & (wl < 2.8)
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw=dict(width_ratios=(1.5, 1)))
    for s_, col, lab in (('grow', CNEW, 'version 2: new step'), ('zero', CZ, 'version 3: + zero group')):
        dep = c[f'depth|{s_}'][:, 0]
        r = dep - so - np.median(dep[u] - so[u])
        m = aff & np.isfinite(kb) & np.isfinite(r)
        x = wl[m]
        ra = r[m] - np.polyval(np.polyfit(x, r[m], 3), x)
        ka = (kb[m] - np.polyval(np.polyfit(x, kb[m], 3), x))*100
        cc = np.corrcoef(ra, ka)[0, 1]
        sl = np.polyfit(ka, ra, 1)
        say(f'kappa: {lab}: r {cc:+.2f}; slope {sl[0]:+.0f} ppm per % of factor; rms {ra.std():.0f} ppm, after the '
            f'factor {np.std(ra - np.polyval(sl, ka)):.0f}')
        axs[0].plot(x, ra, '-o', color=col, ms=3.5, lw=1.0, label=f'{lab} (rms {ra.std():.0f} ppm)')
        axs[1].plot(ka, ra, 'o', color=col, ms=4.5, label=f'{lab}: r = {cc:+.2f}')
        kk = np.linspace(ka.min(), ka.max(), 10)
        axs[1].plot(kk, np.polyval(sl, kk), '-', color=col, lw=1.0, alpha=0.8)
    ax2 = axs[0].twinx()
    ax2.plot(x, ka, ':', color='0.3', lw=1.2)
    ax2.set_ylabel('November\'s slope factor - 1 (%, cubic removed), dotted', fontsize=8)
    ax2.grid(False)
    ax2.spines['right'].set_visible(True)
    axs[0].axhline(0, color='0.4', lw=0.8)
    axs[0].set_xlabel('wavelength (um), boxes with a flagged pixel')
    axs[0].set_ylabel('PRISM - SOSS (ppm, cubic removed)')
    axs[0].legend(fontsize=8, loc='upper left')
    axs[0].set_title('WASP-39: the per-box zig-zag against SOSS', fontsize=10)
    axs[1].axhline(0, color='0.4', lw=0.8)
    axs[1].set_xlabel('November\'s per-column slope factor - 1 (%, cubic removed)')
    axs[1].set_ylabel('PRISM - SOSS (ppm, cubic removed)')
    axs[1].set_title('How much of it the slope factor would absorb', fontsize=10)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'kappa.png', dpi=140)
    plt.close(fig)


def fig_t1():
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 3.9), sharey=True)
    for ax, v in zip(axs, (T1E, T1H)):
        R = np.load(P.OUT/v/'zgm_ratio_diff.npy')               # wl, touched, diff, err, emcee diff, err grow, err zero
        t = R[:, 1] > 0
        ax.errorbar(R[~t, 0], R[~t, 2], yerr=R[~t, 3], fmt='o', color='0.55', ms=4, lw=1, capsize=2,
                    label='boxes inside the zero-scheme columns, no flagged pixel')
        ax.errorbar(R[t, 0], R[t, 2], yerr=R[t, 3], fmt='o', color=CZ, ms=5, lw=1.2, capsize=2,
                    label='boxes with a flagged pixel')
        w = 1/R[t, 3]**2
        mu, emu = (R[t, 2]*w).sum()/w.sum(), 1/np.sqrt(w.sum())
        chi = ((R[t, 2]/R[t, 3])**2).sum()
        er = np.median(R[t, 6]/R[t, 5])
        ax.axhline(0, color='0.4', lw=0.8)
        ax.set_title(NAME[v], fontsize=10)
        ax.text(0.98, 0.97, f'flagged boxes: {mu:+.0f} ± {emu:.0f} ppm on average\n'
                f'χ² about zero {chi:.1f} for {t.sum()} boxes\ntheir depth errors ×{er:.2f}', transform=ax.transAxes,
                ha='right', va='top', fontsize=8, bbox=dict(facecolor='white', edgecolor='0.8', boxstyle='round'))
        ax.set_xlabel('wavelength (um)')
        say(f't1: {NAME[v]}: touched mean {mu:+.0f} +- {emu:.0f}, chi2 {chi:.1f}/{t.sum()}, error ratio {er:.3f}')
    axs[0].set_ylabel('version 3 - version 2 (ppm)\nfrom the ratio light curve')
    axs[0].legend(fontsize=7.5, loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT/'t1.png', dpi=140)
    plt.close(fig)


FIGS = dict(response_weights=fig_response_weights, rows=fig_rows, migration=fig_migration, reset=fig_reset,
            kappa=fig_kappa, t1=fig_t1)

if __name__ == '__main__':
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
    (OUT/'numbers.txt').write_text('\n'.join(LINES) + '\n')
