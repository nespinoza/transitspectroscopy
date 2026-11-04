"""Figures of cloude_brainstorming.md, from the products of the quick checks (run_all.sh).

Writes prism_multi/doc/brainstorm/fig_*.png. Run from validation/ after run_all.sh.
"""
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

B = Path('runs/prism_multi/brainstorm')
LOGS = B/'logs'
OUT = Path('prism_multi/doc/brainstorm')
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
SC = 6e4
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.size': 12, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.spines.top': False,
    'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False,
    'axes.titlesize': 13, 'axes.titlelocation': 'left'})


def own_curve():
    return np.load(B/'lamp_own_curve.npy')


def lin(x, e):
    u = x/SC
    return (u + sum(c*u**(n + 2) for n, c in enumerate(e)))*SC


def fig_depth_map():
    """Recorded depth over true depth per row and increment: a read responds through its slope."""
    d = np.load(B/'wasp39_depmap.npz')
    dep, base, rows, cols = d['dep'], d['base'], list(d['rows']), list(d['cols'])
    cmap = LinearSegmentedColormap.from_list('div', [BLUE, '#f0efec', '#e34948'])
    norm = TwoSlopeNorm(vmin=-1., vcenter=1., vmax=3.)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    picks = ((106, 'Column 106: the core fills by read 2'),
             (140, 'Column 140: no pixel fills'))
    use_rows = list(range(12, 19))
    for ax, (col, title) in zip(axes, picks):
        j = cols.index(col)
        ii = [rows.index(r) for r in use_rows]
        ratio = dep[:, ii, j].T/22700e-6
        inc = base[:, ii, j].T
        counts = np.cumsum(inc, axis=1)
        show = np.where(inc > 500, ratio, np.nan)
        ax.imshow(show, cmap=cmap, norm=norm, aspect='auto', origin='upper')
        ax.grid(False)
        for a in range(show.shape[0]):
            for b in range(show.shape[1]):
                if np.isfinite(show[a, b]):
                    txt = f'{show[a, b]:.2f}' if abs(show[a, b]) < 10 else f'{show[a, b]:.0f}'
                else:                               # too little charge in the increment to show
                    txt = 'full' if counts[a, b] > 52e3 else 'faint'
                ax.text(b, a, txt, ha='center', va='center', fontsize=11,
                        color=INK if np.isfinite(show[a, b]) else INK2)
        ax.set_xticks(range(5), [f'{k}' for k in range(5)])
        ax.set_yticks(range(len(use_rows)), use_rows)
        ax.set_xlabel('group increment')
        ax.set_title(title)
    axes[0].set_ylabel('row')
    fig.suptitle('Recorded depth over true depth: WASP-39 b, data only', x=0.01, ha='left',
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT/'fig_depth_map.png', dpi=130)
    plt.close(fig)


def flat4_table():
    rows = []
    for line in open(LOGS/'flat4_rate.log'):
        m = re.match(r'\s+([\d.]+)\s+(\d+)\s+data ([\d.]+)\s+lamp ([\d.]+)\s+0024 ([\d.]+)\s+'
                     r'0022 ([\d.]+)', line)
        if m:
            rows.append([float(x) for x in m.groups()])
    return np.array(rows)


def fig_own_curve():
    """The response in uniform light, from the slow and the fast lamp, against the CRDS files."""
    table = []
    for line in open(LOGS/'lamp_law.log'):
        m = re.match(r'\s*(\d+) kDN\s+lamp ([\d.]+)\s+\(.*\)\s+0024 ([\d.]+)\s+0022 ([\d.]+)', line)
        if m:
            table.append([float(x) for x in m.groups()])
    table = np.array(table)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    x = np.linspace(1e3, 46e3, 100)
    e = own_curve()
    ax.plot(x/1e3, x/lin(x, e), color=BLUE, label='Lamp, 3 epochs (FLAT5)')
    ax.plot(table[:, 0], table[:, 2], color=ORANGE, marker='o', ms=8, label='CRDS 0024')
    ax.plot(table[:, 0], table[:, 3], color=AQUA, marker='o', ms=8, label='CRDS 0022')
    ax.set_xlabel('recorded counts (kDN)')
    ax.set_ylabel('recorded / linear')
    ax.set_title('Uniform light, 0.44 kDN per group')
    ax.legend(loc='lower left')
    ax = axes[1]
    t = flat4_table()
    ax.axhline(0, color=INK2, lw=1)
    for col, color, label in ((3, BLUE, 'Lamp curve (slow)'), (4, ORANGE, 'CRDS 0024'),
                              (5, AQUA, 'CRDS 0022')):
        ax.plot(t[:, 0], 100*(t[:, col] - t[:, 2])/t[:, 2], color=color, marker='o', ms=8,
                label=label)
    ax.set_xlabel('first read (kDN); the second reads up to 50 kDN')
    ax.set_ylabel('predicted minus measured read 1 / read 0 (%)')
    ax.set_title('Test at a stellar rate: FLAT4, up to 25 kDN per group')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT/'fig_own_curve.png', dpi=130)
    plt.close(fig)


def fig_slit_edge():
    """Charge moved across the sharp edges of the slit image, against the one-coefficient law."""
    rows = []
    for line in open(LOGS/'lamp_test.log'):
        m = re.match(r'\s+(\d+):\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$', line)
        if m:
            rows.append([float(x) for x in m.groups()])
    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    pos = np.arange(len(rows))
    w = 0.38
    ax.bar(pos - w/2 - 0.01, rows[:, 1], w, color=BLUE, label='Lamp data')
    ax.bar(pos + w/2 + 0.01, rows[:, 2], w, color=ORANGE, label='Law with one coefficient')
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(pos, [f'{int(r)}' for r in rows[:, 0]])
    ax.set_xlabel('row (the slit image covers rows 8-21; both edges shown)')
    ax.set_ylabel('change in linearised rate, late\nminus early in the ramp (DN/group)')
    ax.set_title('Charge moved across the slit edges, no pixel near full')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(OUT/'fig_slit_edge.png', dpi=130)
    plt.close(fig)


def fig_conservation():
    """Column rate per read, raw and through the lamp curve, in columns with and without full
    pixels."""
    rows = {}
    for line in open(LOGS/'conservation.log'):
        m = re.match(r'(\w+)\s+(with a full pixel at the end|no full pixel, bright \(>30 kDN\))'
                     r'\s+n\s+\d+ raw ([\d. ]+)\| linearised ([\d. ]+)', line)
        if m:
            rows[(m.group(1), m.group(2)[:2])] = (np.array(m.group(3).split(), float),
                                                 np.array(m.group(4).split(), float))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    picks = (('wasp39', 'WASP-39', BLUE), ('trappist1a', 'TRAPPIST-1', ORANGE),
             ('teegarden', "Teegarden's star", AQUA))
    for ax, key, title in ((axes[0], 'no', 'Columns where no pixel fills'),
                           (axes[1], 'wi', 'Columns where a pixel has filled by the last read')):
        for name, label, color in picks:
            raw, q = rows[(name, key)]
            n = np.arange(len(raw))
            ax.plot(n, q, color=color, marker='o', ms=8, label=f'{label}, through the lamp curve')
            ax.plot(n, raw, color=color, ls=(0, (3, 2)), lw=1.5, label=f'{label}, raw')
        ax.set_xlabel('read')
        ax.set_title(title)
    axes[0].set_ylabel('column-sum rate / first-read rate')
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc='lower left', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT/'fig_conservation.png', dpi=130)
    plt.close(fig)


def fig_ross():
    """A knee resolved in time: Ross 458C, linearised rate around the brightest pixel."""
    d = np.load(B/'ross_a.npz')
    m, r0, c0 = d['m'], int(d['r0']), int(d['c0'])
    e = own_curve()
    rate0 = (m[20] - m[0])/20
    x = m - m[0] + rate0
    q = lin(np.maximum(x, 0.), e)
    edges = np.arange(10, 300, 30)
    mid = 0.5*(edges[1:] + edges[:-1])
    rate = (q[edges[1:]] - q[edges[:-1]])/np.diff(edges)[:, None, None]
    col = 108 - c0
    counts = 0.5*(x[edges[1:], 15 - r0, col] + x[edges[:-1], 15 - r0, col])/1e3
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.plot(counts, rate[:, 15 - r0, col], color=BLUE, marker='o', ms=8, label='row 15')
    ax.plot(counts, rate[:, 14 - r0, col], color=ORANGE, marker='o', ms=8, label='row 14')
    ax.plot(counts, rate[:, 16 - r0, col], color=AQUA, marker='o', ms=8, label='row 16')
    ax.set_xlabel('recorded counts of the core pixel (15, 108), kDN')
    ax.set_ylabel('linearised rate (DN/group)')
    ax.set_title('Column 108: the core gives way, its neighbours take over')
    ax.legend(loc='center left')
    ax = axes[1]
    window = rate.sum((1, 2))
    row15 = rate[:, 15 - r0].sum(1)
    near = rate[:, 14 - r0].sum(1) + rate[:, 16 - r0].sum(1)
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(counts, row15 - row15[0], color=BLUE, marker='o', ms=8, label='row 15')
    ax.plot(counts, near - near[0], color=ORANGE, marker='o', ms=8, label='rows 14 + 16')
    ax.plot(counts, window - window[0], color=INK, marker='o', ms=8, label='whole window')
    ax.set_xlabel('recorded counts of the core pixel (15, 108), kDN')
    ax.set_ylabel('change in summed rate since the start (DN/group)')
    ax.set_title('Summed over 26 columns: the total stays flat')
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT/'fig_ross.png', dpi=130)
    plt.close(fig)
    print('Ross mid-groups', mid[:3], '...')


def fig_depths():
    """Depths against SOSS: slopes only, reset as zero point, linearised column sum."""
    tab = np.load(B/'colsum_lin.npz')['lamp_own_curve_53']
    cut = np.load(B/'cut_split.npz')
    wl = tab[:, 0] + 0.02
    soss = tab[:, 2]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(wl, cut['slopes'] - soss, color=ORANGE, marker='o', ms=8,
            label='Group cut, slopes only (the usual ramp fit)')
    ax.plot(wl, cut['zero'] - soss, color=AQUA, marker='o', ms=8,
            label='Group cut, reset as zero point')
    ax.plot(wl, tab[:, 1] - soss, color=BLUE, marker='o', ms=8,
            label='Linearised column sum, no sharing model')
    ax.set_xlabel('wavelength (micron)')
    ax.set_ylabel('flat-bottom depth minus SOSS (ppm)')
    ax.set_title('WASP-39 b, 0.04 micron bins; SOSS scaled to the flat bottom with its limb '
                 'darkening')
    ax.set_ylim(-1050, 400)
    ax.legend(loc='lower left', ncol=1)
    fig.tight_layout()
    fig.savefig(OUT/'fig_depths.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    fig_depth_map()
    fig_own_curve()
    fig_slit_edge()
    fig_conservation()
    fig_ross()
    fig_depths()
    print('saved', sorted(p.name for p in OUT.glob('*.png')))
