"""Figures for the general-reader overview of the PRISM response model (doc/model_overview/).
  python prism_multi/model_overview_plots.py   (from validation/, PYTHONPATH=prism_multi)
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle              # noqa: E402
import numpy as np                                                     # noqa: E402

import crds_compare as CC                                              # noqa: E402
import fill_onset as FO                                                # noqa: E402
import flow_law as FL                                                  # noqa: E402
import transit_test_bestmodel as TB                                    # noqa: E402

OUT = Path('runs/prism_multi/diff')
DOC = Path('prism_multi/doc/model_overview')
TH = np.load(OUT/'fill_onset_filled.npz')['50000|+ onset rows + cols|train']
CUR = TH[:6]
plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
C_RAW, C_LIN, C_CRDS, C_CRDS2, C_MOD = '#8c8c8c', '#1f4e9c', '#c7a76c', '#7fa6dd', '#e07b39'


def fig_ramp():
    X, _ = FL.levels('trappist1_1331o001', FL.visit_files())
    r, c = 11, 161                                                     # row index in FL.RW (row 15), column 161
    x = X[:, r, c]
    q = x*(1 + TB.curve(CUR, x))
    g = np.arange(1, 6)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].plot(g, x/1e3, 'o-', color=C_RAW, label='recorded level')
    ax[0].plot(g, q/1e3, 's-', color=C_LIN, label='linearised (charge collected)')
    ax[0].plot(g, (q[0] + (q[1] - q[0])*(g - 1))/1e3, ':', color=C_LIN, lw=1, label='straight line through groups 1-2')
    ax[0].set_xlabel('group (read)')
    ax[0].set_ylabel('level (kDN)')
    ax[0].set_title('A bright pixel: the recorded ramp bends', fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(g[:-1] + 0.5, np.diff(x), 'o-', color=C_RAW, label='recorded')
    ax[1].plot(g[:-1] + 0.5, np.diff(q), 's-', color=C_LIN, label='after the response curve only')
    ax[1].set_xlabel('group difference (between reads k and k+1)')
    ax[1].set_ylabel('DN per group')
    ax[1].set_title('Group differences: same light, shrinking signal', fontsize=10)
    ax[1].set_xticks(g[:-1] + 0.5, ['1', '2', '3', '4'])
    ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(DOC/'fig1_ramp.png', dpi=160)


def fig_curve():
    xx = np.linspace(500, 52e3, 120)
    cube = np.broadcast_to(xx[:, None, None], (len(xx), 24, 512)).copy()
    q22 = np.median(CC.Q22(cube).reshape(len(xx), -1), 1)/xx
    q24 = np.median(CC.Q24(cube).reshape(len(xx), -1), 1)/xx
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(xx[xx <= 50e3]/1e3, 100*TB.curve(CUR, xx[xx <= 50e3]), color=C_MOD, lw=2.2, label='this model (stars, fitted to 50 kDN)')
    ax.plot(xx/1e3, 100*q22, '--', color=C_CRDS2, lw=1.6, label='CRDS 0022 (pipeline default), pixel median')
    ax.plot(xx/1e3, 100*q24, '--', color=C_CRDS, lw=1.6, label='CRDS 0024 (ground window mode), pixel median')
    ax.axvspan(38, 50, color='0.93', zorder=0)
    ax.text(44, 1, 'near full:\nspill onset', ha='center', fontsize=8, color='0.35')
    ax.axvline(52, color='0.5', lw=0.8, ls=':')
    ax.text(52.3, 2.5, 'typical\nfull level', ha='left', rotation=90, fontsize=8, color='0.35')
    ax.set_xlabel('recorded level X (kDN)')
    ax.set_ylabel('charge not recorded, Q/X - 1 (%)')
    ax.set_xlim(0, 55)
    ax.set_ylim(0, 19)
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(DOC/'fig2_curve.png', dpi=160)


def pix(ax, x, y, label, shade):
    ax.add_patch(Rectangle((x, y), 1.6, 1, fc=shade, ec='0.3', lw=0.8))
    ax.text(x + 0.55, y + 0.62, label, ha='center', va='center', fontsize=8)


def arrow(ax, a, b, col, w=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, color=col, lw=w,
                                 connectionstyle=f'arc3,rad={rad}'))


def fig_mechanisms():
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.6))
    titles = ['1. Response curve\n(each pixel on its own)', '2. Boundaries move\n(wells flatten as a pixel fills)',
              '3. Spill onset\n(within ~15 kDN of full)', '4. Full pixel\n(not modelled: dropped)']
    shades = ['#e3e8ef', '#94a6be', '#e3e8ef']
    for ax, t in zip(axs, titles):
        ax.set_xlim(-0.3, 3.3)
        ax.set_ylim(-0.4, 3.6)
        ax.axis('off')
        ax.set_title(t, fontsize=9.5)
    for i, ax in enumerate(axs):
        sh = list(shades)
        if i == 3:
            sh[1] = '#5f7491'
        if i == 2:
            sh[1] = '#7486a0'
        for j, (lab, s) in enumerate(zip(['row +1', 'peak', 'row -1'], sh)):
            pix(ax, 0.2, 2.3 - 1.1*j + 0.1, lab, s)
    a = axs[0]
    a.text(2.05, 1.6, 'light in = charge\ncollected;\nrecorded level\nfalls behind\n(capacitance)',
           fontsize=7.8, va='center')
    a = axs[1]
    for y in (1.3, 2.4):
        a.plot([0.15, 1.85], [y, y], color=C_MOD, lw=2)
    arrow(a, (2.0, 1.65), (2.0, 2.25), C_MOD)
    arrow(a, (2.0, 2.05), (2.0, 1.45), C_MOD)
    a.text(2.15, 1.85, 'edges move\ninto the\nfuller pixel:\nlight near the\nedge goes to\nthe neighbour', fontsize=7.4,
           va='center')
    a = axs[2]
    arrow(a, (1.45, 1.75), (1.45, 2.75), '#b23a2e', rad=0)
    arrow(a, (1.45, 1.6), (1.45, 0.65), '#b23a2e', rad=0)
    a.text(2.0, 1.75, 'a growing share\nof new charge\ngoes up and\ndown the column\n(2.8% each way\nat 50 kDN)',
           fontsize=7.6, va='center')
    a = axs[3]
    a.text(0.75, 1.45, 'FULL', ha='center', va='center', color='white', fontsize=8, fontweight='bold')
    arrow(a, (1.45, 1.95), (1.45, 2.75), '#b23a2e', w=2.6)
    arrow(a, (1.45, 1.35), (1.45, 0.65), '#b23a2e', w=2.6)
    a.text(2.0, 1.75, 'most new charge\nis passed on;\ngroup differences\nnear it are\nnot used', fontsize=7.6,
           va='center')
    fig.tight_layout()
    fig.savefig(DOC/'fig3_mechanisms.png', dpi=160)


def fig_spill():
    xx = np.linspace(30e3, 50e3, 100)
    s = FO.spill(TH[FO.C_OR], xx)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(xx/1e3, 100*s, color='#b23a2e', lw=2, label='to each row neighbour')
    ax.plot(xx/1e3, 200*s, color='#b23a2e', lw=1.2, ls='--', label='total lost by the peak (both rows)')
    ax.axvline(36, color='0.6', lw=0.8, ls=':')
    ax.text(36.3, 2.6, 'onset\n36 kDN', fontsize=8, color='0.4')
    ax.set_xlabel('level of the pixel (kDN)')
    ax.set_ylabel('share of its new charge (%)')
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(DOC/'fig4_spill.png', dpi=160)


def parse(path, pat):
    out = {}
    for ln in Path(path).read_text().splitlines():
        m = re.search(pat, ln)
        if m:
            nums = re.findall(r'([+-]\d+)\+-\s*(\d+)', ln.split('WASP-39')[0])
            out[m.group(1)] = np.array(nums, float).T
    return out


def fig_transit():
    pre = parse(OUT/'transit_test_bestmodel.txt', r'peak 10-38 kDN\s+(\S+)\s+TRAPPIST-1')
    near = parse(OUT/'transit_test_nearfill.txt', r'ceiling 50, n=4 \(\d+ box-visits\) (\S+)')
    wt = parse(OUT/'transit_test_weighted.txt', r'ceiling 50, n=4 (\S+)')
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    sets = [(axs[0], [('raw', pre['raw'], C_RAW), ('CRDS 0022', pre['crds22'], C_CRDS2), ('this model', pre['ours'], C_MOD)],
             'Columns peaking at 10-38 kDN (before any fill)'),
            (axs[1], [('raw', near['raw'], C_RAW), ('model fitted < 38 kDN, extrapolated', near['ours'], C_CRDS),
                      ('model fitted to 50 kDN, box sum', near['pix<50'], C_MOD),
                      ('same, optimal pixel weights', wt['horne'], C_LIN)],
             'Saturating columns, group differences ending < 50 kDN')]
    for ax, items, title in sets:
        for i, (lab, (mu, se), col) in enumerate(items):
            x = np.arange(1, 5) + (i - (len(items) - 1)/2)*0.13
            ax.errorbar(x, mu, se, fmt='o', color=col, ms=5, lw=1.1, mec='white', mew=0.5, label=lab)
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel('group difference k')
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.8, frameon=False, loc='lower left')
        ax.grid(axis='y', color='0.92')
    axs[0].set_ylabel('transit depth from k minus mean (ppm)')
    axs[0].set_ylim(-420, 420)
    fig.suptitle('TRAPPIST-1, five visits pooled: does every group difference see the same transit?', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(DOC/'fig5_transit.png', dpi=160)


if __name__ == '__main__':
    fig_ramp()
    fig_curve()
    fig_mechanisms()
    fig_spill()
    fig_transit()


def fig_frame():
    """Detector view of TRAPPIST-1 o001: level at the last read, pixels used by the fit, and one column's profile."""
    import fill_onset as FO2
    import joint_depletion as JD
    import trace_profile as TP
    import matplotlib.colors as mcolors
    vf = FL.visit_files()
    FL.LFILL = 50e3
    FL.validity = FO2.validity_filled
    P = JD.prepare('trappist1_1331o001', vf)
    X, ok, sel = P['X'], P['ok'], P['sel']
    rows = FL.RW
    fig = plt.figure(figsize=(11, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 0.9], hspace=0.45, wspace=0.32)
    ax0 = fig.add_subplot(gs[0, :2])
    im = ax0.imshow(X[-1]/1e3, origin='lower', aspect='auto', cmap='magma', norm=mcolors.PowerNorm(0.5, 0, 55),
                    extent=[-0.5, 511.5, rows[0] - 0.5, rows[-1] + 0.5])
    ax0.contour(np.arange(512), rows, X[-1], [38e3, 50e3], colors=['#7fd3ff', 'white'], linewidths=0.8)
    fig.colorbar(im, ax=ax0, pad=0.01, label='level at read 5 (kDN)')
    ax0.set_title('TRAPPIST-1 (1331 o001), median ramp: level at the last read; contours 38 (blue) and 50 kDN (white)',
                  fontsize=9)
    ax0.set_ylabel('detector row')
    ax0.set_xlabel('column (wavelength)')
    ax1 = fig.add_subplot(gs[1, :2])
    nk = np.where(sel, ok.sum(0), -1)
    cmap = mcolors.ListedColormap(['#ffffff', '#d9d9d9', '#fdd49e', '#fc8d59', '#d7301f', '#7f0000'])
    ax1.imshow(nk, origin='lower', aspect='auto', cmap=cmap, vmin=-1.5, vmax=4.5,
               extent=[-0.5, 511.5, rows[0] - 0.5, rows[-1] + 0.5])
    for i, lab in enumerate(['not fitted', '0', '1', '2', '3', '4']):
        ax1.add_patch(Rectangle((0, 0), 0, 0, color=cmap(i), label=lab))
    ax1.legend(title='group differences used', fontsize=7.5, title_fontsize=8, ncol=6, loc='upper center',
               bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax1.set_title('Group differences per pixel used by the fit (50 kDN ceiling; fill rule of section 2.3)', fontsize=9)
    ax1.set_ylabel('detector row')
    ax2 = fig.add_subplot(gs[:, 2])
    c = 161
    F = P['F'][:, c]
    w = np.where(ok[:, :, c].sum(0) > 0, 1/np.sqrt(np.maximum(F, 0) + 2*JD.RN**2), 0)
    cc, s1, s2, A1, A2 = TP.fit_column(F, w)
    yy = np.linspace(0, 23, 400)
    dens = A1*TP._dens(cc, s1, yy) + A2*TP._dens(cc, s2, yy)
    r = np.arange(24)
    ax2.bar(r + rows[0], F, width=0.9, color='#c4cfdd', label='light per pixel F (DN/group)')
    ax2.plot(yy + rows[0], dens, color='#1f4e9c', lw=1.6, label='fitted profile f(y)')
    ax2.plot(r[:-1] + 0.5 + rows[0], A1*TP._dens(cc, s1, r[:-1] + 0.5) + A2*TP._dens(cc, s2, r[:-1] + 0.5), 'o',
             color='#e07b39', ms=4, label='light at row edges I')
    ax2.set_xlim(rows[0] + cc - 6, rows[0] + cc + 6)
    ax2.set_xlabel('detector row')
    ax2.set_ylabel('DN per group')
    ax2.set_title(f'Column {c}: trace profile\n(centre {cc + rows[0]:.2f}, widths {s1:.2f}, {s2:.2f} px)', fontsize=9)
    ax2.legend(fontsize=7.5, frameon=False, loc='upper left')
    fig.savefig(DOC/'fig0_frame.png', dpi=160, bbox_inches='tight')
