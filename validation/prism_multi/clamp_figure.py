"""Illustrate how a pixel's clamp is defined and measured (saturation_cut.part_a), on the sky data.

(a) one TRAPPIST-1 o001 pixel that fills: raw DN vs group from the median ramp, with the group difference from which
    it is full, its clamp C_p (highest raw value), the calibration limit C_p - 2 kDN and the CRDS saturation value;
    its brighter-than-limit-but-never-full neighbour for contrast.
(b) the same pixels' group differences: the pixel is full from the first one below half its first (above 25 kDN).
(c) the same detector pixel in the four TRAPPIST-1 visits that share the pointing: the clamp repeats to a few DN.
(d) all 560 full pixels of the 23 visits: clamps in our (bias-subtracted) levels spread over 45-56 kDN, in raw DN
    they sit in a narrow band; CRDS lies below.
  python prism_multi/clamp_figure.py   (from validation/, PYTHONPATH=prism_multi)
Output: prism_multi/doc/model_overview/saturation_cut_clamp.png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402

import flow_law as FL                                                  # noqa: E402
import saturation_cut as SC                                            # noqa: E402

MARGIN = 2e3
VIS = ['trappist1_1331o001', 'trappist1_1331o002', 'trappist1_1331o003', 'trappist1_1331o104']
INK, MUTED = '#222222', '#777777'
C_FULL, C_NB, C_CRDS, C_LIM = '#1f5fbf', '#c2571a', '#6b6b6b', '#1f5fbf'


def visit(v, vf):
    R, _ = FL.median_ramp(vf[v])
    X = FL.bad_fix(R - R[:1] + (R[1] - R[0]))
    sat, sb, _ = SC.sat_cutout(vf[v][0])
    full = SC.full_mask(X)                     # (group differences, rows, cols)
    return X, R + sb[None], sat, full


def main():
    vf = FL.visit_files()
    V = {v: visit(v, vf) for v in VIS}
    X, raw, sat, full = V[VIS[0]]
    fa = full.any(0)
    fa[:, FL.HOT] = False
    fa[:, :16] = fa[:, 500:] = False
    # a pixel that fills mid-ramp (first full group difference k = 3) and is full in all four visits
    kfirst = np.where(fa, full.argmax(0), 99)
    cand = [(r, c) for r, c in zip(*np.where(kfirst == 2))
            if all(V[v][3][:, r, c].any() for v in VIS)]
    r, c = max(cand, key=lambda rc: raw[-1][rc])
    nb = (r - 1, c) if X[-1, r - 1, c] > X[-1, r + 1, c] else (r + 1, c)
    g = np.arange(1, X.shape[0] + 1)
    Cp = raw[:, r, c].max()
    row = FL.RW[r]

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax = axs[0, 0]
    ax.plot(g, raw[:, r, c]/1e3, 'o-', color=C_FULL, lw=2, ms=7, label=f'pixel (row {row}, col {c}): fills')
    ax.plot(g, raw[:, nb[0], nb[1]]/1e3, 's-', color=C_NB, lw=2, ms=6,
            label=f'neighbour (row {FL.RW[nb[0]]}): never full')
    k0 = full[:, r, c].argmax()               # group difference k0+1 (groups k0+1 -> k0+2) is the first flat one
    ax.plot(g[k0 + 1:], raw[k0 + 1:, r, c]/1e3, 'o', mfc='white', mec=C_FULL, ms=11, mew=2,
            label='after the fill: flat (full)')
    ins = ax.inset_axes([0.07, 0.5, 0.5, 0.36])
    ins.plot(g, raw[:, r, c]/1e3, 'o-', color=C_FULL, lw=2, ms=6)
    ins.plot(g[k0 + 1:], raw[k0 + 1:, r, c]/1e3, 'o', mfc='white', mec=C_FULL, ms=9, mew=2)
    for y, col, ls, txt in [(Cp, C_FULL, '--', f'clamp $C_p$ = {Cp/1e3:.2f} (highest raw value)'),
                            (Cp - MARGIN, C_LIM, ':', 'calibration limit $C_p$ - 2'),
                            (sat[r, c], C_CRDS, '-.', f'CRDS saturation {sat[r, c]/1e3:.2f}')]:
        ins.axhline(y/1e3, color=col, lw=1.2, ls=ls)
        ins.text(2.95, y/1e3 + 0.12 if ls != '-.' else y/1e3 - 0.45, txt, color=col, fontsize=7.5)
    ins.set_xlim(2.9, 5.2)
    ins.set_ylim(sat[r, c]/1e3 - 0.8, Cp/1e3 + 0.7)
    ins.set_xticks(g[2:])
    ins.tick_params(labelsize=7)
    ins.set_title('zoom on the top (kDN)', fontsize=7.5)
    ax.indicate_inset_zoom(ins, edgecolor=MUTED)
    ax.set_xlabel('group')
    ax.set_ylabel('raw value (kDN, level + superbias)')
    ax.set_title('(a) one pixel, median ramp (TRAPPIST-1 o001)', fontsize=10, loc='left')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_xticks(g)

    ax = axs[0, 1]
    k = np.arange(1, X.shape[0])
    d, dn = np.diff(X[:, r, c]), np.diff(X[:, nb[0], nb[1]])
    ax.plot(k, d/1e3, 'o-', color=C_FULL, lw=2, ms=7, label='pixel')
    ax.plot(k, dn/1e3, 's-', color=C_NB, lw=2, ms=6, label='neighbour')
    ax.axhline(0.5*d[0]/1e3, color=C_FULL, lw=1.2, ls='--')
    ax.text(k[-1] + 0.15, 0.5*d[0]/1e3, 'half of its first\ngroup difference', color=C_FULL, fontsize=9,
            va='center', ha='left')
    ax.plot(k[k0:], d[k0:]/1e3, 'o', mfc='white', mec=C_FULL, ms=11, mew=2)
    ax.annotate('first group difference below half\nthe first (level > 25 kDN): full from here',
                (k[k0], d[k0]/1e3), (k[0] + 0.1, 0.2*d[0]/1e3 + 1), fontsize=9,
                arrowprops=dict(arrowstyle='->', color=INK, lw=0.8))
    ax.annotate('the neighbour gains the\ncharge the full pixel cannot keep', (k[-1], dn[-1]/1e3),
                (k[0] + 0.6, dn.max()/1e3 + 1.2), fontsize=9, color=C_NB,
                arrowprops=dict(arrowstyle='->', color=C_NB, lw=0.8))
    ax.set_xlim(0.6, k[-1] + 1.3)
    ax.set_ylim(min(d.min(), 0)/1e3 - 1, max(d.max(), dn.max())/1e3 + 3.5)
    ax.set_xticks(k)
    ax.set_xticklabels([f'{i}-{i+1}' for i in k])
    ax.set_xlabel('group difference (groups)')
    ax.set_ylabel('new charge per group (kDN)')
    ax.set_title('(b) how "full" is detected', fontsize=10, loc='left')
    ax.legend(fontsize=8, loc='upper right')

    ax = axs[1, 0]
    cols = ['#1f5fbf', '#c2571a', '#2e8b57', '#8a3fa0']
    tops = []
    for v, col in zip(VIS, cols):
        rr = V[v][1][:, r, c]
        tops.append(rr.max())
        ax.plot(g, rr/1e3, 'o-', color=col, lw=1.6, ms=5, label=f'{v[-4:]}: clamp {rr.max():.0f} DN')
    ax.set_xticks(g)
    ax.set_xlabel('group')
    ax.set_ylabel('raw value (kDN)')
    ax.set_title(f'(c) same pixel, four visits: clamps within {np.ptp(tops):.0f} DN', fontsize=10, loc='left')
    ax.legend(fontsize=8, loc='lower right')
    ins = ax.inset_axes([0.08, 0.5, 0.38, 0.4])
    for v, col in zip(VIS, cols):
        rr = V[v][1][:, r, c]
        ins.plot(g[k0 + 1:], rr[k0 + 1:] - Cp, 'o-', color=col, lw=1.2, ms=4)
    ins.set_title('groups 4-5, DN relative to the o001 clamp', fontsize=7.5)
    ins.tick_params(labelsize=7)
    ins.set_xticks(g[k0 + 1:])

    ax = axs[1, 1]
    A = np.load(SC.OUT/'saturation_cut_A.npz')['A']
    bins = np.arange(40, 70.01, 0.5)
    ax.hist(A[:, 3]/1e3, bins=bins, color=MUTED, alpha=0.6, label='clamp in our levels (bias removed)')
    ax.hist(A[:, 4]/1e3, bins=bins, color=C_FULL, alpha=0.85, label='clamp in raw DN')
    ax.hist(A[:, 5]/1e3, bins=bins, histtype='step', color=INK, lw=1.4, label='CRDS saturation, same pixels')
    ax.set_xlabel('kDN')
    ax.set_ylabel('full pixels (all 23 visits)')
    ax.set_title(f'(d) all {len(A)} full pixels: raw clamps are tight', fontsize=10, loc='left')
    ax.legend(fontsize=8, loc='upper left')
    for a in axs.flat:
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(SC.DOC/'saturation_cut_clamp.png', dpi=130)
    print(f'pixel row {row} col {c}: k0={k0}, clamp {Cp:.0f}, CRDS {sat[r, c]:.0f}, '
          f'visits {[round(t) for t in tops]}, neighbour end {raw[-1, nb[0], nb[1]]:.0f}')


if __name__ == '__main__':
    main()
