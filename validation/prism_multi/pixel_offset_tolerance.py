"""How fast does a per-pixel calibration stop working as the trace moves? Leave-one-visit-out over the usual position.

pixel_level_shape.py: per-pixel response deviations f_p(X) measured at the usual trace position predict other
usual-position visits (held-out TRAPPIST-1 -69 %) but not visits whose light sits a row away, and the f_p measured
with the light elsewhere differ even over the same level range (r ~ 0.28 vs 0.9). If what matters is where the light
lands inside each pixel (sub-pixel geometry x the pixel's own boundaries / intra-pixel response), the gain should
fall off with the trace offset already within the usual-position visits (centres 14.68-14.89).
For every usual-position training visit: f_p fitted on all the OTHER usual-position training visits (shared law fixed
at the current best theta, flexible level shape, prior 0.003), gain = 1 - chi2(with f)/chi2(current best) on that
visit; held-out and off-centre visits use the fit on all usual-position training visits. Gain against the visit's
trace centre (light-weighted row of the bright columns).
  PRISM_ARCHIVE=1 python prism_multi/pixel_offset_tolerance.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/pixel_offset_tolerance.txt, prism_multi/doc/archive/pixel_offset_tolerance.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402

import fill_onset as FO                                                # noqa: E402
import flow_law as FL                                                  # noqa: E402
import joint_depletion as JD                                           # noqa: E402
import pixel_boundary_compare as PC                                    # noqa: E402
import pixel_level_shape as LS                                         # noqa: E402
import pixel_response_fit as PR                                        # noqa: E402
import residual_maps as RM                                             # noqa: E402

SIG = 0.003
NPIX, NK = LS.NPIX, LS.NK


def contrib(v, th):
    y, A, pid, _ = PR.load(v)
    r = y - A @ th
    Kc = LS.loadK(v)
    g = np.zeros((NPIX, NK, NK))
    h = np.zeros((NPIX, NK))
    for s in range(NK):
        h[:, s] = np.bincount(pid, Kc[:, s]*r, NPIX)
        for t in range(NK):
            g[:, s, t] = np.bincount(pid, Kc[:, s]*Kc[:, t], NPIX)
    return g, h, (r**2).sum(), len(r)


def solve(g, h, s2):
    a = np.einsum('pst,pt->ps', np.linalg.inv(g + s2/SIG**2*np.eye(NK)[None]), h)
    a[g[:, 0, 0] <= 0] = 0
    return a


def gain(v, th, a):
    y, A, pid, _ = PR.load(v)
    r = y - A @ th
    r2 = r - (LS.loadK(v)*a[pid]).sum(1)
    return 1 - (r2**2).sum()/(r**2).sum(), (r**2).mean()


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    FL.validity = FO.validity_filled
    FL.LFILL = 50e3
    vf = FL.visit_files()
    th = RM.theta()
    cen = {v: PC.centre(PR.load(v)[3][0]) for v in vf}
    med = np.median(list(cen.values()))
    held = [v for v in vf if v.startswith(JD.HELD)]
    U = sorted(v for v in vf if abs(cen[v] - med) < 0.25 and v not in held)
    C = {v: contrib(v, th) for v in U}
    G = sum(c[0] for c in C.values())
    H = sum(c[1] for c in C.values())
    s2 = sum(c[2] for c in C.values())/sum(c[3] for c in C.values())
    a_all = solve(G, H, s2)
    rows = []
    for v in U:
        g, h, _, _ = C[v]
        a = solve(G - g, H - h, s2)
        gn, c0 = gain(v, th, a)
        rows.append((v, cen[v], gn, c0, 'train (leave one out)'))
    others = [v for v in vf if v not in U]
    for v in others:
        gn, c0 = gain(v, th, a_all)
        rows.append((v, cen[v], gn, c0, 'held-out' if v in held else 'other (not in this training)'))
    lines = [f'median centre {med:.3f}; usual-position training visits {len(U)}; gain = 1 - chi2(with f)/chi2(current)']
    cs = np.array([r[1] for r in rows])
    gs = np.array([r[2] for r in rows])
    bright = np.array([r[3] for r in rows]) > 0     # all
    for lo, hi in ((0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.25), (0.25, 0.8), (0.8, 10)):
        m = (np.abs(cs - med) >= lo) & (np.abs(cs - med) < hi) & bright
        if m.sum():
            lines.append(f'  |centre - median| {lo:.2f}-{hi:.2f} rows: {m.sum():3d} visits, median gain '
                         f'{np.median(gs[m])*100:+6.1f} %  (quartiles {np.percentile(gs[m], 25)*100:+.1f}, '
                         f'{np.percentile(gs[m], 75)*100:+.1f})')
    lines.append('\nper visit (sorted by centre):')
    for v, c, gn, c0, kind in sorted(rows, key=lambda r: r[1]):
        lines.append(f'  {v:34s} centre {c:6.2f}  gain {gn*100:+6.1f} %  chi2/n {c0:.5f}  {kind}')
    txt = '\n'.join(lines)
    print('\n'.join(lines[:8]))
    Path('runs/prism_multi/diff/pixel_offset_tolerance.txt').write_text(txt + '\n')
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, xl in zip(axs, ((12.9, 17.2), (med - 0.3, med + 0.3))):
        for kind, col, mk in (('train (leave one out)', '0.35', 'o'), ('held-out', 'C3', 's'),
                              ('other (not in this training)', 'C0', 'D')):
            sel = [r for r in rows if r[4] == kind]
            ax.scatter([r[1] for r in sel], [r[2]*100 for r in sel], s=22, c=col, marker=mk, label=kind,
                       edgecolor='white', linewidth=0.4)
        ax.axhline(0, color='k', lw=0.6)
        ax.axvline(med, color='0.7', lw=0.8, ls=':')
        ax.set_xlim(*xl)
        ax.set_xlabel('trace centre (detector row)')
        ax.grid(color='0.93', lw=0.6)
    axs[0].set_ylabel('gain from per-pixel f(X): 1 - chi2 ratio (%)')
    axs[0].set_title('all visits', fontsize=10)
    axs[1].set_title('zoom: usual position', fontsize=10)
    axs[0].legend(fontsize=8)
    axs[0].set_ylim(-60, 100)
    axs[1].set_ylim(-60, 100)
    fig.suptitle('Per-pixel calibration measured at the usual trace position: gain on each visit vs its trace centre',
                 fontsize=10)
    fig.savefig('prism_multi/doc/archive/pixel_offset_tolerance.png', dpi=120, bbox_inches='tight')


if __name__ == '__main__':
    main()
