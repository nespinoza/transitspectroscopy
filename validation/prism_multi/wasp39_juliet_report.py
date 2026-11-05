"""PDF describing the juliet study of WASP-39 b: data, PRISM estimator, model, fits and results.
Numbers come from the fit products. Needs reportlab on the path. Run from validation/.
Output: prism_multi/doc/wasp39_juliet_model.pdf and two diagnostic figures.
"""
import json
import sys
from pathlib import Path

import batman
import matplotlib
import numpy as np
from scipy.stats import chi2 as chi2_dist

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

OUT = Path('runs/wasp39/juliet')
DOC = Path('prism_multi/doc')
FIG = DOC/'brainstorm'
J = 'JW'
PER, A_RS, INC = 4.0552842, 11.390, 87.7369
BLUE, ORANGE, INK2, GRID, SURFACE = '#2a78d6', '#d9711c', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
                     'font.size': 11, 'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'axes.titlesize': 12,
                     'axes.titlelocation': 'left'})
z = np.load(OUT/'spectra.npz', allow_pickle=True)
P, S = z['prism'], z['soss']
LC = {i: np.load(OUT/f'lc_{i}.npz') for i in ('prism', 'soss')}
T0 = {i: json.load(open(OUT/f'white_{i}.json')) for i in LC}
WHITE = {i: np.load(OUT/f'post_{i}_white.npz') for i in LC}


def best_model(t, p):
    """Transit times trend at the highest-likelihood sample (no GP)."""
    k = int(np.argmax(p['loglike']))
    q1, q2 = p[f'q1_{J}'][k], p[f'q2_{J}'][k]
    m = batman.TransitParams()
    m.t0 = float(p['t0_p1'][k]) if 't0_p1' in p.files else None
    m.per, m.rp, m.a, m.inc, m.ecc, m.w = PER, p['p_p1'][k], A_RS, INC, 0., 90.
    m.limb_dark, m.u = 'quadratic', [2*np.sqrt(q1)*q2, np.sqrt(q1)*(1 - 2*q2)]
    return m, k


def curve(inst, which):
    d = LC[inst]
    t = d['t']
    if which == 'white':
        y, p, t0 = d['white'], WHITE[inst], None
    else:
        y, p, t0 = d['flux'][which], np.load(OUT/f'post_{inst}_{which}.npz'), T0[inst]['t0']
    m, k = best_model(t, p)
    if t0 is not None:
        m.t0 = t0
    tr = batman.TransitModel(m, t).light_curve(m)
    mod = tr/(1 + p[f'mflux_{J}'][k])*(1 + p[f'rampA_{J}'][k]*np.exp(-(t - t[0])/p[f'ramptau_{J}'][k]))
    return t, y, mod, m.t0


def fig_curves():
    idx = {i: int(np.argmin(np.abs(LC[i]['centres'] - 1.18))) for i in LC}
    fig, ax = plt.subplots(4, 2, figsize=(10.5, 9.2), sharex='col',
                           gridspec_kw=dict(height_ratios=[2, 1, 2, 1]))
    for c, inst in enumerate(('prism', 'soss')):
        col = BLUE if inst == 'prism' else ORANGE
        nbin = 10 if inst == 'prism' else 5
        for r, which in enumerate(('white', idx[inst])):
            t, y, mod, t0 = curve(inst, which)
            h = 24*(t - t0)
            a, b = ax[2*r, c], ax[2*r + 1, c]
            a.plot(h, y, '.', ms=2, color=col, alpha=0.5)
            a.plot(h, mod, color='#22211f', lw=1.3)
            res = 1e6*(y - mod)
            n = len(res)//nbin
            b.plot(h, res, '.', ms=1.5, color=col, alpha=0.3)
            b.plot(h[:n*nbin].reshape(n, nbin).mean(1), res[:n*nbin].reshape(n, nbin).mean(1), color='#22211f', lw=1)
            lim = 4*1.4826*np.median(np.abs(res))
            b.set_ylim(-lim, lim)
            b.axhline(0, color=INK2, lw=0.6)
            band = 'white light' if which == 'white' else '1.18 micron bin (saturated band)'
            a.set_title(f'{inst.upper()}, {band}')
            if c == 0:
                a.set_ylabel('relative flux')
                b.set_ylabel('residual (ppm)')
        ax[3, c].set_xlabel('hours from mid-transit')
    fig.tight_layout()
    fig.savefig(FIG/'fig_w39_juliet_curves.png', dpi=140)
    plt.close(fig)


def fig_pars():
    fig, ax = plt.subplots(4, 1, figsize=(10.5, 8.6), sharex=True)
    rows = ((4, 'q1'), (5, 'q2'), (6, 'jitter (ppm)'), (7, 'GP amplitude (ppm)'))
    for a, (i, lab) in zip(ax, rows):
        a.plot(S[:, 0], S[:, i], 's-', ms=4, lw=1, color=ORANGE, label='SOSS')
        a.plot(P[:, 0], P[:, i], 'o-', ms=4, lw=1, color=BLUE, label='PRISM')
        a.set_ylabel(lab)
    ax[2].plot(P[:, 0], P[:, 11], '--', lw=1, color=BLUE, label='PRISM formal error')
    ax[2].plot(S[:, 0], S[:, 11], '--', lw=1, color=ORANGE, label='SOSS formal error')
    ax[2].legend(ncol=4, loc='upper left')
    ax[2].set_ylim(0, 2000)
    ax[3].set_yscale('log')
    ax[-1].set_xlabel('wavelength (micron)')
    fig.tight_layout()
    fig.savefig(FIG/'fig_w39_juliet_pars.png', dpi=140)
    plt.close(fig)


fig_curves()
fig_pars()
wp, ws = np.round(P[:, 0], 2), np.round(S[:, 0], 2)
com, ip, iss = np.intersect1d(wp, ws, return_indices=True)
diff = P[ip, 1] - S[iss, 1]
ediff = np.hypot(P[ip, 3], S[iss, 3])


def band_row(lo, hi):
    m = (com > lo) & (com < hi)
    w = 1/ediff[m]**2
    mu = (diff[m]*w).sum()/w.sum()
    ch = ((diff[m] - mu)**2*w).sum()
    return [f'{lo:.2f}–{hi:.2f}', str(m.sum()), f'{mu:+.0f} ± {w.sum()**-0.5:.0f}'.replace('-', '−'), f'{diff[m].std():.0f}',
            f'{np.median(ediff[m]):.0f}', f'{ch:.1f} / {m.sum() - 1}', f'{chi2_dist.sf(ch, m.sum() - 1):.2f}']


m_core = (com > 0.86) & (com < 2.06)
k5 = m_core.sum()//5
a5 = diff[m_core][:k5*5].reshape(k5, 5).mean(1)
b5 = np.sqrt((ediff[m_core][:k5*5]**2).reshape(k5, 5).sum(1))/5
cub = diff[m_core] - np.polyval(np.polyfit(com[m_core], diff[m_core], 3), com[m_core])
q1r = np.corrcoef(P[ip, 4][m_core], S[iss, 4][m_core])[0, 1]
dt0 = T0['soss']['t0'] - T0['prism']['t0']
et0 = np.hypot(T0['soss']['t0_err'], T0['prism']['t0_err'])
pct = lambda a: np.percentile(a, [16, 50, 84])


def wfmt(inst, key, scale=1., fmt='{:.0f}'):
    lo, med, hi = pct(scale*WHITE[inst][key])
    return f'{fmt.format(med)}'.replace('-', '−') + f' (+{fmt.format(hi - med)}/−{fmt.format(med - lo)})'


mpl_ttf = Path(matplotlib.get_data_path())/'fonts/ttf'
for name, f in (('DV', 'DejaVuSans.ttf'), ('DVB', 'DejaVuSans-Bold.ttf'), ('DVI', 'DejaVuSans-Oblique.ttf'),
                ('DVBI', 'DejaVuSans-BoldOblique.ttf'), ('DVM', 'DejaVuSansMono.ttf')):
    pdfmetrics.registerFont(TTFont(name, str(mpl_ttf/f)))
pdfmetrics.registerFontFamily('DV', normal='DV', bold='DVB', italic='DVI', boldItalic='DVBI')
INK = colors.HexColor('#22211f')
ACC = colors.HexColor(BLUE)
body = ParagraphStyle('b', fontName='DV', fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=6, alignment=TA_LEFT)
small = ParagraphStyle('s', parent=body, fontSize=8.2, leading=11, textColor=colors.HexColor(INK2), spaceAfter=8)
cell = ParagraphStyle('c', parent=body, fontSize=8.2, leading=10.6, spaceAfter=0)
cellh = ParagraphStyle('ch', parent=cell, fontName='DVB')
h1 = ParagraphStyle('h1', parent=body, fontName='DVB', fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle('h2', parent=body, fontName='DVB', fontSize=10.4, leading=14, spaceBefore=8, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle('t', parent=body, fontName='DVB', fontSize=20, leading=25, spaceAfter=4)
eq = ParagraphStyle('e', parent=body, leftIndent=16, fontName='DV', leading=18, spaceBefore=3, spaceAfter=9,
                    backColor=colors.HexColor('#f4f3f0'), borderPadding=(4, 6, 4, 6))
bul = ParagraphStyle('bl', parent=body, leftIndent=12, bulletIndent=1, spaceAfter=3.5)
W_ = A4[0] - 4*cm
ST = []
p_ = lambda s, st=body: ST.append(Paragraph(s, st))
b_ = lambda s: ST.append(Paragraph(s, bul, bulletText='•'))


def table(rows, widths, header=True, keep=True):
    data = [[Paragraph(str(c), cellh if header and i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w*W_ for w in widths], repeatRows=1 if header else 0)
    t.setStyle(TableStyle([('LINEBELOW', (0, 0), (-1, 0), 0.7, INK), ('LINEBELOW', (0, 1), (-1, -1), 0.25, colors.HexColor(GRID)),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 2.6),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 2.6), ('LEFTPADDING', (0, 0), (-1, -1), 3),
                           ('RIGHTPADDING', (0, 0), (-1, -1), 3)]))
    ST.append(KeepTogether([t, Spacer(1, 7)]) if keep else t)
    if not keep:
        ST.append(Spacer(1, 7))


def image(path, caption, frac=1.0):
    w, h = ImageReader(str(path)).getSize()
    ST.append(KeepTogether([Image(str(path), width=W_*frac, height=W_*frac*h/w), Spacer(1, 3), Paragraph(caption, small)]))


p_('WASP-39 b: PRISM against SOSS with juliet', title)
p_('The light-curve model, the data and the fits behind the comparison. Generated from the fit products on 4 November 2026.', small)
p_('In short', h1)
p_(f'We asked whether NIRSpec PRISM can recover the spectral range where its detector core saturates, using NIRISS SOSS as the reference. '
   f'Both instruments went through the same juliet model. <b>From 0.86 to 2.06 µm, which includes the saturated band, PRISM and SOSS agree within their errors</b> '
   f'(χ² = {band_row(0.86, 2.06)[5].replace(" / ", "/")} about a constant), with no visible break at the saturated band.')
p_(f'Two caveats matter. The agreement comes with larger errors, not lower scatter: the PRISM error is 68 ppm per 0.04 µm bin, up from 42 ppm with least squares and fixed limb darkening, while the scatter stays near 80 ppm. '
   f'And below 0.86 µm PRISM is deeper than SOSS by {band_row(0.62, 0.86)[2]} ppm, which is unexplained.')
image(FIG/'fig_w39_juliet.png', 'Figure 1. WASP-39 b transmission spectra in 0.04 µm bins, each bin fitted independently. Top: both instruments. Bottom: PRISM minus SOSS, with the columns that have only two usable reads shaded. SOSS passes through the PRISM line profile so both have the same resolution.')
rows = [['Band (µm)', 'Bins', 'Weighted mean PRISM−SOSS (ppm)', 'Scatter (ppm)', 'Expected (ppm)', 'χ² about a constant', 'p']]
for lo, hi in ((0.62, 0.86), (0.86, 2.06), (1.00, 1.32), (0.94, 1.50), (2.06, 2.80), (0.62, 2.80)):
    rows.append(band_row(lo, hi))
table(rows, [.14, .07, .25, .12, .13, .18, .11])
p_('Scatter is the plain standard deviation of the difference; expected is the median of the two errors combined. Bins count only if their centre is strictly inside the band, and the bands overlap. The 2.82 µm bin is left out: its SOSS error is over 1100 ppm.', small)

p_('1. Data', h1)
table([['Dataset', 'What', 'Use here'],
       ['PRISM time series', 'ERS 1366, observation 4, jw01366004001_04101_00001, NRS1, SUB512, NRSRAPID, 5 groups, 21500 integrations, 4 segments, uncal. Transit of 2022 July 10.', 'The light curves being tested. 1024 blocks of 20 integrations, one every 27.55 s, 7.8 hours.'],
       ['SOSS time series', 'ERS 1366, observation 1, jw01366001001_04101_00001, 4 segments. Transit of 2022 July 27, four orbits later.', f'The reference. 537 integrations, one every 54.9 s, 8.2 hours. Order 1 above 0.85 µm, order 2 below.'],
       ['FLAT5 lamp ramps', 'NRS_LAMP, PRISM, SUB512, 110 groups × 10 integrations. Programs 6647, 9275, 12554 (2024, 2025, 2026).', 'The shared non-linearity curve L(x).'],
       ['CRDS references', 'jwst_nirspec superbias and mask for the exposure.', 'Bias subtraction and masks only. The CRDS linearity isn’t used for PRISM.'],
       ['PRISM wavelengths', 'runs/wasp39/prism/spec_trunccrds_seg001.npz, from the package stage 2 run on this exposure.', 'Wavelength per column, 0.63–4.34 µm in the columns used.']],
      [.17, .48, .35])
p_('FLAT4 lamps, other stars and TRAPPIST-1 were used to develop and test the estimator, and aren’t inputs to these fits. '
   'The two transits are 16 days apart, so any real change in the star or the planet would show up as a PRISM−SOSS difference.', small)

p_('2. The PRISM light curves: the current model', h1)
p_('The idea', h2)
p_('A pixel near full well doesn’t only lose response. Part of its charge moves to its neighbours, which makes one pixel’s ramp hard to model but leaves the sum over a column much better behaved. '
   'So we don’t model pixels. We correct each pixel for the non-linearity it would have on its own, measured from uniform lamp light, where sharing between equal neighbours cancels, then sum across the spatial rows. '
   'In 10 visits these linearised column sums rise at a constant rate to 0.1–0.3% until a pixel fills, so we use reads only up to that point, and we anchor each ramp at the reset, which is what makes a column with only two reads usable.')
p_('A transit acts like slowing down time: a ramp in transit is the out-of-transit ramp read at (1−d)t. '
   'So what the depth needs is the local slope at the reads, not the ramp’s absolute level, and a ramp that isn’t perfectly straight changes the measured depth by a calculable factor. That is the slope factor below.')
p_('The steps', h2)
for s in ('<b>Blocks.</b> From each uncal segment: subtract the CRDS superbias, then the median of background rows 0–4 and 27–31 per integration, group and column (bias and 1/f). Crop to rows 8–23 and columns 16–335. Average every 20 integrations, rejecting values beyond 5 robust σ (cosmic rays). Keep all 5 reads. The first 1000 integrations are skipped.',
          '<b>Hot pixels.</b> Pixels (row, column) (14, 125), (21, 130) and (9, 257) are replaced by the mean of their row neighbours, because dropping one would break charge conservation in its column.',
          '<b>Linearise.</b> Every pixel goes through the same curve L(x) below.',
          '<b>Sum.</b> Sum rows ±5 about the trace (row 15) per column and read, giving C<sub>k</sub> for read k.',
          '<b>Zero drift.</b> In columns that never get near full (3–35 kDN), a line through reads 2 onward, extended back to the reset, tracks the slow zero-level drift through the visit. Its smoothed median (41 blocks) is subtracted from all reads.',
          '<b>Read limit.</b> A read is allowed in a column only if no pixel in rows ±5 of that column or the columns beside it is above 53 kDN. This leaves 2 reads in 33 columns at 0.94–1.5 µm and 3–5 in the rest.',
          '<b>Light per column.</b> A generalised least-squares line through the reset gives the weights w<sub>k</sub>, using photon, read (7.1 DN) and reset (27.9 DN) noise and gain 1.4.',
          '<b>Slope factor.</b> κ for each 0.04 µm bin, below.',
          '<b>Bins.</b> Columns are summed in 0.04 µm bins, normalised to the out-of-transit median, and the flux change is divided by κ.'):
    b_(s)
p_('The equations', h2)
p_('Shared curve, with x in DN and u = x / 6×10<super>4</super>; fitted to the interior of the lit slit image in FLAT5, with each pixel’s rate and offset projected out:')
p_('L(x) = 6×10<super>4</super> [ u + 0.0676 u<super>2</super> + 0.3494 u<super>3</super> − 0.5158 u<super>4</super> + 0.3256 u<super>5</super> ]', eq)
p_('Light per column j and block, and its slope factor, with t<sub>k</sub> = k and C′ taken from the column’s own increments (the first read lasts 1 + τ groups, with τ = −0.0048 measured from columns with several reads):')
p_('F<sub>j</sub> = B<sub>j</sub> = Σ<sub>k</sub> w<sub>k</sub> C<sub>k</sub><br/>A<sub>j</sub> = Σ<sub>k</sub> w<sub>k</sub> t<sub>k</sub> C′(t<sub>k</sub>)<br/>κ = Σ<sub>j</sub> A<sub>j</sub> / Σ<sub>j</sub> B<sub>j</sub>  (over the columns j in the bin)', eq)
p_('Light curve passed to juliet, with f the bin’s summed light and f<sub>oot</sub> its out-of-transit median:')
p_('y(t) = 1 + [ f(t) / f<sub>oot</sub> − 1 ] / κ', eq)
p_(f'κ ranges from {LC["prism"]["kappa"].min():.3f} to {LC["prism"]["kappa"].max():.3f} across bins. The formal error of each block comes from the same noise model as the weights, divided by the 20 integrations in a block.')

p_('3. The SOSS light curves', h1)
p_('SOSS uses the existing reduction: the package’s self non-linearity correction and its joint (deblended) optimal extraction (spec_self_optimal_order1 and order2 in runs/wasp39/soss). Columns with more than 1% non-finite values are dropped.')
p_('SOSS resolves features that PRISM smears, and a PRISM bin’s effective wavelength differs from its centre. So for each PRISM bin we build one SOSS light curve: pixels weighted by the PRISM line profile of each column in that bin, weighted by that column’s flux:')
p_('w<sub>i</sub> ∝ Δλ<sub>i</sub> Σ<sub>j</sub> F<sub>j</sub> exp[ −(λ<sub>i</sub> − λ<sub>j</sub>)<super>2</super> / 2s<sub>j</sub><super>2</super> ] / s<sub>j</sub><br/>s<sub>j</sub><super>2</super> = (2δλ<sub>j</sub> / 2.355)<super>2</super> + δλ<sub>j</sub><super>2</super> / 12<br/>f(t) = Σ<sub>i</sub> w<sub>i</sub> S<sub>i</sub>(t)', eq)
p_('δλ is the PRISM dispersion per column. The 2-column width is an assumption, not a measurement. Changing it from 1 to 4 columns leaves the scatter in PRISM columns 89–121 at 141–144 ppm per column. Neighbouring SOSS bins share some light through this kernel, so they are slightly correlated.')

p_('4. The juliet model', h1)
p_('Each light curve is one independent fit, with the same model for both instruments. The transit depth and the limb darkening are free in each bin, so PRISM’s curve shape isn’t forced to follow SOSS or a stellar model. Slow settling goes to the exponential; correlated noise goes to the GP; white noise above the formal errors goes to the jitter.')
p_('y(t) = T(t; p, q<sub>1</sub>, q<sub>2</sub>, t<sub>0</sub>) / (1 + m) × [ 1 + A exp( −(t − t<sub>1</sub>) / τ<sub>r</sub> ) ] + g(t) + ε(t)', eq)
p_('g ~ GP with k(Δ) = σ<sub>GP</sub><super>2</super> (1 + √3 Δ/ρ) exp(−√3 Δ/ρ)<br/>ε ~ N(0, σ<sub>formal</sub><super>2</super> + σ<sub>w</sub><super>2</super>)', eq)
p_('T is a batman transit with quadratic limb darkening in the (q<sub>1</sub>, q<sub>2</sub>) parametrisation, and t<sub>1</sub> is the first point. The kernel is juliet’s celerite Matern-3/2 approximation (GP_sigma, GP_rho), on time, with juliet’s default ε = 0.01.')
table([['Parameter', 'Meaning', 'Prior or value'],
       ['p', 'R<sub>p</sub>/R<sub>★</sub>', 'uniform 0.05–0.25'],
       ['q<sub>1</sub>, q<sub>2</sub>', 'limb darkening', 'uniform 0–1, each'],
       ['m', 'mean flux offset (mflux)', 'normal, mean 0, σ 0.01'],
       ['σ<sub>w</sub>', 'jitter', 'log-uniform 1–10<super>4</super> ppm'],
       ['σ<sub>GP</sub>', 'GP amplitude (relative flux)', 'log-uniform 10<super>−6</super>–10<super>−2</super>'],
       ['ρ', 'GP timescale', 'log-uniform 0.001–0.5 d'],
       ['A', 'exponential amplitude', 'uniform −0.01 to +0.01'],
       ['τ<sub>r</sub>', 'exponential timescale', 'log-uniform 0.003–0.2 d'],
       ['t<sub>0</sub>', 'mid-transit', 'white light: normal around the expected time, σ 0.01 d. Bins: fixed to the white-light value of that instrument.'],
       ['P, a/R<sub>★</sub>, i', 'orbit, shared by both', f'fixed: {PER} d, {A_RS}, {INC}° (Carter, May et al. 2024); b = {A_RS*np.cos(np.radians(INC)):.3f}; e = 0'],
       ['dilution', '', 'fixed to 1']],
      [.17, .33, .50])
p_('<b>Sampling.</b> dynesty’s dynamic nested sampling through juliet (sampler dynamic_dynesty), 500 live points, one bin per process, other settings at their defaults. Before each fit, points more than 5 robust σ from an 11-point running median are removed; this took 0–3 points in the bins checked.')
p_('<b>Software.</b> juliet 2.2.10, dynesty 2.1.5, celerite 0.4.3, batman 2.5.1, Python 3.13.')

p_('5. The fits', h1)
p_('White light', h2)
p_('The white-light fits exist to set each instrument’s mid-time. PRISM covers 0.6–5.3 µm without the slope factor and SOSS order 1 covers 0.85–2.83 µm, so their depths shouldn’t be compared with each other.')
table([['', 'PRISM', 'SOSS'],
       ['Depth (ppm)', f'{np.median(1e6*WHITE["prism"]["p_p1"]**2):.0f} ± {np.std(1e6*WHITE["prism"]["p_p1"]**2):.0f}', f'{np.median(1e6*WHITE["soss"]["p_p1"]**2):.0f} ± {np.std(1e6*WHITE["soss"]["p_p1"]**2):.0f}'],
       ['t<sub>0</sub> (BJD)', f'{T0["prism"]["t0"]:.6f} ± {T0["prism"]["t0_err"]:.6f}', f'{T0["soss"]["t0"]:.6f} ± {T0["soss"]["t0_err"]:.6f}'],
       ['q<sub>1</sub>', wfmt('prism', f'q1_{J}', 1, '{:.3f}'), wfmt('soss', f'q1_{J}', 1, '{:.3f}')],
       ['q<sub>2</sub>', wfmt('prism', f'q2_{J}', 1, '{:.3f}'), wfmt('soss', f'q2_{J}', 1, '{:.3f}')],
       ['Jitter (ppm)', wfmt('prism', f'sigma_w_{J}'), wfmt('soss', f'sigma_w_{J}')],
       ['GP amplitude (ppm)', wfmt('prism', f'GP_sigma_{J}', 1e6), wfmt('soss', f'GP_sigma_{J}', 1e6)],
       ['GP timescale (d)', wfmt('prism', f'GP_rho_{J}', 1, '{:.4f}'), wfmt('soss', f'GP_rho_{J}', 1, '{:.4f}')],
       ['Exponential A (ppm)', wfmt('prism', f'rampA_{J}', 1e6), wfmt('soss', f'rampA_{J}', 1e6)],
       ['Exponential τ<sub>r</sub> (d)', wfmt('prism', f'ramptau_{J}', 1, '{:.3f}'), wfmt('soss', f'ramptau_{J}', 1, '{:.4f}')]],
      [.28, .36, .36])
p_(f'A check with no shared information: the two mid-times differ by {dt0:.6f} ± {et0:.6f} d, and four periods are {4*PER:.6f} d. They agree to {abs(dt0 - 4*PER)*86400:.0f} s.')
image(FIG/'fig_w39_juliet_curves.png', 'Figure 2. Light curves with the transit and exponential at the highest-likelihood sample, GP not included. Residual panels show the points and a running bin (black). Top: white light. Bottom: the 1.18 µm bin, in the saturated band. All points are shown, including those removed before the fit, such as the spike near mid-transit in the SOSS 1.18 µm bin.')
p_('Bins', h2)
p_(f'All {len(P)} PRISM bins (0.62–4.34 µm) and {len(S)} SOSS bins (0.62–2.82 µm) finished, at a median of {np.median(P[:, 12]):.0f} s and {np.median(S[:, 12]):.0f} s per fit.')
image(FIG/'fig_w39_juliet_pars.png', 'Figure 3. Fitted parameters per bin (posterior medians). Dashed lines in the jitter panel are the formal errors of one light-curve point. The SOSS jitter at 2.82 µm, about 7000 ppm, runs off that panel.')
b_(f'<b>Limb darkening agrees without being tied together.</b> At 0.86–2.06 µm q<sub>1</sub> has medians {np.median(P[ip, 4][m_core]):.3f} (PRISM) and {np.median(S[iss, 4][m_core]):.3f} (SOSS), r = {q1r:.2f}, rms difference {np.std(P[ip, 4][m_core] - S[iss, 4][m_core]):.3f}.')
b_(f'<b>Noise.</b> Median jitter is {np.median(P[:, 6]):.0f} ppm on a formal {np.median(P[:, 11]):.0f} ppm for PRISM, and {np.median(S[:, 6]):.0f} on {np.median(S[:, 11]):.0f} ppm for SOSS. So SOSS sits further above its formal errors.')
b_(f'<b>GP.</b> Median amplitude is {np.median(P[:, 7]):.0f} ppm for PRISM and {np.median(S[:, 7]):.0f} ppm for SOSS.')

p_('A fit error worth recording', h2)
p_('The first runs gave unconstrained depths with every sampler. The cause was the GP prior: in juliet 2.2.10 this kernel’s GP_sigma is in relative flux, while sigma_w is in ppm, so a prior of 1–10<super>4</super> allowed amplitudes above 100%, and the GP absorbed the transit. '
   'The fault was found by comparing with a plain least-squares fit (21162 ppm, log-likelihood about 4077 against 3741) and adding components one at a time. The mean flux and exponential priors were also tightened at this stage, to remove a degeneracy between them when the exponential timescale is long.')

ST.append(CondPageBreak(6*cm))
p_('6. How this compares with earlier results', h1)
table([['Method, 0.86–2.06 µm, 0.04 µm bins', 'Scatter about a cubic (ppm)', 'Expected', '0.2 µm bins: scatter (expected)'],
       ['Pipeline group cut, least squares, fixed limb darkening', '154', '56', '74 (27)'],
       ['Current estimator, least squares, fixed limb darkening', '74–82', '49–53', '17–29 (21–23)'],
       ['Current estimator, this juliet study', f'{cub.std():.0f}', f'{np.median(ediff[m_core]):.0f}', f'{a5.std():.0f} ({np.median(b5):.0f})']],
      [.46, .2, .12, .22])
p_(f'The large gain came from the estimator, between the first two rows. <b>The juliet fit doesn’t lower the per-bin scatter; its errors now account for it. And in 0.2 µm bins its scatter is larger than the least-squares version, {a5.std():.0f} ppm against 17–29.</b> '
   'Free limb darkening in each bin is one candidate, since it adds freedom that doesn’t average out as cleanly, but I haven’t tested that. The two rows also differ in the SOSS reference: the earlier ones used sharp 0.04 µm SOSS bins, not the line profile.')
p_('Earlier tests on this excess found it’s about 100 ppm per column, independent between columns, steady through the visit, and largest in columns with two reads. Most of it repeats in WASP-6 and not in TOI-4010, so it isn’t fixed in ppm. It may be a fractional response error, or specific to those G-star systems.')

p_('7. Limits of this result', h1)
for s in ('<b>Offset below 0.86 µm</b> is unexplained. That range uses SOSS order 2 and PRISM’s low-flux blue columns.',
          f'<b>A small offset</b> of {band_row(0.86, 2.06)[2]} ppm at 0.86–2.06 µm is under 2σ, and the transits are 16 days apart.',
          '<b>No SOSS comparison above 2.8 µm.</b> The PRISM spectrum out to 4.34 µm, including the rise at 4.2–4.34 µm, isn’t checked by this study.',
          '<b>The orbit is fixed</b> to one published solution. The effect of that choice wasn’t tested.',
          '<b>The first 1000 PRISM integrations are skipped</b>, though the exponential could now model them. Not tested.',
          '<b>SOSS is a reference, not the truth.</b> It has its own reduction choices, and they aren’t reassessed here.',
          '<b>Slope factor.</b> In the two-read columns it rests on a single difference of two increments, and these columns have the largest excess.',
          '<b>Convergence</b> was judged from the sampler finishing, the white-light check and the plots, not from repeat runs with different seeds or live points.'):
    b_(s)

p_('8. Reproducing this', h1)
mono = ParagraphStyle('m', parent=small, fontName='DVM', fontSize=7.8, leading=10.6, textColor=INK)
p_('python prism_multi/wasp39_juliet.py prepare<br/>python prism_multi/wasp39_juliet.py fit prism white<br/>python prism_multi/wasp39_juliet.py fit soss white<br/>prism_multi/wasp39_juliet_all.sh<br/>python prism_multi/wasp39_juliet_plot.py<br/>python prism_multi/wasp39_juliet_report.py', mono)
p_('Run from validation/. The estimator is in prism_multi/prism_colsum_lc.py and the block reduction in prism_multi/prism_reduce_means.py. Products are in runs/wasp39/juliet/: lc_prism.npz and lc_soss.npz (light curves), post_*.npz (thinned posteriors), spectra.npz (the table below).', small)

ST.append(PageBreak())
p_('Appendix: spectra', h1)
p_('Depths in ppm, with the half-width of the 16–84% interval as the error, plus PRISM’s slope factor per bin. SOSS passes through the PRISM line profile.', small)
sd = {round(a, 2): (b, c) for a, b, c in S[:, [0, 1, 3]]}
rows = [['λ (µm)', 'PRISM', 'κ', 'SOSS', 'λ (µm)', 'PRISM', 'κ', 'SOSS']]
kap = {round(a, 2): k for a, k in zip(LC['prism']['centres'], LC['prism']['kappa'])}
ent = []
for a, b, c in P[:, [0, 1, 3]]:
    k = round(a, 2)
    s = f'{sd[k][0]:.0f} ± {sd[k][1]:.0f}' if k in sd else '–'
    ent.append([f'{a:.2f}', f'{b:.0f} ± {c:.0f}', f'{kap[k]:.3f}', s])
h = (len(ent) + 1)//2
for i in range(h):
    rows.append(ent[i] + (ent[i + h] if i + h < len(ent) else ['', '', '', '']))
table(rows, [.09, .165, .08, .165, .09, .165, .08, .165], keep=False)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('DV', 7.5)
    canvas.setFillColor(colors.HexColor(INK2))
    canvas.drawString(2*cm, 1.1*cm, 'WASP-39 b: PRISM against SOSS with juliet')
    canvas.drawRightString(A4[0] - 2*cm, 1.1*cm, str(doc.page))
    canvas.restoreState()


out = DOC/'wasp39_juliet_model.pdf'
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                  title='WASP-39 b: PRISM against SOSS with juliet', author='').build(ST, onFirstPage=footer, onLaterPages=footer)
print(out, out.stat().st_size)
