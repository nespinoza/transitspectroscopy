"""Plain-language PDF: recovering saturated NIRSpec PRISM transits, WASP-39 b. Numbers are from the runs
logged in runs/wasp39/juliet/ (stats.txt, lit_compare.txt, crds_compare.txt, ld_compare.txt) and
runs/prism_multi/brainstorm/logs/. Needs reportlab on the path. Run from validation/.
Output: prism_multi/doc/wasp39_prism_summary.pdf
"""
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

DOC = Path('prism_multi/doc')
FIG = DOC/'brainstorm'
ttf = Path(matplotlib.get_data_path())/'fonts/ttf'
for name, f in (('DV', 'DejaVuSans.ttf'), ('DVB', 'DejaVuSans-Bold.ttf'), ('DVI', 'DejaVuSans-Oblique.ttf'),
                ('DVBI', 'DejaVuSans-BoldOblique.ttf')):
    pdfmetrics.registerFont(TTFont(name, str(ttf/f)))
pdfmetrics.registerFontFamily('DV', normal='DV', bold='DVB', italic='DVI', boldItalic='DVBI')
INK, INK2, GRID = colors.HexColor('#22211f'), colors.HexColor('#52514e'), colors.HexColor('#e4e3df')
body = ParagraphStyle('b', fontName='DV', fontSize=10, leading=14.4, textColor=INK, spaceAfter=7)
small = ParagraphStyle('s', parent=body, fontSize=8.3, leading=11.2, textColor=INK2, spaceAfter=9)
cell = ParagraphStyle('c', parent=body, fontSize=8.5, leading=11, spaceAfter=0)
cellh = ParagraphStyle('ch', parent=cell, fontName='DVB')
h1 = ParagraphStyle('h1', parent=body, fontName='DVB', fontSize=14, leading=18, spaceBefore=13, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle('h2', parent=body, fontName='DVB', fontSize=10.6, leading=14, spaceBefore=7, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle('t', parent=body, fontName='DVB', fontSize=21, leading=26, spaceAfter=4)
eq = ParagraphStyle('e', parent=body, leftIndent=14, leading=18, spaceBefore=3, spaceAfter=9,
                    backColor=colors.HexColor('#f4f3f0'), borderPadding=(4, 6, 4, 6))
box = ParagraphStyle('bx', parent=body, leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=11,
                     backColor=colors.HexColor('#eaf1fb'), borderPadding=(7, 8, 7, 8))
bul = ParagraphStyle('bl', parent=body, leftIndent=13, bulletIndent=1, spaceAfter=4)
W_ = A4[0] - 4*cm
ST = []
p_ = lambda s, st=body: ST.append(Paragraph(s, st))
b_ = lambda s: ST.append(Paragraph(s, bul, bulletText='•'))


def table(rows, widths):
    data = [[Paragraph(str(c), cellh if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w*W_ for w in widths], repeatRows=1)
    t.setStyle(TableStyle([('LINEBELOW', (0, 0), (-1, 0), 0.7, INK), ('LINEBELOW', (0, 1), (-1, -1), 0.25, GRID),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 2.8),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 2.8), ('LEFTPADDING', (0, 0), (-1, -1), 3),
                           ('RIGHTPADDING', (0, 0), (-1, -1), 3)]))
    ST.append(KeepTogether([t, Spacer(1, 8)]))


def image(name, caption, frac=1.0):
    path = FIG/name
    w, h = ImageReader(str(path)).getSize()
    ST.append(KeepTogether([Image(str(path), width=W_*frac, height=W_*frac*h/w), Spacer(1, 3), Paragraph(caption, small)]))


p_('Recovering saturated NIRSpec PRISM transits', title)
p_('WASP-39 b as the test case. A summary for JWST users, covering the method, the fit and what we found. 5 November 2026.', small)
p_('The short version', h1)
p_('NIRSpec PRISM covers 0.6–5.3 µm in one shot, but on a bright star the middle of the spectrum saturates within a few groups. That band is usually lost or unreliable. We wanted to get it back, using NIRISS SOSS, a different instrument observing the same planet, as the check.')
b_('<b>The method is simple.</b> Correct every pixel with one non-linearity curve measured from JWST’s own calibration lamp. Add up the pixels across each column. Stop before any pixel gets too full. Then correct the depth with a small <b>slope factor</b> measured from the star’s own ramps.')
b_('<b>It works in the saturated band.</b> From 0.86 to 2.06 µm PRISM agrees with SOSS within the errors (χ² = 27.6 for 28 degrees of freedom), with the same fit applied to both.')
b_('<b>It is the closest to SOSS of the PRISM light curves we tested.</b> Published PRISM light curves, fitted in exactly the same way, give χ² of 73–94 for the same bins.')
b_('<b>It raises a new question at 2.8–4 µm,</b> where our spectrum is about 1% (200 ppm) shallower than published PRISM spectra. We traced that to the non-linearity correction, but nothing independent has yet confirmed which is right.')
image('fig_w39_juliet.png', 'Figure 1. WASP-39 b. Top: PRISM (this work) and SOSS, each 0.04 µm bin fitted separately with the same model. Bottom: their difference. Shaded: PRISM columns where only two groups could be used, the hardest part of the spectrum.')

p_('1. The problem', h1)
p_('A NIRSpec detector records the charge in each pixel non-destructively, several times per integration: the “ramp”. WASP-39 is bright enough that with only 5 groups per integration, the brightest pixels near 1 µm reach their limit by group 3. Most of the light in a PRISM column lands on two or three pixels, so these are the pixels that matter most.')
image('fig_s_detector.png', 'Figure 2. The real WASP-39 data. Top: charge at the end of the integration, with the spectrum running left to right. Bottom: groups we can use per column before any pixel gets too full. In 33 columns (0.94–1.5 µm) only two are usable.')
p_('A standard treatment cuts the same groups around the saturated region, applies the CRDS non-linearity correction and fits slopes. In this data that gives 154 ppm of scatter against SOSS per 0.04 µm bin, in a least-squares fit, where about 56 ppm would be expected from noise. The method described here brings that to about 80 ppm. With the fuller noise model of Section 7, that’s within the errors (Section 8 has the caveats).')

p_('2. What happens as a pixel fills', h1)
p_('Two things happen together:')
b_('<b>Non-linearity.</b> As charge builds up, a pixel gets slightly less efficient at collecting more. It happens to every pixel and starts at low charge: about 2% at 10 kDN, about 10% at 40 kDN. (kDN is thousands of detector counts.)')
b_('<b>Charge moves.</b> A much fuller pixel loses some of its charge to its neighbours, and more once it’s nearly full. So the brightest pixel’s ramp collapses early while its neighbours’ ramps get a boost.')
p_('The second effect is what makes single pixels so hard to model. We tried: detailed models of charge moving between pixels reproduced the ramps themselves, but not the small changes in them that a transit causes. <b>The key realisation is that the moving charge mostly stays in the column.</b> Along a row, neighbouring columns hold similar charge, so little moves that way. Across rows the charge changes sharply, so that’s where it goes: from one row to the next. So if you add up the rows, it largely cancels.')
image('fig_s_pixel_sum.png', 'Figure 3. Column 110 (1.28 µm). Left: three pixels as recorded; the brightest stops at about 56 kDN. Right: charge gained per group. The brightest pixel’s rate collapses, while the corrected sum of the column holds until the limit (the first two groups) and then falls.')

p_('3. The method', h1)
for s in ('<b>Remove the bias.</b> Subtract the CRDS superbias, then subtract the 1/f noise using rows outside the slit image. Average every 20 integrations, rejecting cosmic rays.',
          '<b>Correct non-linearity with one shared curve.</b> Every pixel goes through the same curve, measured from the in-flight lamp (Section 4).',
          '<b>Sum across rows.</b> Rows ±5 around the trace, per column and group. Charge moving along the column no longer matters.',
          '<b>Stop in time, per column.</b> Use a group only if no pixel in that column or the two beside it has passed 53 kDN, and use the same groups for every pixel in the column. Flagging whole columns isn’t new: Rustamkulov et al. and Carter et al. flag a column when its central row saturates.',
          '<b>Fit a straight line through zero.</b> We know where each ramp starts, at the reset, so the line needn’t have a free intercept. This adds information when few groups are usable; Section 9 shows how much it helps. A slow drift in the zero level through the visit is measured from fainter columns and removed.',
          '<b>Apply the slope factor,</b> per wavelength bin (Section 5).',
          '<b>Fit each bin’s light curve</b> with juliet (Section 7).'):
    b_(s)
p_('No step uses SOSS or any other outside knowledge of the spectrum, so the SOSS comparison is a genuine test.')

p_('4. Why a curve from the lamp?', h1)
p_('A correction curve needs light that is uniform across pixels, so that charge moving between pixels cancels and only the pixel’s own behaviour remains. JWST’s internal lamp provides that, in flight, in the same mode we observe in: PRISM, SUB512, NRSRAPID. The ramps we used have 110 groups, repeated in 2024, 2025 and 2026, and they agree to better than 0.1%.')
image('fig_s_curves.png', 'Figure 4. Left: how much a pixel falls behind true charge, for the lamp curve (fitted to these ramps) and the mean of CRDS reference file 0024. Dots: the lamp itself, in bright columns. Right: local response, which is what matters for a transit. In the shaded range, the two curves differ by a few percent.')
p_('The lamp curve and CRDS 0024 (a ground-based file) differ most at low charge. That matters in the red, where faint columns have only 3–12 kDN. With the lamp curve, ramps there come out straight. With the CRDS curve, they don’t, and that has consequences we return to in Section 9.')

p_('5. What the slope factor is', h1)
p_('This is the one “factor” in the method, and the idea behind it is simple. During a transit the star is dimmer by some fraction <i>d</i>. A dimmer star fills a pixel more slowly, so an in-transit ramp is <b>the same ramp, played slower</b>. So a transit depth depends on how steep the ramp is at the groups you used, not on how bright it ends up.')
p_('If the corrected ramp is perfectly straight, its steepness matches its average level and the measured depth is correct. If any curvature is left, the two differ and the depth comes out wrong by that ratio. The slope factor κ is that ratio, for each wavelength bin:')
p_('κ = (how steep the ramp is, weighted by time) / (the light estimate)<br/>corrected depth = measured depth / κ', eq)
p_('It’s measured from the star’s own ramps, averaged through the visit, with no fitting to the transit. In a simulation (Figure 5, left) it recovers the true depth almost exactly. In the real data (right) it’s close to 1 with the lamp curve. It reaches about 1.009 with the CRDS curve at 2.8–4 µm, which on a 2.1% transit is about 190 ppm.')
image('fig_s_factor.png', 'Figure 5. Left: a simulated ramp with a 2% transit and leftover curvature. Without the factor the depth is wrong; with it, it’s nearly exact. Right: the factors measured on WASP-39. The lamp curve’s factor is small but not zero, especially in the two-group columns near 1–1.5 µm.')
p_('The factor matters even with the lamp curve: without it the scatter against SOSS per column is 177 ppm, and with it 121 ppm. Its column-to-column pattern repeats between different stars (correlation 0.72–0.87), so it’s measuring the detector, not noise.')

p_('6. Why a shared curve, and not one per pixel?', h1)
p_('<b>A tempting explanation is wrong.</b> The shared curve doesn’t work because summing pixels “averages out” their differences. It can’t: about 80% of the light in a column sits in its two brightest pixels. Pixels really do differ, by about 1.5% at 38 kDN, and those differences do matter. The real answer has three parts.', box)
b_('<b>We can’t measure each pixel where it’s needed.</b> The star takes its brightest pixels to 50 kDN at 1 µm, where the lamp is faint and the slow lamp reaches only about 8–26 kDN (Figure 6, top left). A per-pixel curve there is an extrapolation, and it fails: the same pixels from the 2024 and 2026 lamps give unrelated answers (top right). This extrapolated noise makes the result worse, at 154 ppm against 121.')
b_('<b>Where we can measure them, the slope factor already has most of that information.</b> The faster lamp measures pixels very repeatably (bottom left). In columns 105–121, where it’s usable, it explains part of the star’s factor, but the scatter only improves from 140 to 127 ppm, against 61 of noise.')
b_('<b>So the shared curve and the factor split the job.</b> The curve sets the overall shape, which is known very well. The factor then measures what each column does differently, from the star’s own ramps, at exactly the charge and rate that apply. It’s effectively a calibration per column and wavelength bin, which is what the measurement uses anyway.')
image('fig_s_pixel.png', 'Figure 6. Top left: charge reached by the star and by each lamp, per column. Top right and bottom left: repeatability of per-pixel departures between lamp epochs. Bottom right: scatter against SOSS per column. The last bar corrects pixels in columns 105–121 only. These bars come from simple least-squares fits, not the full juliet fit.')
p_('<b>This isn’t a fully solved problem.</b> In the bright fast-lamp columns (121–180), per-pixel corrections made things worse, and we don’t know why. The factor also has a clear weak spot: with only two groups, it rests on one comparison between two increments. Columns with three groups reach nearly the noise (73 against 61 ppm), while those with two don’t (142 against 64). About 100 ppm per column remains unexplained, largely in those columns. It averages down in wider bins, and it doesn’t appear in a shallower transit (TOI-4010), so it shouldn’t limit shallow planets, but we can’t yet say what it is. It may be a detector effect that scales with depth, or something shared by the two G-star systems where it appears.')

p_('7. How the light curves are fitted', h1)
p_('Every 0.04 µm bin is fitted on its own, with <a href="https://juliet.readthedocs.io"><u>juliet</u></a> and the same model for both instruments:')
table([['Part of the model', 'What it does', 'Choices'],
       ['Transit', 'The planet, via batman', 'Depth free. Quadratic limb darkening free in each bin, not tied to a stellar model. Period, a/R★ and inclination fixed to one value for both instruments. Mid-time from each instrument’s white-light fit.'],
       ['Exponential trend', 'Slow settling of the detector', 'Amplitude and timescale free; multiplies the transit.'],
       ['Gaussian process', 'Correlated noise', 'Matérn-like kernel (celerite) in time; amplitude and timescale free.'],
       ['Jitter', 'White noise beyond the formal errors', 'Free; added to the formal error.'],
       ['Sampling', 'Maps the posterior', 'dynesty dynamic nested sampling, 500 live points.']],
      [.2, .28, .52])
image('fig_w39_juliet_curves.png', 'Figure 7. White light and the 1.18 µm bin (saturated band), with the transit and exponential at the best-fit sample, without the GP. The residuals show no transit-shaped structure. Points shown include a few rejected before the fit.', 0.92)
p_('<b>Two checks.</b> The PRISM and SOSS transits, 16 days apart and fitted independently, have mid-times that differ by exactly four orbits to within 1 s. Limb darkening also comes out the same in both without being tied together (at 0.86–2.06 µm, q<sub>1</sub> has medians 0.141 and 0.140, r = 0.96).')
p_('<b>Does the limb darkening parametrisation matter?</b> We tested this because <a href="https://arxiv.org/abs/2409.03812"><u>Coulombe, Roy &amp; Benneke</u></a> find that the common (q<sub>1</sub>, q<sub>2</sub>) form biases radii low when limb darkening is weak. Refitting all bins with free (u<sub>1</sub>, u<sub>2</sub>) changed the depths by −38 to −10 ppm at 2.8–4 µm, the wrong way to explain the red difference, and left the comparison with SOSS unchanged (χ² 27.9/28). In these bins limb darkening is clearly detected, which is probably why. This may differ for finer bins.')

ST.append(CondPageBreak(7*cm))
p_('8. PRISM against SOSS', h1)
table([['Band (µm)', 'Bins', 'Mean difference (ppm)', 'Scatter (ppm)', 'Expected from errors (ppm)', 'χ² / dof'],
       ['0.62–0.86', '5', '+132 ± 37', '87', '82', '5.1 / 4'],
       ['0.86–2.06', '29', '−26 ± 15', '82', '80', '27.6 / 28'],
       ['1.00–1.32 (saturated core)', '8', '−20 ± 26', '62', '78', '5.0 / 7'],
       ['0.94–1.50 (two groups)', '13', '−20 ± 21', '68', '77', '9.7 / 12'],
       ['2.06–2.80', '18', '−15 ± 34', '153', '144', '10.9 / 17']],
      [.3, .07, .19, .12, .18, .14])
b_('<b>The saturated band now agrees within errors,</b> with no break at its edges.')
b_('<b>The errors are honest but larger.</b> Free limb darkening and the noise model raise the PRISM error to about 68 ppm per bin, from 42 ppm with a simple least-squares fit, while the scatter stays near 80 ppm. In 0.2 µm bins the scatter is 49 ppm against 37 expected, so a small excess remains, and it’s larger than the 17–29 ppm that simple fits gave. We haven’t tested why.')
b_('<b>Below 0.86 µm PRISM is deeper by 132 ± 37 ppm.</b> This is unexplained. That range uses SOSS order 2 and PRISM’s faint blue columns.')
b_('<b>The transits are 16 days apart,</b> so real changes in the star could also show up as differences.')

p_('9. Against published PRISM spectra', h1)
p_('We took the published light curves of Rustamkulov et al. (2023; four reductions) and Carter et al. (2024), and fitted them exactly like ours: same integrations, same bins, same model. Since all use the same raw data, the noise in each column matches ours, which let us confirm the column and time alignment directly.')
table([['0.86–2.06 µm, against SOSS', 'Scatter (expected), ppm', 'χ² / 28', '0.2 µm bins: scatter (expected), ppm'],
       ['<b>This work</b>', '<b>82 (80)</b>', '<b>27.6</b>', '<b>49 (37)</b>'],
       ['T-shirt', '163 (101)', '72.6', '77 (49)'],
       ['Eureka', '170 (104)', '79.3', '107 (50)'],
       ['FIREFLy', '154 (94)', '83.0', '70 (43)'],
       ['Tiberius', '156 (90)', '93.5', '77 (42)']],
      [.34, .22, .12, .32])
p_('Those light curves were made with the calibrations of their time; the in-flight lamp ramps we use date from August 2024 onward. Carter et al. also report that saturated PRISM disagrees with SOSS and ask for better non-linearity calibration. So this isn’t a criticism: it shows what the newer data and the slope factor gain. The Carter et al. channels are on a different grid, so they aren’t in this table.')
image('fig_w39_lit_fits.png', 'Figure 8. All light curves fitted with the same model, 0.12 µm bins. Bottom: each minus ours. Below 2.5 µm everything broadly agrees; from about 2.5 µm the published curves sit above ours.', 0.92)
p_('The red difference', h2)
p_('Our spectrum is about 150–300 ppm shallower than these curves at 2.8–3.6 µm, and 50–210 ppm shallower at 3.6–4 µm. This band isn’t saturated, so we had to find out why. We tested it in steps:')
b_('It isn’t the fit: using one model for all of them doesn’t remove it.')
b_('It isn’t sky in the slit, the number of rows summed, or how the line is anchored.')
b_('<b>It follows the non-linearity curve.</b> Running our own method with the CRDS curve and no factor lands on the published curves (Figure 9, blue). Adding the factor brings it back near ours (green).')
image('fig_s_crds.png', 'Figure 9. Everything minus our spectrum, with the same fit throughout. Our method with the CRDS curve and no factor (blue) follows the published curves (grey band) in the red. The same run with the factor (green) comes back near zero.', 0.92)
table([['Our method, against SOSS', '0.86–2.06 µm: χ² / 28', '2.06–2.8 µm: mean difference (ppm)'],
       ['Lamp curve + factor', '27.6', '−15'],
       ['CRDS curve + factor', '40.4', '+13'],
       ['CRDS curve, no factor', '111.5', '+107']],
      [.42, .26, .32])
p_('<b>Our reading:</b> a correction curve that leaves low-charge ramps curved, with no slope factor, makes PRISM about 1% too deep at 2.5–4 µm. <b>This is a hypothesis.</b> We haven’t checked which calibration files each published reduction used, and we used the mean of one CRDS file. SOSS supports it only up to 2.8 µm. G395H and NIRCam also sit above us at 3.2–3.6 µm, but they carry their own linearity corrections, so they’d need the same treatment to act as a fair test.')

p_('What each ingredient contributes', h2)
p_('To see what actually matters, we changed one thing at a time and ran the same fit. All rows use a limit per column unless stated. “Pipeline ramp fit” is the real stcal code used by the JWST calibration pipeline, run on the same corrected, cleaned blocks with our 53 kDN limit; it isn’t the full pipeline.')
table([['Ramp fit, 0.86–2.06 µm against SOSS', 'Curve', 'Factor', 'Scatter (expected), ppm', 'χ² / 28'],
       ['Pipeline ramp fit, <b>limit per pixel</b>', 'Lamp', 'No', '3395 (197)', '13319'],
       ['Line on sums, free intercept', 'Lamp', 'No', '194 (85)', '147.6'],
       ['Pipeline ramp fit', 'Lamp', 'No', '192 (86)', '147.1'],
       ['Line on sums, zero point', 'CRDS', 'No', '155 (79)', '111.5'],
       ['Pipeline ramp fit', 'Lamp', 'Yes', '103 (86)', '43.2'],
       ['Line on sums, free intercept', 'Lamp', 'Yes', '103 (85)', '42.4'],
       ['Line on sums, zero point', 'CRDS', 'Yes', '94 (79)', '40.4'],
       ['<b>Line on sums, zero point (this work)</b>', '<b>Lamp</b>', '<b>Yes</b>', '<b>82 (80)</b>', '<b>27.6</b>']],
      [.42, .09, .09, .24, .16])
b_('<b>A limit per pixel fails badly.</b> Depths at 0.86–1.64 µm come out about 6000 ppm too deep, up to about 10000 ppm, while unsaturated light is fine. A pixel that keeps all its groups is also receiving charge from a full neighbour, and that charge changes with the star’s brightness.')
b_('<b>The slope factor is the largest gain after that.</b> It takes χ² from about 147 to about 43.')
b_('<b>The ramp-fit algorithm itself hardly matters.</b> The pipeline’s fit and a line on column sums agree (χ² 43.2 and 42.4), given the same groups.')
b_('<b>The zero point and the lamp curve each help by a smaller amount.</b> The zero point takes χ² from 42.4 to 27.6 and lowers the error by about 14% at 0.86–1.32 µm. It doesn’t help everywhere: in 0.2 µm bins the scatter is unchanged (49 against 50 ppm), and depth errors are a little larger at 1.64–2.8 µm, for a reason we haven’t established.')
b_('<b>None of these moves the red difference.</b> Removing the zero point shifts 2.8–4 µm by only −57 to +17 ppm per band.')
image('fig_w39_zero.png', 'Figure 10. Top: depth with a free intercept, or the pipeline ramp fit, minus this work, both with a limit per column and the factor. Middle: the pipeline ramp fit with a limit per pixel; note the scale. Bottom: depth errors.', 0.9)
p_('In practice, a large part of this gain is available with the standard ramp fit: a limit per column, the lamp curve and the slope factor reach χ² = 43.')

p_('10. What we’d conclude, and what we wouldn’t', h1)
table([['We’re confident that…', 'We don’t yet know…'],
       ['Summing corrected pixels across rows and stopping before a fill recovers the saturated band of WASP-39 b.', 'What causes the leftover ~100 ppm per column in two-group columns.'],
       ['A slope correction is essential, and a group limit per column is necessary but not sufficient. The ramp-fit algorithm itself matters little.', 'Whether published red spectra are too deep, or ours too shallow. G395H reduced with this method would test it.'],
       ['The in-flight lamp curve is the better of the two curves tested, in this comparison and in how straight it makes ramps in other visits.', 'Why PRISM is deeper than SOSS below 0.86 µm.'],
       ['A shared curve plus the factor beats per-pixel curves with the lamp data available today.', 'How well per-pixel curves could do with a lamp exposure that reaches 50 kDN in the blue columns; that would need new calibration data.']],
      [.5, .5])
p_('WASP-39 b is the only target with this depth check, and only PRISM has been through the full test. Applying this to much shallower planets, such as TRAPPIST-1, relies on the method carrying over; there, slow noise in the blue, unrelated to the transit, looks like the larger limit.')

ST.append(CondPageBreak(9*cm))
p_('Terms and data', h1)
table([['Term', 'Meaning'],
       ['Group', 'One non-destructive read of the detector within an integration. Here each integration has 5.'],
       ['Ramp', 'Charge in a pixel against time, through the groups of an integration.'],
       ['kDN', 'Thousands of detector counts. A pixel here tops out near 56 kDN after bias subtraction.'],
       ['Non-linearity curve', 'Converts recorded charge to true charge, per pixel.'],
       ['Shared curve', 'One non-linearity curve applied to all pixels.'],
       ['Slope factor κ', 'Ratio of a ramp’s time-weighted steepness to its light estimate; 1 for a perfectly straight ramp. Measured depths are divided by it.'],
       ['Two-group columns', 'The 33 columns, 0.94–1.5 µm, where only two groups pass the 53 kDN limit.'],
       ['FLAT5, FLAT4', 'The in-flight lamps. FLAT5: faint, 110 groups, used for the curve. FLAT4: brighter, 2 groups.']],
      [.25, .75])
table([['Data', 'Details'],
       ['PRISM', 'ERS 1366 observation 4, jw01366004001_04101_00001, NRS1, SUB512, 5 groups, 21500 integrations. 2022 July 10.'],
       ['SOSS', 'ERS 1366 observation 1, jw01366001001_04101_00001. 2022 July 27. Self non-linearity correction, optimal extraction; passed through the PRISM line profile so the two have the same resolution.'],
       ['Lamps', 'FLAT5: programs 6647, 9275, 12554. FLAT4: 1123, 1486, 4458, 6647, 9275, 12554.'],
       ['Published', 'Rustamkulov et al. 2023 (Nature; Zenodo 7388032). Carter et al. 2024 (Nature Astronomy; Zenodo 10161743).'],
       ['Details', 'prism_multi/doc/wasp39_juliet_model.pdf has every equation and prior. cloude_brainstorming.md has each test.']],
      [.14, .86])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('DV', 7.5)
    canvas.setFillColor(INK2)
    canvas.drawString(2*cm, 1.1*cm, 'Recovering saturated NIRSpec PRISM transits')
    canvas.drawRightString(A4[0] - 2*cm, 1.1*cm, str(doc.page))
    canvas.restoreState()


out = DOC/'wasp39_prism_summary.pdf'
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                  title='Recovering saturated NIRSpec PRISM transits', author='').build(ST, onFirstPage=footer, onLaterPages=footer)
print(out, out.stat().st_size)
