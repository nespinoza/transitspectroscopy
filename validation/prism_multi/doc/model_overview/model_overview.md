# What happens to bright light in a NIRSpec PRISM pixel: the response model, explained

*Overview for a general reader. State of the model on 7 December 2026 (SUB512, NRSRAPID, PRISM/CLEAR time series).*

**In one paragraph.** A NIRSpec detector pixel does not record light in proportion to how much falls on it once it holds a lot of charge, and some of the charge it should collect ends up in the pixels above and below it. For faint targets this hardly matters. For bright ones like TRAPPIST-1 and WASP-39, the effect is large enough to change transit depths by hundreds of ppm from one group to the next. The pipeline treats each pixel on its own with a fixed correction curve. Our model describes what physically happens: how much charge each pixel stops recording as it fills, and where the charge that changes pixels goes. It is learned entirely from stars observed in transit programmes (never from calibration lamps): 17 visits of 13 targets. TRAPPIST-1 and WASP-39 are kept out of the fit and used only to test it. With it, every group of a ramp gives the same transit depth to within the noise (about 25 ppm on TRAPPIST-1), up to 50 kDN, where the brightest pixels are a few percent from full.

## 1. How the detector records a ramp

Think of each pixel as a small bucket that collects the electrons freed by incoming light. The detector does not empty the bucket to measure it. Instead it reads the voltage across the pixel again and again during an integration without resetting: each read is a **group**, and the series of reads is a **ramp**. For PRISM time series in SUB512 there are typically 3 to 5 groups.

The quantity we work with is the **group difference** (also called CDS, correlated double sampling): the level at one read minus the level at the read before. It is the amount of new signal recorded between two reads. If the light is steady and the pixel were ideal, every group difference of a ramp would be equal. Group differences are the natural unit for this problem because each one is measured with its own noise, and each one tells us how the pixel behaves at a particular fill level.

Levels are counted in DN (data numbers; about one electron each). A typical pixel is full at 49 to 56 kDN (thousand DN). TRAPPIST-1's brightest pixels fill at 52-54 kDN, partway through the ramp.

## 2. Why a ramp bends: the response curve

The voltage of a pixel measures charge divided by capacitance. As charge accumulates, the region that collects it (the depleted region of the diode) gets thinner, the capacitance grows, and each new electron changes the voltage a little less. The recorded level therefore falls behind the true amount of charge collected. This is the classical **non-linearity**, and it is a property of each pixel and its level, not of where the light comes from.

We describe it by one **response curve**: given a recorded level X, how much charge Q was actually collected. Applying the curve to each read turns recorded levels into collected charge ("linearises" the ramp).

![Figure 1. One of TRAPPIST-1's brightest pixels (column 161, row 15, visit 1331 o001), which reaches 37 kDN at the end of the ramp. Left: the recorded level bends away from a straight line; the response curve straightens most of it. Right: the same in group differences. The recorded group differences fall by 17% over the ramp although the star is constant. After the response curve they still fall by 5%: that remaining loss is charge collected by this pixel's neighbours (section 3), not missing charge.](prism_multi/doc/model_overview/fig1_ramp.png)

The curve we find is stronger than the pipeline's default (CRDS reference file 0022): at 40 kDN about 12% of the charge is not recorded, against 7.3% in CRDS 0022. Near 50 kDN the loss reaches about 17%. An older ground-test file (CRDS 0024, taken in a window mode under different conditions) sits on the other side. We find our curve by asking the data a direct question: which curve makes the group differences of constant stars agree, once the charge that moves between pixels is also accounted for?

![Figure 2. Fraction of the collected charge that is not recorded, as a function of the recorded level. Orange: our response curve, fitted on stars without TRAPPIST-1 and WASP-39, up to 50 kDN. Dashed: the median over pixels of the two CRDS reference files. Grey band: the range in which the pixel nearest to full starts to spill (section 4).](prism_multi/doc/model_overview/fig2_curve.png)

**Why not lamps.** The internal calibration lamps illuminate the whole detector rather evenly, so they cannot show what a narrow spectrum does: in a spectrum, a nearly full pixel sits next to much fainter ones, and that contrast drives the charge movement of section 3. Lamp ramps also carry a small persistence signal from the previous integration. We therefore use lamps only as a cross-check, never in the fit.

**Each pixel's own curve.** Pixels differ slightly. An optional term lets each pixel's curve be a little stronger or weaker than the common one; it improves the fit modestly but makes no difference to the transit tests below.

## 3. Charge that changes pixels

A PRISM spectrum is only a few pixels tall, so the brightest pixel of a column (one wavelength) can hold ten times more charge than its neighbours one or two rows away. That contrast changes where charge is collected:

- **Boundaries move.** The boundary between two pixels is set by the electric field inside the detector. As a pixel fills, its collecting region flattens, and its boundaries with its neighbours shift into it. Light that lands near the edge of the full pixel is then collected by the neighbour. In this model the boundaries move by an amount set by the difference in fill between the two pixels; the light that crosses depends on how much light falls near that edge, which we take from the shape of the spectrum across the rows.
- **Coupling to nearby pixels.** A small fraction of a pixel's new charge, growing with its level, is collected by the pixels one and two rows away, and to a lesser degree one column away.

**The collecting surface (after Argyriou et al. 2023).** The boundary movement is the picture Argyriou et al. (2023, A&A 680, A96) used for the brighter-fatter effect in the JWST MIRI detectors, built from 3-D electrostatic simulations. Imagine the detector as a landscape with one bowl (a potential well) under each pixel. A photo-electron freed anywhere rolls into the deepest bowl at that point, so the rims between bowls are the pixel boundaries. Stored charge makes a pixel's bowl shallower. Its rims then sit lower than its neighbours' rims, so the boundary slides into it: the pixel collects light from a smaller area, and the neighbours from a larger one. In our model every pixel has the same bowl shape, the depth lost grows with the pixel's level by one law fitted to the stars, and the light that changes hands is the light falling in the strip between the old and the new boundary. For the TRAPPIST-1 peak pixel of Figure 1, the collecting area shrinks by about 1% at the first group difference and 6.5% at the last (37 kDN). That growing loss, about 5%, is the decline left in Figure 1 after the response curve.

![Figure 3. The fitted collecting surface around TRAPPIST-1's peak (column 161, peak row 15, visit 1331 o001, fitted without TRAPPIST-1), at the first group difference (left, peak at 16 kDN) and the last (right, peak at 37 kDN). Top: the surface in 3-D, one well per pixel, depth changes exaggerated ten times. Second row: pixel boundaries, moves exaggerated ten times. Third row: collecting area gained (red) or lost (blue), in % of a pixel. Bottom: cross-section along the column at true scale; the peak's well is shallower and its rims, the boundaries, move in.](prism_multi/doc/model_overview/depletion_surface_trappist1_1331o001.png)

What we take from Argyriou et al. is the picture, not the simulation. We do not solve the electrostatics. We fit the depth law directly to the group differences of the stars. Three simplifications follow from what the data support:

- **Only the boundaries between rows move.** When boundaries between columns were also allowed to move, the fit preferred them fixed (aspect A_x/A_y → 0). Along a column the contrast between neighbours is large; across columns (neighbouring wavelengths) it is small, so there is little to move.
- **One law for every pixel.** Per-pixel differences enter only through the small per-pixel scale of the response curve.
- **No depth inside the detector.** Red light makes its charge deeper in the HgCdTe than blue light, so in principle the wells should deflect it differently along the spectrum. A version with a depth law that changes with column (wavelength) barely changed the fit below 38 kDN and was left out. It has not been retested near full.

The coupling terms (a pixel handing a fraction of its new charge to the pixels one and two rows away) are what this simple bowl picture misses: the field of a much fuller pixel reaches beyond its own edge.

Both effects **conserve charge**: what one pixel loses, its neighbours gain. That is the key to why they matter. If you sum all the rows of a column, the movement between rows cancels and only the response curve is left. If you weight the rows unequally, the movement does not cancel.

![Figure 4. The four regimes of the model, for the brightest pixel of a column and the rows above and below. 1: the response curve acts on each pixel by itself. 2: as the peak fills, its boundaries move in and its neighbours collect some of the light falling on it. 3: within about 15 kDN of full, a growing share of the peak's new charge goes straight up and down the column. 4: a full pixel passes on most of its new charge; we do not use the group differences around a full pixel.](prism_multi/doc/model_overview/fig3_mechanisms.png)

![Figure 5. TRAPPIST-1, column 161, five rows around the peak (row 15), with the model fitted without TRAPPIST-1. Top: group differences (black) and models. The peak (centre) loses signal over the ramp while the rows on either side gain: charge moving between rows. Bottom: model minus data. Grey and tan dashed: the CRDS curves alone, which treat each pixel on its own and miss by up to hundreds of DN. Light blue: CRDS 0022 with our charge movement. Dark blue: the same with the CRDS curve scaled by the 1.69 the data ask for. Orange and red: our model, without and with the per-pixel term. "Last valid level" is the highest level used in the fit for that pixel.](prism_multi/doc/model_overview/fig_gdiff_trappist1.png)

## 4. Close to full: the spill onset

Below about 38 kDN, sections 2 and 3 are the whole story. Above it, a new effect switches on: the barrier that keeps charge in the nearly full pixel weakens, and a growing share of the charge it collects spills straight into the pixels above and below. We describe this with a **spill fraction** that is zero below 36 kDN and rises steeply above it, reaching about 3% to each row neighbour at 50 kDN (so the peak keeps about 94% of its new charge). Like the boundary movement, the spill conserves charge. We first saw it as a pattern in the misfit of the model fitted below 38 kDN: the peak row recorded 1-3% less than predicted and the rows on either side recorded the difference.

![Figure 6. The fitted spill fraction: the share of a pixel's new charge that goes to each of its row neighbours (solid) and to both together (dashed), against the pixel's level.](prism_multi/doc/model_overview/fig4_spill.png)

## 5. Full pixels

Once a pixel is full, it stops recording new charge and passes most of it on, mainly along the column. This regime is not part of the current model. Instead, the model identifies full pixels and does not use group differences that could be affected by them:

- A pixel counts as full from the group difference in which its new signal drops below half of its first group difference (above 25 kDN). This catches pixels that fill partway between two reads, and pixels that fill well below 50 kDN (some pixels of very bright targets clamp at 42-48 kDN).
- From then on, group differences within 6 rows and one column of a full pixel are not used, and neither are group differences that end above the chosen ceiling (50 kDN).

So a pixel that fills during the ramp still contributes its earlier group differences. For a saturating TRAPPIST-1 column this typically keeps 2 to 4 of the 4 group differences.

## 6. How the model is learned

- **Data.** Median ramps of 23 PRISM SUB512 visits of targets of different brightness, pixel by pixel, in group differences. The model is fitted to the 17 visits of 13 targets other than TRAPPIST-1 (five visits) and WASP-39 (one), which are kept for testing.
- **Unknowns.** One response curve, the strength of the boundary movement and of the coupling as functions of level, the spill onset, and each pixel's light rate (how much light it receives). The light rate is fitted for each pixel separately, so the model never needs to know the spectrum in advance.
- **Noise.** Each group difference is weighted by its expected photon and read noise, with the correlation between consecutive group differences (they share a read).
- **Score.** How well the model predicts the group differences of the targets it has not seen.

## 7. How well it works

**Against the pipeline's correction.** Misfit of the group differences of the held-out targets, relative to our model below 38 kDN (1 = our model; lower is better):

| Treatment | Misfit relative to our model |
|---|---|
| CRDS 0022 curve, nothing else (pipeline) | 54 |
| CRDS 0024 curve, nothing else | 34 |
| CRDS 0022 curve + our charge movement | 11 |
| 1.69 × CRDS 0022 curve + our charge movement | 1.3 |
| Our model | 1 |
| Our model + per-pixel term | 0.6 |

Two conclusions: most of what the pipeline misses is charge moving between pixels, and once that is modelled, the data want a response curve about 1.7 times stronger than CRDS 0022.

**On transits.** The test that matters for a transit is simple: a transit dims every pixel of a column by the same fraction, so if the response is right, every group difference must give the same depth. We sum 3-column boxes over all rows (so the movement between rows cancels), measure the depth separately from each group difference, and compare.

- Columns peaking at 10-38 kDN: with our model the four group differences of TRAPPIST-1 agree to within 25 ppm (χ² 15 for 15 degrees of freedom); WASP-39 agrees too. With no correction they differ by 280 ppm from first to last; with CRDS 0022 they still drift by 120 ppm.
- Saturating columns, using only group differences that end below 50 kDN: with the curve fitted up to 50 kDN they agree within the noise (χ² 19 for 15). The curve fitted only below 38 kDN and stretched above it leaves a 300 ppm drift.
- Optimal extraction, with each pixel weighted by its expected noise, also passes up to 50 kDN and gives 15-25% smaller errors than plain box sums.

![Figure 7. Transit depth from each group difference minus the mean, TRAPPIST-1 (five visits pooled). Left: columns that never pass 38 kDN. Right: saturating columns, keeping the four group differences that end below 50 kDN. A correct response puts all points on zero.](prism_multi/doc/model_overview/fig5_transit.png)

## 8. What it does not do yet

- **Above about 52 kDN, nothing works yet.** Group differences that end that close to full, or next to a full pixel, have to be dropped. Using them needs a model of what a full pixel does with new charge (it passes most of it on, by a fraction that differs from pixel to pixel), which exists in an earlier version of the work but is not yet joined with this one.
- **Pixel by pixel near full.** Between 38 and 50 kDN the model is right on average but individual pixels near the peak scatter well beyond their noise, likely because each pixel fills at its own level (49-56 kDN) while the spill onset is the same for all. Box sums and noise-weighted extraction are not affected, because they weight the peak and its neighbours almost equally. Extraction that weights the brightest pixel much more than its neighbours (for example by the spectral profile with a flat noise) is affected and fails the transit test.
- **Small leftovers.** In saturating TRAPPIST-1 columns, the second group difference reads about 60-80 ppm deeper than the others. WASP-39's brightest columns pass at a 45 kDN ceiling but not quite at 50 kDN. The fitted sideways spill (between columns) comes out with the unexpected sign, so it may be absorbing something else.
- **The first group difference** carries the uncertainty of the level the pixel was reset to; for faint WASP-39 columns it shows a −435 ppm offset under every treatment, which the reset model has to handle.

**Practical recipe today.** Linearise with the response curve fitted to 50 kDN, sum or noise-weight the rows of each column, and keep each column's group differences while every pixel within 6 rows and one column is below 50 kDN and not full (45 kDN for the most conservative choice).

## Glossary

- **Group / ramp.** A non-destructive read of the detector / the series of reads in one integration.
- **Group difference (CDS).** Level at one read minus the level at the previous read: the signal recorded between them.
- **DN, kDN.** Data number (about one electron) and thousands of them.
- **Response curve.** The relation between the recorded level and the charge actually collected.
- **Full pixel.** A pixel that has stopped recording new charge (49-56 kDN for most pixels).
- **Spill onset.** The charge a nearly full pixel hands to its row neighbours before it is full.
- **Held-out targets.** TRAPPIST-1 and WASP-39, never used to fit the model.
- **ppm.** Parts per million of the flux; a transit depth of 1% is 10,000 ppm.
