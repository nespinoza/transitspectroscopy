# Recovering saturated PRISM data: where we stand and what to try next

Co-architect report, 4 November 2026. It is written for you and for the model that will execute
the work. I ran no new detector fits. I did run about 30 short read-only checks on data we
already had, plus a few small downloads, because they changed the recommendation. Section 3 and
the appendix say exactly what they were.

## Overnight results (4 November, added after running the laptop experiments)

**Short version:** the conservation estimator passes the main tests. It takes WASP-39 to about the noise in 0.2 um bins, and it
shows no break at the saturated band across 27 TRAPPIST-1 visits. Reads after a fill are still out of reach for depths, though the
physics of the hand-off is now measured. Everything here is rerunnable from `validation/prism_multi/brainstorm/e*.py`, with logs
in `validation/runs/prism_multi/brainstorm/logs/`.

### WASP-39 b against SOSS (E1)

Full light curves, 20-integration clipped-mean blocks, SOSS fitted in 0.01 um bins and put at the PRISM resolution, 0.86-2.06 um:

| Estimator | 0.04 um bins, scatter about a cubic | Expected from errors | 0.2 um bins, rms | Expected |
|---|---|---|---|---|
| Pipeline group cut (slopes only) | 154 ppm | 56 | 74 | 27 |
| Column sum, slopes only | 154 | 57 | not computed | |
| Column sum, reset as zero point, reads below 53 kDN | 74 | 49 | 29 | 21 |
| Same, reads below 50 kDN | 82 | 53 | 17 | 23 |

![WASP-39 b against SOSS](validation/prism_multi/doc/brainstorm/fig_n_wasp39.png)

- **My pass mark was scatter at most 1.3x the noise. It passes in 0.2 um bins and misses in 0.04 um bins (1.5x).** About 55 ppm per 0.04 um
  bin remains unexplained, and it doesn't change with aperture.
- **Four things got us here:** the reset as zero point; each column's own measured slope (a correction of about +-0.5%); a hot pixel replaced
  rather than dropped; and clipped means rather than medians, which cut the errors from about 60 to about 41 ppm.
- **The saturated band sits at the same SOSS offset as the unsaturated band** (about +120 and +157 ppm). A quadratic baseline shrinks that shared
  offset to about +50 and +20 ppm, so it's mostly baseline, not detector. It also raises the errors from about 40 to about 55 ppm.
- **Caution:** I chose the read limit and the slope correction while looking at SOSS, so these numbers are mildly optimistic. All the limits I tried
  give 71-88 ppm (0.04 um).

### TRAPPIST-1, all 27 SUB512 visits (E2)

Disk turned out not to be a problem: keeping only column sums took 131 MB. This found 48 transits. Planets are named by depth and duration, and
transit times confirm the two best-sampled: b fits one period to 0.3 min rms, e to 10 min. Transits in visits I couldn't fit cleanly were left out.

![TRAPPIST-1 spectra](validation/prism_multi/doc/brainstorm/fig_n_trappist.png)

| Planet | Transits | Saturated band minus its neighbours (ppm) | Slopes only |
|---|---|---|---|
| b | 14 | -72 +- 20 | -49 |
| e | 18 | -12 +- 14 | -1 |
| d | 6 | +61 +- 28 | +70 |
| h | 2 | +36 +- 34 | +61 |
| g | 2 | -64 +- 57 | -45 |

- **No common break at the saturated band.** The signs differ between planets, and e is flat to about 15 ppm. The smooth rise to the blue turned out to be mostly
  my fixed limb darkening (see the section above).
- **Paired test, free of any stellar signal:** the same transit with reads below 53 kDN minus reads below 30 kDN differs by +30 to +40 ppm in the saturated
  band, and by 1-9 ppm in a control band. So a detector effect remains at about 0.5% of the depth. That's near the requirement, not below it.
- **Event-to-event scatter is larger than the noise in the blue:** about 200 ppm in the saturated band (noise about 70), 120-145 in its neighbours (noise about
  60), and 60-80 in the control band (noise 50-65). It doesn't change with the read limit or with slopes against zero point. See the section above: it's slow noise in the light curves, not transit response.
- **Limits of this pass:** one fixed limb darkening for all bins, shapes from the white light with a nominal period, and a quadratic baseline. These depths test
  the detector; they aren't a final spectrum.

### The other experiments

| ID | Result | Verdict |
|---|---|---|
| E3 | Read-to-read depth against the slope prediction: within 0.2-0.6% of the depth in most deep transits; LP 791-18 reaches 1-3% | Mostly passes |
| E4 | FLAT4 stable over 2022-2026 to about 0.1%. A joint FLAT4 + FLAT5 curve flattens stellar sums less well than FLAT5 alone, so FLAT5 stays. FLAT4 sits 0.1-0.7% low at 1.0-1.3 um | One curve to 0.1% not met in the blue |
| E5 | Slit-edge a is 2.0-2.5e-6 at 1.8-2.8 um, 1.2-1.6e-6 with the fast lamp. Hot pixels in dark rows give coupling of 0.68 +- 0.11% horizontally, 0.58 +- 0.12% vertically, 0.07% diagonally | Coupling measured; a not settled |
| E6 | From noise, per DN: 0.61e-6 between rows, 0.64e-6 between columns, 0.24-0.30e-6 diagonally, about zero at two pixels. Effective row coupling 1.15e-6 | Isotropic. Half the slow slit edge (fails my 20% test); agrees with the fast edge |
| E7 | The column sum responds about 100x less to jitter than a single row before a fill, and starts to leak after one | Passes |
| E8 | Pixel matched filter: no noise gain, scatter 206 ppm against 75 | Stopped. The pixel law stays a diagnostic. The fair test of the free laws wasn't run |
| E9 | See below | New data found |
| E10 | See below | Stopped for depths |
| E11 | Column-sum slope after a fill against time since the fill: 6-7% scatter, noise 2%, need 1% | Stopped |
| E12 | No pedestal beyond 10 columns above about 0.5% of a 25-30 DN/group signal. Rows 5+ away in filled columns rise 1-3% at the last read. Background subtraction would hide a uniform pedestal | No sign of long-range glow |

### A correction: public ramps do resolve the hand-off (E9)

Section 2.5 says no public data resolve the hand-off in time. **That was wrong.** Fixed-slit flux calibrators in our exact mode go through it: PG 1057+719 (program
4497) has 250 groups at about 0.5 kDN per group and five trace positions over +-5 rows. TYC 4433 fills early and then has about 25 more reads. Measured with the lamp curve:

- **Before a fill** (36-53 kDN), the pixel's rate plus the gain in rows +-1 stays at 0.985-0.999 of its light. Charge is conserved to about 1%.
- **After a fill,** rows +-1 together take about 77% of the light, rows +-2 about 3%, and about 20% is lost. This stays steady for at least 70 groups.
- **Horizontal spill** at the ends of filled stretches is still inconclusive, with too few clean cases.

### One law for the whole hand-off (E10)

A capture strength that falls to zero at full well, a hop between rows and a little recombination (Model C, one dimension per column, `prism_onelaw.py`). Four numbers
fitted only to PG 1057 reproduce the pixel's rate and the gains in rows +-1 and +-2 from 36 to 54 kDN, including the sharp collapse at fill:

![One law against PG 1057](validation/prism_multi/doc/brainstorm/fig_n_pg1057.png)

Fitting WASP-39's absolute ramps instead gives nearly the same numbers, at about 60x the fill rate, so the law doesn't appear to depend on rate. **But its response to the
WASP-39 transit after a fill is still off by 10-30% per pixel, and depths using those reads scatter by 600-3000 ppm.** So it's a good description of the physics and not yet
useful for depths. My next suspect is that one dimension is too little, since a saturated row walks charge sideways. The fit has several near-equal solutions, so treat
the four numbers as indicative.

### Odds, revisited

| Outcome (from Section 5) | Odds I gave | Result |
|---|---|---|
| A near noise at 60-80 ppm per 0.04 um bin | 65% | 74-82 ppm, at 1.5x the noise: met in ppm, not in ratio |
| A at most 50 ppm per 0.04 um bin against SOSS | 35% | Not met |
| A about 30 ppm in 0.2 um bins | 60% | Met: 17-29 ppm |
| A meets the TRAPPIST-1 response requirement (about 0.5%) | 70-75% | Borderline: paired test gives about 0.5-0.8% of the depth |
| C about 1% response after a fill, current data | 25-35% | Not met in one dimension |
| D about 1% response after a fill | 20-25% | Not met (6-7%) |

### High priority for the new machine

In order:

1. **Per-integration reduction of all 27 TRAPPIST-1 visits and WASP-39.** Everything above uses blocks of 20 integrations. Keep full compact ramps, not only sums.
2. **Proper light-curve fits for TRAPPIST-1:** per-planet orbits, limb darkening by wavelength, overlapping transits fitted jointly, finer bins, flares handled per integration.
   Then test the star as the source of the blue scatter.
3. **E13: all 129 public SUB512 exposures.** More tests of E3, hold-out visits, and more calibrators. About 10 CPU-hours; the limit is disk, not CPU.
4. **E15: the transport law in two dimensions,** with the response in the loss, on all saturated columns, plus PG 1057 and TYC 4433. This is the next honest test of reads after a fill.
5. **E14: cosmic-ray charge steps,** which measure the response to stored charge alone.
6. **E17: posterior and bin covariance,** for the error budget of what gets published.
7. **E16 and E18** (learned flux, device simulation) only if step 4 shows they're needed.

Not machine-limited, but also still open: the unexplained 55 ppm per 0.04 um bin on WASP-39; the slit-edge a against the noise a; FLAT4's 0.1-0.7% in the blue; and E19. With PG 1057 in hand, E19 is
less urgent than I said, though it's still the only clean uniform-light case.

---

## TRAPPIST-1: proper fits and where the blue scatter comes from (4 November, added later)

This replaces the first TRAPPIST-1 pass in "Overnight results". Code: `validation/prism_multi/prism_trappist.py`, `trappist_final.py`, `trappist_star.py`, `trappist_fake.py`,
`trappist_stars_compare.py`, `trappist_step.py`; logs in `validation/runs/prism_multi/trappist/`. These fits use one duration shape per planet, limb darkening per wavelength band shared by all planets, a
wavelength map per visit, and overlapping transits fitted together. Of 48 transits, 40 are clean and named. Blocks are still 20 integrations.

![TRAPPIST-1 spectra](validation/prism_multi/doc/brainstorm/fig_t1_spectra.png)

**Corrections to what I said earlier:**

- **Most of the blue rise was my fixed limb darkening.** The spectra are much flatter now, though a rise remains below about 1 um.
- **The spectrum moves along the dispersion between visits, by up to about 5 columns.** The plain flux peak moves from column 110 to 104, and two column ranges agree. With per-visit wavelengths, the scatter in out-of-transit colour falls from up to 16% to about 3%. The map is tied to one reference
  visit, so a common offset of up to about 1 column is possible.

**Results (saturated band minus other bands, ppm, with total errors):**

| Planet | Transits | White depth | Minus neighbours | Minus 1.64-3 um | Repeatability chi2/dof, white errors -> total errors |
|---|---|---|---|---|---|
| b | 14 | 7445 | -100 +- 30 | +52 +- 26 | 1.10 -> 0.48 |
| e | 18 | 4953 | -32 +- 24 | +66 +- 21 | 1.91 -> 0.75 |
| d | 4 | 3787 | +6 +- 48 | +74 +- 42 | 3.28 -> 0.96 |
| h | 2 | 3446 | -2 +- 69 | -3 +- 60 | 1.89 -> 0.50 |

Total errors below 1 suggest the slow-noise term is somewhat too large. Errors of the mean per 0.08 um bin are 33-49 ppm for b and e.

**Where the blue scatter comes from.** My first explanation, spots on the transit chord, doesn't fit:

- The scatter is about the same in ppm for b and e, though their depths differ by 1.5x; contamination of the chord should scale with depth.
- Same-visit b and e transits don't correlate in the blue (r = -0.20 in the saturated band), and the scatter doesn't follow out-of-transit colour (r = +0.01) or trace position (r = +0.19).
- **Fake transits at times with no planet show the same scatter.** So it's slow noise in the blue light curves, and it has nothing to do with how transits respond. Including it brings repeatability to about 1.

| Fake transits, 1.0-1.32 um relative to 2.2-3.0 um | Scatter (ppm) | In units of white noise |
|---|---|---|
| WASP-103 (F) | 65 | 1.3 |
| Kepler-167 (K) | 73 | 1.1 |
| Teegarden's star (M7), fills at a similar rate | 73 | 1.6 |
| TRAPPIST-1, program 6456 | 84 | 2.3 |
| TRAPPIST-1, program 9256 | 250 | 7.4 |
| TRAPPIST-1, program 12492 | 497 | 16.8 |

Since other stars in the same columns, including one that fills pixels similarly, don't show it, and it changes a lot between TRAPPIST-1 programs, I attribute it to the star's own slow blue variability. That's an inference from a modest sample (95 fake epochs, overlapping), and I haven't identified the mechanism. Removing a drift along the dispersion doesn't help; that drift is only about 0.0025 columns.

**The step just past 1.32 um is not the detector.** It sits at the edge of the band where pixels fill, so I tested it. It survives with reads below 30 kDN only, and it stays at the same wavelength in visits shifted by several columns. It's about twice as large in b as in e. That fits a stellar water band, or the planets, not saturation.

**Still open:**

- Visits with large shifts look about 100-190 ppm deeper at 1.06-1.1 um than the others, in both b and e. With only 5 transits each and this slow noise, that's about 2 sigma; I don't know if it's real.
- Saturated band minus 1.64-3 um is +50-75 ppm in b, e and d, without clearly scaling with depth. The read-limit test gives +30-40 ppm, so part of this may be the detector.
- In the same-visit test, b and e do correlate at 3.0-4.2 um (r = +0.71, p about 0.002 before allowing for five bands). I haven't looked into it.
- I used fixed limb-darkening bands and a quadratic baseline, and I didn't model flares beyond masking them. Slow noise should go into the fit properly, with a noise model rather than as an added error.

---

## WASP-39 b: what the 55 ppm is (4 November, added later)

Code: `validation/prism_multi/wasp39_excess.py`, `wasp39_kappa.py`, `wasp39_pattern.py`, `wasp39_kappa_transfer.py`, `brainstorm/lamp_pixel_test.py`; logs in
`validation/runs/prism_multi/brainstorm/logs/`. All per column, 0.86-2.06 um, cubic removed, SOSS at PRISM resolution (68 columns).

![WASP-39 per column](validation/prism_multi/doc/brainstorm/fig_w39_columns.png)

**In short:** the excess is about 100 ppm per column, independent from column to column, and steady through the visit. It isn't charge moving between neighbouring columns. I haven't removed it. It averages down with bin width, reaching about 19 ppm at 12 columns.

| Columns summed | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| Scatter (ppm) | 121 | 88 | 72 | 61 | 47 | 40 | 27 |
| Expected from errors (ppm) | 65 | 46 | 38 | 33 | 26 | 23 | 19 |
| Excess (ppm) | 102 | 75 | 61 | 51 | 39 | 32 | 19 |

- **Not exchange between columns.** Exchange would make neighbours anticorrelated and cancel quickly when summed. Lag-1 correlation is +0.07, and the excess falls about as 1/sqrt(n).
- **Steady, not noise.** Odd and even blocks agree per column (r = +0.66). SOSS is shared between them, so this can't separate a detector pattern from an error in the truth.
- **Partly repeats elsewhere, without SOSS.** About a running median, the pattern correlates with WASP-6 (r = +0.59), which has a similar depth and mostly the same reads, but barely with WASP-19 (+0.04) or HATS-72 (+0.22), which are noisier and have different reads. Both WASP-39 and WASP-6 are G stars, so a sharp stellar feature isn't excluded.
- **The per-column slope factor is real and needed.** I suspected it was injecting the scatter, and it isn't: without it the scatter is 177 ppm against 121, and smoothing it makes 1 and 5 columns worse (5 columns: 53 becomes 59-66). Its pattern repeats between visits (r = 0.72-0.87).
- **It works best where it is well measured.** Scatter by reads used:

| Reads | Columns | Raw | With factor | Noise |
|---|---|---|---|---|
| 2 (0.94-1.5 um) | 33 | 185 | 142 | 64 |
| 3 | 17 | 166 | 73 | 61 |
| 4 | 6 | 179 | 108 | 65 |
| 5 | 12 | 158 | 110 | 75 |

With 3 reads the slope against the factor is 0.98 and the column is close to noise. With 2 reads the factor rests on a single difference of two increments. The 4 and 5 read columns are few and also above noise, and in the figure they drift together (low at 1.75-1.85 um), so read count isn't the whole story.

**Attempts that didn't remove it:**

| Attempt | Result |
|---|---|
| Per-pixel curves from the lamp | Worse: 154 ppm. The lamp reaches only about 16 kDN in the two-read columns, so this is an extrapolation, and it doesn't repeat between epochs (r = +0.16). Where the lamp reaches 40 kDN (4-5 reads) the factor's pattern halves, but the residual doesn't change. |
| Subtracting the pattern of other visits | No gain: best slope 0.33-0.35, scatter 112-115 ppm. |
| Lower read limit | 5-column scatter 53/29 at 53 kDN, 44/39 at 40 kDN, 55/45 at 32 kDN. The excess shrinks at 40 kDN, but noise grows to match. |
| Slope factor's fine pattern from WASP-19, where 16 of those columns have 3 reads | 157 to 135 ppm in those columns. A small gain, on one visit and few columns. |

**What this means:**
- For WASP-39 at 0.04 um (about 3-5 columns) this limits the comparison at about 40-60 ppm. In wider bins it matters less.
- If the error is a fractional response error, as the slope factor is, it scales with depth: 0.5% of TRAPPIST-1 e's 5000 ppm is about 24 ppm per column and about 10 ppm over 5 columns, below the noise there. Tested in the follow-up below.

**Follow-up with the FLAT4 lamps and TOI-4010 (supersedes the "what this means" list above where they differ).** Code: `brainstorm/flat4_pixel_test.py`, `flat4_clean_test.py`, `two_read_transfer.py`, `depth_scaling.py`.

- **The "16 kDN" above is true of the slow FLAT5 ramps only.** The six FLAT4 exposures on disk reach about 15 kDN at their second read in columns 89-105, 38 kDN in 105-121, and 53 kDN in 121-180. Their per-pixel patterns repeat very well between epochs (r about 0.99 where clean).
- **FLAT4 per-pixel curves help a little.** Only columns 105-121 can be used cleanly: scatter 140 to 127 ppm (noise 61). The lamp does see part of the star's factor there (r +0.50, slope 0.76).
- **Columns 121-180 can't be used this way.** At 53 kDN a second-power correction per pixel makes raw depths worse (160 to 261 ppm in 121-150). I assumed this was the knee; the pattern doesn't follow the pixel's second read (r about 0), so the reason isn't established.
- **Columns 121-133 are already at the noise** (56 ppm against 57), and don't repeat in WASP-6 (r +0.05).
- **The truth isn't the cause in the two-read columns.** Changing the SOSS line width from 1 to 4 pixels leaves columns 89-121 at 141-144 ppm.
- **Most of the two-read excess is shared with WASP-6.** r = +0.78 in columns 89-105 and +0.54 in 105-121. The shared part is about 105 ppm of about 127. Subtracting WASP-6 directly gains nothing at slope 1 (142 to 141 ppm) because its noise comes along; at the best-fit slope it gives 120.
- **It isn't fixed in ppm.** Two TOI-4010 visits (K star, depths 960 and 4671 ppm, same two-read columns) show nothing: pattern 79 ppm against 73 of noise. Amplitude ratio to the shared pattern is -0.05 (95%: -0.25 to +0.20); a pattern fixed in ppm would give 1.00, a fractional one 0.10.

**What this means now:**
- The pattern scales down with depth or is specific to those two systems. Both are G stars with hot giant planets, so a stellar or planetary sharp feature isn't excluded. This test can't separate it from a fractional response error.
- Either way, it doesn't carry over at fixed ppm to shallow transits. At a fractional 0.5% it would be about 24 ppm per column on TRAPPIST-1 e, and TRAPPIST-1 has 3-5 reads in these columns rather than two. It shouldn't limit TRAPPIST-1.
- E19 is weaker as a fix for this excess. Where lamp data exist, they recover only a small part. It can't be ruled out, since the lamp stops near 38 kDN and the core reaches 50 kDN. The case for E19 now rests on the reads after a fill, not on this.
- For WASP-39, more same-read visits (TOI-4010 doesn't help) or a separation of the G-star explanation would be the next step. One way: a K or F star with a deep transit and two reads in these columns.

---

## WASP-39 b with juliet: PRISM against SOSS (4 November, added later)

Full description: `validation/prism_multi/doc/wasp39_juliet_model.pdf`. Code: `validation/prism_multi/wasp39_juliet.py`, `wasp39_juliet_all.sh`, `wasp39_juliet_plot.py`, `wasp39_juliet_report.py`; products in `validation/runs/wasp39/juliet/` (`spectra.npz`, `stats.txt`).

![WASP-39 juliet spectra](validation/prism_multi/doc/brainstorm/fig_w39_juliet.png)

Same model for both, in 0.04 um bins, each fitted with dynesty's dynamic nested sampling: free depth, free quadratic limb darkening, multiplicative exponential trend, Matern-like celerite GP on time, free jitter. Period, a/R* and inclination fixed and shared; mid-time from each white-light juliet fit. SOSS goes through the PRISM line profile. Note for juliet: this kernel's `GP_sigma` is in relative flux, not ppm.

**In short:** PRISM and SOSS agree within the errors over the band where the core saturates, with no break at the saturated band. The scatter between them hasn't fallen, though: the errors grew until they cover it.

| Band (um) | Bins | Weighted mean difference (ppm) | Scatter (ppm) | Expected (ppm) | chi2 about a constant |
|---|---|---|---|---|---|
| 0.62-0.86 | 5 | +132 +- 37 | 87 | 82 | 5.1/4 |
| 0.86-2.06 | 29 | -26 +- 15 | 82 | 80 | 27.6/28 |
| 1.00-1.32 (saturated) | 8 | mean -20 | 62 | 78 | not computed |
| 2.06-2.80 | 18 | -15 +- 34 | not computed | not computed | 10.9/17 |

- **Errors grew.** Median PRISM error at 0.86-2.06 um is 68 ppm with juliet and 42 ppm with least squares and fixed limb darkening. The scatter is 82 ppm, where the least-squares version gave 74-82 about a cubic. So the 55 ppm excess is now covered by the errors; it has not been removed.
- **0.2 um bins, 0.86-2.06 um:** 49 ppm scatter against 37 expected, treating bins as independent, which SOSS bins aren't quite. That's larger than the 17-29 ppm of the least-squares version. Free limb darkening per bin is one candidate, and the SOSS reference also differs (sharp bins then, line profile now); neither is tested.
- **Offset in the blue.** Below 0.86 um PRISM is 132 +- 37 ppm deeper than SOSS. This is SOSS order 2, and I don't know the cause.
- **Limb darkening agrees without being tied together.** q1 at 0.86-2.06 um: medians 0.141 and 0.140, r = 0.96, rms difference 0.014.
- **PRISM extends the spectrum** to 4.34 um, with a sharp rise at 4.2-4.34 um, as expected for CO2. No SOSS comparison exists past 2.8 um.
- **Not tested:** the shared orbit is fixed, and the first 1000 integrations of PRISM are skipped.

## WASP-39 b against the published PRISM spectra (4 November, added later)

Code: `validation/prism_multi/wasp39_literature.py`, `wasp39_benchmark.py`, `wasp39_red_check.py`; numbers in `validation/runs/wasp39/juliet/literature.txt`, `benchmark.txt`, `red_check.txt`. Published data: Rustamkulov et al. 2023 (Zenodo 7388032), Carter et al. 2024 (Zenodo 10161743; only the spectra were fetched). Neither is in the repository.

![Published PRISM spectra](validation/prism_multi/doc/brainstorm/fig_w39_literature.png)

**Below 2.8 um, this work is closest to SOSS.** Difference from the same SOSS reference, 0.86-2.06 um, 0.12 um bins, one level removed:

| Spectrum | Scatter (ppm) | Expected (ppm) | chi2 / 9 |
|---|---|---|---|
| This work | 52 | 45 | 11.8 |
| Tshirt | 93 | 47 | 37.0 |
| FIREFLy | 103 | 45 | 52.2 |
| Tiberius | 130 | 47 | 91.1 |
| Eureka | 160 | 44 | 129.2 |

The comparison favours this work in two ways: its PRISM and SOSS share a fit model, orbit and line profile, while the published spectra have their own, and their grids (0.05-0.07 um near 1.2 um) are binned by a plain mean. So part of the gap may not be data quality.

**From 2.8 to 4 um this work is 140-300 ppm shallower than all four, which agree with each other.** Weighted mean differences, published minus this work:

| Spectrum | 2.5-2.8 | 2.8-3.2 | 3.2-3.6 | 3.6-4.0 | 4.0-4.3 |
|---|---|---|---|---|---|
| Rustamkulov, range of four | +138 to +256 | +175 to +190 | +278 to +301 | +116 to +163 | -21 to +88 |
| Carter G395H, fixed LD | +482 | +59 | +271 | +156 (NRS1), +100 (NRS2) | -19 |
| Carter NIRCam, fixed LD | +27 | -31 | +142 | -19 | no data |

What was tested:

- **Not sky in the slit, reset anchoring, or read limit.** Rows +-3 to +-7 agree within about 20 ppm; slopes-only behaves the same.
- **Not juliet alone.** The tilt is also in the least-squares fits. A quadratic baseline moves all bands by about 170 ppm, and matches the juliet level closely, so absolute levels between studies mean little.
- **The non-linearity curve matters, and the slope factor corrects it.** With the CRDS 0024 mean curve, raw depths follow the published shape, about 140-250 ppm above them at all bands from 1.64 to 4.3 um. The ramps then aren't straight: its factor is about 1.009 at 2.8-4 um. After the factor, lamp and 0024 agree: mean -31, rms 39 ppm per bin.

**Reading (a hypothesis, not established):** a CRDS-linearised PRISM spectrum may be inflated by up to about 1% (about 200 ppm) at low charge in the red, because the curve isn't straight there, and the published reductions used CRDS corrections. NIRCam supports this at 2.8-3.2 and 3.6-4 um, within about 30 ppm. But at 3.2-3.6 um NIRCam and G395H also sit 140-305 ppm above this work, and G395H is 60-270 ppm above it across the band, so this work could also be low. I didn't read which linearity files each published reduction used, and modes have their own offsets.

**To settle it:** run a CRDS-curve PRISM through the juliet model, and compare with G395H and NIRCam over 2.8-4 um with one common level per mode.

---

## WASP-39 b: does the limb darkening parametrisation explain the red offset? (4 November, added later)

Suggested test: Coulombe, Roy & Benneke (arXiv:2409.03812), who find that Kipping's q1, q2 bias radii low when limb darkening is weak, by about 0.8 sigma. All 150 bins were refitted with u1, u2 uniform on [-3, 3], other settings unchanged. Code: `validation/prism_multi/wasp39_ld_compare.py`, `wasp39_ld_sensitivity.py`; numbers in `validation/runs/wasp39/juliet/ld_compare.txt`, posteriors `post_*_u.npz`.

![u1 u2 fits](validation/prism_multi/doc/brainstorm/fig_w39_juliet_u.png)

**It doesn't explain the offset in these fits.** That bias would make the u1, u2 depths deeper. In the red they move slightly the other way, so the gap widens a little:

| PRISM band (um) | Median change, u1,u2 minus q1,q2 (ppm) | Share of posterior physical | Gap to Rustamkulov, q1,q2 to u1,u2 (ppm) |
|---|---|---|---|
| 2.8-3.2 | -38 | 0.73 | +175-190 to +219-234 |
| 3.2-3.6 | -10 | 0.84 | +278-301 to +293-315 |
| 3.6-4.0 | -19 | 0.53 | +116-163 to +141-188 |

- **Limb darkening is detected per bin.** u1 + u2 is about 0.22 with a posterior width of about 0.04 at 3.2-3.6 um, so these 0.04 um fits aren't at zero limb darkening, where the paper's bias is largest. Fits at finer bins could behave differently.
- **Closing the gap by limb darkening alone:** from the posteriors, depth changes by about -1850 ppm per unit of u1 + u2 at 3.2-3.6 um. +300 ppm would need u1 + u2 of about 0.06, or 4.5 sigma per bin. At 2.8-3.2 and 3.6-4.0 um it takes about 2 sigma per bin. Linear estimate.
- **PRISM - SOSS is unchanged at 0.86-2.06 um:** chi2 27.9/28, against 27.6/28. 0.2 um bins: 50 ppm against 49.
- **SOSS at its red end moves:** -32 ppm at 2.5-2.8 um, and the last bins move much more (2.82 um by more than +300 ppm, with a very large error). Scatter at 2.06-2.8 um against PRISM rises from 153 to 174 ppm.

Still possible: fixed limb darkening at published values. Carter et al.'s own fit-to-fixed differences are about 40-90 ppm in these bands, so that would be a partial effect at most.

---

## WASP-39 b: published PRISM light curves fitted with the same juliet model (5 November, added later)

Data: Zenodo 7388032 (Rustamkulov et al. 2023, per column and integration) and 10161743 (Carter et al. 2024, 147 channels; 98 used). Code: `validation/prism_multi/wasp39_lit_map.py`, `wasp39_lit_prepare.py`, `wasp39_lit_all.sh`, `wasp39_lit_compare.py`; numbers in `validation/runs/wasp39/juliet/lit_compare.txt`, `lit_map.json`. All 474 fits succeeded.

![Same model](validation/prism_multi/doc/brainstorm/fig_w39_lit_fits.png)

Same blocks, same q1/q2 priors, exponential + GP, jitter, orbit and sampler. For the four Rustamkulov sets, the same columns in the same 0.04 um bins, with the same flux weights. Column and time mapping come from shared photon noise (r 0.6-0.7 at the right column, about 0.03 one away). Differences: their formal errors aren't published, so point-to-point scatter is used; Tiberius has 973 blocks, not 1024; the slope factor applies only to ours; Carter channels stay as published and aren't on our bins.

**The red gap is in the light curves, not the fits.** Same model, minus our PRISM (ppm):

| Reduction | 1.64-2.06 | 2.06-2.5 | 2.5-2.8 | 2.8-3.2 | 3.2-3.6 | 3.6-4.0 | 4.0-4.34 |
|---|---|---|---|---|---|---|---|
| FIREFLy | +43 | +47 | +132 | +147 | +264 | +198 | +137 |
| Eureka | -41 | +47 | +144 | +265 | +307 | +211 | +175 |
| T-shirt | +10 | +30 | +120 | +174 | +236 | +148 | +89 |
| Tiberius | +5 | +1 | +104 | +183 | +168 | +54 | -62 |
| Carter | +22 | +63 | +166 | +169 | +259 | +202 | +134 |

- This also removes the fairness caveat on the earlier comparison with SOSS: the published curves now share our model, bins and SOSS. Below 2.8 um this work is still closest:

| 0.86-2.06 um, against SOSS | Scatter (expected) | chi2 / 28 | 0.2 um bins, scatter (expected) |
|---|---|---|---|
| This work | 82 (80) | 27.6 | 49 (37) |
| FIREFLy | 154 (94) | 83.0 | 70 (43) |
| T-shirt | 163 (101) | 72.6 | 77 (49) |
| Tiberius | 156 (90) | 93.5 | 77 (42) |
| Eureka | 170 (104) | 79.3 | 107 (50) |

- **Fit choices do matter for levels.** Carter's published PRISM sits 46 to 273 ppm above its own curves refitted here (median about 180), depending on the band; refitted, it joins the Rustamkulov group.
- **Reductions differ by up to about 240 ppm at 3.6-4.3 um under one model,** with Tiberius lowest. So reduction choices alone move this band.
- **Limb darkening agrees** across all of them under this model (q1 about 0.05 at 3.2-3.6 um), so it isn't what separates them.

**Next:** the CRDS-curve light curves through this model. Prediction from the least-squares test: raw CRDS should land on the published group, and the slope factor should bring it back to ours.

---

## WASP-39 b: the red offset follows the non-linearity curve (5 November, added later)

Our estimator with the CRDS 0024 mean curve, through the same juliet model, 94 bins, without the slope factor; the factor is applied after the fit. Code: `validation/prism_multi/wasp39_crds_prepare.py`, `wasp39_crds_all.sh`, `wasp39_crds_compare.py`; numbers in `validation/runs/wasp39/juliet/crds_compare.txt`.

![CRDS test](validation/prism_multi/doc/brainstorm/fig_w39_crds_test.png)

**The prediction held both ways.** Mean of FIREFLy, Eureka, T-shirt, minus each (sign flipped from the log for reading here: published minus estimator, ppm):

| Our estimator | 2.5-2.8 | 2.8-3.2 | 3.2-3.6 | 3.6-4.0 | 4.0-4.34 |
|---|---|---|---|---|---|
| CRDS curve, no factor | -59 | -33 | +21 | -34 | -79 |
| CRDS curve + factor | +104 | +160 | +212 | +126 | +5 |
| Lamp curve + factor | +132 | +195 | +269 | +186 | +134 |

- The factor is 1.007-1.010 at 2.5-4 um with the CRDS curve: the ramps aren't straight at 3-12 kDN, and it's about 1.000 with the lamp curve.
- The two curves agree after the factor: per bin rms 18 ppm at 2.8-4 um, mean +35 to +60. At 4.0-4.34 um the difference is larger, +129 ppm.
- Per-bin differences from the published curves don't shrink (rms 85-95 ppm either way), so only the level is explained. Other reduction differences remain. Tiberius is not explained at 3.6-4.34 um.

**SOSS, independently, prefers the corrected versions:**

| Against SOSS | 0.86-2.06 um: mean, chi2/28 | 0.94-1.5 um: chi2/12 | 2.06-2.8 um: mean, chi2/17 |
|---|---|---|---|
| Lamp + factor | -26, 27.6 | 9.7 | -15, 10.9 |
| CRDS + factor | -33, 40.4 | 12.6 | +13, 11.3 |
| CRDS, no factor | -56, 111.5 | 38.4 | +107, 13.3 |

So the factor removes most of the damage from the CRDS curve, and the lamp curve is better still. SOSS has its own correction and stops at 2.8 um, and its last bins are unstable.

**Reading:** a CRDS-like curve without a response correction makes PRISM about 1% too deep (about 200 ppm) at 2.5-4 um, where charge is low. The published curves' level at 2.8-4 um matches that. Not established: which linearity file and version each reduction used (this test uses the 0024 mean, not per pixel), and whether charge really grows linearly in time, which the factor assumes. The lamp curve supports it, since it straightens these ramps without being fitted to stars.

**Next, not started:** G395H with our pipeline. SUB2048 FLAT3 lamps exist (programs 1123, 6647, 9275), reach unknown. 4.27 GB per detector, one segment at a time. NIRCam: much more work, lamp availability unknown.

---

## WASP-39 b: zero point and pipeline ramp fit (6 November, added later)

All with the lamp curve and the same juliet model, 94 bins each, all fits succeeded. The pipeline fit is stcal OLS_C with optimal weighting, on our linearised, cleaned blocks with a 53 kDN limit; it is not the full pipeline. Code: `validation/prism_multi/wasp39_zero_prepare.py`, `wasp39_zero_all.sh`, `wasp39_zero_compare.py`; numbers in `validation/runs/wasp39/juliet/zero_compare.txt`.

![Zero point](validation/prism_multi/doc/brainstorm/fig_w39_zero.png)

| 0.86-2.06 um, against SOSS | Scatter (expected) | chi2 / 28 | 0.2 um bins |
|---|---|---|---|
| Pipeline fit, limit per pixel | 3395 (197) | 13319 | 1467 (90) |
| Free intercept, no factor | 194 (85) | 147.6 | 69 (38) |
| Pipeline fit, column limit, no factor | 192 (86) | 147.1 | 71 (38) |
| Free intercept + factor | 103 (85) | 42.4 | 50 (39) |
| Pipeline fit, column limit + factor | 103 (86) | 43.2 | 55 (38) |
| Zero point + factor (current) | 82 (80) | 27.6 | 49 (37) |

- **Ranking:** a limit per column is required; then the slope factor; the zero point and the lamp curve add smaller gains; the ramp-fit algorithm hardly matters.
- **Limit per pixel:** about +6000 ppm at 0.86-1.64 um, up to about +10000; fine beyond about 1.9 um. Corrects my earlier guess that flagging changing between blocks or stcal's weights were to blame: a plain line per pixel gives the same, and only 9 pixels change groups.
- **Zero point:** errors 62 against 72 ppm at 0.86-1.32 um. But larger at 1.64-2.8 um (for example 71 against 65, 138 against 122), possibly slow zero-level noise, not established. Mean against SOSS is -26 +- 15 with it, -1 without. 0.2 um scatter unchanged.
- **Red offset:** free intercept moves 2.8-4 um by -57 to +17 ppm per band; it isn't the cause.
- **Corrected claim:** the summary PDF said the zero point is what lets two-group columns give a measurement. Not so: a free line through two groups works too, with more noise. Fixed.
- **Credit:** Rustamkulov et al. and Carter et al. already flag whole columns (Carter et al., Extended Data Figure 6 caption). Our CRDS, no-factor run has that limit and sits at their level, so the limit alone isn't the gain.

---

## WASP-39 b: can groups past the 53 kDN limit be recovered? (6 November, added later)

Code: `validation/prism_multi/wasp39_above_limit.py`, `wasp39_above_limit2.py`, `wasp39_above_limit3.py`; numbers in `validation/runs/wasp39/juliet/above_limit*.txt`. Least-squares fits, not juliet.

![Response](validation/prism_multi/doc/brainstorm/fig_w39_above_response.png)

**Not with the data we have.** The transit-as-slower-ramp argument doesn't need straight ramps, and past the limit the response is stable within a visit, but we can't learn it per column to the precision needed.

| Attempt, 0.86-2.06 um against SOSS | chi2 / 28 |
|---|---|
| Current, limit 53 kDN | 48.8 |
| Limit 56 kDN with the slope factor | 33541 |
| Limit 70 kDN (all groups) with the slope factor | 86779 |
| All groups, response learned from other columns of similar charge | 23610 |

- **Dimming past the limit falls in steps,** measured to about 0.2% in stacked columns: for columns 105-121 relative to group 1, 1.00, 1.00, 0.86, 0.85, 0.70. The slope from increments predicts 1.00, 0.96, 0.91, 0.82, 0.72: off by several percent. Five groups are too coarse for that, and the steps follow fills.
- **No simple law:** at equal charge in group 1, columns differ by 5-10%. A 5% response error is about 1000 ppm.
- **No transfer between stars:** WASP-39 against WASP-6, two-group columns: r 0.02-0.31 at group 3, 0.10-0.13 at group 4, differences 5-10%.
- **Within one transit it's circular:** a column's own response comes from its usable groups, so late groups then add no independent depth.
- **Lamp:** uniform light can't reproduce a star's sharp profile, so it wouldn't give this response (reasoned, not tested).

**Best case if the response were known exactly (WASP-39, 1.0-1.32 um):** noise per block 525 to 432 ppm with weights set at 30 blocks, or 538 to 317 with weights set per block; at 30 blocks 84 to 44 ppm. These are upper bounds: the weights are fitted to the same noise with few samples, and the 120-block values rest on few points after a quadratic baseline. An earlier fit with a learned response showed almost no change in depth error (42 to 41 ppm), which isn't reconciled with this.

**TRAPPIST-1 (one visit, response borrowed by charge from WASP-39, noise only):** noise ratio 0.84 at 1.0-1.32 um, 0.94-0.99 elsewhere. Small gain.

**Idea not tested:** a star with many transits at the same pointing shares a response across transits, so late groups could add information as transits accumulate. TRAPPIST-1 visits shift by up to 5 columns, and the gain is small.

---

## Back to a per-pixel model: what the slope factor really is (6 November, added later)

Code: `validation/prism_multi/pixel_causes.py`, `pixel_decompose.py`, `pixel_core_curves.py`; numbers in `validation/runs/prism_multi/pixel/`. Least-squares fits per column, WASP-39 held out, no SOSS in any calibration.

**The factor's column pattern is one pixel per column, the brightest.** In columns 89-121, curvature between groups 1 and 2, pattern between columns:

| Row | Pattern sd (DN) | Share of the column's pattern variance | r, WASP-39 against WASP-6 |
|---|---|---|---|
| 14 | 138 | -0.04 | +0.97 |
| 15 (brightest) | 400 | +1.03 | +0.98 |
| 16 | 55 | 0.00 | +0.94 |
| Total | 351 | | +0.95 |

So it isn't column-level physics, and it's fixed to the detector. Sharing with neighbours isn't what varies between columns (row 15 against 14: r -0.43).

**Ruled out:** a zero-level error per pixel. Lamp-measured map: pixel MAD 20 DN, mostly noise (epochs r 0.43); about 75 DN per column, 0.16% of a two-group sum, against a 0.8% factor pattern. Applying it leaves the pattern in place (r 0.95).

**Stars constrain these pixels.** 18 visits; row 15, columns 89-121: 72 samples per pixel, all 5 kDN bins to 50 kDN, 20 samples above 30 kDN from 12 visits. Rows 14 and 16 have about 2 samples above 30 kDN, so their fine structure at high charge isn't constrained.

**Curves from other stars (12 visits, trace on row 15, only departure from neighbouring columns applied; two parameters per pixel):**
- Disjoint sets of stars agree: r 0.77, 0.81, 0.89 at 20, 30, 40 kDN; sd 1.2-1.5% at 40 kDN. It's a real pixel property.

| Held-out WASP-39, per column | No factor (ppm) | With factor (ppm) | Factor pattern |
|---|---|---|---|
| Shared curve | 177 | 121 | 0.80% |
| Core pixel curves, row 15 | 158 | 108 | 0.48% |
| Core pixel curves, rows 14-16 | 350 | 141 | 1.90% (unconstrained high charge) |

Noise is 65 ppm. By usable groups, row 15: pattern 0.76 to 0.46% (2), 0.68 to 0.47% (3), 0.71 to 0.10% (4). With factor: 142 to 124, 73 to 66. **Partial:** in 5 column bins with no factor it's worse, 83 to 96 ppm, and no-factor scatter is still 2.4x noise.

**Reading of our old per-pixel models.** They were already differentiable (JAX), so autodiff alone isn't what's new. They fitted absolute counts including groups after a fill, with per-pixel sharing freedom degenerate with non-linearity (correlation -0.84), and were never asked to match transit response.

**Proposed model (Ferrer-Chavez et al. 2026 style, all on existing data):**
1. Pre-calibrate shared parts, not on the science target: lamp curve, sharing from FLAT4 noise and slit edge.
2. Per-pixel departures: low-dimensional (CRDS shows about 3 shapes), hierarchical prior so poorly reached pixels stay near the mean; L1 loss; below the fill only.
3. Train on transit response too: dimming per pixel and group equals the model's Jacobian (jvp) times the bin depth, from other stars' transits, with one depth per column so the planet cancels.
4. Injected fake transits to choose when to stop; WASP-39 and SOSS never touched in training.
5. Success: predicted factor needs no fitting, measured factor pattern below 0.1%, chi2 near 28/28 against SOSS with no factor.

---

## A simple per-pixel model: lamp curve, one halo, an onset per pixel (6 November, added later)

Code: `validation/prism_multi/pixel_halo.py`; logs `validation/runs/prism_multi/pixel/halo_*.log`. Patch: rows 8-23, columns 90-125, 12 training visits, all groups, WASP-39 held out (only its light map fitted), near-L1 loss, JAX, 9163 parameters, about 4 minutes. Fits stopped at the iteration limit, not converged.

Not tried before in this form. `share_exp_halo` had an exponential halo as a small side branch of a much bigger model; the hook model had 6 Chebyshev terms plus per-pixel amplitudes and sharing.

Model: Q = lambda t; E = softplus(Q - q_p) per pixel; S = Q - (sum K) E + keep (K * E) - beta (gentle sharing); L(X) = S.

| Variant (start q0 40-45 kDN) | Loss | Arrives | Group 2/1 dimming | Column 105-121 steps, group 3, 4, 5 (measured .86 .85 .70) |
|---|---|---|---|---|
| Free curve, kernel only | 398k-404k | 1 | 1.04 measured | .98 1.00 .99 |
| Free curve, lost charge | 347k | 0.79 | 1.04 measured | .89 .91 .89 |
| Lamp curve, kernel only | 586k | 1 | ok | .96 1.00 .99 |
| Lamp curve, lost charge | 515k | 0.82 | ok | .89 .90 .90 |
| Lamp curve, lost charge, sharing at noise strength | 813k | 0.81 | ok | .92 .90 .89 |
| **Lamp curve, lost charge, sharing scale free (0.42)** | **268k** | **0.75** | ok | **.88 .90 .89** |

What the data say:
- A wall appears without being put in: total kernel 0.82-0.99, plateau scatter recovered (row 15 onset sd about 1.2 kDN).
- About 20-25% of what's given away is lost, from fits that never saw PG 1057, where we measured about 20%.
- Charge goes to adjacent rows, little along the row (A_c about 0).
- The free curve moves up to 14% from the lamp curve and breaks group 2/1. So the lamp curve is kept.
- Gentle sharing is needed, but at 0.42 of the noise-based strength. Not explained.
- Starts matter: a 30 kDN start stuck in a bad minimum (loss 1.47M).

What's still missing:
- The last group (.70 measured, .89 model): the model has no further drop.
- Pixels next to full ones misfit by about 4% on WASP-39, pixels at 5-20 kDN by 2.4%.
- Depths are not yet better than the lamp sum; see the log for column-sum estimates. All-group depths scatter about 900 ppm.

---

## Per-pixel model with delta-driven sharing (7 November, added later)

Code: `validation/prism_multi/pixel_delta.py`; logs `validation/runs/prism_multi/pixel/delta_*.log`. Same patch, training visits and held-out WASP-39 as `pixel_halo.py`. Not converged (iteration caps); held-out light fits capped too.

Curve: below 20 kDN three terms from the lamp (2681 pixels, rate and intercept free), fixed; above, three Chebyshev terms free. The lamp fit is within 0.6% of the earlier lamp curve.
Sharing: F(p to q) = A_dir exp(-(r - 1)/l) gate(Q_p - q_p) softplus(Q_p - Q_q); four amplitudes, one length, onset per pixel; all charge conserved unless stated. Fits start from measured plateaus; the gate narrows in stages unless stated.

Earlier single-stage runs failed for an optimiser reason: onsets stayed where they started.

| Gate | Loss | Width | l (pixels) | Up, down, left, right |
|---|---|---|---|---|
| Staged down to 300 DN | 847k | 300 | 0.25 | .10 .16 .01 .07 (other start: .08 .13 .20 .13) |
| Fixed | 540k | 6000 | 0.24 | .14 .20 .00 .01 |
| Free width | 461k | 10868 | 0.01 | .23 .33 .21 .43 |

See the log `delta_wfl.log` for free width with lost charge. Previous best (`pixel_halo.py`, excess kernel, lost charge, gentle sharing): 268k.

- The data want sharing to switch on gradually: the loss rises as the gate narrows.
- Charge goes to adjacent pixels only (l 0.01-0.25). Left and right are poorly determined between starts.
- Down exceeds up by 1.3-1.6 in all runs. The earlier model did not need asymmetry; the trace sits off-centre between rows 14 and 16, so this may not be physical. Not tested.
- Without lost charge the Jacobian stays about 1 and shows no dimming steps.
- Held-out depths (column sums, no factor): 302-395 ppm against 166 for the lamp sum. Model factor pattern doesn't match the measured one (r -0.26 to -0.03).
- Held-out light fits are about 10x worse per value than training and capped, so held-out depths may improve with a better fit.

---

## Per-pixel model with a wall (7 November, added later)

Code: `validation/prism_multi/pixel_wall.py`, plots `pixel_plots.py wall_w1`; log `validation/runs/prism_multi/pixel/wall_w1.log`; figures `validation/prism_multi/doc/pixel/*wall_w1*`. Delta-driven gradual sharing as before, plus a wall: a pixel never exceeds its limit (common level plus a per-pixel offset). Excess passes on through the same kernel shape, a fraction lost, four passes so excess moves on through full neighbours. Warm start from the delta fit; 9000 iterations, not converged.

| | Delta + lost (before) | Delta + wall |
|---|---|---|
| Training loss | 346k | **221k** (lowest of all models) |
| Held-out light fit, loss per value | 127 | 41 |
| Held-out misfit, own 20-40 / 40-53 kDN | 0.18% / 0.02% | 0.32% / 0.01% |
| Brightest pixel in held-out WASP-39 | climbs again past the plateau | flat at the plateau |
| Dimming, columns 105-121, groups 3-5 (measured .855 .853 .703) | .865 .907 .964 | **.872 .871 .738** |
| Depth scatter, column sums, no factor (lamp sum 166) | 265-290 | 329-388 |
| Model factor pattern vs measured (0.80%) | 0.35%, r +0.36 | 0.08%, r +0.12 |

- The cascade is reproduced: row 15 plateau, row 14 rises then stops, row 16 rises steeply.
- The wall sits at 66.6 kDN linearised; per-pixel offsets in row 15 sd about 1 kDN. 76% of the excess passed on arrives.
- Gate width 24 kDN: the gradual sharing is very gradual.
- Curve above 20 kDN stays within 0.7% of the earlier lamp curve.
- What's missing: the model's columns are too alike. Its factor pattern is 0.08%, against 0.80% measured, so depths don't improve. The per-pixel onset doesn't carry it (row 15 onset sd 4.7 kDN, no match).

---

## Does the wall model need a per-pixel curve? (7 November, added later)

Code: `validation/prism_multi/pixel_residuals.py`; numbers `validation/runs/prism_multi/pixel/residuals.txt`; figure `validation/prism_multi/doc/pixel/residuals_wall_w1.png`. Residuals of `wall_w1`, data minus model, at the last group with row 15 at 20-50 kDN before filling.

**No, not as proposed.**

| Residual pattern between columns | sd (% of counts) | Median r between visits |
|---|---|---|
| Row 15 | 0.09 | +0.10 |
| Row 14 | 0.71 | +0.36 |
| Row 16 | 3.27 | +0.69 (3 visits) |
| Column sum, rows 10-20 | 0.23 | +0.44 |

- Row 15 is already fitted and its residual doesn't repeat. Held-out WASP-39 against the training mean: r +0.01.
- The model already has the per-pixel information. The row-15 onset pattern follows the measured slope factor, r +0.64. It reaches it through the onsets, by moving charge to the neighbours.
- What remains is in the neighbours and the column sums: they repeat between visits (r +0.36 to +0.69; column sum +0.44), and neighbour and column-sum residuals go together (r +0.50). So the open question is how that per-pixel charge is shared or lost, not an extra curve.
- Held-out WASP-39 column sums show structure of about 2-4% over columns 109-123 that the training visits don't (r +0.36 with them). Its light fit stopped at 4000 iterations (loss per value 41), so part of it may be the fit.
- My earlier proposal of a per-pixel curve came from data alone (core curvature repeats, r 0.98). Within this model that curvature is already carried by the onsets.

---

## Wall model: converged held-out test, and sharing amplitude on the difference (7 November, added later)

Code: `validation/prism_multi/pixel_eval.py`, `pixel_wall.py ... dpow`; numbers in `validation/runs/prism_multi/pixel/eval_wall_*.txt`, `wall_dp.log`.

| | Wall | Wall, amplitude x (difference / 20 kDN)^beta |
|---|---|---|
| beta | 0 | -0.12 (flow about difference^0.88) |
| Training loss | 221k | 207k |
| Held-out WASP-39, loss per value (converged) | 40.8 | 40.0 |
| Depth scatter, no factor (lamp sum 166) | 365 | 357 |
| Model factor pattern vs measured 0.80% | 0.12%, r +0.05 | 0.29%, r +0.49 |
| Column-sum residuals repeat between visits | r +0.44 | r +0.49 |

- The data barely want the amplitude to depend on the difference (beta -0.12). The fit improves 6% and the factor pattern starts to match (r +0.49), but depths don't move.
- Held-out convergence isn't the issue: WASP-39's loss per value flattens at 40 over 30000 iterations.

**Why WASP-39 fits worse: it's outside the training range.** Loss per value against how fast the brightest pixel fills (rank r 0.87):

| Visit | Loss per value | Row 15 at group 1 (kDN) | Usable groups | Row 14 at last group (kDN) |
|---|---|---|---|---|
| Non-saturating and TRAPPIST-1 | 2.1-5.6 | 1.9-12.4 | 4-17 | 11-26 |
| WASP-19 | 10.6 | 19.9 | 3 | 35.6 |
| WASP-6 | 14.0 | 22.8 | 2 | 37.0 |
| HATS-72 | 18.0 | 29.8 | 2 | 45.4 |
| **WASP-39 (held out)** | **40.0** | 24.9 | 2 | **55.3** |

WASP-39 is the only visit where the second pixel, row 14, reaches the plateau. So training never constrains a second wall, which is why the row 14 and 16 wall offsets don't move. The depth test needs exactly that regime.

**Next:** train on WASP-39's out-of-transit ramps (pre-calibrating on the science target before judging, as in Ferrer-Chavez et al.), keep the transit and SOSS for the test, and check that depths don't depend on which part was used.

---

## Wall model trained on WASP-39's out-of-transit ramps (7 November, added later)

Code: `validation/prism_multi/pixel_wall.py ... w39A|w39B|w39all`, `pixel_eval.py`; numbers `validation/runs/prism_multi/pixel/eval_wall_w39*.log`. Same model as `wall_dp` (wall plus difference power); WASP-39 out-of-transit counts added to the loss for half the columns (A: 90-107, B: 108-125) or all. Transit and SOSS never used.

| Depth scatter per column, no factor (ppm) | Columns 90-107 | Columns 108-125 | WASP-39 loss per value | Dimming, columns 105-121, groups 3-5 (measured .855 .852 .703) |
|---|---|---|---|---|
| Lamp sum | 193 | 120 | | |
| Not trained on WASP-39 | 207 | 386 | 40.0 | .876 .879 .746 |
| Trained on 90-107 (A) | 204 (trained) | 381 (unseen) | 30.1 | .882 .862 .746 |
| Trained on 108-125 (B) | 215 (unseen) | 361 (trained) | 32.3 | .867 .854 .712 |
| Trained on all | 212 | 370 | 27.6 | .877 .851 .734 |

- Training on WASP-39's ramps improves its fit (loss per value 40 to 28-32) and the dimming steps; B matches the measured steps within about 0.01.
- **Depths don't change, even in the columns it was trained on.** Columns 108-125 stay at 360-386 ppm against 120 for the lamp sum; columns 90-107 stay near the lamp sum.
- So fitting ramps better, even the target's own, doesn't fix the response per column. The model's factor pattern still matches the measured one only partly (0.23-0.26% against 0.80%, r +0.57-0.59).
- This is the earlier lesson again: absolute counts don't pin down response. **Next:** make transit response part of the loss. The dimming per pixel and group from other stars' transits must equal the model's Jacobian, with one depth per column.

---

## Static residual map of the wall model (9 November, added later)

Code: `validation/prism_multi/pixel_resid_map.py`, `pixel_resid_state.py`; numbers `validation/runs/prism_multi/pixel/resid_map_wall_w39all.txt`, `resid_state_wall_w39all.txt`; figures `validation/prism_multi/doc/pixel/resid_map_wall_w39all.png`, `resid_state_wall_w39all.png`. Fit `wall_w39all`; residual = data minus model, % of counts, groups before a pixel fills, median over 13 visits.

- **The map is real:** two disjoint halves of the visits agree, r 0.88 (rows 12-18), 0.78-0.94 by row. It is 10-30x the noise and the same in and out of transit.
- **Pooled over pixels it averages to about zero** at every group and charge, so it isn't a missing global curve term. Faint-pixel first-group offset is a few DN at most, with no row-parity pattern (my earlier first-group guess was wrong).
- **Rows differ systematically:** row 13 +0.42%, 14 -0.28%, 15 +0.05%, 16 +0.23%, 17 +0.18%, 18 -0.21%. Below the trace the model gives row 14 too much and row 13 too little, so charge reaches two rows down more than a single short length allows. Above, rows 16 and 17 both get too little.
- **Pixels beside a full one are overpredicted** by 35 DN median: the wall hands too much to immediate neighbours.
- **The column pattern is tied to the depth pattern:** measured slope factor against row 16 r -0.60, row 14 -0.43, column sum of rows 13-17 -0.41. Lamp gain shows no relation (r 0.01), so it isn't sensitivity or flat field.
- Rows 14 and 16 rise and fall together across columns (r +0.32), so it's how much each core pixel gives away in total, not only the split between up and down.

**Reading:** two missing pieces. (1) How much charge each core pixel gives away varies from pixel to pixel, and that variation is the depth pattern. (2) The reach differs up and down and extends two rows, which one global length can't do.

---

## Self-consistent gradual sharing (9 November, added later)

Code: `validation/prism_multi/pixel_wall.py ... selfc8`; logs `validation/runs/prism_multi/pixel/wall_sc8*.log`, `eval_wall_sc8b.log`, `w39plots_sc8b.log`, `residmap_sc8b.log`. Gradual sharing now driven by the charge each pixel holds, repeated 8 times (each halfway) with the wall in between; it settles (last change 13 DN). Same training as `wall_w39all`, 7500 iterations in total from that fit, not converged (beta still drifting: -0.13, -0.37, -0.60).

| | One pass (`wall_w39all`) | Self-consistent (`wall_sc8b`) |
|---|---|---|
| Training loss | 287k | 303k |
| WASP-39 loss per value | 27.6 | 30.1 |
| Core residual, rows 13-17 | 37 DN | 76 DN |
| Dimming, columns 105-121, groups 3-5 (measured .853 .856 .703) | .851 .854 .734 | .882 .869 .786 |
| Depth scatter, no factor (lamp sum 166) | 341 | 326 |
| Static residual vs measured factor (row 14, row 16, rows 13-17) | -0.43, -0.60, -0.41 | -0.57, -0.65, -0.52 |

- So far self-consistency doesn't improve anything and is somewhat worse. It may still be converging: beta keeps drifting.
- The link between the static residual and the measured factor stays, which is consistent with the missing piece being how much each core pixel gives away, not whether sharing responds to received charge.

---

## Per-pixel sharing amount, up/down reach, and self-consistency from a correct start (9 November, added later)

Code: `validation/prism_multi/pixel_wall.py ... sp | sp lud | selfc8`; logs `validation/runs/prism_multi/pixel/{wall,eval_wall,w39plots,residmap}_{spA,spB,scC}.log`. All start from `wall_w39all` (loss 286,673, now reproduced exactly). Training includes WASP-39 out of transit in all columns, so its "held-out" fit isn't held out for ramps; the transit and SOSS are not used.

**Bug fixed first:** warm starts dropped WASP-39's out-of-transit light map and restarted it from a crude guess. The earlier self-consistent runs (`sc8`, `sc8b`) were affected, so their comparison was unfair; `scC` is the corrected rerun.

| | One pass (`wall_w39all`) | A: per-pixel amount (`spA`) | B: amount + reach (`spB`) | C: self-consistent (`scC`) |
|---|---|---|---|---|
| Training loss | 287k | **230k** | 232k | 325k |
| WASP-39 loss per value | 27.6 | **16.6** | 17.1 | 33.7 |
| Core residual, rows 13-17 (out of transit) | 37 DN | **24 DN** | 27 DN | 106 DN |
| In minus out, rows 13-17 | 3.1x noise | **2.7x** | 3.0x | 5.9x |
| Static residual vs measured factor (rows 14, 16, 13-17) | -0.43, -0.60, -0.41 | -0.44, -0.45, -0.45 | -0.35, -0.39, -0.29 | -0.61, -0.69, -0.55 |
| Rough depth scatter, no factor (lamp sum 166) | 341 | **146** | 145 | 328 |
| Columns 90-107 / 108-125 (lamp 193 / 120) | | 178 / 100 | 169 / 103 | |
| Dimming, columns 105-121, groups 3-5 (measured about .856 .850 .702) | .851 .854 .734 | .859 .819 .669 | .857 .823 .667 | .886 .875 .791 |

- **A per-pixel sharing amount helps.** First time the rough depth estimate beats the lamp sum, in both halves of the patch. This isn't a held-out test for WASP-39's ramps.
- **The amounts didn't stay near 1:** row 15 median 3.7 (5-95% 1.0-6.0), rows 14 and 16 0.93 and 0.63. The global amplitudes fell (up/down 0.13 to 0.08). So the fit traded the global amplitude against the core row. Mostly the core gives away more than its neighbours, with real per-pixel spread on top. The prior (30%) didn't prevent that.
- **Separate reach adds nothing:** up and down lengths shrank to about 0.1 pixels; sideways 0.83. Row 13's offset is still there (+0.25 to +0.28%).
- **Self-consistency, fairly started, is still worse** (WASP-39 33.7, depths 328). Not pursued further for now.
- Residuals still exceed the noise (20x in rows 13-17) and the map still repeats (r 0.85), so something remains.

---

## Per-pixel sharing factors from two halves of the visits (9 November, added later)

Code: `pixel_wall.py ... dpow rowamt sp visA|visB`; logs `validation/runs/prism_multi/pixel/{wall,eval_wall}_{hA,hB}.log`. Each half trains on 6 visits (A: TRAPPIST-1 1 and 3, HATS-72, TOI-3984, LP 791-18, WASP-6; B: TRAPPIST-1 2 and 4, TOI-3714, Kepler-51, PH2, WASP-19). No WASP-39 data in either, so WASP-39 is truly held out. The other half's visits get light-only fits.

- **Factors agree only partly.** Total sharing amount per pixel (row amount x per-pixel factor), A vs B across columns: row 14 r +0.53, row 15 +0.65, row 16 +0.50 (fine pattern +0.47, +0.53, +0.32). Real, but about half the spread is fit-dependent.
- **Row level differs between halves:** global amplitude x row-15 amount about 0.29 (A) vs 0.17 (B). The level isn't well pinned by 6 visits.
- **Unseen visits fit about as well as seen ones:** e.g. TRAPPIST-1 visit 2 4.9 (unseen, A) vs 4.4 (seen, B); worst are HATS-72 16.9 and WASP-6 13.9 unseen vs 10.0 and 8.1 seen.
- **WASP-39, truly held out:** loss per value 26.0 (A), 32.0 (B), against 16.6 with its out-of-transit ramps in training. Rough depth scatter 210 and 252 ppm, against 166 for the lamp sum. So without WASP-39 in training the model does not beat the lamp sum; the earlier 146-165 ppm needed WASP-39's own ramps.

---

## All 12 other visits, WASP-39 fully held out (10 November)

Code: `pixel_wall.py all12 9000 wall_dp dpow rowamt sp`; logs `validation/runs/prism_multi/pixel/{wall,eval_wall}_all12.log`, `w39plots_all12.log`. Starts from `wall_dp`, which never saw WASP-39 (chain `delta_wfl` -> `w1` -> `dp`). Compared with `wall_dp` itself (same training, no per-pixel or row amounts).

| WASP-39 held out | `wall_dp` (no per-pixel) | `all12` (row + per-pixel) | lamp sum |
|---|---|---|---|
| Training loss | 207k | 174k | |
| WASP-39 loss per value | 40.0 | 28.3 | |
| Rough depth scatter, no factor | 357 | 262 | 166 |
| Columns 90-107 / 108-125 | 207 / 386 | 295 / 165 | 193 / 120 |
| Dimming 105-121, groups 3-5 (measured .856 .849 .702) | .876 .879 .746 | .856 .815 .655 | |

- Per-pixel sharing helps a truly held-out WASP-39 (40.0 to 28.3; depth scatter 357 to 262), but still doesn't reach the lamp sum (166), in either half of the patch.
- Factors now reproduce better against the half fits: row 15 r +0.98 / +0.74, row 16 +0.80 / +0.87, row 14 +0.68 / +0.60.
- The model overshoots the late dimming (group 5: .655 vs .702 measured), the regime where row 14 also fills in WASP-39 but in no training visit.
- Core residuals 25x the noise, in and out of transit alike (r 0.98).

---

## Moving boundaries in physical space, and what happens after a pixel fills (10 November, architect pass)

Code: `validation/prism_multi/pixel_subpix.py <tag> <maxiter> [flat] [from<tag>] [pre<N>] [onekeep]` (model, fit, held-out test) and `pixel_subpix_plot.py` (counts against group). Logs `validation/runs/prism_multi/pixel/subpix_{sub1,flat1,sub1pre,keep2,one2}.log`; median ramps of the 13 visits in `medians.npz` (rows 8-23, columns 16-335, 200 integrations each). Numbers marked "scratch" come from one-off scripts that are not in the repo; they are checks, not validated results. This is a basic version: nothing here has been scored against SOSS yet.

**The question.** The held-out WASP-39 fit misses at low counts and in groups 1-2 (row 16 in the figure of 10 November). Did the fit fail to converge, or is a piece of physics missing?

**Short answer.** Neither convergence nor one missing piece. Four things, in order of size:

1. **Errors made after the fill were leaking into groups 1-2.** Each held-out pixel has one free number, its light. With an absolute-error fit that number settles so that the model passes exactly through one group (group 4 in most panels). If the model is wrong after the fill, the fit pays for it at groups 1-3. Fitting the light on groups 1-2 only removes the early misfit (table below).
2. **Before the fill, sharing follows where the light sits inside the pixel**, which no law written in whole pixels can know. A model with pixel boundaries that move in physical space reproduces it with three shared numbers.
3. **After the fill, the model is wrong in three ways**: the fraction a full pixel passes on is a property of that pixel; charge hops through full neighbours and loses some at each one; and the wall is a level of the recorded signal, which the present treatment of the capacitance breaks.
4. **Every pixel carries a fixed offset of 9-18 DN** from the bias, the same in all groups. It is 1-2% for the faint pixels and is the floor of their misfit.

### 1. Why groups 1-2 looked bad

Picture a pixel whose light is the only free number. A least-absolute-error fit of one number to five points lands on one of the points. In WASP-39 the points after the fill carry errors of hundreds of DN, so the fit trades them against the early groups.

Test: fit the light on groups 1-2 only (`pre2`), freeze it, and predict groups 3-5. Held-out WASP-39, same shared parameters (`sub1`):

| Held-out WASP-39, median miss (DN) | light from all 5 groups | light from groups 1-2 | old static map `all12`, light from all 5 groups |
|---|---|---|---|
| Quiet, 1-5 kDN | 5 | 12 | 15 |
| Own counts 5-20 kDN | 162 | 31 | 150 |
| 20-40 kDN | 118 | 26 | - (0.26%) |
| 40-53 kDN | 2 | 14 | - (0.05%) |
| Below 40 kDN, next to a full pixel | 351 | 765 | 254 |
| Own counts above 53 kDN | 210 | 220 | 125 |

The early misfit goes (162 to 31 DN) and the late misfit shows at its true size (351 to 765 DN). Caveat: one number fitted to two points flatters the first rows of this table; the light-free test in section 2 is the fair one.

Counts gained in each group, model minus data (DN), median over columns 90-125; `sub1` parameters, light from groups 1-2:

| Row | group 1 | 2 | 3 | 4 | 5 | data, kDN per group |
|---|---|---|---|---|---|---|
| 13 | +13 | -15 | -25 | -147 | -189 | 1.40 1.44 1.52 1.93 4.30 |
| 14 | -21 | +12 | +443 | +158 | -377 | 10.30 11.19 14.20 19.48 11.31 |
| 15 | +63 | -41 | -227 | +235 | +244 | 26.66 25.03 14.81 -0.23 -0.15 |
| 16 | +23 | -27 | -66 | -710 | -628 | 3.22 3.72 6.35 13.33 14.18 |
| 17 | +5 | -6 | +16 | +30 | -14 | 0.83 0.84 0.89 1.01 1.12 |
| All rows | +104 | -91 | -39 | -956 | -1779 | about 43 |

Reading: groups 1-3 hold to 0.1-0.25% of the column sum. In group 3, where row 15 fills, too much goes to row 14 (+443). In groups 4-5 too little reaches rows 16 and 13 and the column loses 1-1.8 kDN too much.

### 2. Before the fill: boundaries that move

**Intuition.** A pixel collects the light that lands between its two boundaries. As it stores charge its collecting region shrinks, so each boundary moves towards it and the neighbour collects the strip that changed hands. The charge that moves is the light in that strip. A strip on the side of the trace centre holds more light than a strip on the far side, so the fuller pixel gives more to its brighter neighbour. That is what the data show (60/40 towards row 14 in every visit), and it is the opposite of what a law driven by the contrast in counts predicts.

**Equations.** For rows i and i+1 of a column, with stored charge Q:

- boundary: y = i + 1/2 + s(Q[i+1]) - s(Q[i])
- shift: s(Q) = a Q/65 kDN + b (-ln(1 - rho u) - rho u), u = Q/W (W the full well)
- collection: dQ[i]/dt = light between the two boundaries of pixel i, from a continuous profile

The profile per visit and column is a Gaussian core plus exponential wings fitted to the first group (core width 0.42-0.45 pixels, centres 14.78-14.92). It only supplies the light in the strips; the rate of every pixel stays free. Fitted on 12 visits: a 0.061, b 0.20, rho 0.71, so a boundary has moved 0.05 pixels at half well and 0.17 at the wall.

**Light-free test** (no fitted light involved): change of the counts gained from group 1 to group 2 in held-out WASP-39, DN, median over columns 90-125. Row 15 is below 53 kDN at group 2 in all 36 columns.

| Row | data | moving boundaries (`sub1`) | same law in pixel space (`flat1`) | old static map (`all12`) |
|---|---|---|---|---|
| 13 | +53 | +26 | +57 | +55 |
| 14 | +889 | +940 | +654 | +682 |
| 15 | -1124 | -1376 | -1235 | -1088 |
| 16 | +514 | +479 | +657 | +700 |
| 17 | +16 | +4 | +6 | +20 |

Both pixel-space models give the two neighbours about the same (650-700 each). The moving boundary gets the split (940/479 against 889/514). It takes too much from row 15 (-1376 against -1124).

**Training loss does not show this.** `flat1` has the lower training loss (290k against 296k) because per-pixel freedom absorbs the asymmetry in visits it has seen. Only the held-out, light-free test separates the two.

### 3. After the fill: what the data say

Census of full pixels, receivers below 53 kDN, capacitance removed, lamp curve (scratch). Median ramps of 18 visits: the 13 above plus TOI-4010 (three visits), WASP-103 and WASP-19 visit 2 (`medians_extra.npz`, built for this check). 236 records with one full pixel in 13 visits, on rows 13, 14, 15 and 17; 8 records with two adjacent full pixels.

- **A full pixel passes on 0.61-0.85 of its light** (median 0.80), split evenly up and down; 1-2% lands two rows away.
- **The fraction belongs to the pixel, not the column.** Same pixel in two visits: 116 pairs, correlation +0.89, median difference 0.036 (row 14 alone, TOI-4010 and TOI-4010b: +0.97, 0.023). Same column but a different row (WASP-39 row 15 against TOI-4010 row 14 or TOI-4010c row 13): correlation +0.13 to +0.53. Columns 113-115 of row 15 pass on 0.58-0.61 in both WASP-6 and WASP-39; columns 97-110 pass on 0.82-0.94. Pixels with a low fraction come in runs of 2-5 columns, so neighbouring pixels are related.
- **The fraction does not change with time at full well.** Same pixel, next full group: change +0.001 (TOI-4010b, n 12).
- **Visit offsets of up to 0.08 remain** (TRAPPIST-1 and PH2 below WASP-6 by 0.07; WASP-39 equal to WASP-6). Cause unknown.
- **Lead on sideways spill.** Arrival is 0.69, 0.75 and 0.82 with 0, 1 and 2 full pixels beside the full one in the same row (n 5, 18, 77); within one column across visits, +0.036 per full sideways neighbour (r +0.36). A full pixel next door sends charge back into this column, or blocks charge that would otherwise leave sideways.

**Hop picture.** A full pixel re-emits what it cannot hold, half up and half down, and loses a fraction each time. Charge that lands on a full neighbour is re-emitted with that neighbour's loss. For two adjacent full pixels, with fractions k_a, k_b and light shares f_a, f_b = 1 - f_a, the charge each re-emits (x_a, x_b) satisfies x_a = f_a + (k_b/2) x_b and x_b = f_b + (k_a/2) x_a; what reaches the outer neighbours is (k_a/2) x_a and (k_b/2) x_b.

Test on the 8 records, with k of each pixel from another visit (no free number):

| Picture | rms miss per side | total arriving, model - data |
|---|---|---|
| Hops through full neighbours | 0.078 | +0.07 |
| One pass, no return | 0.096 | +0.13 |
| Walls: nothing crosses a full pixel | 0.170 | +0.21 |

Measured totals 0.55-0.66 (one outlier at 0.26). Hops are best, but still predict 0.07 too much. So something more is lost when two pixels are full. This amends the earlier rule "no bouncing between full pixels" (30 October). Eight records in three visits; a lead, not a result.

**TOI-4010 is the training set for this regime.** Its three visits have two adjacent full pixels by the last group in 18-33 of columns 90-125 (rows 13-14 or 14-15), against none in the 12 training visits. It has never been in the per-pixel training.

**The wall is a level of the recorded signal.** WASP-39 row 15, counts gained per group, median over columns 90-125:

| | group 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Recorded | 24912 | 20310 | 10178 | +9 | +5 |
| Capacitance removed | 25112 | 20462 | 10186 | -144 | -99 |
| Rows 14 + 16, recorded | 13491 | 14092 | 18484 | 27170 | 18325 |

The recorded level of a full pixel stays flat while its neighbours gain 27 kDN. A linear capacitance would have added 158 DN. Removing the capacitance from the data therefore creates a decline that isn't there, and the model, which holds a full pixel flat, is charged 150-250 DN for it. Across visits the plateau of a pixel repeats to 5 DN (same star) and 17 DN (different stars), does not depend on brightness, and is not one raw level (plateau plus superbias scatters more than the plateau alone), so it is not the converter's ceiling. Physical reading: a full pixel's node is clamped, and a clamped node does not follow its neighbours.

### 4. The fixed offset of every pixel

In columns with almost no light the recorded counts are not zero at group 1 and do not change afterwards: TRAPPIST-1 visit 1, rows 11-19: +9, -8, +11, -8, +11, +2, +8, -2, +7 DN in every group (scratch). The pattern per pixel:

- scatter 9-18 DN per pixel (robust), odd rows above even rows by 8-14 DN in most visits;
- repeats between visits in two families: TRAPPIST-1 (4 visits), TOI-3714, TOI-3984, Kepler-51 and LP 791-18 correlate at 0.68-0.97; HATS-72, PH2, WASP-6 and WASP-19 at 0.94-0.97; across families 0.0-0.47; WASP-39 sits between (0.53-0.79);
- in the second family it follows the difference between two superbias reference files (0299 minus 0476: r 0.74-0.79, slope 0.89-0.94). So it is a mismatch between the bias of the day and the reference.

The model starts every pixel at zero and uses a noise scale of 3 DN, so this is a misfit of 3-6 noise units on every value before any physics. It is the floor of the "quiet" class (12-15 DN held out). It is negligible for the core in relative terms.

Separately, the column sum of group 1 is low against group 2 by 1.05-1.20% in the four visits of the second family and by 0.1-0.6% in the others (WASP-39 0.66%), in proportion to the light, so it is not this offset. The model has one shared first-group factor (0.9982). Cause unknown.

### 5. Basic version of the post-fill change

**Change.** The fraction a full pixel passes on becomes a number per pixel: `keep = sigmoid(h[4] + kq)`, with a robust prior pulling `kq` to 0, so pixels never seen full keep the shared value. Six cascade passes, so charge that lands on a full neighbour is re-emitted (the hop picture). Run `keep2`, with the control `one2` (one shared fraction, `onekeep`). Both start from `sub1`, train 2500 iterations (stopped at the limit, not converged, about 630 s each) and fit the held-out light on groups 1-2.

| Median miss (DN) | `sub1pre` (800 it., shared) | `one2` (shared) | `keep2` (per pixel) |
|---|---|---|---|
| Training loss | 296k | 246k | 213k |
| Training: next to a full pixel | 116 | 133 | 130 |
| Training: own above 53 kDN | 98 | 88 | 74 |
| Held out: quiet 1-5 kDN | 12 | 12 | 11 |
| Held out: 5-20 kDN | 31 | 34 | 42 |
| Held out: next to a full pixel | 765 | 696 | 544 |
| Held out: own above 53 kDN | 220 | 212 | 223 |

Column sum, counts gained, model minus data (DN), groups 4 / 5, held-out WASP-39:

| Columns | `sub1pre` | `one2` | `keep2` |
|---|---|---|---|
| All | -956 / -1779 | -811 / -1103 | -860 / -1142 |
| 20 whose row 15 fills in training | | -1639 / -1307 | -1300 / -681 |
| The other 16 | | -57 / -282 | -380 / -1391 |

**Reading.**

- **Convergence is not the problem.** Three times the iterations lowered the training loss by 17% (296k to 246k) and moved the held-out misses by 10% (765 to 696 DN). The misfit is in the model.
- **The per-pixel fraction helps where a pixel has been seen full** (next to a full pixel 696 to 544 DN; column loss at group 5 -1307 to -681 in those 20 columns). In the other columns group 5 gets worse (-282 to -1391). That is the regime of two full pixels, which no training visit has, so the shared value there is a guess either way.
- **The fitted fractions follow the census** (row 15, columns 96-115: r +0.97) **but sit 0.09 lower** (fit 0.48-0.89 against 0.58-0.94 measured). The fit is using the fraction to absorb something else, most likely the false decline of full pixels (section 3: 150-250 DN per group charged to every full pixel). Fix the wall first (step 1), then fit the fraction again.
- **Two misses stay the same in every run.** Group 3, where row 15 fills: +437 to +443 DN too much to row 14. Groups 4-5: row 16 short by 540-1080 DN. Neither depends on the fraction. The first is the boundary law near full well (the shift at the wall, 0.15-0.17 pixels, is the least constrained part of s(Q)). The second is the hop regime.

### 6. Which regime each target needs

TRAPPIST-1 in five groups never has two full pixels in one column. Its brightest pixels reach the plateau in groups 4-5 (6 pixels at group 4, about 20 at group 5; row 15 at 51.5 kDN median in columns 90-125). WASP-39 groups 1-3 are the same regime at twice the rate (row 15 at 24.9, 45.1, 55.2 kDN; no column with two full pixels before group 4). WASP-39 groups 4-5 (11 and 29 of 36 columns with two full pixels) are a harder regime that no training visit reaches.

So the pre-fill law plus the first arrivals after one fill cover TRAPPIST-1 and WASP-39 up to group 3. WASP-39 with all five groups also needs the hop law. Both are still required; this only orders the work.

**What the transit does to each pixel** (WASP-39, median ramps in transit minus out of transit, recorded counts, so the fixed offsets cancel; columns 90-125; scratch). This is the response a model must reproduce, before any light-curve fit:

| Counts gained, in - out, % | group 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Row 13 | -2.49 | -2.45 | -3.07 | -4.45 | -11.06 |
| Row 14 | -2.36 | -2.54 | -4.29 | -1.05 | +948 DN |
| Row 15 | -2.04 | -1.42 | +7.59 | full | full |
| Row 16 | -2.28 | -2.78 | -7.06 | -2.43 | -2.39 |
| Column sum | -2.18 | -1.94 | -1.82 | -1.42 | -0.98 |
| Scatter of the column sum over 36 columns | 0.04 | 0.06 | 0.45 | 0.84 | 1.26 |

The faint rows give the plain depth (about -2.3 to -2.5%, rows 12, 17, 18 included). Row 15 gains more in transit at group 3 because it fills later. The column sum responds less and less after the fill. Its response varies from column to column after the fill: that is the factor pattern seen in the light curves.

### 7. Recommended next steps

Ordered by value for the cost. Each is written so that it can be run without further design.

| # | Step | Question it answers | Pass / fail | Cost |
|---|---|---|---|---|
| 1 | Forward model in recorded counts: state = stored charge; signal = inverse lamp curve of the charge; capacitance applied to the signals of pixels that are not full; a full pixel reads its own plateau; add the fixed offset; compare with recorded counts | Does the 150-250 DN misfit of full pixels and the 12-15 DN floor of faint pixels go? | Full pixels within 30 DN; quiet class below 5 DN held out | 1 day |
| 2 | Offsets: per-pixel intercepts from Kepler-51 (17 groups) for its family; superbias difference plus residual for the other; WASP-39 from its unlit pixels and row parity | Is the offset predictable for the core pixels? | Residual scatter below 5 DN in unlit pixels of a visit not used | 2-3 hours |
| 3 | Light of held-out visits from pre-fill groups only (done here as `pre<N>`), and report the light-free table as the headline | Keeps post-fill errors out of the light | Already passes: 31 DN at 5-20 kDN | done |
| 4 | Hop law with a per-pixel passed-on fraction (basic version here), trained on the 12 visits plus TOI-4010 (three visits: two adjacent full pixels in 18-33 columns). Rows 8-23 of `medians_extra.npz` match `medians.npz`; add the visits to `TRAIN` and a source for their arrays | Does the WASP-39 group 4-5 column loss (-0.8 to -1.4 kDN) close? Do fitted fractions match the census without the 0.09 offset once step 1 is in? | "All rows" within 200 DN in groups 4-5 in all columns; fitted against census fraction: offset below 0.03 | half a day; one fit of about 15 min |
| 5 | Transit response test, no light-curve fit: run the model on WASP-39 with the out-of-transit light and with that light times (1 - d), d about 2.3% from the faint rows; compare the change per pixel and group with the in - out table of section 6 | Does the model carry the depth through the fill? It is the cheapest proxy for the SOSS test | Column sum response within 0.1% of the measured -2.18 ... -0.98% and its column scatter matched in groups 3-5 | 1 hour |
| 5b | Score on SOSS with groups 1-3 only, then with all five (`pixel_eval.py` adapted: Jacobian of the model with respect to the light) | Does the model beat the lamp sum (166 ppm scatter) with no factor? | Below 166 ppm with 3 groups; factor pattern at 1 | half a day |
| 6 | One profile of the light per column shared by all visits (width, wings), centre per visit | Removes 36 x 6 numbers per visit taken from the first group | Light-free table unchanged or better | half a day |
| 7 | First-group deficit by family: read exposure headers (date, superbias used, read pattern) for the 13 visits | Why is group 1 low by 1.1% in four visits? | A header difference that lines up with the two families | 1 hour once raw files are on disk |
| 8 | Sideways spill: do the neighbours in the next columns gain when a pixel fills? Use the census records with 0 or 1 full sideways neighbour (arrival 0.69-0.75 against 0.82 with 2) and columns next to the low-fraction columns 113-116 | Is the "lost" 15-40% going sideways? | Gain in next columns that matches the loss | 2 hours |
| 9 | Boundary law near full well: let the shift at the wall be free per row pair, or add a term that grows as u approaches 1 | Removes the +440 DN to row 14 at group 3 | Group 3 row 14 within 100 DN held out | half a day |

Order: 1 and 2 together (they change what the model is compared with), then 4 with TOI-4010, then 5, then 5b. 6-9 when 5 shows where the remaining response error is.

Risks. The per-pixel passed-on fraction can only be learned for pixels that fill in some visit; elsewhere the shared value applies (0.80, scatter 0.10). Low fractions come in runs of columns, so a smooth prior along the row may predict unseen pixels better than the shared value. The hop law rests on 8 records. The profile is taken from the first group of each visit, which is already 0.4-1% non-linear at the core.

---

## Pixel-space model with a noise model, zero-point offsets and a forward model (11 November)

Code: `pixel_subpix.py <tag> 2500 flat onekeep fromflat1 noise off [fwd]`; logs `validation/runs/prism_multi/pixel/subpix_{flatN,flatNF,flatNO,flatNFO}.log`. All are pixel space (no moving boundaries) with one shared passed-on fraction, so against `flat1` only the loss, the offsets and the forward model change. Held-out WASP-39: light, walls and offsets fitted on all five groups (no pinning to groups 1-2).

- `noise`: loss on the counts gained per group (nearly independent), sigma = sqrt(3^2 + pi/2/200 (gain/1.4 + 2 x 7.1^2)) DN, about 12 DN for a core pixel at 25 kDN per group; pseudo-Huber beyond 4 sigma.
- `off`: zero-point offset per pixel and visit, Gaussian prior 15 DN. With the gain loss it only enters group 1, so it is solved in closed form. A first version with free offset parameters left them at 0 (gradients 1e4 smaller than those of the light; `flatN`, `flatNF` are therefore noise-only).
- `fwd`: charge -> inverse lamp curve -> capacitance only between pixels that are not full -> offset; compared with recorded counts.

Held-out WASP-39, median miss on the counts gained per group (DN):

| | `flat1` old loss | `flatN` noise | `flatNF` + fwd | `flatNO` noise + off | `flatNFO` all three |
|---|---|---|---|---|---|
| Quiet 1-5 kDN | 6 | 4 | 4 | 3 | 3 |
| Own 5-20 kDN | 136 | 95 | 66 | 50 | 38 |
| Own 20-40 kDN | 97 | 202 | 142 | 109 | 94 |
| Own 40-53 kDN | 181 | 135 | 123 | 193 | 142 |
| Next to a full pixel | 485 | 491 | 436 | 511 | 494 |
| Full pixel | 251 | 207 | 41 | 211 | 39 |

Change of the counts gained from group 1 to 2, rows 14 / 16 (DN): `flatNO` 749 / 523 against 889 / 514 (lamp-linearised); `flatNFO` 251 / 444 against 263 / 437 (recorded). Column sum, model - data, groups 1-5, `flatNFO`: +65 +163 +302 -925 -1450.

- The forward model fixes full pixels (211 -> 39 DN): the clamped node is confirmed.
- Noise model plus offsets cut the miss at 5-20 kDN from 136 to 38 DN without pinning.
- In recorded counts the pixel-space model gets the 1 -> 2 split within 12 DN. The case for moving boundaries was made with the old loss; it has to be tested again with `noise off fwd` (sub-pixel against `flatNFO`).
- The offsets of core pixels are not bias: row 15 median +40 to +76 DN in the first family of visits, -43 DN in WASP-39, against 9-18 DN scatter in unlit pixels. They take up the group-1 deficit that is proportional to the light (TRAPPIST-1 about -0.5%). The prior is too weak for core pixels (shrinkage 0.6 at sigma 12 DN). Needed: a first-group factor per visit (or the physical cause), and offsets from unlit pixels and row parity, not free for the core.
- Untouched: next to full pixels (about 500 DN), row 16 short by 700-800 DN in groups 4-5, the column losing 0.9-1.5 kDN too much. That is the hop regime; train with TOI-4010.

---

## Moving boundaries vs pixel space on equal terms; first group per visit; TOI-4010 in training (11 November)

Code: `pixel_subpix.py` switches `fg` (first-group factor per visit), `offfaint` (offsets free only where group 1 is below 5 kDN, brighter pixels take the faint mean of their row parity), `toi` (TOI-4010 x3 in training, `medians_extra.npz`). All runs `noise off fwd onekeep`, 2500 iterations (not converged). Plot: `prism_multi/pixel_compare_plot.py <tag>,<tag>` -> `doc/pixel/compare_*_w39.png`.

Held-out WASP-39, median miss on counts gained per group (DN):

| | `flatNFO` | `subNFO` | `flatG` | `subG` | `flatGT` | `subGT` |
|---|---|---|---|---|---|---|
| Own 5-20 kDN | 38 | 39 | 54 | 74 | 53 | 60 |
| Own 20-40 kDN | 94 | 54 | 155 | 84 | 141 | 131 |
| Own 40-53 kDN | 142 | 171 | 275 | 148 | 256 | 112 |
| Next to a full pixel | 494 | 490 | 417 | 471 | 369 | 502 |
| Full pixel | 39 | 42 | 50 | 42 | 38 | 37 |
| Column sum, groups 4 / 5 | -925 / -1450 | -1023 / -1805 | -793 / -1324 | -1009 / -1871 | -598 / -1021 | -817 / -1308 |

Row 15, model - data at groups 1 / 2 / 3, 16-84% range over 36 columns: `flatNFO` [-47,+114] [-204,+255] [-142,+569]; `subGT` [-106,+584] [-358,+554] [-349,+827]; `flatGT` [-409,+263] [-514,+503] [-606,+1109].

- Moving boundaries beat pixel space only at 20-40 kDN (54 against 94 DN) and in the column sum of groups 1-3; elsewhere they tie.
- Per-visit first-group factors: 0.985-1.017. Second family (HATS-72, PH2, WASP-6, WASP-19) 0.991-0.998, WASP-39 0.985-0.996, Kepler-51 1.010-1.017 (17 groups; probably absorbing something else).
- With offsets held to the faint pixels, core offsets are bias-sized (row 15 median -22 to +2 DN), but the pre-fill misses rise (5-20 kDN 38 -> 53-74 DN) and row 15 scatters by several hundred DN between columns from group 1. The free core offsets were hiding a real misfit of the brightest pixel at group 1-2: the drop of its gain from group 1 to 2 is not what lamp curve + sharing give, and it differs from column to column. Next: per-pixel ratio of gains 2/1 for row 15, data against model, across visits (does it repeat per pixel?).
- TOI-4010 in training helps the post-fill column loss in both models (groups 4/5: -925/-1450 -> -598/-1021 pixel space; -1023/-1805 -> -817/-1308 moving boundaries) and next to full in pixel space (494 -> 369 DN). Still 0.6-1.3 kDN short; the per-pixel passed-on fraction is off in all of these runs (`onekeep`).

---

## Second exponential once a pixel fills: in charge and in distance (11 November)

Code: `pixel_subpix.py` switches `spill2` (a filling pixel spills A2 exp((Q - W)/L2) of its incoming light, passed on like the excess) and `kern2` (passed-on charge lands with exp(-(d-1)/L1) + B exp(-(d-1)/L2)). Pixel space, `noise off fwd onekeep fg offfaint toi`, 2500 iterations from `flatGT` (no control run of 2500 more iterations without the terms, so part of the loss drop may be iterations).

| Held-out WASP-39, miss per group (DN) | `flatGT` | `flatS` spill2 | `flatK` kern2 | `flatSK` both |
|---|---|---|---|---|
| Training loss | 541k | 529k | 535k | 529k |
| Own 5-20 kDN | 53 | 52 | 50 | 54 |
| Own 20-40 kDN | 141 | 156 | 154 | 144 |
| Own 40-53 kDN | 256 | 234 | 250 | 231 |
| Next to a full pixel | 369 | 389 | 354 | 397 |
| Full pixel | 38 | 38 | 39 | 38 |
| Column sum, groups 4 / 5 | -598 / -1021 | -647 / -878 | -543 / -1016 | -667 / -880 |
| Row 15 at group 1, 16-84% over columns | [-409,+263] | [-460,+304] | [-439,+389] | [-458,+309] |

- Second spill: A2 0.78 of the incoming light at the wall, e-folding 1.9 kDN. It acts only in the last few kDN (6% of the light at 5 kDN below the wall), and its amplitude equals the measured passed-on fraction (0.78). It trims the column loss at group 5 (-1021 -> -878) and the 40-53 kDN class; nothing else.
- Second kernel: L1 0.22, B 0.015, L2 1.4-1.5 rows, i.e. the same shape as before (0.975 to the neighbour, 0.018 two rows away). Nothing gained.
- Neither touches row 15 at groups 1-2 (25-45 kDN, 10-30 kDN below the wall). The brightest pixel's misfit is a response far below full well and differs between columns: a per-pixel response term, not a spill.

---

## A term that starts at the wall (11 November)

Code: `pixel_subpix.py ... spillw`: from the wall on, the passed-on fraction is k + A2 (1 - exp(-C/L2)), C the charge the pixel has spilled so far, |A2| < 0.3. Run `flatW`, pixel space, same set-up as `flatGT`, 2500 iterations from it. Plot `doc/pixel/compare_flatGT_flatW_w39.png`.

- Fit: k 0.42 right after the fill, rising by +0.30 (at the bound) with a length of 3.0 kDN of spilled charge, to 0.72. Training loss 541k -> 494k (-9%; the second spill and kernel gave -1 to -2%).
- Held-out WASP-39 per group: next to a full pixel 369 -> 296 DN; full pixels 38 -> 36; column sum groups 4 / 5 -598 / -1021 -> -367 / -431 DN. Row 16 at group 5 short by 1.2 kDN instead of 2.3 (column 100). Worse at 20-40 kDN (141 -> 215 DN): row 14 of column 100 is now 0.7-1.4 kDN high from group 1.
- A2 sits at its bound: widen it. A newly full pixel passes on less than one that has been full a while; this conflicts with the census (no change over successive full groups, n 12), which measured groups after the first full one, where C is already several kDN.

---

**Terms used throughout**

- A **read** is the recorded counts at one group; read 0 is the first.
- A pixel **fills** when it reaches its plateau, about 55.5 kDN above bias.
- The **hand-off** is what happens around a pixel as it fills and its neighbours take over.
- The **response** of a read is how much it changes per unit of fractional dimming.

## Bottom line

**1. I don't believe any of our current setups reaches tens of ppm.** This covers the time-stepped
flow model (stages 2-6), the hook model and the static map with free pair laws.

- They all fit absolute ramps and read the depths off the fit.
- The best depth scatter in saturated bins is 603 ppm: stage 6, with a new estimator, over only
  6 bins. The group cut gets 110-180 ppm in comparable tests.
- Since the walls model in October (919 ppm), the best scatter has improved only to that 603 ppm.
  The reads after a fill would need about 3-10x better response than we have (Section 2.3).
- In every visit that saturates, the hand-off happens inside a single group, so the data barely
  constrain what the depth needs there. For those reads, more modelling on the same data will
  give incremental gains. That is a data limit, not only a model limit.

**2. The wall comes from what we asked of the data, not from the detector being too complicated.**
A transit depth depends on how each read responds to a small dimming, which is the local slope of
the ramp at that read. It does not depend on how well a model matches the ramp's values. Our
models with the best absolute fits have the worst response (Section 2.2).

**3. Two findings from this session change the plan.**

- **Lamp ramps exist in exactly our mode.** MAST has in-flight internal lamp exposures in SUB512
  with PRISM: 110 groups in nearly uniform light, plus 2-group ones at stellar rates. They give a
  pixel's own response directly. Above about 10 kDN its slope is close to CRDS 0024, and it rules
  out the "0022 plus linear sharing" reading in our progress report.
- **Charge is conserved until a pixel fills.** Pass each pixel through the lamp curve and sum the
  rows of a column, and the summed rate stays constant to about 0.1-0.3% in all 10 visits I
  checked, with nothing fitted to any star (Figure 4). Before the first fill, a column sum needs
  no sharing model at all.

**4. The simplest estimator is already limited by noise in the test I could run.** It passes every
pixel through the lamp curve, sums the rows, uses the reset as a zero point, and stops at the first
fill in the column.

- On WASP-39, in the flat-bottom test, it scatters about 80-130 ppm per 0.04 um bin against SOSS.
  Its own noise in that test is 80-160 ppm.
- The usual slopes-only cut scatters about 200-260 ppm in the same test (Figure 6).
- This test cannot see below about 100 ppm. Experiment E1 is what can show whether this reaches
  tens of ppm.

**5. The reads after a fill are worth much less than we assumed.** For TRAPPIST-1 (5 groups), they
would improve the noise by at most 12%, in the worst band. For WASP-39 the figure is about 40% in
the worst bands. Using the reset as a zero point gains 15-45% with no physics model.

**My recommendation, in order:**

1. Build and test the conservation estimator on WASP-39 and TRAPPIST-1 (hours on the laptop).
2. Pin the physics where it pays: the lamp curve and a one-coefficient sharing law.
3. Treat the reads after a fill as a separate research problem, and get data that resolve the
   hand-off in time. That includes a small lamp calibration request.

This is not giving up physics for a cut. A read before the fill cannot know what happens after it,
so stopping there is exact, not an approximation. The physics stays in the lamp curve and in
charge conservation, and the only cost is the photons left unused.

---

## 1. What we tried and what each attempt taught us

Depth scatter is PRISM minus SOSS in saturated bins, in ppm. The ranges and bins differ between
rows, so treat these as orders of magnitude.

| Attempt | Scatter | Lesson |
|---|---|---|
| CRDS or per-pixel self-correction, all groups | 610-790 | Neighbours receive charge that no own-pixel curve can explain |
| Group cut | 110-170 | Hard to beat; it keeps only reads before the hand-off |
| Per-pixel GP maps with exchange | 490-3560 | Flexible fields absorb misfit; ramp chi2 and depths rank models differently |
| Blooming terms, joint five-target fit | 4700-4900 | A filling source acts as a step that amplifies errors |
| JAX forward model | 4300 | Sharing and blooming are degenerate |
| Sharing, spill and walls | 920 | The first real step forward; full pixels as walls is right |
| Knee and finer time steps | 1220-2600 | Chi2 halved while depths got worse |
| Exponential refusal and halo | 1130; 640 through the full reduction | Column-to-column misfit sets the limit |
| 17 visits, stage 2 | 1235 | Per-pixel sharing trades against per-pixel non-linearity (r about -0.85) |
| Stage 6, global sharing | 603 (new this session) | Worse chi2 than stage 2, much better depths |
| Hook model | none computed | The hook amplitudes absorbed wing misfit |
| Static map, free pair laws | absolute error 0.13-0.9%; depths 3185 with its crude spill | Best absolute prediction, worst response |

Three patterns run through this:

- Better chi2 has repeatedly come with worse depths.
- Fewer free parameters have repeatedly meant better depths.
- The group cut was never beaten, and we never asked why it works. Section 3.3 answers that:
  below the first fill, column sums conserve charge.

---

## 2. Why we hit the wall

### 2.1 A transit is the ramp played slightly slower

We showed that a pixel's response depends on accumulated charge, not on rate. So when all the light
dims by a fraction d, the detector goes through the same sequence of states, only slower. The
in-transit ramp is the out-of-transit ramp replayed at speed (1 - d):

```
X_in(t) = X_out((1 - d) t)     so     X_out(t_k) - X_in(t_k) = d * t_k * X'(t_k)
```

The depth signal at a read is the **local slope of the ramp at that read, times the time**. Nothing
else enters. Figure 1 shows this in plain data, as the depth recorded in each group increment
divided by the true depth.

![Recorded depth over true depth per row and group increment](validation/prism_multi/doc/brainstorm/fig_depth_map.png)

*Figure 1. WASP-39 b, no model. Left: a column whose core fills. Right: a column where nothing
fills. A value of 1 means the increment records the true depth.*

- **Column 140, row 15 (nothing fills).** The recorded depth falls from 0.95 to 0.22 of the truth
  as the ramp flattens. There is no spill here; this is only the slope.
- **Column 106, row 15 (fills).** Once the pixel is full, its slope is zero and it records no
  depth. The increment in which it fills reads about -6 times the truth, because in transit it
  fills later and collects more.
- **Column 106, row 16 (neighbour of the core).** At read 2 the ramp has just turned upward, with a
  slope of about 14.9 kDN/group against 19.8 kDN recorded at t = 3. The formula predicts 2.26 times
  the true depth in the cumulative counts; the measured value is 2.22.

These amplifications are the source of our false dips. A dimming of 2% delays a fill by 2% of its
time, and that moves a large chunk of charge between increments.

**What this requires.** The error in the response must be smaller than target/depth:

| Target | Depth | Response error allowed |
|---|---|---|
| WASP-39 b, 30 ppm | ~22,700 ppm at the flat bottom | 0.13% |
| TRAPPIST-1 planets, 30 ppm | ~3500-7500 ppm, by planet | about 0.4-0.9% |

So at the same number of ppm, TRAPPIST-1 is about 3-6x easier than WASP-39.

### 2.2 Absolute fit quality does not rank response quality

I took three existing fits and computed each one's response by dimming its light map by 2.25%. I
then compared that with the real in-minus-out difference of the WASP-39 ramps, solving for one
depth per bin. The model's absolute misfit cancels in this estimator; only its response matters.
This covers columns 100-112 and 6 bins. "Median |z|" is the misfit in units of the data noise.

| Fit | Absolute median \|z\| | Response chi2/obs | Depth - SOSS rms |
|---|---|---|---|
| **All reads** | | | |
| Stage 2 (per-pixel sharing) | 9.5 | 142 | 1385 |
| Stage 6 (global sharing) | 9.7 | 65 | 603 |
| Static map with saturation | 13.9 | 1338 | 3185 |
| **Reads before the hand-off** | | | |
| Stage 2 | 7.8 | 2.7 | 73 |
| Stage 6 | 7.2 | 5.3 | 82 |
| Static map with saturation | **2.1** | **31** | **1645** |

In the reads before the hand-off, the static map fits the ramps more than 3x better than stage 6
and responds about 6x worse. Stage 6 has twice the chi2 of stage 2 and half the depth scatter. This
agrees with your point that training chi2 is not the test. It also adds something: absolute
predictive error isn't a sufficient test either, because it doesn't measure the slope at the read.

Changing the estimator alone is not the fix. Stage 2 gives 1385 ppm with this estimator and 1235 ppm
with the old tied in-transit fit, so its response is simply wrong.

I can't fully separate the static map's crude spill from its free laws here. The laws fitted to the
non-saturating visits, applied to WASP-39, give a response of 0.999 at read 0 and 0.04 at later
reads, but those laws are extrapolating into charge pairs they never saw. E8 includes a fair test.

### 2.3 Reads after a fill are far from what they would need

Response error by state in the same window, as data over model with 1.00 meaning correct. These are
averages over a state. Individual pixels are off by about 10%.

| State of the increment | Stage 2 | Stage 6 |
|---|---|---|
| Before the hand-off, group 0 | 0.988 | 0.944 |
| Before the hand-off, later groups | 1.017 | 1.032 |
| Neighbour fills during the increment | 0.934 | 0.957 |
| Neighbour already full, own charge < 40 kDN | 1.013 | 1.063 |
| Own charge above 40 kDN beside a full pixel | -0.104 | 0.998 |
| Fills during the increment | 0.976 | 1.003 |

Using all reads would cut the photon noise roughly in half in this window (from 107 to 55 ppm). But
with stage 6, weighting those reads by an assumed 5% response error gives scatter 192 ppm at noise
92 ppm, while using only the reads before the hand-off gives 82 ppm at noise 107 ppm. By a rough
scaling of those numbers, they only start to help once their response is good to about 1-2%, and they
are at about 3-10%.

### 2.4 The fits drove the own non-linearity the wrong way

Since stage 3 we have let the shape of the own non-linearity float, and it moved toward CRDS 0022
below 20 kDN. The progress report read this as "own curve like 0022, plus linear sharing". The lamp
data say otherwise (Section 3.1). This probably explains why stage 6 has a response error of 5.6% at
read 0 and a mean depth 640 ppm below the cut in the reads before the hand-off.

### 2.5 No visit resolves the hand-off in time

*(Correction: true of the visits we had fitted, but not of the public data. See "Overnight results".)*

A fill takes a few kDN. The visits in which a pixel fills step by about 13-33 kDN per group at the
first read. The hand-off therefore always happens within one group, and only its integrated effect is
measured, while the depth needs the slope on either side of it.

The visits that sample finely never reach the plateau: WD 0145 and Kepler-51 step by about 2-3 kDN
per group. The best public case I found is Ross 458C (300 groups, 0.3 kDN per group), which reaches the
knee and stops at 53.3 kDN.

### 2.6 Free laws wander where the data don't constrain them

In the non-saturating static fit, for 45 kDN next to 18 kDN, the one-row law moves 332 DN while the
two-row law moves -1156 DN in the opposite direction. The lamp slit edge says the two-row term is
consistent with zero (Section 3.2). The fit found a combination that matches reads, not the physics.

---

## 3. New evidence from this session

### 3.1 Lamp ramps give the own response directly

The exposures are NRS_LAMP, SUB512, PRISM, NRSRAPID, with all MSA shutters closed:

| Lamp | Groups x integrations | Programs (year) | Rate in the lit columns |
|---|---|---|---|
| FLAT5 | 110 x 10 | 6647 (2024), 9275 (2025), 12554 (2026) | about 0.44 kDN/group, reaching 46 kDN |
| FLAT4 | 2 x 500 | 1123, 1486 (2022), 4458 (2023), 6647, 9275, 12554 | up to about 25 kDN/group, reaching 50 kDN |

Rows 8-21 are lit nearly uniformly, with sharp edges. I read this as the image of the S1600A1 fixed
slit; the headers don't name the slit. In uniform light, what a pixel gives to its neighbours it
gets back, so the ramp shows the own response alone.

![Own response from the lamps against the CRDS files](validation/prism_multi/doc/brainstorm/fig_own_curve.png)

*Figure 2. Left: recorded over linear counts in uniform light. Right: the test at stellar rates,
as predicted minus measured ratio of the two FLAT4 reads, using the 2025 exposure.*

- **Slope.** About -0.006 per kDN from 6 to 38 kDN in all three epochs. CRDS 0024 gives -0.005 to
  -0.008, and 0022 gives -0.0034 to -0.0041. The stellar core has -0.007, so sharing adds only about
  -0.001, not the -0.0035 we inferred.
- **Repeatability.** The three epochs agree to better than 1e-3 in recorded/linear below 46 kDN
  (spread 1-7e-4).
- **Rate.** The curve from the slow lamp predicts the fast lamp to within 0.4% up to a second read of
  50 kDN, a factor of about 50 in rate. CRDS 0024 is off by up to 1%, and 0022 by up to 3.7%. A joint
  fit should absorb the remaining 0.3%, unless it is a real rate effect (E4).
- **0024 at low charge.** The lamp doesn't show 0024's extra curvature below 10 kDN. The two differ
  by about 2% at 10 kDN.
- **Per-pixel differences.** Slope deviations repeat between epochs at r = 0.17 below 20 kDN (mostly
  noise) and r = 0.50 above 20 kDN. That matches the earlier finding that pixel differences are real
  only at high charge. The sd is about 0.001 per kDN above 20 kDN.

### 3.2 The slit edge is a clean sharing experiment

At the slit edge, a bright row sits next to a faint one, with no full pixels and with the own curve
known. Taking the own curve out shows charge moving across the edge as the ramp fills.

![Charge moved across the slit edges](validation/prism_multi/doc/brainstorm/fig_slit_edge.png)

*Figure 3. Change in linearised rate from early to late in the ramp, per row, against a law with one
coefficient.*

The law is the integrated brighter-fatter form, the same as the difference-driven sharing proposed
in the progress report:

```
dA_pq/dt = a (Q_p - Q_q) (lambda_p + lambda_q)/2     integrates to     A_pq = (a/4)(Q_p^2 - Q_q^2)
S_p = Q_p - sum_q A_pq                               X_p = g(S_p), with g the lamp curve
```

- a = (2.10 +- 0.16)e-6 per DN between adjacent rows.
- The two-row coefficient is (-0.04 +- 0.09)e-6, consistent with zero.
- The residual is 1.24 DN/group, against 4.11 without sharing.
- Interpreted as a change in effective pixel area, this is about 1.5e-6 per electron, roughly 5x the
  2.9e-7 that Choi & Hirata measured on an H4RG-10. It is a different detector and my conversion is
  rough, so I would not lean on that comparison yet.

**Test with nothing fitted to any star.** I took the mean 0024 curve plus this one coefficient, with
the light map from read 0 only, and compared the response with real WASP-39 data, in reads before the
hand-off across columns 40-205 (using 0024 here rather than the lamp curve did slightly better):

| Read | Bright pixels, no sharing | Bright pixels, with sharing | Faint pixels, no sharing | Faint pixels, with sharing |
|---|---|---|---|---|
| 0 | 1.003 | 1.002 | 1.026 | 1.015 |
| 1 | 1.008 | 0.996 | 1.054 | 0.996 |
| 2 | 1.008 | 1.012 | 1.100 | 0.972 |
| 3 | 0.965 | 1.000 | 1.189 | 0.975 |
| 4 | 0.952 | 1.016 | 1.195 | 0.926 |

The statistical errors are 0.001-0.005. This uses one lamp-measured number and is at least as good as
any fitted model we have on bright-pixel response, though over a wider window than Section 2.3. Faint
pixels are still off by up to 7%, but they carry little weight.

The same law predicts absolute ramps on the five non-saturating visits to 0.6-1.0% of the increment
(lamp curve), against 2.3-3.1% with no sharing. The fitted static map does better in absolute terms
(0.13-0.9%, with a slightly different selection of reads), which fits Section 2.2: it was trained on
absolute ramps, with about 1750 parameters.

The mean depth is a strong lever on a. Mean depth minus SOSS goes from +252 ppm at a = 0 to -24 ppm
at the lamp value and -387 ppm at a = 3e-6. So the lamp's uncertainty alone is worth about +-50 ppm
in the mean. That landing near zero is encouraging but not decisive.

### 3.3 Charge is conserved until a pixel fills

This is the most useful result. Sum each column over rows, through the lamp curve, and look at the
rate per read.

![Column-sum rate per read, raw and through the lamp curve](validation/prism_multi/doc/brainstorm/fig_conservation.png)

*Figure 4. Dashed: raw counts. Solid: through the lamp curve. The first read's small offset is a
per-visit first-read effect.*

- **No pixel fills:** from read 1 on, the linearised rate is flat to about 0.1-0.3% in all 10 visits
  (WASP-39, HATS-72, TOI-4010, WASP-103, TRAPPIST-1, Teegarden's star, LP 791-18, PH2, TOI-3714,
  Kepler-167). The raw rate falls by 7-12% in the same reads.
- **A pixel fills:** the rate stays flat until the read where a pixel reaches its plateau, then
  drops. For WASP-39 it goes 1.006, 1.000, 0.930, 0.842; for TRAPPIST-1 it goes 1.005, 1.005, 1.005,
  0.963.

So:

1. The own curve is right to this level, using a curve measured with no star at all. It also holds
   across these columns (60-175, about 0.75-2.5 um), which suggests it depends little on wavelength.
2. Before the first fill, sharing moves charge but loses none.
3. Below the first fill, nothing else is missing: no unrecorded fraction is needed beyond the own
   curve.
4. Real loss starts only with a fill. A rough fit gives about 0.28 of the light of a full pixel lost,
   though that fit describes the data poorly (Section 3.6), and the lamp curve is extrapolated above
   about 50 kDN.

**Ross 458C shows the same thing at the knee, resolved in time.** The core reaches 53.3 kDN. Row 15
gives up 114 DN/group, rows 14 and 16 gain 100 DN/group, and the window total falls by only 20 of 2600
DN/group, or 0.8%.

![Ross 458C knee resolved in time](validation/prism_multi/doc/brainstorm/fig_ross.png)

*Figure 5. Ross 458C, 300 groups, about 0.3 kDN per group. Left: one column. Right: summed over 26
columns.*

This dataset is also the first I know of that can isolate horizontal transfer. Its spectral peak is
only a few columns wide, so a bright pixel has a pixel at half its rate beside it in the same row. It
also lands on the same columns as WASP-39's core, and the second exposure puts the trace on row 19.

### 3.4 The simplest estimator is already limited by noise

The recipe is: linearise every pixel, sum rows 10-20, use the reset as a zero point, and stop at the
first read where the column or a neighbouring column has a pixel above a limit. No sharing law is
involved, because transfers cancel in the sum. Jitter across the dispersion cancels for the same
reason.

![Depth minus SOSS for three estimators](validation/prism_multi/doc/brainstorm/fig_depths.png)

*Figure 6. Flat-bottom test: 3000 integrations, median ramps, line baseline. SOSS is scaled to the
flat bottom with its own limb darkening.*

All in ppm per 0.04 um bin:

| Estimator | 0.6-2.08 um mean / rms | 1.0-1.5 um mean / rms | Noise |
|---|---|---|---|
| Cut, slopes only (the usual ramp fit) | -198 / 214 | -310 / 261 | 180-190 |
| Cut, reset as zero point | -37 / 122 | -88 / 109 | 105-155 |
| Column sum, reads below 50 kDN | -67 / 112 | -60 / 97 | 84-160 |
| Column sum, reads below 53 kDN | -78 / 131 | -57 / 78 | 82-156 |

Noise comes from comparing the two halves of the flat bottom. It is lower toward 1.0-1.5 um. For the
two cut rows it was measured over 1.0-1.7 um rather than 1.0-1.5 um.

- Using a per-pixel 0024 curve instead of one mean curve doesn't help at this noise level.
- The test bottoms out at the noise, so it can't yet say whether per-pixel terms matter.
- For comparison, the pipeline group cut (full light curves, slopes only) scatters 154-183 ppm about a
  smooth trend, where its errors predict 61 ppm. That excess is about the same size as the systematic
  I find for slopes only below, so I think the slopes-only ramp fit is causing most of it.

**Projected noise for full light curves.** The slopes-only cut has 47-50 ppm in full light curves and
about 185 ppm in this test. The same ratio applied to the column sum gives about 20-40 ppm per 0.04 um
bin. This is a projection; E1 measures it.

### 3.5 Why the reset as a zero point matters

The reset fixes where the ramp starts. Using it does two things:

- **Less noise.** A pixel with two usable reads collects twice the photons from the reset as between
  the reads. Measured on column sums per block, the noise falls by 1.85x (WASP-39, read 1), 1.66x
  (TRAPPIST-1, read 1) and 1.22x (TRAPPIST-1, read 4). Reset noise (about 28 DN) is small next to
  photon noise in bright columns.
- **Less systematic error.** With slopes only, everything rests on the last read, where the curve is
  least certain. With the zero point, a line through the origin gives high-charge reads less leverage.
  Comparing the two halves of the flat bottom, their shared residual is 153-215 ppm for slopes only and
  16-72 ppm with the zero point. By my estimate, shared noise alone (baseline and SOSS) gives about
  60-100 ppm, so I see no detector systematic left in the zero-point version at this sensitivity.

Faint columns need care, since reset noise matters there and the bias drifts by about 1 DN per visit.
The right form is a generalized least-squares ramp fit that treats the reset as one more read with 28
DN of noise. This could help all few-group PRISM time series, not only saturated ones.

### 3.6 What later reads are worth, and what didn't work

**Noise gains in photon-count terms**, using reads before a pixel in the column or its neighbours passes
53 kDN:

| Visit (groups) | Band (um) | Reads usable | Gain from the zero point | Further gain from all reads |
|---|---|---|---|---|
| WASP-39 (5) | 1.0-1.3 | 2 | 1.45 | 1.40 |
| WASP-39 (5) | 1.3-1.6 | 2 | 1.36 | 1.32 |
| WASP-39 (5) | 1.6-1.85 | 3 | 1.21 | 1.16 |
| TRAPPIST-1 (5) | 1.0-1.3 | 4 | 1.19 | 1.12 |
| TRAPPIST-1 (5) | 1.3-1.6 | 5 | 1.15 | 1.03 |
| TRAPPIST-1 (5) | 1.6-1.85 | 4 | 1.15 | 1.04 |
| WASP-103 (5) | 1.0-1.3 | 3 | 1.24 | 1.21 |
| HATS-72 (3) | 1.0-1.3 | 1 | 2.34 | 1.39 |
| Teegarden's star (7) | 1.0-1.3 | 5 | 1.13 | 1.15 |

22 of the 27 TRAPPIST-1 visits have 5 groups. I didn't measure a 6-group visit; I expect about 1.2 for
the last column there. Reads after a fill also have extra leverage, because of the amplification in
Section 2.1. In the 13-column test that took the noise from 107 to 55 ppm, so 1.40 can understate the
gain for WASP-39, if the response were known to better than 1%.

**Things I tested that failed:**

| Idea | Result (depth rms in saturated bins) |
|---|---|
| Model-free slope at each read, per pixel | 800-2000 ppm |
| Same, on the linearised column sum, all reads | 700-1700 ppm |
| One-parameter loss after a fill, with fill times from the data | 700-1800 ppm; increments still off by 4.5-5.7% |
| Soft-weighting later reads with current fits | No gain unless their response is good to about 1% |

Slopes over one group are too coarse near a kink. Reads after a fill need something better than
interpolation.

**Smaller findings:**

- **Inter-pixel capacitance has never been in our models.** The hot pixel at (21,130) gives 0.57% per
  horizontal neighbour (0.59, 0.57, 0.56 in the three cleanest visits; the vertical value is
  contaminated by the trace wing). If the vertical value is similar, that is about 4% of the signal of a
  faint pixel next to a bright one. Its share also stops growing when the bright pixel fills.
- **The plateau does not depend on rate.** It shifts by -8 DN per e-fold in rate (156 pixel-visits, over
  a factor of only about 2.5 in rate). If a forward-biased diode set the plateau, I would expect hundreds
  of DN per e-fold (kT/q is about 3.4 mV at 40 K; I assumed about 6 uV/DN). So the 1.1 kDN refusal scale
  should not be read as a diode turn-on. Yet the neighbour's kink and the core's plateau coincide to about
  0.03 group in column 106. What sets the plateau is an open question.
- **Pointing jitter is a second perturbation with high signal.** In blocks of 20 integrations, the first
  mode changes rows 14 and 16 by about +-0.5% with opposite signs. That is a test of the response to
  moving light, comparable in total signal to the transit. It exists even in visits with no transit.
- **Long-range charge.** A 2026 SPHEREx paper (Fazar et al.) speculates that saturated pixels are forward
  biased and glow like an LED, reaching tens to hundreds of pixels. They say this hasn't been tested in the
  lab. It may bear on where our lost fraction goes; E12 is a cheap look.

### 3.7 How far to trust all this

- The flat-bottom tests use one visit and bottom out at 100-150 ppm per bin. "Limited by noise" means no
  systematic is visible at that level, not that none exists at 30 ppm.
- The pixel-level comparisons with existing fits use 6 bins.
- The depth means rest on scaling SOSS by its limb darkening, which I did approximately. Treat means below
  about 100 ppm as unresolved.
- I measured the slow lamp curve only where the lamp is bright: columns 118-194, or 1.44-2.76 um. WASP-39's core
  reaches down to about 0.7 um and TRAPPIST-1's to about 1.05 um, and absorption depth changes with wavelength.
  The fast lamp and Figure 4 reach shorter wavelengths, and E4 and E5 check this directly.
- The lamp curve is measured to 46 kDN slowly and to 50 kDN fast. Anything above that is extrapolated.
- TRAPPIST-1 hasn't been tested with any of this. Conservation holds there, but I have computed no depths.
- SOSS has its own limit: 39 ppm per bin, and our pipeline PRISM-SOSS offset at 2.06-2.84 um is +156 ppm
  where Carter & May report -10 +- 27 ppm. That needs understanding before we quote tens of ppm on WASP-39.

---

## 4. How to judge models from now on

Absolute predictive error stays useful, but it can't be the deciding metric (Section 2.2). I propose this
order:

1. **Scatter against noise.** Depth scatter about a smooth curve, divided by noise measured from independent
   halves of the data. A value near 1 means no visible systematic.
2. **Consistency without any truth.** Within a column, the depth from each read and each row should agree once
   the response is applied. This needs no SOSS and covers every visit with a transit.
3. **Repeatability.** The same planet across visits (27 TRAPPIST-1 visits; WASP-19 twice; TOI-4010 three times).
4. **SOSS, last,** for WASP-39 only, in wide bins as well as 0.04 um, since SOSS noise limits it at about 55 ppm per
   0.04 um bin in the difference.
5. **Absolute prediction on held-out integrations and visits,** as you set it, for any pixel-level model.

Fit on absolute ramps with a robust loss and on the response together. Hold out columns and visits for the response
too.

---

## 5. The top models

Listed by what I expect them to deliver for the effort. The odds are my judgement, not measurements.

### Model A: conservation estimator (linearise and sum)

**Picture.** Charge moves between rows but isn't lost until a pixel fills, so count all of it. Pass each pixel
through the lamp curve to undo its own response, then add the rows. Before the first fill, the sum tracks the light
collected so far, to the 0.1-0.3% measured in Section 3.3.

```
C_c(t_k) = sum_r L(X_r,c,k)  =  Lambda_c * t_k     (reads before the first fill in the column)
depth_c  = 1 - Lambda_c,in / Lambda_c,out           (line through the reset)
```

- **Free parameters:** none beyond the lamp curve, plus the choice of the read limit.
- **Why it's first:** it needs no sharing law, jitter cancels, and it works per integration, so it can replace ramp
  fitting in these columns.
- **What it can't do:** use the reads after a fill.

### Model B: lamp-anchored pixel law

**Picture.** The same physics at pixel level, for when a column sum isn't enough. Each pixel has its own curve from
the lamp; charge crosses each boundary in proportion to the charge difference and the light there; then capacitive
coupling copies a little of each signal to its neighbours.

```
S_p = Q_p - (a/4) sum_q (Q_p^2 - Q_q^2)     X_p = g_p(S_p)     X_p -> X_p + alpha sum_q (X_q - X_p)
```

- **Free parameters:** none fitted to stellar ramps. a comes from the slit edge, alpha from hot pixels, and a per-pixel
  high-charge term from the lamps and CRDS.
- **What it adds to A:** optimal row weights, pixel reads beyond the column limit, jitter modelling, a meaningful
  ramp prediction test, and the starting state for Model C.
- **Rule:** nothing in this model is fitted to stars until it fails a test that says what to add.

### Model C: one transport law from first electron to full well

**Picture.** A photo-electron wanders above the junctions until one captures it. A junction captures less well as it
fills, and not at all when full. A little charge recombines on the way.

- Early on, this gives brighter-fatter: the emptier neighbour captures slightly more.
- Near full, it gives refusal.
- Once full, the pixel is a wall. Charge walks past it to the nearest pixel with room. It can walk along a saturated
  row, and it spills horizontally wherever a neighbour in the row has room, as you ruled there must be.
- The further it walks, the more recombines, so loss grows with cluster size. The halo is the tail of the walk.

```
n = (D + diag(sigma(Q)) + beta)^-1 lambda     (D: hopping between neighbours)
dQ_p/dt = sigma(Q_p) n_p                       X_p = r(Q_p)
```

- **Free parameters:** about 4-7 global numbers: reach, sigma near full (2-3), beta, perhaps a glow term. The read-out
  r(Q) is fixed so that uniform light reproduces the lamp curve, and the slope of sigma is fixed so that the slit edge
  gives the measured a.
- **Fits:** no per-pixel parameters. Light comes from the early reads, so it can't absorb misfit.
- **Why it's attractive:** it replaces sharing fractions, the spill split, walls, room weights and the halo with one
  mechanism, and each of those was added because a fit needed it. The solver machinery already exists.
- **Limit:** it can only be pinned down where the data constrain it, which is the point of E9 and E19.

### Model D: empirical column response after a fill

**Picture.** In linearised column sums, the rate after a fill is the full rate minus a loss that depends on which rows
are full. The transit measures that rate at each read directly, since y_k / (d t_k) is the slope. Take d from the reads
before the fill in the same column, then learn the loss as a function of fill state across columns and visits.

- **Free parameters:** 5-10. The one-parameter version failed, so this needs more than a constant.
- **Appeal:** it's cheap, needs no truth, and targets exactly what the depth needs.
- **Risk:** the loss may depend on sub-group timing that no low-dimensional state captures.

### Model E: learned flux (only if C shows the structure is right but the form is wrong)

**Picture.** Keep the structure: a time-stepped flow with conserving pair fluxes and a local loss. Replace sigma and the
hop law with small neural networks of (Q_p, Q_q, lambda_p, lambda_q), trained on absolute ramps, response and jitter
across all public visits.

- **Risk:** like the static map, it can fit reads and get slopes wrong unless the response is in the loss.
- **Needs:** many more visits, and GPUs.

### Model F: device simulation (low priority)

**Picture.** A 3-D drift-diffusion simulation of a small pixel patch gives the true form of sigma(Q) and the spill
kernel. It's useful only if Model C's functional form is in dispute. As far as I know the layer structure isn't public,
so the results would still need calibrating to the data.

### My odds

| Outcome | Odds |
|---|---|
| A reaches scatter near noise on WASP-39 in full light curves (at most 60-80 ppm per 0.04 um bin, against 154-183 now) | 65% |
| A reaches at most 50 ppm per 0.04 um bin against SOSS | 35%, limited partly by SOSS itself |
| A reaches about 30 ppm in 0.2 um bins | 60% |
| A (or A + B) meets the response requirement for TRAPPIST-1 (about 0.5%) | 70-75% |
| C reaches about 1% response after a fill with current data | 25-35% |
| C reaches about 1% with the Ross 458C knee and new lamp data | about 50% |
| D reaches about 1% response after a fill | 20-25% |
| E beats C, given enough data and GPU time | 30-40% |

---

## 6. Experiments

Costs are for this laptop (8 GB RAM, about 5.6 GB of free disk) unless stated. Development time is separate. Cost
estimates for the larger experiments are rough.

| ID | Experiment | Tests | CPU/GPU | Disk |
|---|---|---|---|---|
| E1 | Full light curves, WASP-39 | A | < 1 CPU-h | none |
| E2 | TRAPPIST-1: 4 visits, then 27 | A | ~1 CPU-h, then ~2 h | then ~3 GB |
| E3 | Read and row consistency across visits | A, B | ~1 CPU-h | none |
| E4 | Final lamp curve | A, B | minutes | ~170 MB |
| E5 | Final sharing law and capacitance | B | minutes | none |
| E6 | Noise correlations in the flats | B | minutes | none |
| E7 | Jitter as a response test | B, C | minutes per visit | none |
| E8 | Pixel law through to depths | B | 1-2 CPU-h | none |
| E9 | Ross 458C knee; survey of long ramps | B, C | < 1 CPU-h | 1.5 GB per segment, transient |
| E10 | Transport model | C | hours to overnight | none |
| E11 | Empirical response after a fill | D | < 1 CPU-h | none |
| E12 | Far-field charge | C | minutes | none |
| E13 | Reduce all public SUB512 visits | all | ~10 CPU-h | ~1 TB transient, ~18 GB kept |
| E14 | Cosmic-ray charge steps | B, C | 50-100 core-h | ~10 GB per visit, transient |
| E15 | Transport fit on all saturated columns | C | 100-500 core-h or ~10 GPU-h per fit | ~20 GB |
| E16 | Learned flux | E | 400-1000 GPU-h | ~20 GB |
| E17 | Posterior and depth covariance | C | ~80 GPU-h or ~1000 core-h | small |
| E18 | Device simulation | F | 1e4-1e5 core-h, plus a licence | ~100 GB |
| E19 | Lamp calibration request | B, C | JWST internal time, tens of minutes | small |

### Tier 0: do now (hours)

**E1. Full light curves with the conservation estimator, WASP-39.**

- **Question:** does the column sum stay near noise once noise is 3-5x lower?
- **How:** for each block, compute the column sums through the lamp curve at the allowed reads. Fit a line through the
  reset in generalized least squares, treating the reset as a read with 28 DN of noise. Fit the light curves as in
  `validation/wasp39/wasp39_spectrum.py`, with the orbit fixed and the same limb-darkening treatment as the SOSS fits.
  Start from `validation/prism_multi/brainstorm/check_colsum_lin.py`. Scan the read limit (46, 50, 53 kDN).
- **Also check:** the PRISM-SOSS level at 2.06-2.84 um (the +156 ppm).
- **Pass:** scatter about a smooth curve at most 1.3x the noise; noise at most 40 ppm per 0.04 um bin in 1.0-1.5 um.
- **Fail:** scatter stays near 150 ppm. Then look at baselines, limb darkening and bias drift before any detector term.

**E2. TRAPPIST-1.**

- **Question:** is the method good enough for the actual goal?
- **How:** run E1 on 1331 o001-o003 and o104. Compare the saturated and unsaturated bands for a break in the spectrum,
  and compare visits of the same planet. Then reduce the other 23 visits. MAST also lists TRAPPIST-1 in SUB512S (program
  2420), which is not in our survey table and reads faster.
- **Disk warning:** the fetch script stops below 4 GB free, and the compact ramps need about 3 GB, so this needs space
  freed or the other machine.
- **Pass:** no break at the band edge; visit-to-visit scatter consistent with the noise.

**E3. Consistency without truth.**

- **Question:** do reads and rows agree within a column, in every visit with a usable transit?
- **How:** for the column sum, depth per read. For pixel laws, depth per row and read.
- **Why:** this metric covers visits with no SOSS, and it finds where the response breaks.

**E4. Final lamp curve.**

- **How:** a joint fit of FLAT5 (0-46 kDN) and FLAT4 (to 50 kDN) from all epochs, with the first-read offset free. Then
  check against time (2022-2026) and against wavelength (split by column).
- **Pass:** a single curve to about 0.1%.
- **Fail:** a wavelength dependence would mean the star's own spectrum matters, and the curve must depend on column.

**E5. Final sharing law and capacitance.**

- **How:** slit edges against wavelength, against rate (the FLAT4 edges reach stellar rates) and against the charge
  difference. Capacitance from all hot pixels, with the trace wing subtracted, for a vertical value.
- **Fail:** if a differs much between the fast and slow lamps, the law isn't purely charge-driven, and that needs rethinking.

### Tier 1: this week and next

**E6. Noise correlations in the flats.**

- **Question:** does an independent measurement give the same a?
- **How:** FLAT4 has 500 integrations at stellar rates. Remove the lamp's flicker first (it dominates the correlation
  now), then measure variance and neighbour covariance against charge, following Hirata & Choi. Variance separates
  read-out non-linearity from lost charge, and it was already falling with charge in `prism_noise.py`.
- **Pass:** a within about 20% of the slit-edge value.

**E7. Jitter as a response test.**

- **How:** extract modes from block-to-block changes. Use read 0's pattern as the light perturbation, propagate it through
  the model, and compare with later reads.
- **Why:** it tests the response next to full pixels without any transit, including where a full pixel's light goes.

**E8. Pixel law through to depths.**

- **Question:** does pixel-level modelling beat the column sum, and by how much?
- **How:** apply Model B with optimal row weights and with reads beyond the column limit. As a fair test of the free laws,
  compare the response of the static fit in its own domain, on the TOI-3714 and TOI-3984 transits.
- **Stop if:** it can't beat A by about 10-20% in noise without added scatter.

**E9. Knee resolved, and a survey.**

- **How:** reduce all 6 Ross 458C segments (1.5 GB each, cropped and deleted one at a time). Measure the refusal curve at
  0.3 kDN sampling, where the charge goes, horizontal against vertical, and how far it reaches. Then survey which long
  ramps pass full well: fixed-slit calibrators in SUB512 (340, 250 and 160 groups exist) and lamp exposures in any
  subarray, including full frame.
- **Why:** this is the only way to constrain the hand-off with current data.

**E10. Transport model.**

- **How:** replace `rate` in `prism_share_model.simulate` with Model C. Use the window of columns 100-112 and about 8
  visits. Fit about 6 parameters with light from early reads, on absolute ramps plus the response on flat-bottom data. Hold
  out columns and visits.
- **Pass:** response within about 1% per state after a fill on held-out columns; it reproduces the Ross 458C knee.
- **Stop if:** response errors stay above 3%, or parameters drift between visits, after about 2 weeks. Then drop reads after
  a fill unless E19 data arrive.

**E11. Empirical response after a fill.**

- **How:** fit the loss against fill state on half the columns, and predict the rest and other visits. Extend
  `check_colsum_loss.py`.
- **Stop if:** increments remain off by more than 1%.

**E12. Far-field charge.**

- **How:** in far rows and columns, compare late-read excess across visits against the number of full pixels. Look for a
  pedestal that follows the fill time, as the SPHEREx glow idea predicts.

### Tier 2: if you have the machine

These are worth doing only after Tier 0 and Tier 1 say so, except E13, which is cheap on a larger machine and helps everything.

**E13. Reduce all public SUB512 visits.** There are 129 exposures in the survey table. It takes about 1 minute per segment and
needs network and disk rather than CPU, so a few parallel streams are enough. It gives a full-scale test of E3 and a data set
for E16.

**E14. Cosmic-ray charge steps.** A cosmic ray adds charge to a pixel mid-ramp without changing the light. Stacking events
measures how a pixel and its neighbours respond to stored charge alone, separating stored charge from accumulated light. It
needs raw integrations, and I estimate hundreds of usable events per visit on the trace.

**E15. Transport fit on all saturated columns.** The same as E10, on all columns and visits. The dense solve must become sparse.
Run it only if E10 passes.

**E16. Learned flux.** Model E on all visits: roughly 20 GPU-hours per configuration and 20-50 configurations, so tens of GPUs
for a day or two. Run it only if E10 shows the structure works but its form limits the response. Without the response in the
loss, it will repeat the static map's failure.

**E17. Posterior and depth covariance.** HMC over the few global parameters with light solved in an inner step, for an honest
covariance between bins. It's needed for a publishable error budget if Models B or C are used. With A, propagating the lamp-curve
uncertainty is enough and takes minutes.

**E18. Device simulation.** Only if the form of sigma(Q) is disputed after E9 and E19.

### Non-computing

**E19. Lamp calibration request.** This is what I would ask for if I could ask for only one thing:

- **FLAT5, 200-260 groups (10 integrations).** The existing monitoring ramp stops at 46 kDN. Going on to about 250 groups passes
  full well at 0.44 kDN per group, in uniform light, with a sharp edge next to dark rows. That resolves the hand-off in the simplest
  geometry there is, which no data do today.
- **FLAT4, 6-10 groups (100-200 integrations).** The same at stellar rates, which tests whether the hand-off depends on rate.

It uses no target and adds only tens of minutes to a monitoring program that already exists. Persistence after long saturation is
for the NIRSpec team to judge. Whether this is possible is your call; I can't assess the access.

---

## 7. Recommended order and decision points

1. **E1, then E2 (1-2 days).** This is the decision that matters most.
   - *If they pass:* you have a TRAPPIST-1 reduction and a WASP-39 proof of concept that rest on physics measured off-sky. Reads after a
     fill become an optional gain, not a requirement.
   - *If they fail:* the flat-bottom test misled us. Find out why before building anything else.
2. **E3, E4, E5 (days).** These harden Model A and measure its limits. Run them alongside step 1.
3. **E6, E7, E8 (1-2 weeks).** Decide whether Model B adds enough to keep.
4. **E9 and E19, then E10 and E11.** Decide on reads after a fill. For WASP-39, the gain is about 1.3-1.4x in photon terms, possibly more
   with leverage. For TRAPPIST-1, it's about 1.1x.
5. **Tier 2** only as those results call for it.

### What I would stop doing

- Ranking models by absolute chi2, or by absolute prediction alone.
- Fitting the own curve to stars below about 46 kDN. The lamps measure it.
- Per-pixel sharing, and free 2-D pair laws. Both can absorb misfit and both have the wrong response.
- Fitting free per-pixel light in transit. Use one depth per column.
- Using 17-visit global fits with thousands of parameters as the inner loop of model development.
- Using slopes-only ramp fits for few-group time series in bright columns.
- Reading "lost charge" from raw column sums. Most of it was the own curve.

---

## 8. What would change my mind

- E1 shows scatter well above noise in full light curves. Then conservation is not the whole story at the level we care about.
- The lamp curve depends on wavelength beyond about 0.2% (E4). Then it can't be transferred to stars this simply.
- TRAPPIST-1 shows a break at the band edge (E2). Then its lower flux, or its spectrum, brings in something I haven't seen.
- The slit-edge a differs a lot from the noise-based a (E6) or between lamps (E5). Then the sharing law is not what I think it is.
- E9 shows charge escaping far beyond the window at the knee. Then a column sum needs a wider aperture or a far-field term.

---

## Appendix: checks and references

Everything is in `validation/prism_multi/brainstorm/`. From `validation/`, `prism_multi/brainstorm/run_all.sh` reruns all but the
Ross 458C download in under 10 minutes once the lamp files are in place, and writes logs to `runs/prism_multi/brainstorm/logs/`. `make_figures.py` makes the figures.
I reran everything from that location and got the same numbers.

| Script (`check_*.py`) | What it does |
|---|---|
| `depthmap` | Recorded depth per row and group, data only (Figure 1) |
| `differential`, `classes`, `soft`, `colsum` | Response of the stage 2, stage 6 and static fits (Sections 2.2, 2.3) |
| `static_nonsat`, `laws` | Static laws without spill; the shape of the free laws (Sections 2.2, 2.6) |
| `lamp`, `lamp2`, `lamp_law`, `flat4`, `flat4_rate` | Lamp curves against CRDS and against rate (Section 3.1) |
| `lamp_edge`, `lamp_test`, `lamp_abs` | Slit-edge law and its zero-parameter test on stars (Section 3.2) |
| `conservation` | Linearised column-sum rate per read, all visits (Section 3.3) |
| `longramps`, `ross`, `ross2` | Long ramps; Ross 458C (Sections 2.5, 3.3) |
| `colsum_lin`, `cut_split`, `cutfull` | The estimators against SOSS; noise from halves (Sections 3.4, 3.5) |
| `misc`, `prize` | Zero-point noise, plateau against rate, hot pixel; gains per visit (Sections 3.5, 3.6) |
| `stretch_pixel`, `colsum_loss` | The failed model-free and one-parameter attempts (Section 3.6) |
| `jitter` | Block-to-block modes (Section 3.6) |

Downloads: three FLAT5 and one FLAT4 exposure (about 140 MB, kept in `runs/prism_multi/brainstorm/lamp`), six small rate files, and one
Ross 458C segment from each exposure (cropped to about 1 MB, raw files deleted). Nothing is pushed.

**References**

- Hirata & Choi 2020, flat auto-correlations: [arXiv:1906.01846](https://arxiv.org/abs/1906.01846)
- Choi & Hirata 2020, H4RG-10 analysis (the 2.87e-7 figure): [arXiv:1906.01847](https://arxiv.org/abs/1906.01847)
- Freudenburg et al. 2020, Fourier treatment: [arXiv:2003.05978](https://arxiv.org/abs/2003.05978)
- Zengilowski et al. 2021, blooming in H2RG arrays (more than 60% of the photocurrent shared): [JATIS 7, 026002](https://ui.adsabs.harvard.edu/abs/2021JATIS...7b6002Z)
- Fazar et al. 2026, SPHEREx artifacts (forward-bias glow, speculative): [arXiv:2608.09862](https://arxiv.org/abs/2608.09862)
- Sarkar et al. 2024, JexoPipe, WASP-39 b (grows saturation flags, calls the region tentative): [arXiv:2405.06737](https://arxiv.org/abs/2405.06737)
- A March 2026 A&A comparison of six PRISM reductions looks relevant, but I could not open it: [doi:10.1051/0004-6361/202558193](https://www.aanda.org/10.1051/0004-6361/202558193)
