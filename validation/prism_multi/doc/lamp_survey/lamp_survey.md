# Lamp ramps against a star: a visual survey

Before using the lamps to build the response curve, this survey shows what the lamp data are: how bright they are, where the light falls, which combinations of time since reset and level they cover, and how the gains (group differences) behave within and between integrations. Each property is shown next to the same property of a star, TRAPPIST-1 (program 1331, visit o001, 2023).

## The short version

- **There are two lamps, and they are very different datasets.** FLAT5 is faint: about 150 DN/group, in 10 long ramps of 110 groups (25 s). FLAT4 is about 70 times brighter, at 10,000–26,000 DN/group, in 500 short ramps of 2 groups (0.45 s). FLAT4's brightness matches TRAPPIST-1's core pixels.
- **The lamp is an extended source and the star is not.** Both lamps light the whole slit evenly: rows 8–21 are flat to a few percent, and the shape across columns is smooth. The star puts half its light into 2–3 rows per column. A lamp pixel's neighbours carry about the same charge as the pixel itself. A star's core pixel has neighbours that are 3 to 30 times fainter.
- **FLAT5 never reaches the star's regime.** Within the first 1.1 s, which is the star's whole ramp, FLAT5 pixels reach at most about 2–3 kDN, apart from a few hot pixels; the star's core reaches 30–55 kDN. FLAT5 gets to high levels only after 10–25 s. FLAT4 does sample the star's times and levels (2–30 kDN at read 1, 4–52 kDN at read 2), but only with one gain per ramp.
- **FLAT5's gain falls with time even where the level is low.** At low levels, the lamp's gain falls about 1.4% between 0.8 and 2 kDN, over 1.6 s. The star's falls 0.2% between 1.4 and 3.6 kDN, over 0.7 s. This is the "time term" from the last fit, seen directly in the data. The gain also carries about 2% extra early in every integration that follows another ramp.
- **FLAT4 is clean and stable.** Its gain is constant to 0.03% across 500 integrations, with no first-integration effect, and the same in six epochs from 2022 to 2026 to within about 0.3%. Its second gain over its first read, (X2 − X1)/X1, follows the old lamp curve from 3 to 30 kDN to within about 0.5%. The star's isolated pixels follow the same relation, except its brightest pixels, which sit 2–4% below. That is where the star's core pixels lose charge to their neighbours and the lamp's pixels don't.

Your hunch holds for FLAT5: it is informative about slow, time-dependent behaviour, but it cannot isolate the curve in the star's regime. FLAT4 is the lamp dataset that looks like the star, and it has hardly been used so far.

## 1. The datasets

| Exposure | Lamp | Groups × integrations | Per integration | Total | Rate of lit pixels (DN/group) | Highest level |
|---|---|---|---|---|---|---|
| jw06647 / 09275 / 12554 _01202 (2024, 2025, 2026) | FLAT5 | 110 × 10 | 25.1 s | 251 s | median 150, 99th percentile 415 | 47–54 kDN at read 110 |
| jw01123, 01486 (2022), 04458 (2023), 06647 / 09275 / 12554 _01203 (2024–26) | FLAT4 | 2 × 500 | 0.70 s (0.45 s ramp) | 349 s | median 10,600, 99th percentile 25,000 | 52 kDN at read 2 |
| TRAPPIST-1 1331 o001 (2023) | star | 5 × 10,497 | 1.38 s (1.13 s ramp) | 4 h | median 99 (unsaturated), core up to 16,000 | 56 kDN at read 5 |

The group time is 0.226 s in every case, with the same SUB512 subarray at the same position. In each visit (2024–26), FLAT4 starts about 1.5 minutes after FLAT5 ends.

## 2. Where the light falls

![Rate images (log scale). Top two: FLAT5 and FLAT4 of 2025 light the slit evenly along rows 8–21. A second, fainter strip at rows 28–31 is lamp light through another aperture. Bottom two: TRAPPIST-1's rate and the level at read 5, concentrated in rows 13–17 with diffraction structure at columns 60–200. Dots are hot or dead pixels.](prism_multi/doc/lamp_survey/f01_images.png)

The two lamps have the same shape; FLAT4 is only scaled up. The light peaks at columns 140–190 in both, and from there the level slopes down smoothly to column 480. Along the slit the lamp is a flat-topped box, so every lit pixel's neighbours above and below receive about the same light. The star is a narrow ridge.

![The same as surfaces: rate (height) over rows and columns. The lamps form a plateau with a step at column ~190; the star forms a ridge 2–3 rows wide.](prism_multi/doc/lamp_survey/f02_surfaces.png)

![Cuts. Left: rate across rows at fixed columns (median of 5 columns). Right: rate across columns at fixed rows. Symmetric-log scale. The lamp rows overlap almost exactly; the star's rows differ by factors of 10–100.](prism_multi/doc/lamp_survey/f04_cuts.png)

![Row profiles normalised to each column's peak. At every column the lamp is flat from row 8 to row 21, with edges about 1.5 rows wide. The star's core is 2–3 rows. Column 60 is at the blue end, where the lamp is faint and noisy.](prism_multi/doc/lamp_survey/f05_rowprofiles.png)

## 3. How bright

![Left: distribution of pixel rates (DN/s). FLAT5 sits at 10²–10³ DN/s, FLAT4 at 10⁴–10⁵, and the star spans 10²–10⁵. The spikes in FLAT5 are columns of equal brightness along the slit. Middle: the highest level each pixel reaches at its last read. Right: how concentrated the signal is. Half the star's light is in pixels above about a fifth of its peak rate; half the lamp's is in pixels above about 40–50% of its peak.](prism_multi/doc/lamp_survey/f03_distributions.png)

Both lamps fill the detector over the whole range from 4 to 50 kDN with hundreds of pixels per bin. In the star, only about 80 pixels pass 30 kDN, and most lit pixels stay below 2 kDN.

## 4. Which time and level each dataset samples

This is the central figure. A response curve fitted to lamps is only tested where the lamps have data. A time term or persistence can only be told apart from the curve where the data cover the same levels at different times.

![Density of samples (log scale) of level against time since reset. FLAT5 (integration 1, all lit pixels): by 1.1 s it has reached at most ~2–3 kDN (a few hot pixels aside), and it reaches 20–50 kDN only after 10–25 s. FLAT4: two reads at 0.23 and 0.45 s, with levels up to 26 and 52 kDN. TRAPPIST-1: five reads within 1.13 s, up to 55 kDN. The shaded band marks the star's ramp duration.](prism_multi/doc/lamp_survey/f06_coverage.png)

FLAT5 and the star don't overlap where it matters: the star's bright pixels sit in the top-left corner, at high level and short time, where FLAT5 has no data. A curve built from FLAT5 is applied to stars by assuming that the response depends only on level. FLAT4 lies in the same column as the star's reads 1–2.

![Left: (X2 − X1)/X1 against the level at read 1, all six FLAT4 epochs (lines, medians in 1 kDN bins), TRAPPIST-1 pixels (dots; block medians, superbias-subtracted), and the old lamp curve, assuming read 1 collects exactly one group of light (dashed). Without non-linearity the ratio would be 1. Right: number of pixels at each read-1 level.](prism_multi/doc/lamp_survey/f13_read1_read2.png)

The six FLAT4 epochs from 2022 to 2026 lie on top of each other. They follow the old curve, which was fitted to FLAT5 with late reads dominating, to within about 0.5% from 3 to 30 kDN; they sit slightly above it at 5–20 kDN. The faint end goes to 1, so read 1 collects one group of light.

Most of the star's pixels follow the lamp. Its pixels at 5–18 kDN at read 1 are the core pixels of bright columns, and they fall 2–4% below. In a lamp, every pixel's neighbours fill at the same pace, so charge has nowhere to go. In the star, the core's neighbours are emptier, and the core loses part of its second-group charge to them: the migration seen before.

## 5. Behaviour in time

![Top: FLAT5, the median over lit pixels of each gain relative to the pixel's late gain (groups 79–110), at every group of all 10 integrations; three epochs overlaid. Middle: FLAT4, the gain of each integration relative to its median. Bottom: TRAPPIST-1 white light per integration (background-subtracted band medians), first gain and four-gain difference.](prism_multi/doc/lamp_survey/f07_whitelight.png)

FLAT5's sawtooth is the ramp, not the lamp: within each integration the gain falls by about 14% (lit-pixel median) from group 2 to group 110. It then recovers at the next reset. The 10 teeth are alike, except that integration 1 starts 1–2% lower. The three epochs agree point by point.

FLAT4's gain rises by about 0.04% over the first ~100 s and is flat afterwards, with no first-integration jump. TRAPPIST-1's white light shows the transit (about 0.5% deep) and nothing at the start at the 0.1% level. This visit has no visible first-integration ramp.

![Left: the first ~7 minutes on one axis: FLAT5 mean gain per integration, FLAT4 gain (averaged in 10-integration bins), and the star's first gain, each relative to its later level. Right: the star's ramp shape per integration, (X5 − X1)/(4 (X2 − X1)), over the first 14 minutes.](prism_multi/doc/lamp_survey/f08_first_minutes.png)

Between integrations, none of the three shows more than about 0.15% (FLAT5 integration 1: −0.15%). Effects from one integration to the next are small. What differs between the datasets happens inside the ramp.

## 6. Inside the ramp: the group differences

![Gain at each group relative to the late gain (FLAT5, top) or to the mean of gains 2–5 (star, bottom), for three brightness classes. Each line is one integration (FLAT5: black = integration 1) or one block of 20 integrations (star: black = block 1). The level reached at the last read is given in each title.](prism_multi/doc/lamp_survey/f09_gain_series.png)

In FLAT5 the gain falls through the whole ramp in every class, including the faint one, which ends at only 10 kDN. In the star, the faint and middle classes (up to 3.6 kDN) are flat to 0.1–0.2% over their 4 gains. The bright class (5–13 kDN) falls 3%, which is the non-linearity plus migration out of the core. Within each dataset the integrations (or blocks) overlap tightly. In FLAT5, integration 1 sits about 2% lower in the first few gains.

![The same gains against level (left) and against time since reset (right). FLAT5 integration 1 is solid, integrations 2–10 dashed, and the star is shown with markers. Each class is normalised on its own ramp, so the vertical offsets between classes are arbitrary; compare slopes.](prism_multi/doc/lamp_survey/f10_gain_vs_level_time.png)

If the response depended only on level, the slopes would match wherever the levels overlap. They don't. FLAT5's middle class falls about 1.4% between 0.8 and 2 kDN (reads 5–12). The star's middle class falls about 0.2% between 1.4 and 3.6 kDN (reads 2–5). Over 5–13 kDN, FLAT5 falls about 0.5% per kDN and the star 0.38% per kDN, and the star's value includes the migration out of its core. Against time since reset, the lamp curves stay high and flat at first and bend down after a few seconds, in every class. The star's whole ramp fits inside the lamp's flat start.

![FLAT5 2025, early gain over late gain per pixel, binned 2 rows × 8 columns. Top three: gain 2 (integration 1), gain 2 (integrations 2–10) and gain 12 (integration 1). The pattern follows the illumination: brighter columns end their ramp at higher levels, so their late gain is lower and the ratio higher. Bottom: integrations 2–10 minus integration 1, the extra early gain after a previous ramp.](prism_multi/doc/lamp_survey/f11_ratio_maps.png)

![Left: the same ratios in bins of pixel rate. Right: the extra gain at group 2 after a previous ramp, about +2% across rates (noisy at the faint end). This is a fraction of the pixel's own rate, so persistence from the previous ramp scales with the previous ramp's light.](prism_multi/doc/lamp_survey/f11b_ratio_vs_rate.png)

![Integration-to-integration structure as images. FLAT4 integration 1 and integrations 2–6, each divided by the median over all 500, and TRAPPIST-1 block 1 divided by the median of all blocks. All are structureless at the ±1–3% per-pixel noise level. Neither lamp nor star shows a spatial first-integration pattern.](prism_multi/doc/lamp_survey/f12_first_int_maps.png)

## 7. What this means for using the lamps

- **FLAT5 can't separate level from time in the star's regime.** In a FLAT5 ramp, level and time rise together and the pair never reaches the star's corner of high level at short times. Its gains fall with time even at low levels, which the star doesn't show. A curve fitted to FLAT5 alone either absorbs that time behaviour (the old cumulative fit, dominated by late reads, mostly averaged it out) or needs a time term that may not apply to stars. FLAT5 stays useful for the slow, time-dependent part: persistence and the decline after a few seconds.
- **FLAT4 is the star-like lamp.** It has the same times since reset, levels up to 52 kDN, six epochs that agree, 500 integrations each, and no first-integration effect. Its single gain per ramp gives a direct read of (X2 − X1)/X1 against level, which is one point of the curve per pixel per epoch. It already shows the old curve is nearly right at 0.23–0.45 s. The remaining differences between lamp and star at that time scale are in the core pixels, so they come from geometry (where charge can go), not from the curve.
- **What the lamps can't give.** The star's core sits next to much emptier neighbours; every lamp pixel sits next to equally full ones. The lamps measure the curve without migration. Migration has to come from the stars themselves.

Products: `prism_multi/lamp_survey.py` (figures and numbers in `prism_multi/doc/lamp_survey/`).
