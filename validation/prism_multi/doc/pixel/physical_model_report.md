# A physical model of the PRISM ramps: three versions against our earlier model

11 November 2026. Data: median ramps of 16 visits, rows 8-23, columns 90-125. Training: 15 visits (TRAPPIST-1 x4, HATS-72, TOI-3714, TOI-3984, Kepler-51, LP 791-18, PH2, WASP-6, WASP-19, TOI-4010 x3). Test: WASP-39 out of transit, never seen in training. Code: `validation/prism_multi/pixel_phys.py` (new model), `pixel_subpix.py` (earlier model). Status: all three versions finished (2500 iterations each, not converged).

---

## 1. The picture

A pixel is a reverse-biased junction, not a bucket. Three things happen as it collects light:

- **It reads less per electron.** As charge builds up, the junction's capacitance grows, so each new electron moves the voltage less. This is the classical non-linearity. It belongs to the pixel alone and is the same whatever its neighbours do.
- **It collects less of the light falling on it.** As the junction loses bias, its collecting field shrinks. Light landing near its edges is taken by neighbours that still have a strong field. Already stored charge stays put; only *new* light changes destination. This is brighter-fatter, and it starts long before full well, as soon as one pixel holds more than its neighbour.
- **At full well it stops retaining charge.** New light still arrives. Part of it is collected by the neighbours, and the rest is lost to recombination and leakage.

The readout then adds two things that are not charge moving at all: inter-pixel capacitance (a neighbour's voltage leaks into the reading, unless the pixel is full and clamped) and a fixed zero-point offset per pixel.

The models below are different ways of writing the second and third points. The first point (the response curve) and the readout are shared, with one difference noted below.

## 2. Our earlier model (`flatW`)

**Intuition.** Each boundary between two rows sits halfway between them. When one pixel holds more charge, the boundary moves towards it and the neighbour starts collecting a thin strip of light. How far it moves depends on each pixel's own charge through a shift law s(Q). The law was fitted, and it grows steeply in the last part of the well. At full well the excess goes up and down the column. A fraction passes on; full neighbours take it in and pass it on again with the same loss. That fraction starts at 0.42 the moment a pixel fills and rises to 0.72 as the pixel keeps spilling.

**Pieces.**
- Charge moves only along the column; columns are independent.
- Light that changes hands: (shift of pixel j − shift of pixel i) × the mean light of the two.
- Fixed lamp curve for the response.
- Full well per pixel.
- Overflow: 97.5% to the next row, 1.8% two rows away.
- Capacitance with clamped full pixels; zero-point offset per pixel (faint pixels only); first-group factor per visit.

**Result on WASP-39.** Training loss 494k. Held-out miss per group:
- 3 DN for quiet pixels;
- 55 DN at 5-20 kDN;
- 215 DN at 20-40 kDN;
- 263 DN at 40-53 kDN;
- 296 DN next to a full pixel;
- 36 DN for full pixels.

Column sum, model − data, at groups 4 / 5: −367 / −431 DN.

## 3. The new model, in common to all three versions

**Intuition.** Every pixel collects its own light minus what its neighbours steal. A neighbour steals in proportion to how much less charged it is (the charge contrast) and how close it is. The closeness is set by a kernel with its own length along rows (ℓ_y) and along columns (ℓ_x), so charge can go sideways and diagonally too. No pixel ever gives away stored charge. With equal charges nothing moves, which is why uniform lamp light measures the pure response curve.

At full well a pixel keeps nothing new. A fraction ρ of the excess goes to the neighbours through a second kernel (ℓ_x,sat, ℓ_y,sat); the rest is lost. The stored charge then goes through a free response curve (a Chebyshev polynomial of degree 6) that starts on the lamp curve. After that, capacitance and the offset.

**Equations.** Light nominally in pixel i goes to neighbour j with probability

  P(i→j) = α · u_ij / (1 + U_i),  u_ij = W(Δx, Δy) · [c_i − c_j]₊ / 70 kDN,  U_i = Σ_j u_ij,

with W = exp(−√((Δx/ℓ_x)² + (Δy/ℓ_y)²)), neighbours up to 2 rows and 1 column away. Recorded counts = G(N) + capacitance + offset, with G(N) = N + Σ_{k=2..6} a_k H_k, where the H_k have no value and no slope at zero charge.

**What is new compared with `flatW`:**
- Two dimensions (sideways and diagonal transfer).
- The source pixel's own light is what moves, not the mean of the two.
- A contrast law with three numbers instead of a fitted shift law.
- A free response curve, kept near the lamp curve by a prior of about 300 DN.
- One shared fraction ρ with no growth after the fill.

**Synthetic checks (all pass):**
- Linear ramps are recovered exactly with no migration and no curve.
- Uniform light gives identical pixels.
- Charge is conserved to 10⁻⁸ DN.
- An isolated bright pixel gives light to all eight neighbours.
- Full pixels stay flat and never exceed the wall, with every electron accounted for, for one and for two full pixels.

## 4. The three versions

| | `p1` | `p2` | `p3` |
|---|---|---|---|
| Contrast c | stored charge | converted counts G(N), i.e. the voltage | stored charge |
| Overflow goes to | pixels with room left (prompt as written) | pixels with room left | all neighbours; full ones take it in and pass it on again, with loss each time ("hop") |
| Question it answers | does the specification work as written? | does the field follow voltage rather than charge? | is a full neighbour a wall that charge slides past, or a pixel that re-emits with a loss? |

**Why `p2` might matter.** The collecting field depends on the junction voltage, not on the electron count. Near full well each electron moves the voltage less, so a voltage contrast grows *more slowly* than a charge contrast at high counts. Our earlier fitted shift law did the opposite: it grew fastest near full well. `p2` tells us which way the data lean.

**Why `p3` might matter.** In the 8 cases with two adjacent full pixels, the outer neighbours received 0.55-0.66 of the light. A full neighbour that charge slides past predicts about 0.78. A full neighbour that takes the charge in and loses part of it again predicts 0.6-0.7. So `p3` is the version the data favoured before any fit.

## 5. Results

### `p1`: specification as written

**Fitted values.**
- α = 0.9999, at its limit.
- ℓ_x = 0.52, ℓ_y = 0.33 pixels before saturation.
- ρ = 0.71; ℓ_x,sat = 0.19, ℓ_y,sat = 0.21. Of what is passed on, 28% goes to each vertical neighbour, 17% to each sideways one and 3% to each diagonal.
- Response curve: 0.2 kDN below the lamp curve at 10 kDN and 1.2 kDN below at 60 kDN.
- First-group factor 0.963-0.997 (WASP-39: 0.969).

**Held-out WASP-39, median miss on the counts gained per group:**

| | `flatW` | `p1` |
|---|---|---|
| Training loss | 494k | 730k |
| Quiet, 1-5 kDN | 3 DN | 10 DN |
| Own 5-20 kDN | 55 | 66 |
| Own 20-40 kDN | 215 | **99** |
| Own 40-53 kDN | 263 | 242 |
| Next to a full pixel | 296 | 453 |
| Full pixel | 36 | 31 |
| Column sum, groups 4 / 5 | −367 / −431 | −1079 / +1337 |

**Reading.**

- **Close to the earlier model, with far less tuning.** It wins in the middle of the ramp (20-40 kDN: 99 against 215 DN). It also handles the hand-over from row 15 to row 14 better. In column 100, row 14 goes from 0.7-1.4 kDN high (`flatW`) to +0.5-0.7 kDN at groups 1-3, returning to −0.1 kDN at group 5. In column 116, row 15 goes from −2.9 to −1.2 kDN. A single contrast law gets the order of events right: row 14 takes light from row 15, then fills itself.
- **The transfer law is too weak.** α sits at its limit. The form α·U/(1+U) caps the outflow, and realistic contrasts give small U. In the test that needs no fitted light (change of the counts gained from group 1 to 2), row 14 gains +64 DN in the model against +263 measured.
- **The other pieces compensate.** Because the transfer is too weak, the response curve moved 1.2 kDN away from the lamp curve, and group 1 lost 2-4% of its light. The second is what spoils the quiet pixels (3 → 10 DN).
- **Sending overflow only to pixels with room is wrong at groups 4-5.** Once rows 14 and 15 are both full, the charge goes on to rows 13 and 16 with no extra loss. Row 16 then overshoots by up to 3.6 kDN (column 108), and the column sum swings from −1.1 to +1.3 kDN in one group. The two-full-pixel records predicted this failure.
- **The sideways share of the overflow is probably not real.** In the core, sideways neighbours are usually full at the same time, and this routing skips full pixels. So ℓ_x,sat is barely constrained here.
- **No charge leaves the patch.** The "left the patch" line in the log (3.1% at group 1, falling as 1/group) is exactly the first-group factor. The bookkeeping does not yet include that factor; it is not a leak.

### `p2` and `p3`

| Held-out WASP-39 | `flatW` | `p1` as specified | `p2` voltage contrast | `p3` hop routing |
|---|---|---|---|---|
| Training loss | 494k | 730k | 760k | **702k** |
| Quiet, 1-5 kDN | 3 DN | 10 | 10 | 10 |
| Own 5-20 kDN | 55 | 66 | 79 | 73 |
| Own 20-40 kDN | 215 | 99 | 110 | **93** |
| Own 40-53 kDN | 263 | 242 | 307 | 370 |
| Next to a full pixel | 296 | 453 | 454 | 481 |
| Full pixel | 36 | 31 | 31 | **26** |
| Column sum, groups 4 / 5 | −367 / −431 | −1079 / +1337 | −1152 / +1360 | −906 / **−1116** |
| Row 14, change of gain group 1 → 2 (data +263) | | +64 | +16 | +95 |
| α (limit 1) | | 0.9999 | 0.9996 | 0.9995 |
| ρ (passed on) | | 0.71 | 0.71 | 0.79 |

**`p2`: voltage contrast is worse.** Training loss 760k against 730k. It is worse in every class before the fill, and row 14 gains +16 DN instead of +263 in the light-free test. A voltage contrast flattens near full well, which is exactly where the data need the transfer to grow. So the steep growth near full well that our earlier shift law had is real and has to come from elsewhere: a voltage that collapses faster than the Chebyshev response suggests, or a collection area that shrinks non-linearly with the bias. Contrast in electrons stays.

**`p3`: hop routing removes the post-fill overshoot.**
- The best training loss of the three (702k).
- The column sum at group 5 no longer jumps to +1.3 kDN; it is −1.1 kDN, short in the same direction as `flatW`.
- Row 16 at group 5 is −0.6 kDN (median over columns) instead of +1.4. In the plot: column 108 row 16 is −0.8 kDN instead of +3.6, and column 116 row 16 is +0.3 instead of +1.4. In column 100, row 16 goes to −2.0 kDN: too little arrives there.
- ρ = 0.79, matching the census (0.80), with 30% to each vertical neighbour.
- The transfer stays too weak (α at its limit, row 14 +95 against +263), and the 40-53 kDN class gets worse (370 DN). So the pre-fill law, not the routing, is now the main limit.

**Overall.** Hop routing is right and voltage contrast is wrong. All three versions hit the same limit on the transfer strength. Before the fill, the physical model already beats the earlier one at 20-40 kDN, by half. After the fill it is still worse (next to full pixels 453-481 against 296 DN). That is expected: it lacks the earlier model's passed-on fraction that grows after the fill, which was worth 9% of the training loss on its own.

## 6. What we already know regardless of the pending fits

- **Capacitance and a per-pixel full well are needed from the start.** Capacitance is about 150 DN per group in each neighbour of the core, the same size as the sharing. The full-well level scatters by 568 DN from pixel to pixel.
- **The specification's normalisation is too restrictive.** α·u/(1 + α·U) keeps probabilities between 0 and 1 and charge conserved, but lets the transfer be strong.
- **The earlier model's best ingredients have no counterpart yet:**
  - the passed-on fraction that grows after the fill (0.42 → 0.72), which cut the training loss by 9%;
  - light that changes hands weighted by both pixels, not the source alone;
  - per-pixel response for the brightest pixels.

## 7. Next

One combined fit run to convergence, starting from `p3`:
- contrast in electrons;
- hop routing;
- the relaxed normalisation α·u/(1 + α·U), so the transfer can be as strong as the data ask;
- the passed-on fraction growing from the wall.

Expected: row 14 approaches +263 DN in the light-free test, 40-53 kDN improves, and the miss next to full pixels drops towards `flatW` (296 DN) or below. If the transfer still saturates, the contrast law itself needs a steeper form near full well.

Then:
- per-pixel response coefficients for pixels that reach above 20 kDN;
- the transit response test (in-transit minus out-of-transit per pixel and group, no light-curve fit);
- SOSS.
