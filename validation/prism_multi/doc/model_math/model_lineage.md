# The PRISM charge model: its equations, and how they descend from the moving-boundary model

12 November 2026. Code: `validation/prism_multi/pixel_phys.py` (physical model; fits `k1`, and `f1` running) and `pixel_subpix.py` (earlier moving-boundary model; fit `flatW`). Data: median ramps of 16 visits, rows 8-23, columns 90-125; 15 visits train, WASP-39 and the new TRAPPIST-1 visit (jw09256 o013) are held out.

---

## 1. The picture

A pixel is a reverse-biased junction. Light makes electrons, and the junction's field collects them. Four things happen between the light and the number we record.

- **The neighbours take some of the light.** A pixel that holds more charge has less bias left, so its collecting field is weaker than its neighbour's. Light that lands near the edge it shares with a less charged neighbour ends up in that neighbour. Charge already stored never moves; only new light changes destination. The fuller the pixel, the more it gives away.
- **At full well the pixel stops keeping charge.** Light still arrives. What the pixel cannot hold either reaches the neighbours or is lost. A full neighbour takes it in and passes it on again, losing some each time.
- **The readout converts charge to counts non-linearly.** Each new electron moves the voltage less as the junction fills. This belongs to the pixel alone.
- **The reading carries two things that are not charge.** A neighbour's voltage leaks into the reading through the capacitance between pixels (unless the pixel is full and clamped), and every pixel has a fixed zero-point offset.

Both models describe exactly these four things. The earlier model said *how far the boundary between two pixels moves*. The physical model says *how much of the depletion region a pixel has lost*, and lets that contrast decide where new light goes. The main result of this note is that these are the same equation in a limit:

**The moving-boundary model is the physical model taken in one dimension, with the light of both pixels averaged, the normalisation dropped, and the readout inverted instead of modelled.** The two fitted laws for how a pixel's charge pulls the boundary agree within a factor 1.5 over the whole well (Figure 1, left). And the passed-on fraction after a fill came out almost the same in both, fitted independently (Figure 1, right).

![Figure 1. Left: the quantity that moves light to a neighbour, as a function of the charge a pixel holds. Black: the boundary shift s(Q) of the earlier model (flatW). Solid blue: k_y·c(G(N)) of the physical model k1, where c is the lost depletion width. Dashed blue: the electron contrast of p3, which was far too weak and pinned α at its limit. Right: the fraction of the excess a full pixel passes on, against the charge it has spilled since it filled; earlier model and k1, both shared by all pixels and fitted freely.](prism_multi/doc/model_math/fig_lineage.png)

## 2. Notation

| Symbol | Meaning |
|---|---|
| i, j | pixels; j runs over the 14 neighbours up to 2 rows and 1 column away (y: rows, across the trace; x: columns, along the dispersion) |
| F_i | light per group that would land in pixel i with nothing moving (DN, lamp-linearised), fitted per pixel and visit |
| N_i(t) | charge held by pixel i (lamp-linearised DN; gain fixed to 1) |
| G(N) | the response: recorded counts that a charge N produces |
| W_i | full well of pixel i (lamp-linearised DN) |
| X_i(g) | recorded counts at the end of group g (superbias and background rows removed) |
| t | time in groups; each group is integrated in 6 equal sub-steps; group 1 lasts f (first-group factor, per visit) |

## 3. The earlier model: moving boundaries (`flatW`)

**Intuition.** Between two rows there is a boundary. At rest it sits halfway. When a pixel holds charge, it pushes its own side of every boundary towards itself by a distance s(Q) that grows with its charge. The strip that changes sides carries the light that falls on it into the neighbour. Charge moves only along a column.

**Collection.** The boundary between rows i and i+1 sits at

  y_{i+½} = i + ½ + s(Q_{i+1}) − s(Q_i),

so the net light per group that flows from pixel i to its neighbour j = i ± 1 is the strip width times the light there. In the pixel-space version (`flat`), the light in the strip is the mean of the two pixels:

  J_{i→j} = [s(Q_i) − s(Q_j)] · ½(F_i + F_j),

  dQ_i/dt = F_i − Σ_{j=i±1} J_{i→j}.

The shift law, fitted:

  s(Q) = a·Q/65 kDN + b·[−ln(1 − ρ_s u) − ρ_s u],  u = Q/W.

The log term is zero with zero slope at Q = 0 and grows steeply near full well. Fitted: a = 0.023, b = 0.208, ρ_s = 0.843, so s = 0.011, 0.038, 0.094, 0.159 and 0.233 pixels at 25, 50, 75, 90 and 100% of the well.

**The wall.** Above W the excess is removed smoothly over 100 DN:

  E_i = 100 DN · softplus((Q_i − W_i)/100 DN),  Q_i ← Q_i − E_i.

A fraction κ of E_i is passed on along the column, with weights w(d) at distance d (0.975 to d = 1, 0.019 to d = 2, a tail beyond); the rest is lost. Passing on is repeated 6 times per sub-step, so charge that lands in a full pixel is passed on again with the same loss ("hop"). The fraction is shared by all pixels in this fit (`onekeep`; the code also allows one per pixel) and grows once a pixel has spilled (`spillw`):

  κ(C_i) = κ₀ + A₂(1 − e^{−C_i/L₂}),

where C_i is the charge pixel i has spilled so far: κ₀ = 0.42, A₂ = +0.30 (at its cap), L₂ = 2.96 kDN.

**Readout.** Already forward (`fwd`): the charge goes through the inverse of the fixed lamp curve L, then the capacitance, switched off for full pixels, then the offset:

  X_i = L⁻¹(Q_i) + m_i·[capacitance] + b_i.

Offsets: faint pixels have their own, brighter ones take the mean of their row parity. The wall is one shared level, W₀ + 2 kDN·h_W, plus a per-pixel offset. A first-group factor per visit (`fg`).

Run `flatW`: `pixel_subpix.py flat noise off fwd onekeep fg offfaint toi spillw`, the same 15 training visits and the same objective as the physical model (section 6).

## 4. The physical model (`k1`; `f1` adds family offsets)

**Intuition.** Each pixel collects its own light minus what its less charged neighbours take. The amount taken depends on the difference in *lost depletion width* between the two pixels: almost nothing while both have bias to spare, then fast as the fuller one runs out. Neighbours above and below (across the trace) are strongly coupled; neighbours along the dispersion barely at all. A pixel can never give away more than the light it receives. The wall and the readout are then modelled forward, all the way to recorded counts.

**Contrast.** The depletion a pixel has lost, from its converted counts G(N):

  c(N) = 1 − (1 − G(N)/V₀)^p,  0 < p < 1,

with V₀ the level (in recorded counts) where the depletion is gone. It is slow at first and steep as G approaches V₀.

**Collection.** Neighbour j takes from the new light of pixel i in proportion to its weight and to how much less depleted it is:

  u_ij = w_ij · [c_i − c_j]₊,  U_i = Σ_j u_ij,

  T_{i→j} = F_i · u_ij / (1 + U_i),

  dN_i/dt = F_i − Σ_j T_{i→j} + Σ_j T_{j→i}.

The weights are fitted directly (`kxy`), nearest neighbours first, with q for anything further:

  w(Δy, Δx) = k_y^{|Δy|} · k_x^{|Δx|} · q^{|Δy|+|Δx|−1}.

By construction: nothing moves between equal pixels (uniform lamp light measures the pure response); the fraction given away, U/(1+U), stays below 1; charge is conserved.

**The wall.** As in the earlier model, with three changes:

  E_i = 100 DN · softplus((N_i − W_i)/100 DN),

  ρ(C_i) = ρ₀ + A₂(1 − e^{−C_i/L₂})  (shared by all pixels),

and ρ·E_i is split among all 14 neighbours by a normalised kernel of its own (lengths ℓ_x,sat, ℓ_y,sat): 0.20 to each vertical neighbour, 0.22 to each sideways one, 0.04 to each diagonal. Full neighbours receive it and pass it on again (6 passes per sub-step). W_i = W₀ + 1 kDN·wq_i, with a prior that keeps the wall near its starting value.

**Readout, forward.**

  G(N) = N + Σ_{k=2..6} a_k H_k(2N/70 kDN − 1),

where H_k are Chebyshev polynomials with their value and slope at N = 0 removed, so G(0) = 0 and G′(0) = 1. A prior keeps G within about 300 DN of the lamp curve and monotonic. Then the capacitance, which is switched off for a full pixel (its node is clamped):

  X_i = G_i + m_i [α_V (G_up + G_down − 2G_i) + α_H (G_left + G_right − 2G_i)] + b_i,

  m_i = σ((W_i − N_i)/100 DN − 3),  α_V = 0.0058, α_H = 0.0068.

**Offset b_i.** In `k1`, as in the earlier model: own value for faint pixels, row-parity mean for the rest. In `f1`, b_i = M_{family}(i) + c_{visit, parity}: one map per family of visits (one number per pixel, the same in every visit of the family and in every group), plus one level per row parity and visit. Ramp intercepts showed the family pattern repeats to about 5 DN between visits, while lamps and darks did not reproduce it.

## 5. The direct connection, term by term

### 5.1 Sharing: the moving boundary is the linearised contrast law

Take two neighbours with c_i > c_j. The physical model's net flow from i to j is

  T_{i→j} − T_{j→i} = w_ij (c_i − c_j) · F_i/(1 + U_i).

The earlier model's net flow is

  J_{i→j} = [s(Q_i) − s(Q_j)] · ½(F_i + F_j).

They are the same expression once three things are done to the physical model:

- **Drop the normalisation:** 1 + U_i → 1. This is the weak-transfer limit, U ≪ 1.
- **Move the mean light, not the source's:** F_i → ½(F_i + F_j). The code has this as an option (`mean`).
- **Keep only the column, and identify the law:** k_x = q = 0, and k_y·c(N) ≡ s(Q).

So s(Q) of the earlier model *is* k_y·c of the physical model. The boundary moves by an amount proportional to the depletion the pixel has lost.

**The two fitted laws agree** (Figure 1, left):

| fraction of the well | 25% | 50% | 75% | 90% | 100% |
|---|---|---|---|---|---|
| earlier model, s(Q) (pixels) | 0.011 | 0.038 | 0.094 | 0.159 | 0.233 |
| physical k1, k_y·c(G(N)) | 0.017 | 0.039 | 0.072 | 0.109 | 0.179 |
| physical p3, electron contrast | 0.011 | 0.022 | 0.032 | 0.039 | 0.043 |

**The remaining factors almost cancel.** Take the hand-over from row 15 to row 14, where row 14 receives about 40% of row 15's light. The earlier model moves s·½(1 + 0.4)·F₁₅ = 0.7·s·F₁₅. The physical model moves k_y c·F₁₅/(1 + U), with U ≈ 2k_y c up to 0.36 for the two vertical neighbours. Near full well that is 0.233 × 0.7 = 0.16 against 0.179/1.36 = 0.13 of the core's light.

**Why the shapes match.** For small p the depletion contrast becomes logarithmic:

  1 − (1 − G/V₀)^p ≈ −p·ln(1 − G/V₀).

That is the same family as the earlier model's −ln(1 − ρ_s u). The fit of `k1` drove p to its lower limit, 0.10. In doing so it has rediscovered the earlier model's logarithmic law from a different starting point. This also explains two things:

- **Why p sits at the limit:** for small p only the product k_y·p is fixed by the data (0.051).
- **Why the electron contrast of p3 failed:** it is linear in N, too weak near full well by a factor 4-5. That is what pinned its α at the limit.

### 5.2 The wall: the same mechanism, with one assumption moved

| | earlier (`flatW`) | physical (`k1`) |
|---|---|---|
| excess above the wall | 100 DN softplus, removed | the same |
| fraction passed on | shared: κ₀ = 0.42 | shared: ρ₀ = 0.51 |
| growth after the fill | +0.30 (1 − e^{−C/2.96 kDN}), A₂ at its cap | +0.30 (1 − e^{−C/2.85 kDN}), A₂ at its cap |
| where it goes | along the column: 0.975 at d = 1 | 2-D kernel: 0.41 vertical, 0.44 sideways, 0.15 diagonal |
| full neighbours | take it in and pass it on (6 passes) | the same (`hop`) |
| full well | W₀ + 2 kDN·h_W + 1 kDN·wq_i | W₀ + 1 kDN·wq_i |

The growth term was fitted twice from different starting points and came out the same: +0.30 over about 3 kDN of spilled charge. In both fits it sits at its cap of 0.3, so the cap should be lifted. The starting fraction differs (0.42 against 0.51), because the physical model also sends 44% of the spill sideways. That sideways share is weakly constrained: in the core, the sideways neighbours are usually full at the same time.

### 5.3 The readout: fixed versus free response

Both models are forward models of the recorded counts, with the same capacitance (off for full pixels), offsets and first-group factor. The only difference is the response: the earlier model uses the inverse lamp curve L⁻¹, fixed. The physical model uses G(N), free but kept within about 300 DN of the lamp curve. In `k1`, G moved by −145 DN at 10 kDN and −680 DN at 60 kDN.

### 5.4 What has no counterpart

- **In the physical model only:**
  - the normalisation 1/(1 + U) (a pixel cannot give away more than its light);
  - the sideways and diagonal weights (k_x = 0.002 before the fill, so in practice only the spill kernel uses them);
  - the free response;
  - family offset maps (`f1`).
- **In the earlier model only:**
  - a sub-pixel version in which the light in the moving strip comes from a fitted profile across rows, instead of the mean of the two pixels (not used in `flatW`);
  - one global wall level plus per-pixel offsets, instead of per-pixel walls around a fixed level (equivalent in practice).

## 6. The fit

**Objective.** For every visit, pixel and group, the miss in the counts gained per group, in units of their noise, through a pseudo-Huber loss:

  r = [ΔX_model − ΔX_data]/σ,  loss = Σ H²(√(1 + (r/H)²) − 1),  H = 4,

  σ² = (3 DN)² + (π/2)/200 · (ΔX/g + 2 RN²),  g = 1.4 e/DN, RN = 7.1 DN.

The second term is the noise of a median of 200 integrations. Using gains rather than counts means the offset enters only group 1.

**Priors.**
- Response: within 300 DN of the lamp curve, and monotonic.
- Walls: near their starting level.
- First-group factor: 1% per unit.
- Family maps (`f1`): 20 DN.

**Training.** About 9,250 numbers: 15 shared, plus walls (576), light (576 per visit) and the first-group factor per visit; `f1` adds 3 × 576 map values. The optimiser is L-BFGS-B, 2500 iterations. The gradient is computed one visit at a time (memory: one graph for all 15 visits froze the 8 GB machine).

**Held out.** All shared numbers stay fixed. Only the light, the walls of pixels with a plateau, the first group and the offsets are fitted.

## 7. Where the two models stand

| median miss per group (DN) | quiet 1-5 kDN | 5-20 kDN | 20-40 kDN | 40-53 kDN | next to full | full |
|---|---|---|---|---|---|---|
| WASP-39, earlier `flatW` | 3 | 55 | 215 | 263 | 296 | 36 |
| WASP-39, physical `p3` | 10 | 73 | 93 | 370 | 481 | 26 |
| WASP-39, physical `k1` | 10 | 64 | 267 | 300 | 272 | 21 |
| WASP-39, physical `f1` (family offsets) | 11 | 58 | 253 | 293 | 319 | 20 |
| new TRAPPIST-1, earlier `flatW` | 2 | 14 | 22 | 56 | 85 | 54 |
| new TRAPPIST-1, physical `k1` | 2 | 17 | 31 | 77 | 104 | 20 |
| new TRAPPIST-1, physical `f1` | 3 | 19 | 37 | 88 | 126 | 21 |
| new TRAPPIST-1, CRDS (kept groups) | 7 | 145 | 200 | 362 | discarded | discarded |

Training loss, same 15 visits and objective: 494k for the earlier model, 500k for `k1`, 536k for `f1` (all stopped at 2500 iterations; `f1` has fewer offset freedoms, so its loss is higher by construction). With the same data the two models are equally good overall. They differ in where they miss.

### 7.1 Where we started

The diagnostic that started this line of work: for the brightest pixel of WASP-39 and its eight neighbours, the recorded counts against the counts a linear detector would have recorded (fitted light × time). The orange dashed line is what a non-linearity curve alone predicts. The core (middle row) bends far below the curve and then stops at the wall. The rows above and below bend *above* the straight line. Their extra counts are the core's light, which no per-pixel curve can give them.

![Figure 2. The original plot (earlier wall fit, wall_w1): WASP-39, brightest pixel (row 15, column 108) and neighbours; observed against linear counts, with the linear line, the curve alone and the model.](prism_multi/doc/pixel/linear_vs_observed_wasp39_wall_w1.png)

### 7.2 WASP-39, held out: the earlier model and the physical model

The same nine pixels for each model. What to look at:
- **The core:** both models follow the bend below the curve, then the wall.
- **The neighbours above and below:** both reproduce how they climb above the line. The earlier model does it by moving the boundary; the physical model by depletion contrast.
- **Groups 4-5:** the two differ most here, after the fill.

![Figure 3. Earlier model (flatW), WASP-39 held out: observed against linear counts for the brightest pixel and its neighbours. Curve only: the fixed lamp curve, up to the wall.](prism_multi/doc/pixel/linobs_subpix_flatW_wasp39.png)

![Figure 4. Physical model (k1), the same pixels. Curve only: the fitted response G, up to the wall.](prism_multi/doc/pixel/linobs_phys_k1_wasp39.png)

![Figure 5. WASP-39 held out, rows 13-17 (down) and columns 100, 108, 116 (across): recorded counts against group for the data, the earlier model (blue) and the physical model k1 (orange dashed); below each, model minus data (DN). Row 14: k1 is closer in column 100 and further in column 108. Rows 13 and 16 at group 5 (after the fill): both miss, by up to 2 kDN.](prism_multi/doc/pixel/compare_flatW_phys_k1_w39.png)

### 7.3 TRAPPIST-1, never trained

This visit mostly tests the regime before the fill (like WASP-39's groups 1-3): only 3 core pixels reach a plateau, at groups 4-5. The core bends below the curve and the neighbours climb above the line, as for WASP-39 but milder.
- **Both models follow both.** The earlier model is somewhat closer in every class except full pixels (table above). Pixel by pixel the two trade places (Figure 9).
- **The straight-line treatments do not.** CRDS and the per-pixel lamp curve (straight lines through the kept groups) leave a ±100-250 DN bow, the same for both.

![Figure 6. Earlier model (flatW) on the never-trained TRAPPIST-1 visit: observed against linear counts, brightest pixel (row 15, column 110) and neighbours.](prism_multi/doc/pixel/linobs_subpix_t1flatW_trappist1new.png)

![Figure 7. Physical model (k1), the same pixels.](prism_multi/doc/pixel/linobs_phys_t1k1_trappist1new.png)

![Figure 8. TRAPPIST-1, rows 13-17 (down) and columns 96-120 (across): data, physical model k1 (blue), CRDS (orange dashed, kept groups only; shaded: groups CRDS discards) and the per-pixel lamp curve with the same line fit (green dotted); below, model minus data (DN).](prism_multi/doc/pixel/crds_vs_t1k1.png)

![Figure 9. TRAPPIST-1, never trained, rows 13-17 (down) and columns 100, 110, 120 (across): data, earlier model (blue) and physical model k1 (orange dashed); below, model minus data (DN).](prism_multi/doc/pixel/compare_t1flatW_phys_t1k1_trappist1new.png)

![Figure 10. The same comparison as Figure 8 at 0.75, 2.2, 3.2 and 4.3 µm: k1 applied to all reduced columns in blocks of 36.](prism_multi/doc/pixel/crds_vs_t1k1w_4col.png)

**Open points:**

- **The exponent p sits at its lower limit.** Per section 5.1, the data want the logarithmic law itself. The next step is to write c = −ln(1 − G/V₀), with k_y as the only amplitude.
- **The growth of the passed-on fraction is at its cap (0.3) in both models.** The cap should be lifted.
- **The onset of the fill (groups 4-5 of WASP-39, and the TRAPPIST-1 core at 1.32 µm) is the largest remaining miss in both models.** On WASP-39 neither model is better everywhere: next to full pixels the earlier model misses by 296 DN against 272-481 for the physical versions; at 20-40 kDN by 215 against 93-267.
- **On the never-trained TRAPPIST-1 visit the earlier model is ahead:** 14/22/56/85 DN against 17/31/77/104 for `k1` from 5 kDN to next-to-full. The physical model is better only on full pixels (20 against 54 DN).
- **So far, the physical model reproduces the earlier one rather than improving on it** (section 5 explains why the two converge). The candidates for what the earlier model still does better:
  - its light-weighted transfer, the mean of the two pixels;
  - its quadratic start of s(Q);
  - its fixed lamp response.
- **The offset.** `f1` replaced the per-visit offsets of faint pixels with one map per family of visits. Away from the trace the maps are bias: they match the ramp intercepts to 7-8 DN (r 0.73, 0.93, 0.61 for the TRAPPIST-1, WASP and TOI-4010 families). In the core they did not separate:
  - The TRAPPIST-1 and WASP maps stayed at their starting value, 0 ± 1 DN, all along row 15.
  - The TOI-4010 map took +90 to +210 DN, because its three visits are too alike in brightness to tell bias from physics.
  - Held out, `f1` is slightly worse than `k1` on both visits (TRAPPIST-1: 3/19/37/88/126 against 2/17/31/77/104 DN). The faint pixels no longer absorb part of their group-1 miss into a free offset, so that miss is now visible.
