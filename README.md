> **Scope, stated first.** No new measurements here. This is a set of
> physical models of gas hyperpolarization, spin-exchange optical pumping of
> 129Xe and parahydrogen-based transfer to 15N, with every rate constant
> taken from the literature *as a range*. The question asked of each model
> is not "what is the answer" but "what is the answer, how sure can we be of
> it, and which measurement would make us surer". Nothing here should be used
> to run a polarizer. It is for understanding why one behaves as it does.

# Hyperpolarization budget: where nuclear polarization is made, and where it goes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23529555.svg)](https://doi.org/10.5281/zenodo.23529555)

Hyperpolarized gases raise an NMR signal by four to five orders of magnitude,
and everything about them follows from one fact: the polarization is not
renewable. It is manufactured, at a rate set by a competition between
processes. It is then spent, by every surface, every oxygen molecule, every
field gradient and every radio-frequency pulse between the polarizer and the
image. The review this repository grows out of ([*NMR Hyperpolarization
Techniques of Gases*, Chem. Eur. J. 2017](https://doi.org/10.1002/chem.201603884))
laid the methods side by side. This is the arithmetic that sits under them,
written down so that its assumptions can be seen and its sensitivities
measured.

Five questions, five models, and one physics-informed neural network.

---

## Background

Hyperpolarization is where my career in physics began. My research on NMR hyperpolarization of gases and on parahydrogen chemistry was published in *Chemistry – A European Journal* (2017) and *Bioconjugate Chemistry* (2016), with groups working on molecular and lung imaging. Since then the question has come back through research and industrial partners again and again: how much of the signal survives the journey from the polarizer to the patient? This repository answers it stage by stage, with the physics of every loss written down.

## Summary

| # | Finding | Where |
|---|---------|-------|
| 1 | The right cell temperature is a property of the laser, not of xenon. The optimum moves from 115 °C at 25 W to 145 °C at 200 W, and past it the back of the cell is dark. | 1 |
| 2 | Polarization and production are a frontier, not a setting. At 200 W the same cell delivers 95% polarized xenon at 5 mL/min or 46% at 116 mL/min. Dilute xenon at the same total pressure wins at every point of it. | 1 |
| 3 | With the rate constants uncertain by their published ranges, the predicted polarization at the nominal optimum is 0.52 with a 90% interval of **0.34 to 0.67**. Ranked by correlation the largest single source is not a physical constant but the rubidium density in the cell relative to the vapour-pressure formula; ranked by what measuring it would buy, the Rb–Xe spin-destruction rate is its equal (40 % of the variance each; 29 % and 24 % of the width, from opposite ends), four constants carry 92 % of the width, and the other five nothing. That is the 50 W reading: at 100 and 200 W the density factor leads outright (33 % and 31 % of the width), at 200 W spin exchange buys nothing, and at 25 W measuring the density *widens* the interval by 14 %. | 1 |
| 4 | A build-up curve at one temperature cannot measure the in-cell relaxation rate at all, and no series of build-up curves can separate the spin-exchange coefficient from the rubidium density. The two enter only as a product, so a "measured" κ inherits the full uncertainty of n_Rb. | 2 |
| 5 | A temperature series taken with a laser that runs out of photons at the top of the range returns κ **2.2× too high** and Γ **100× too low**, with a reduced χ² of 120 that says so, if anyone looks. | 2 |
| 6 | Of the polarization leaving a polarizer, **23%** reaches the first excitation in a representative clinical chain. The lung itself costs the most (T1 ≈ 20 s from alveolar oxygen), transport time the next, and a leaking bag valve everything. Every upstream repair made at once delivers 64 %, not the 82 % the one-at-a-time ratios multiply to; the lung alone then caps the chain at 67 % for an 8 s breath-hold. | 3 |
| 7 | The SABRE-SHEATH matching field for a single bound 15N is 0.20 µT, 0.1 µT below the first-order level-crossing formula. A second bound substrate moves it to **0.38 µT**. The field an experiment finds is a statement about the structure of the complex. | 4 |
| 8 | A physics-informed network with an *unknown function* P_Rb(T) in the rate equation recovers κ to **0.88×** and Γ to 0.90× from the laser-starved series that a constant-P_Rb least-squares fit gets 2.2× and 0.01× wrong. Where the model is right, least squares is better (1.00 vs 0.97). The network is a repair, not an upgrade, and the 0.88 is a bias (κ low in **5 of 5** replicates), not scatter. The repair also removes the warning: least squares flags the wrong model with χ²/dof 123, every PINN run reports 0.1–0.45 whether the model is right or wrong. | 5 |

---

## 1 Build-up

### The operating point of a xenon polarizer

![operating point](figures/01_seop_operating_point.png)

The whole polarizer is four rates. Rubidium vapour absorbs circularly
polarized light at a rate R set by the laser. It loses its electron
polarization at a rate Γ_SD set by collisions, above all with xenon. What it
keeps, P_Rb = R/(R + Γ_SD), it passes to xenon nuclei at a rate γ_SE
proportional to the rubidium density, and the xenon loses it again at a rate
Γ_Xe set by the walls. Along the cell the light is eaten by atoms it has not
yet polarized, so the back of the cell sees less than the front.

The left panel is the trade this creates. Heating the cell raises the
rubidium density, which raises γ_SE and shortens the time xenon needs. But
the same photons now have to polarize more atoms, and there comes a
temperature at which they cannot. The optimum is **115 °C for 25 W, 120 °C
for 50 W, 130 °C for 100 W, 145 °C for 200 W** (dilute mix, 5% Xe at 3
amagat, 1 standard litre per minute). The middle panel shows what
happens past it. The transmitted laser fraction falls off a cliff and the
far half of the cell is polarizing nothing. A polarizer's temperature set
point is therefore not transferable between machines with different lasers.
A laser that ages moves the optimum without anyone changing a setting.

The right panel is the other trade: residence time against throughput.
Every point on each curve is a (temperature, flow) pair that no other pair
improves on along both axes at once. Two things are visible. **Dilute xenon
dominates.** At 200 W the 5% mix gives 88% polarization at 50 mL/min of
polarized xenon, the 25% mix 67%, pure xenon at the same 3 amagat 42%. The
reason is that the rubidium spin-destruction rate scales with the xenon
density, and pure xenon costs 20× the photons per polarized spin. Pure
xenon at low pressure (0.5 amagat) recovers most of that and reaches the
largest production of all, which is the regime the high-throughput
pure-xenon polarizers work in. And **the frontier is steep at its knee**.
Going from 5 to 50 mL/min at 200 W costs 7 points of polarization; going
from 50 to 116 costs 42.

### How much of that survives the uncertainty in the constants

![uncertainty](figures/02_seop_uncertainty.png)

Every rate constant above is a literature value, and each has a range: the
binary and van der Waals spin-exchange coefficients, four spin-destruction
coefficients, the pressure broadening of the D1 line, the in-cell xenon
relaxation, and one that is not a physical constant at all. That last one is
the ratio of the actual rubidium density to what a vapour-pressure formula
and a thermocouple predict, which in a real cell is anywhere from 0.5 to 1.6.

Drawing all nine from their ranges 400 times and recomputing the 50 W
operating point gives the left panel: nominal 0.52, median 0.47, **90% of
draws between 0.34 and 0.67**. That is the real precision of a
first-principles prediction of polarizer performance. It is why the
literature reports measured values and models are used for trends.

The right panel says where the spread comes from. The rubidium-density
factor leads (ρ = +0.54), then the two spin-exchange coefficients and the
Rb–Xe spin-destruction rate. The Rb–N2, Rb–He and Rb–Rb terms, the line
width and the wall relaxation barely register at this operating point.
Improving those constants would not improve the prediction. The optimum
*temperature* is more robust than the polarization at it, median 125 °C,
90% interval 115–135 °C. That is the usual pattern: the location of an
optimum survives uncertainty better than its height.

### Which measurement would buy the most

A correlation ranks the constants by how much of the spread they *track*.
The question the scope note asks is different: which measurement would
make the prediction surer. The same 400 draws recomputed with each constant
in turn held at its nominal value, the other eight as drawn — the interval a
measurement of that one constant would leave — and, the other way round,
with only that constant varying (`results/uncertainty_fixing.json`; the
script sits with the Monte Carlo sweep, which is not public):

| constant held at nominal | ρ (as stored) | 90 % interval left | width removed | variance removed | width when it alone varies |
|---|---|---|---|---|---|
| Rb–Xe spin destruction | -0.38 | 0.35–0.59 | 29 % | 40 % | 39 % |
| rubidium density factor | +0.54 | 0.41–0.65 | 24 % | 40 % | 48 % |
| van der Waals spin exchange κ | +0.43 | 0.35–0.64 | 11 % | 17 % | 37 % |
| binary spin exchange κ | +0.47 | 0.35–0.65 | 8 % | 20 % | 46 % |
| Rb–He spin destruction | -0.04 | 0.34–0.67 | 1 % | 0 % | 1 % |
| Rb–N2 spin destruction | -0.04 | 0.34–0.67 | 0 % | 0 % | 0 % |
| D1 pressure broadening | +0.02 | 0.34–0.67 | 0 % | 0 % | 1 % |
| Rb–Rb spin destruction | +0.07 | 0.34–0.67 | 0 % | 0 % | 0 % |
| in-cell xenon relaxation | -0.02 | 0.34–0.67 | -1 % | 0 % | 8 % |

The correlation ranking is right about the top four and wrong about the
order. Holding the rubidium-density factor removes 24 % of the width and
cuts off the *low* end of the interval (0.41–0.66); holding the Rb–Xe
spin-destruction rate, fourth by correlation, removes **29 %** of the width
and cuts off the *high* end (0.35–0.59); by variance the two are equal at
40 % each. So the largest single source of the spread is a pair, one
physical constant and one cell property, and which of them to measure
depends on which end of the interval matters. The other five constants
remove nothing (≤ 1 %), which turns "would not improve the prediction"
into a number. The interval is also lopsided: 67 % of the draws fall below
the nominal 0.52 (median 0.47), because the density factor's range runs
0.5–1.6 and a cell above nominal density is already laser-starved at 50 W,
so the high half of that range buys little and the low half costs much.

Several at once, and the measurement section 2 says is actually possible:

| known | 90 % interval left | width removed |
|---|---|---|
| density factor and binary κ | 0.42–0.62 | 40 % |
| … and van der Waals κ | 0.44–0.57 | 61 % |
| … and Rb–Xe spin destruction | 0.50–0.53 | 92 % |
| every constant except the density factor | 0.37–0.53 | 52 % |
| the product κ·f known to ±10 % (what a build-up series measures; 65 of 400 draws) | 0.38–0.60 | 32 % |
| the density factor alone known to ±10 % (64 draws) | 0.39–0.63 | 29 % |

Four constants carry 92 % of the width. A build-up temperature series does
not measure κ or the density factor but their product (section 2), and
knowing that product to ±10 % removes about a third of the width — slightly
more than knowing the density factor alone to the same tolerance, because
the product is what the spin-exchange rate depends on. It does not remove
the Rb–Xe half of the spread, which no build-up curve reaches.

*What this does not show.* Holding a constant at its nominal value is the
limit of a perfect measurement; a real one with its own interval sits
between the "held" and "alone" columns. The ranges are the published ones
and are treated as uniform and independent; a correlated pair (the two
spin-exchange coefficients are measured against the same density) moves
the shares — by how much is in the next subsection. One operating point,
50 W; the next subsection runs the table at the other three lasers. Until
2026-12-07 this paragraph said that at 200 W the laser-starvation
asymmetry would be smaller; it is not.

### The same table at the other three lasers, and with the two κ drawn together

The table above is one operating point. The same 400 constant sets were
re-run at 25, 100 and 200 W, each at its own optimum temperature from the
scan at the top of this section (`results/uncertainty_power.json`; the
script sits with the Monte Carlo sweep and is not public; the 50 W block
reproduces the table above to the digit, and the 200 W samples are
recomputed by the test from the public `seop.py`). The last six columns are
the width removed by holding that constant, or set, at its nominal value:

| laser | T | nominal | 90 % interval | width | draws below nominal | density factor | Rb–Xe spin destruction | binary κ | van der Waals κ | the four together | κ·f to ±10 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 W | 115 °C | 0.31 | 0.21–0.43 | 0.21 | 55 % | -14 % | 31 % | 14 % | 10 % | 92 % | 0 % |
| 50 W | 120 °C | 0.52 | 0.34–0.67 | 0.33 | 67 % | 24 % | 29 % | 8 % | 11 % | 92 % | 32 % |
| 100 W | 130 °C | 0.75 | 0.52–0.86 | 0.34 | 72 % | 33 % | 25 % | 8 % | 5 % | 91 % | 24 % |
| 200 W | 145 °C | 0.91 | 0.61–0.95 | 0.34 | 70 % | 31 % | 13 % | 0 % | 2 % | 92 % | -12 % |

Four readings.

**The asymmetry does not go away with laser power; it changes cause.** The
share of draws below nominal is 55 % at 25 W, 67 % at 50 W, 72 % at 100 W
and 70 % at 200 W. At 50 W the reason given above holds: the high half of
the density range is laser-starved. At 200 W the nominal 0.91 sits 0.04
below the top of the interval and 0.30 above its bottom — the polarization
is near its ceiling, so a lucky draw has nowhere to go and an unlucky one
falls off it.

**The density factor is the leading measurement from 100 W up, and a
harmful one at 25 W.** Held at nominal it removes 24 % of the width at
50 W, 33 % at 100 W and 31 % at 200 W, ahead of the Rb–Xe rate (29 / 25 /
13 %) at the two higher powers. At 25 W holding it *widens* the interval by
14 % (0.21–0.43 becomes 0.23–0.47) and raises the variance by 23 %. The
factor enters twice — in the spin-exchange rate as the product κ·f, and in
the laser absorption on its own — and the balance of the two moves with the
laser: its Spearman correlation with the polarization is +0.18 at 25 W,
+0.54 at 50 W, +0.48 at 100 W and **−0.20 at 200 W**, where more rubidium
is more starvation. At 25 W the two roles nearly cancel, and the draws of
f partly offset the draws of κ inside the product; with f held, the κ draws
act unopposed. Measuring the rubidium density in a 25 W cell would make the
prediction of its polarization less sure, not more. The correlation ranking
misleads in both directions here: at 200 W the factor's ρ is −0.20 and it is
the best single measurement there is.

**Spin exchange stops mattering at 200 W.** The two coefficients remove
14 + 10 % of the width at 25 W, 8 + 11 % at 50 W, 8 + 5 % at 100 W and
0 + 2 % at 200 W; the Rb–Xe rate falls from 31 % to 13 % over the same
range. A 200 W polarizer is limited by its rubidium density and its light,
and knowing either spin-exchange coefficient exactly buys nothing. The four
together remove 91–92 % at every power; none of the other five constants
moves the width by more than 3 % anywhere.

**What a build-up series measures is worth a third of the width at 50 W
and nothing at the ends.** The draws with κ·f within ±10 % of nominal (65
of 400 at every power) leave 0.38–0.60 at 50 W (32 % removed), 0.56–0.81
at 100 W (24 %), 0.21–0.42 at 25 W (0 %) and 0.57–0.95 at 200 W, which is
*wider* than the full interval by 12 %: the subset keeps the density draws
that matter there and discards nothing that does. Sixty-five draws put the
ends of such an interval on a handful of values; the sign at 200 W is the
reading, not the 12.

**The two κ drawn together.** The binary and van der Waals coefficients are
measured against the same rubidium density, so their published errors are
not independent. The 50 W table was re-run with the van der Waals κ drawn at
the same quantile of its range as the binary κ — a perfectly correlated
pair; the other seven constants keep their draws (in the independent draw
the two have a log correlation of +0.02):

| held at nominal | independent draw | correlated draw |
|---|---|---|
| none (the full interval) | 0.34–0.67, width 0.33 | 0.31–0.67, width 0.35 |
| density factor | 0.41–0.65, 24 % | 0.38–0.68, 16 % |
| Rb–Xe spin destruction | 0.35–0.59, 29 % | 0.31–0.62, 15 % |
| binary κ | 0.35–0.65, 8 % | 0.36–0.63, 22 % |
| van der Waals κ | 0.35–0.64, 11 % | 0.35–0.64, 18 % |
| both κ | not run | 0.37–0.61, 31 % |
| the four together | 0.50–0.53, 92 % | 0.50–0.53, 93 % |
| the product κ·f to ±10 % | 0.38–0.60, 32 % | 0.33–0.60, 24 % |

Under correlation the pair, measured together, is the best single
measurement (31 % of the width, 52 % of the variance, ahead of the density
factor's 16 % and the Rb–Xe rate's 15 %), and measuring one of the two is
worth 22 % instead of 8 % because it tells the other. The full interval is
8 % wider, the shares of the two other constants fall (24 → 16 %, 29 →
15 %), and the four together still remove 93 %. Which column applies depends on how
the published pair was measured, and the answer sits between the two.

*What this does not show.* Each power at its own optimum temperature only.
No correlation and perfect correlation are the two ends of the κ question.
The 65-draw product subsets are statements to a few hundredths. The
spin-destruction rates' own correlations (several are measured in the same
cells) are untouched.

---

## 2 Identifiability

![identifiability](figures/03_identifiability.png)

The standard way to measure the rate constants is to watch the xenon
polarization build up in a sealed cell,

P(t) = P_∞ (1 − e^{−γt}),  P_∞ = P_Rb · κ n_Rb / (κ n_Rb + Γ),  γ = κ n_Rb + Γ,

and fit. One curve gives two numbers, P_∞ and γ. The model has three
unknowns, κ, Γ and P_Rb, and a fourth hides in n_Rb. Four designs, each
fitted to 200 noisy synthetic replicates (0.5% absolute + 3% relative noise,
16 time points):

| design | κ / true | Γ / true | P_Rb (true 0.85) | χ²/dof |
|---|---|---|---|---|
| A: one temperature (130 °C) | 1.02 [0.97, 1.08] | **not identifiable** | 0.83 | 1.0 |
| B: four temperatures (90–150 °C) | 1.00 [0.97, 1.03] | 0.99 [0.85, 1.15] | 0.85 | 1.0 |
| C: B + P_Rb known to ±0.08 | 1.00 [0.97, 1.03] | 0.99 [0.86, 1.13] | 0.85 | 1.0 |
| D: B with a 50 W laser | **2.23** [2.08, 2.41] | **0.01** | 0.28 | **123** |
| D: B with a 100 W laser | **1.58** [1.52, 1.65] | **0.01** | 0.51 | **76** |

**At one temperature Γ is invisible.** The Fisher information matrix is
singular in its direction, and the fitted values in the table are whatever
the bounds allow. This is not a matter of noise. At 130 °C, γ_SE exceeds Γ
by a factor of 30 and P_∞ ≈ P_Rb, so nothing in the curve depends on Γ. The
left panel shows the profile likelihood. With one temperature the confidence
region for κ is asymmetric and open on the low side, because a smaller κ can
be repaid by a smaller Γ.

**A temperature series identifies all three, and cannot identify the
fourth.** With four temperatures γ(T) has a slope and an intercept, and κ and
Γ separate cleanly. But the slope is κ × (n_Rb per degree). If the true
rubidium density is f times the formula, the fit returns κ × f with no
residual to warn anyone. Data generated with f = 0.6 and f = 1.6 fit
perfectly and return 0.60 and 1.60 of the true κ. Every spin-exchange
coefficient measured this way carries the uncertainty of the rubidium density
it was divided by. That is the factor of 1.5–2 seen between published values.

**Design D is the one that happens.** The fit assumes P_Rb is the same at
every temperature. The right panel shows what a 50 W and a 100 W laser
actually deliver across the series, from the cell model of section 1:
near-complete at 90 °C, 0.19 and 0.37 at 150 °C. Fitting a constant P_Rb to
those curves returns κ 2.2× (or 1.6×) too high and Γ two orders of magnitude
too low. The only way the model can make P_∞ fall with temperature is to
invent relaxation. The reduced χ² of 76–123 flags it unambiguously, since the
misspecification *is* visible in the residuals. But only to someone who
computes it.

---

## 3 The budget

![delivery](figures/04_delivery_budget.png)

A representative clinical chain for 129Xe: ten minutes of cryogenic
accumulation (xenon ice at 77 K, T1 2.5 h), a thaw (15% loss), two minutes in
a polymer bag (wall T1 40 min, 500 ppm residual oxygen), ten minutes of
transport in the Earth's field with a 1 µT/cm gradient, and a 15 s breath-hold
in a lung whose alveolar oxygen gives the gas a T1 of about 20 s.

| stage | duration | T1 | survives | cumulative |
|---|---|---|---|---|
| cryogenic accumulation | 10 min | 2.5 h | 0.97 | 0.97 |
| thaw | 30 s | n/a | 0.85 | 0.82 |
| bag | 2 min | 25 min | 0.92 | 0.76 |
| transport | 10 min | 24 min | 0.66 | 0.50 |
| inhalation and breath-hold | 15 s | 20 s | 0.47 | **0.23** |

**Less than a quarter of what leaves the polarizer is there for the first
excitation.** The ranking of the losses is not the ranking of the effort
usually spent on them. Read per unit time rather than per stage, the chain
is simpler than the table makes it look: the cryogenic step costs 0.7 % a
minute, the bag 3.9 % a minute and the transport 4.1 % a minute (their T1s
are 25 and 24 min, the same to within 4 %), and the lung 4.9 % a *second*.
Transport is the largest loss before the lung not because a transport
line is worse than a bag but because it is five times longer; and the
seven seconds of breath-hold that the first row of the next table saves
are worth the same as the eight minutes of transport that the second row
saves (×1.42 against ×1.40). What a single change buys:

| change | delivered | vs baseline |
|---|---|---|
| breath-hold 8 s instead of 15 | 33% | ×1.42 |
| transport 2 min instead of 10 | 33% | ×1.40 |
| coated glass instead of a bag | 30% | ×1.28 |
| skip the cryogenic step | 29% | ×1.22 |
| bag oxygen 50 ppm instead of 500 | 27% | ×1.13 |
| thaw loss 5% instead of 15% | 26% | ×1.12 |
| transport in a 1 mT carrier | 24% | ×1.01 |
| transport 30 min | 10% | ×0.43 |
| 5 µT/cm gradient during transport | 17% | ×0.71 |
| bag oxygen 2% (a leaking valve) | 0.1% | ×0.004 |

The middle panel is the oxygen curve: flat below a few hundred ppm, then a
cliff. 0.388 s⁻¹ per amagat of O2 turns 1% oxygen into a 4-minute T1 and 2%
into a 2-minute one. It is the only loss in the chain with no floor. The
magnetic carrier, often the most visible piece of transport hardware, buys
1% here. Xenon diffuses slowly enough that gradient relaxation in the
Earth's field is a 12-hour T1 at 1 µT/cm. The carrier matters only when
gradients are large or the gas is helium-diluted.

The right panel is the imaging end. Sixty-four excitations in a 20 s lung.
A constant 15° flip spends the magnetization on the first lines and leaves
7% of the first signal for the last, which is an apodization of k-space
that blurs the image. The variable schedule tan αₙ = E sin αₙ₊₁, run
backwards from 90°, returns exactly equal signal from every line, and
its mean signal per excitation is 6 % *higher* than the constant 15°
schedule's (0.097 against 0.091), not lower as an earlier version of this
sentence said. What it gives up is the first line, 0.37× as strong, and
with it the summed signal energy, 0.60 against 0.82: the constant flip
angle spends the magnetization early and the sum of squares rewards that,
the image does not. Ignoring T1 in that schedule costs a 38% droop across
the acquisition. That is small next to the losses upstream, which is the
point of putting the two on one page.

### All at once

The table above scores one change at a time, and the ratios invite
multiplication. They do not multiply (`src/budget_extremes.py`,
`results/budget_extremes.json`). The five repairs that can be made together
(the shorter breath-hold, the 2 min transport, coated glass, no cryogenic
step, 50 ppm oxygen; the thaw row is moot once there is no thaw) deliver
**64 %** against the baseline 23 %, ×2.74, where the one-at-a-time ratios
multiply to ×3.52. The bag and the transport share one T1 (walls plus
oxygen), so once the transport is two minutes the oxygen is worth less, and
once the walls are glass the oxygen is most of what is left. In the other
direction the same sharing makes things worse: 30 minutes of transport and a
5 µT/cm gradient together deliver 3.6 %, ×0.15, where their ratios multiply
to ×0.31 — the gradient shortens the T1 that the longer transport then
spends three times over.

With every upstream repair made, 96 % of the polarization reaches the mouth
and the lung is the whole budget. That puts a floor under the chain that no
hardware reaches:

| breath-hold | lung alone (T1 19.8 s) | best upstream chain | baseline chain |
|---|---|---|---|
| 3 s | 86 % | 79 % | 43 % |
| 5 s | 78 % | 71 % | 39 % |
| 8 s | 67 % | 61 % | 33 % |
| 10 s | 60 % | 55 % | 30 % |
| 15 s | 47 % | 43 % | 23 % |
| 20 s | 36 % | 33 % | 18 % |

The baseline chain at a 3 s breath-hold delivers about what the best chain
delivers at 15 s. Read the other way, the whole of the upstream engineering
— cryogenics, bag, transport, carrier — multiplies the signal by 1.92,
which is what shortening the breath-hold from 15 s to 3 s does (×1.83).
That is the number a protocol designer should have before buying anything.

---

## 4 SABRE

![sabre](figures/05_sabre_sheath.png)

The 15N route is different chemistry and the same accounting. Parahydrogen
is a singlet and carries no polarization, only order. In SABRE the iridium
complex holds the two hydrides and the substrate's 15N together, and the
hydride *trans* to the nitrogen couples to it (J ≈ −24 Hz) while the *cis*
one barely does. That asymmetry lets singlet order flow. It flows only at a
field where the singlet–triplet gap J_HH matches the proton–nitrogen Zeeman
difference (γ_H − γ_N)B, which for J_HH ≈ −8 Hz is a fraction of a
microtesla. The magnetic shield in SABRE-SHEATH exists to get there.

The model is the smallest one that has the effect: two hydrides and one
15N (an 8-state quantum system), the complex living for an exponentially
distributed time before the substrate leaves with whatever 15N polarization
it has. The residence-time average is done in closed form in the
Hamiltonian's eigenbasis. A time-grid version was tried first and aliased
above 0.7 µT.

- **The matching field is 0.20 µT**, not the 0.17 µT of |J_HH|/(γ_H − γ_N)
  and not the 0.30 µT of the first-order level crossing
  (−J_HH − (J_aN + J_bN)/4)/(γ_H − γ_N). The resonance is broad (FWHM 0.5 µT)
  because the mixing element is a quarter of the coupling that sets the
  crossing, and its peak is shifted by that mixing.
- **Per binding event, 19% 15N polarization.** Equal-strength couplings to
  both hydrides give **exactly zero**. The asymmetry is the whole mechanism.
- **A second bound substrate moves the field to 0.38 µT** and halves the
  polarization per nitrogen, since the singlet is shared. The experimental
  optimum most often reported for pyridine-type substrates, around 0.4 µT,
  is the two-substrate number. The field is diagnostic of the complex.
- With J_HH drawn from −11 to −6 Hz and the trans coupling from −28 to −18,
  the matching field stays within 0.14–0.24 µT. Residence time between 50 ms
  and 1 s changes the peak height by 10% and its position by 0.02 µT.

This is the physics behind the 15N-labelled nicotinamide made for
parahydrogen hyperpolarization in
[Bioconjugate Chem. 2016](https://doi.org/10.1021/acs.bioconjchem.6b00148).
The label is worth having only if there is a field at which order reaches
it. The model says where that field is and how forgiving it is.

---

## 5 Two PINNs

![pinn](figures/06_pinn.png)

The rate models above are cheap to solve exactly, so a neural network is not
needed to solve them, and the left panel says so. A network trained only on
the residual of the light-attenuation equation reproduces the Runge–Kutta
solution of the cell model to 10⁻⁴ in the laser flux and 10⁻⁵ in the
rubidium polarization, in 2 seconds against 6 milliseconds. That is the
scoreboard for a forward PINN on a one-dimensional ODE, and it is not
flattering.

The inverse problem is where it changes something. The network takes
(t, T) → P, with P(0) = 0 built in, and the rate equation

dP/dt = κ n_Rb(T) · (P_Rb − P) − Γ P

as a residual with κ and Γ trainable. The rubidium polarization is either
one trainable constant, exactly the assumption of the least-squares fit in
section 2, or a small network P_Rb(T) that the physics is free to fill in.

| design | method | κ / true | Γ / true |
|---|---|---|---|
| B: model is right | least squares, constant P_Rb | **1.00** [1.00, 1.02] | 0.95 [0.88, 1.25] |
| B | PINN, constant P_Rb | 0.88 [0.41, 0.91] | 0.53 [0.20, 1.66] |
| B | PINN, P_Rb(T) learned | 0.97 [0.91, 1.04] | 1.19 [0.84, 1.69] |
| D: 50 W laser runs out | least squares, constant P_Rb | 2.20 [2.00, 2.25] | 0.01 |
| D | PINN, constant P_Rb | 0.02 | 0.02 |
| D | PINN, P_Rb(T) learned | **0.88** [0.81, 0.93] | **0.90** [0.73, 1.04] |

Five noisy replicates each; brackets are the range.

Three things follow, and the first is against the network. **When the model
is right, least squares wins.** It recovers κ to 1% and the constant-P_Rb
PINN to 12%, with one replicate at 0.41. A soft physics residual is a worse
curve-fitter than an exact one, and nothing about "physics-informed" changes
that.

**When the model is wrong in the way real experiments are wrong, the
network with a function slot is the only one of the three that returns a
usable answer.** The laser-starved series of section 2 makes the plateau
fall with temperature. A constant P_Rb can only explain that by inventing
relaxation (Γ → 0.01, κ → 2.2). The PINN with the same constant does worse
still. It fits the data with the network and lets the physics loss go where
it likes. The PINN with P_Rb(T) learned gets κ to 0.88 and Γ to 0.90. The
rate information lives in the time constant γ(T) = κ n_Rb(T) + Γ, which the
residual enforces at every collocation point, and not in the plateau, which
P_Rb(T) is free to absorb.

**The repair costs precision.** 0.88 is not 1.00, and the range is wider.
A network with an unknown function in it is the tool for a model you know
to be incomplete. It is not a replacement for a fit you trust.

### Reading the five replicates one by one

The table gives medians and ranges. The replicates themselves say two
things the medians do not (`src/replicate_checks.py`,
`results/replicate_checks.json`).

| design | method | κ / true, five replicates | below 1 | Γ / true | below 1 | data χ²/dof |
|---|---|---|---|---|---|---|
| B | least squares | 1.00 1.00 1.00 1.02 1.00 | 2/5 | 1.25 0.88 0.95 1.07 0.93 | 3/5 | 0.98 (median of 200) |
| B | PINN, constant P_Rb | 0.41 0.88 0.88 0.90 0.91 | 5/5 | 0.20 0.53 0.48 1.66 0.72 | 4/5 | 0.10–0.38 |
| B | PINN, P_Rb(T) | 1.03 1.04 0.97 0.94 0.91 | 3/5 | 1.69 1.07 1.44 1.19 0.84 | 1/5 | 0.15–0.40 |
| D | least squares | 2.25 2.20 2.21 2.18 2.00 | 0/5 | 0.01 ×5 | 5/5 | **123** |
| D | PINN, constant P_Rb | 0.02 0.03 0.02 0.00 0.02 | 5/5 | 0.02 ×5 | 5/5 | 0.14–0.45 |
| D | PINN, P_Rb(T) | 0.93 0.87 0.90 0.88 0.81 | **5/5** | 0.89 0.94 1.04 0.73 0.90 | 4/5 | 0.15–0.33 |

**The 0.88 is a bias, not scatter.** On the laser-starved series every one
of the five P_Rb(T) fits returns κ below the truth (0.81 to 0.93, mean
0.88), and four of five return Γ below it. On the well-specified series the
same network straddles the truth in κ (three below, two above, 0.91 to
1.04) and sits *above* it in Γ (four of five, median 1.19). So the 12 %
shortfall belongs to the misspecified series and not to the method, and
the direction is fixed: both rates come out low, so the fitted time
constant γ(T) = κ n_Rb(T) + Γ is short of the truth at every temperature
and the learned P_Rb(T) takes up the difference in the plateau. A reader
who wanted to correct for it could, because the sign is the same in five
of five.

**The repair removes the warning light.** The number that exposed design D
in section 2 was the reduced χ² of the least-squares fit: 0.98 where the
model is right, 123 where it is wrong. The physics-informed fits have no
such number. Their data term, computed with the same noise model, is
0.10–0.45 on every run of every configuration, the misspecified series
included, and below 1 in all twenty, which means the network is fitting
the noise, not just the curve. The physics residual does not help either:
0.0008–0.0013 for P_Rb(T) on the right model, 0.0004–0.0007 on the wrong
one. It is *lower* on the wrong model. The only residual that separates
anything is the constant-P_Rb PINN on design D, at 0.0016–0.0044, three to
six times the function variant, and that separates two network
configurations from each other, not a right model from a wrong one. The
least-squares fit gives a wrong κ and says so; the network with a function
slot gives a nearly right κ and has no way of saying whether the model it
repaired needed repairing. Both facts should be on the same page.

---

## Caveats

- **Rate constants are literature-typical, not measured here.** They are
  used only as ranges, and the conclusions that survive the ranges (section
  1) are the ones offered.
- **No thermal runaway, no laser heating, no rubidium condensation on the
  windows.** Those are the effects that make a real cell's temperature a
  moving target. The models are steady-state and one-dimensional.
- **The delivery chain is one representative chain.** A different route
  (direct dispense, continuous flow to the scanner, helium-diluted delivery)
  has different numbers. The point is the method of accounting, and every
  stage is an argument.
- **Three and four spins.** A real SABRE complex has more coupled nuclei and
  chemical exchange on both the hydride and substrate sides. The model gives
  the location and shape of the resonance, not an absolute polarization.
- **No image.** The flip-angle panel is a signal-per-excitation curve, not a
  reconstruction. The k-space consequence is stated, not simulated.
- **Five replicates per PINN configuration**, not two hundred. Each fit is
  a few minutes of training. The ranges are ranges, not confidence
  intervals.

---

## Lab notebook

This started as a repository called hyperpolarization-budget and was renamed
on 10 September 2026; the old address redirects. The core code went public
on 12 September, the same day the inverse PINN was added. That script takes
about ten minutes on a laptop CPU.

Several errors were caught before publication. The SABRE residence average
was first done on a time grid and aliased above 0.7 µT, which is why the
closed-form eigenbasis version exists. The pseudo-inverse of the Fisher
matrix reported the unidentifiable Γ of design A as a standard deviation of
zero rather than as unidentifiable. The frontier printout had its two ends
swapped. The pure-xenon comparison at 3 amagat was unfair on its own, so the
0.5 amagat case was added. An early version of the bag stage assumed 2000 ppm
residual oxygen, which is not a realistic figure for a bag; the chain now
uses 500 ppm. In the PINN, the residual normalisation
had briefly been made trainable. A trainable scale rewards a large κ, so it
was fixed to a constant before any run was reported.

---

## Reproduce

The core of this repository is public, in `src/`:

| file | what it is |
|---|---|
| `seop.py` | the four-rate SEOP model: rubidium density, D1 cross-section, spin destruction, spin exchange, laser attenuation along the cell, flow-through polarization |
| `exp2_identifiability.py` | build-up model, least-squares fit, Fisher information and profile likelihood, the four designs |
| `exp3_budget.py` | the staged T1 delivery chain and the flip-angle schedules |
| `exp4_sabre.py` | n-spin SABRE-SHEATH dynamics with the closed-form residence average |
| `exp5_pinn.py` | the forward cell PINN and the inverse build-up PINN with the learned P_Rb(T) (PyTorch) |
| `replicate_checks.py` | the five PINN replicates read one by one, per-minute cost of each delivery stage, flip-angle schedule comparison — from `results/` alone, no PyTorch |
| `budget_extremes.py` | the delivery chain with every repair at once, the two worst rows together, the lung-only floor by breath-hold — arithmetic on `exp3_budget.default_chain` |
| `tests/test_all.py` | the fourteen checks below |
| `tests/test_readme_numbers.py` | pins the tables on this page to `results/*.json` |
| `tests/test_second_pass.py` | pins "Which measurement would buy the most" and "All at once" to `results/uncertainty_fixing.json` and `results/budget_extremes.json` |
| `tests/test_uncertainty_power.py` | pins "The same table at the other three lasers" to `results/uncertainty_power.json`; re-draws the 200 W samples with `seop.py` and recomputes the correlations from the stored samples |

`python3 tests/test_all.py` runs in under a minute; `exp5_pinn.py` needs
PyTorch and a few minutes of CPU.

**Not public:** the polarization–production frontier and Monte Carlo
sweeps (exp1, including the constant-fixing re-runs behind
`results/uncertainty_fixing.json` and `results/uncertainty_power.json`)
and the figure scripts. These carry operating-point choices
that belong to ongoing work and are available under NDA. Every number they
produce is in `results/`.

Fourteen checks, all passing (two need PyTorch and are skipped without it):

- the rubidium density is in the known range (≈10¹³ cm⁻³ at 100 °C, 10¹⁴
  at 150 °C) and monotonic; 1 W at 795 nm is 4.0×10¹⁸ photons/s
- **photon conservation along the cell**: photons absorbed equal rubidium
  spins destroyed, integrated over the cell, to 2%. The ODE encodes the
  steady-state balance rather than assuming it
- in the thin-cell limit the laser passes and P_Rb = R/(R + Γ_SD) exactly
- the xenon build-up starts at zero and saturates at P_Rb γ_SE/(γ_SE + Γ)
- the build-up fit recovers κ, Γ and P_Rb from noise-free data to 1–2%
- alveolar oxygen gives the lung a T1 between 15 and 25 s
- the accumulation average lies between the survival of the first atom in
  and the last; the variable flip-angle schedule gives equal signal from
  every excitation (to 10⁻¹²) with and without T1, and reduces to
  arctan(1/√(N − n)) without it
- SABRE transfer is zero at zero field and zero with symmetric couplings;
  the closed-form residence average matches a 20 000-point time integral;
  the 15N polarization never exceeds 1 in the four-spin system
- the forward PINN matches the Runge–Kutta cell profile to 10⁻³; the
  inverse PINN's hard constraint P(0) = 0 holds exactly

---

## Licence

Documentation and figures: CC BY 4.0. The rate constants belong to the
groups that measured them, and are cited in the review linked above.
