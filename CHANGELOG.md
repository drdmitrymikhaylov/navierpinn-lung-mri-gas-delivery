# Changelog

## 2026-12-07

- "Which measurement would buy the most" was one operating point (50 W).
  The same 400 draws re-run at 25 / 100 / 200 W at their own optima: the
  share of draws below nominal is 55 / 67 / 72 / 70 % — not smaller at
  200 W, as the "what this does not show" said (now corrected; at 200 W
  the nominal 0.91 sits 0.04 below the top of the interval). The density
  factor removes 24 / 33 / 31 % of the width at 50 / 100 / 200 W and
  *widens* it by 14 % at 25 W (its Spearman ρ runs +0.18 → −0.20 across
  the powers); spin exchange removes 0 + 2 % at 200 W; the four together
  91–92 % everywhere; κ·f to ±10 % removes 32 % at 50 W and widens the
  interval at 200 W. With the two κ drawn as a perfectly correlated pair
  (50 W) the pair is the best single measurement (31 % of the width, 52 %
  of the variance) and the other shares fall (24 → 16 %, 29 → 15 %).
  Finding 3 qualified; new subsection "The same table at the other three
  lasers, and with the two κ drawn together";
  `results/uncertainty_power.json` (script private, with exp1);
  `tests/test_uncertainty_power.py` (9 tests).

## 2026-10-19

- LICENSE now holds the standard MIT text and LICENSE-CONTENT the standard CC BY 4.0 text, so GitHub recognises the licence (it showed "Other" before). The terms are unchanged; the note on what each licence covers moved to `NOTICE.md`.
- Section 1's "largest single source of the spread is the rubidium density"
  was a correlation ranking. The same 400 draws re-run with each constant
  held at nominal: the Rb–Xe spin-destruction rate (fourth by ρ) removes
  29 % of the 90 % width and the density factor 24 %, from opposite ends;
  40 % of the variance each; four constants carry 92 % of the width, the
  other five ≤ 1 %. Knowing κ·f to ±10 % (what a build-up series measures)
  removes 32 %. 67 % of draws fall below nominal. Finding 3 amended, new
  subsection "Which measurement would buy the most",
  `results/uncertainty_fixing.json` (script private, with exp1).
- Section 3's one-at-a-time ratios do not multiply: the five compatible
  repairs together deliver 64 % (×2.74), not the ×3.52 product; the two
  worst rows together 3.6 % (×0.15 vs ×0.31). Upstream at its best passes
  96 %; the lung alone caps delivery at 67 % for 8 s, 47 % for 15 s. New
  subsection "All at once" with the floor table, finding 6 amended,
  `src/budget_extremes.py`, `results/budget_extremes.json`.
- `tests/test_second_pass.py` (2 tests) pins both; three tracked `._*`
  files removed and ignored.

## 2026-09-23

- Section 5 read replicate by replicate: on the laser-starved series the
  P_Rb(T) PINN returns κ below the truth in 5/5 runs (0.81–0.93) and Γ in
  4/5 — the 0.88 is a bias, not scatter; on the right model it straddles
  (3/5). The data χ²/dof that flags the wrong model for least squares (123
  vs 0.98) is 0.10–0.45 on all 20 PINN runs, right model or wrong, and the
  physics residual is *lower* on the wrong model — the repair removes the
  diagnostic. New subsection "Reading the five replicates one by one".
- Section 3: per-minute cost of each stage (cryogenic 0.7 %/min, bag 3.9,
  transport 4.1 — same T1 to 4 % — lung 4.9 %/s); 7 s of breath-hold = 8 min
  of transport. Flip-angle correction: the variable T1-aware schedule's mean
  signal is 6 % *higher* than constant 15° (0.097 vs 0.091), not lower; it
  gives up the first line (0.37×) and summed energy (0.60 vs 0.82). Leaking
  valve row ×0.005 → ×0.004.
- Added `src/replicate_checks.py`, `results/replicate_checks.json`,
  `tests/test_readme_numbers.py` (7 tests).
