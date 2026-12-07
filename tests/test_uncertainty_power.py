"""Pin "The same table at the other three lasers" (section 1, added
2026-12-07) to results/uncertainty_power.json.  The 50 W block of that file
must equal results/uncertainty_fixing.json; the 200 W samples are re-drawn
and recomputed here with the public seop.py; the table rows on the page are
built by the formatters below and pasted verbatim (run this file directly
to print them).
Run:  /usr/local/bin/python3 -m pytest tests/test_uncertainty_power.py
"""

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))

from seop import CONST, polarizer, sample_constants     # noqa: E402

POWERS = ["25", "50", "100", "200"]
TOP4 = ["rb_scale", "sd_xe", "kappa_se", "kappa_vdw"]
NAMES = {
    "rb_scale": "density factor",
    "sd_xe": "Rb–Xe spin destruction",
    "kappa_se": "binary κ",
    "kappa_vdw": "van der Waals κ",
}


def _load(name):
    with open(os.path.join(HERE, "results", name)) as fh:
        return json.load(fh)


def _readme():
    with open(os.path.join(HERE, "README.md"), encoding="utf-8") as fh:
        return " ".join(fh.read().split())


def pct(frac):
    v = 100 * frac
    return f"{0.0 if abs(v) < 0.5 else v:.0f} %"      # no "-0 %"


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def power_rows(d):
    rows = []
    for pw in POWERS:
        b = d["by_power"][pw]
        f = b["full"]
        cells = " | ".join(pct(b["one_fixed_at_nominal"][k]["width_removed_frac"]) for k in TOP4)
        rows.append(f"| {pw} W | {b['T_C']:.0f} °C | {b['nominal']:.2f} | {f['p05']:.2f}–{f['p95']:.2f} "
                    f"| {f['width90']:.2f} | {100 * b['frac_draws_below_nominal']:.0f} % | {cells} "
                    f"| {pct(b['top4_fixed']['width_removed_frac'])} "
                    f"| {pct(b['product_kappa_se_x_rb_scale_within_10pct']['width_removed_frac'])} |")
    return rows


def corr_rows(d):
    ind, cor = d["by_power"]["50"], d["correlated_spin_exchange_50W"]
    rows = [f"| none (the full interval) | {ind['full']['p05']:.2f}–{ind['full']['p95']:.2f}, width {ind['full']['width90']:.2f} "
            f"| {cor['full']['p05']:.2f}–{cor['full']['p95']:.2f}, width {cor['full']['width90']:.2f} |"]
    for k in TOP4:
        a, b = ind["one_fixed_at_nominal"][k], cor["one_fixed_at_nominal"][k]
        rows.append(f"| {NAMES[k]} | {a['p05']:.2f}–{a['p95']:.2f}, {pct(a['width_removed_frac'])} "
                    f"| {b['p05']:.2f}–{b['p95']:.2f}, {pct(b['width_removed_frac'])} |")
    b = cor["pair_fixed_at_nominal"]
    rows.append(f"| both κ | not run | {b['p05']:.2f}–{b['p95']:.2f}, {pct(b['width_removed_frac'])} |")
    a, b = ind["top4_fixed"], cor["top4_fixed"]
    rows.append(f"| the four together | {a['p05']:.2f}–{a['p95']:.2f}, {pct(a['width_removed_frac'])} "
                f"| {b['p05']:.2f}–{b['p95']:.2f}, {pct(b['width_removed_frac'])} |")
    a, b = ind["product_kappa_se_x_rb_scale_within_10pct"], cor["product_kappa_se_x_rb_scale_within_10pct"]
    rows.append(f"| the product κ·f to ±10 % | {a['p05']:.2f}–{a['p95']:.2f}, {pct(a['width_removed_frac'])} "
                f"| {b['p05']:.2f}–{b['p95']:.2f}, {pct(b['width_removed_frac'])} |")
    return rows


def rho_table(d):
    """Spearman of P against each constant at each power, from the stored
    samples and the re-drawn constants."""
    cs = sample_constants(np.random.default_rng(0), d["n_draws"])
    out = {}
    for pw in POWERS:
        P = np.array(d["by_power"][pw]["samples"])
        out[pw] = {k: spearman(np.array([c[k] for c in cs]), P) for k in CONST}
    return out


# ---------------------------------------------------------------- tests

def test_50w_block_equals_uncertainty_fixing():
    d, fx = _load("uncertainty_power.json"), _load("uncertainty_fixing.json")
    b = d["by_power"]["50"]
    assert d["reproduces_uncertainty_fixing_to"] < 1e-12
    assert abs(b["nominal"] - fx["nominal"]) < 1e-12
    assert abs(b["full"]["width90"] - fx["full"]["width90"]) < 1e-12
    assert b["frac_draws_below_nominal"] == fx["frac_draws_below_nominal"]
    for k in CONST:
        assert abs(b["one_fixed_at_nominal"][k]["width90"]
                   - fx["one_fixed_at_nominal"][k]["width90"]) < 1e-12
    assert abs(b["top4_fixed"]["width90"]
               - fx["several_fixed"]["rb_scale+kappa_se+kappa_vdw+sd_xe"]["width90"]) < 1e-12


def test_nominal_equals_temperature_scan_and_samples_reproduce():
    d, e1 = _load("uncertainty_power.json"), _load("exp1_seop.json")
    for pw in POWERS:
        b, ts = d["by_power"][pw], e1["temperature_scan"][pw]
        assert b["T_C"] == ts["best_T_C"]
        i = ts["T_C"].index(ts["best_T_C"])
        assert abs(b["nominal"] - ts["P_xe"][i]) < 1e-12
    # the 200 W samples, re-drawn and recomputed with the public model
    b = d["by_power"]["200"]
    cs = sample_constants(np.random.default_rng(0), d["n_draws"])
    P = [polarizer(b["T_C"] + 273.15, 200, d["flow_slm"], *d["mix_amagat"], c=c)["P_xe"]
         for c in cs]
    assert max(abs(p - q) for p, q in zip(P, b["samples"])) < 1e-9


def test_full_interval_from_samples():
    d = _load("uncertainty_power.json")
    for pw in POWERS:
        b = d["by_power"][pw]
        P = np.array(b["samples"])
        assert len(P) == d["n_draws"] == 400
        assert abs(np.quantile(P, 0.05) - b["full"]["p05"]) < 1e-12
        assert abs(np.quantile(P, 0.95) - b["full"]["p95"]) < 1e-12
        assert abs(np.mean(P < b["nominal"]) - b["frac_draws_below_nominal"]) < 1e-12
        for k in CONST:
            f = b["one_fixed_at_nominal"][k]
            assert abs(f["width_removed_frac"] - (1 - f["width90"] / b["full"]["width90"])) < 1e-12
        rank = sorted(CONST, key=lambda k: -b["one_fixed_at_nominal"][k]["width_removed_frac"])
        assert rank == b["rank_by_width_removed"]


def test_readings_across_power():
    d = _load("uncertainty_power.json")
    bp = d["by_power"]
    below = [bp[pw]["frac_draws_below_nominal"] for pw in POWERS]
    # the asymmetry is not smaller at 200 W than at 50 W
    assert below[3] > below[1] and below[2] > below[1] and below[0] < below[1]
    assert [round(100 * v) for v in below] == [55, 67, 72, 70]
    rb = [bp[pw]["one_fixed_at_nominal"]["rb_scale"]["width_removed_frac"] for pw in POWERS]
    assert rb[0] < -0.10 and [round(100 * v) for v in rb] == [-14, 24, 33, 31]
    assert bp["25"]["one_fixed_at_nominal"]["rb_scale"]["var_removed_frac"] < -0.20
    sd = [bp[pw]["one_fixed_at_nominal"]["sd_xe"]["width_removed_frac"] for pw in POWERS]
    assert [round(100 * v) for v in sd] == [31, 29, 25, 13]
    assert bp["25"]["rank_by_width_removed"][0] == "sd_xe"
    assert bp["100"]["rank_by_width_removed"][0] == "rb_scale"
    assert bp["200"]["rank_by_width_removed"][0] == "rb_scale"
    for pw in POWERS:
        assert round(100 * bp[pw]["top4_fixed"]["width_removed_frac"]) in (91, 92)
        for k in ("sd_n2", "sd_he", "sd_rb", "broadening_ghz", "gamma_xe"):
            assert abs(bp[pw]["one_fixed_at_nominal"][k]["width_removed_frac"]) < 0.035
    k200 = bp["200"]["one_fixed_at_nominal"]
    assert round(100 * k200["kappa_se"]["width_removed_frac"]) == 0
    assert round(100 * k200["kappa_vdw"]["width_removed_frac"]) == 2
    prod = [bp[pw]["product_kappa_se_x_rb_scale_within_10pct"] for pw in POWERS]
    assert all(p["n"] == 65 for p in prod)
    assert [round(100 * p["width_removed_frac"]) for p in prod] == [0, 32, 24, -12]
    # 200 W: the nominal sits near the ceiling of the interval
    b = bp["200"]
    assert round(b["full"]["p95"] - b["nominal"], 2) == 0.04
    assert round(b["nominal"] - b["full"]["p05"], 2) == 0.30


def test_correlated_pair():
    d = _load("uncertainty_power.json")
    ind, cor = d["by_power"]["50"], d["correlated_spin_exchange_50W"]
    assert abs(cor["log_correlation_of_pair_independent_draw"]) < 0.05
    assert abs(cor["nominal"] - ind["nominal"]) < 1e-12
    assert round(cor["full"]["width90"] / ind["full"]["width90"], 2) == 1.08
    assert round(100 * cor["frac_draws_below_nominal"]) == 65
    c, i = cor["one_fixed_at_nominal"], ind["one_fixed_at_nominal"]
    assert round(100 * c["kappa_se"]["width_removed_frac"]) == 22
    assert round(100 * c["kappa_vdw"]["width_removed_frac"]) == 18
    assert round(100 * c["sd_xe"]["width_removed_frac"]) == 15
    assert round(100 * c["rb_scale"]["width_removed_frac"]) == 16
    pair = cor["pair_fixed_at_nominal"]
    assert round(100 * pair["width_removed_frac"]) == 31
    assert round(100 * pair["var_removed_frac"]) == 52
    assert pair["width_removed_frac"] > max(c[k]["width_removed_frac"] for k in CONST)
    assert c["kappa_se"]["width_removed_frac"] > i["kappa_se"]["width_removed_frac"]
    assert c["sd_xe"]["width_removed_frac"] < i["sd_xe"]["width_removed_frac"]
    assert round(100 * cor["top4_fixed"]["width_removed_frac"]) == 93
    assert round(100 * cor["product_kappa_se_x_rb_scale_within_10pct"]["width_removed_frac"]) == 24


def test_spearman_of_density_factor():
    d = _load("uncertainty_power.json")
    rho = rho_table(d)
    assert [round(rho[pw]["rb_scale"], 2) for pw in POWERS] == RHO_RB
    assert [round(rho[pw]["sd_xe"], 2) for pw in POWERS] == RHO_SD


RHO_RB = [0.18, 0.54, 0.48, -0.20]     # density factor at 25 / 50 / 100 / 200 W
RHO_SD = [-0.58, -0.38, -0.37, -0.47]  # Rb–Xe spin destruction


def test_spearman_50w_matches_stored():
    d, e1 = _load("uncertainty_power.json"), _load("exp1_seop.json")
    rho = rho_table(d)["50"]
    for k in CONST:
        assert abs(rho[k] - e1["monte_carlo"]["spearman"][k]) < 1e-9, k


def test_readme_tables_and_prose():
    d, text = _load("uncertainty_power.json"), _readme()
    for row in power_rows(d) + corr_rows(d):
        assert " ".join(row.split()) in text, row
    for anchor in PROSE:
        assert anchor in text, anchor


PROSE = [
    "55 % at 25 W, 67 % at 50 W, 72 % at 100 W and 70 % at 200 W",
    "the nominal 0.91 sits 0.04 below the top of the interval and 0.30 above its bottom",
    "removes 24 % of the width at 50 W, 33 % at 100 W and 31 % at 200 W, ahead of the Rb–Xe rate (29 / 25 / 13 %)",
    "*widens* the interval by 14 % (0.21–0.43 becomes 0.23–0.47) and raises the variance by 23 %",
    "+0.18 at 25 W, +0.54 at 50 W, +0.48 at 100 W and **−0.20 at 200 W**",
    "14 + 10 % of the width at 25 W, 8 + 11 % at 50 W, 8 + 5 % at 100 W and 0 + 2 % at 200 W; "
    "the Rb–Xe rate falls from 31 % to 13 %",
    "The four together remove 91–92 % at every power; none of the other five constants moves the "
    "width by more than 3 % anywhere.",
    "(65 of 400 at every power) leave 0.38–0.60 at 50 W (32 % removed), 0.56–0.81 at 100 W (24 %), "
    "0.21–0.42 at 25 W (0 %) and 0.57–0.95 at 200 W, which is *wider* than the full interval by 12 %",
    "the two have a log correlation of +0.02",
    "(31 % of the width, 52 % of the variance, ahead of the density factor's 16 % and the Rb–Xe rate's "
    "15 %), and measuring one of the two is worth 22 % instead of 8 %",
    "The full interval is 8 % wider, the shares of the two other constants fall (24 → 16 %, 29 → 15 %), "
    "and the four together still remove 93 %.",
    "at 100 and 200 W the density factor leads outright (33 % and 31 % of the width), at 200 W spin "
    "exchange buys nothing, and at 25 W measuring the density *widens* the interval by 14 %",
]


def test_prose_numbers_not_in_tables():
    d = _load("uncertainty_power.json")
    b25 = d["by_power"]["25"]["one_fixed_at_nominal"]["rb_scale"]
    assert round(100 * b25["var_removed_frac"]) == -23
    assert round(100 * b25["width_removed_frac"]) == -14
    assert f"{b25['p05']:.2f}–{b25['p95']:.2f}" == "0.23–0.47"
    cor = d["correlated_spin_exchange_50W"]
    assert round(cor["log_correlation_of_pair_independent_draw"], 2) == 0.02
    for pw, (lo, hi) in zip(POWERS, [(0.21, 0.42), (0.38, 0.60), (0.56, 0.81), (0.57, 0.95)]):
        p = d["by_power"][pw]["product_kappa_se_x_rb_scale_within_10pct"]
        assert (round(p["p05"], 2), round(p["p95"], 2)) == (lo, hi), pw


if __name__ == "__main__":
    d = _load("uncertainty_power.json")
    print("\n".join(power_rows(d)))
    print()
    print("\n".join(corr_rows(d)))
    print()
    rho = rho_table(d)
    for k in CONST:
        print(f"rho {k:16s}", " ".join(f"{rho[pw][k]:+.2f}" for pw in POWERS))
    for pw in POWERS:
        b = d["by_power"][pw]
        print(pw, "W: p95-nominal", round(b["full"]["p95"] - b["nominal"], 3),
              "nominal-p05", round(b["nominal"] - b["full"]["p05"], 3),
              "rb fixed:", round(b["one_fixed_at_nominal"]["rb_scale"]["p05"], 3),
              round(b["one_fixed_at_nominal"]["rb_scale"]["p95"], 3),
              "var", round(100 * b["one_fixed_at_nominal"]["rb_scale"]["var_removed_frac"]),
              "sd var", round(100 * b["one_fixed_at_nominal"]["sd_xe"]["var_removed_frac"]),
              "kse,kvdw", [round(100 * b["one_fixed_at_nominal"][k]["width_removed_frac"]) for k in ("kappa_se", "kappa_vdw")],
              "others max", round(100 * max(abs(b["one_fixed_at_nominal"][k]["width_removed_frac"]) for k in ("sd_n2", "sd_he", "sd_rb", "broadening_ghz", "gamma_xe")), 1),
              "prod", b["product_kappa_se_x_rb_scale_within_10pct"]["p05"], b["product_kappa_se_x_rb_scale_within_10pct"]["p95"])
    c = d["correlated_spin_exchange_50W"]
    print("corr width ratio", c["full"]["width90"] / d["by_power"]["50"]["full"]["width90"],
          "log corr", c["log_correlation_of_pair_independent_draw"])
    for k in CONST:
        print("  corr fix", k, round(100 * c["one_fixed_at_nominal"][k]["width_removed_frac"], 1),
              round(100 * c["one_fixed_at_nominal"][k]["var_removed_frac"], 1))
    print("  pair", round(100 * c["pair_fixed_at_nominal"]["width_removed_frac"], 1), round(100 * c["pair_fixed_at_nominal"]["var_removed_frac"], 1))
    print("  top4", round(100 * c["top4_fixed"]["width_removed_frac"], 1), "prod", round(100 * c["product_kappa_se_x_rb_scale_within_10pct"]["width_removed_frac"], 1))
