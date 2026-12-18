"""How has the S&P 500's shareholder-payout mix changed over ten years?

Companies return cash to shareholders two main ways: dividends (steady,
sticky, cut only under duress) and buybacks (flexible, ramped up when
cash and confidence are high, slashed fast in a downturn). This script
compares the two using S&P Dow Jones Indices' own annual S&P 500
buyback-report data for 2015-2024: cash dividends, share repurchases,
and operating earnings, all in $ billions.

Coverage: calendar years 2015-2024 (calendar, not fiscal; matches the
S&P DJI report). All figures are final/vintage-published values, not
estimates. Nothing here is a forecast and nothing is presented as
financial advice.

Findings hinge on four derived measures:
- buyback share of total payout: buybacks / (buybacks + dividends)
- payout ratio: (buybacks + dividends) / operating earnings
- growth volatility: sample stdev of year-over-year growth, buybacks vs
  dividends -- a simple read on which channel managers flex first.
- dividend-smooth counterfactual (v2): buybacks re-grown each year at
  that year's dividend growth rate, anchored to actual 2015 buybacks.
  Because both channels share the same 9-year CAGR, the counterfactual
  isolates timing: how far actual buybacks ran ahead of or behind a
  smooth path, and whether the decade total actually changed.
- earnings responsiveness (v3): correlation and regression beta of
  each channel's growth on operating-earnings growth, plus average
  growth in earnings-up years vs earnings-down years. Volatility (v1)
  says buybacks move more; responsiveness says what they move WITH --
  earnings -- and how much of the move dividends simply do not make.
  Only 9 growth years (7 up, 2 down), so this is a description of this
  decade, not a fitted forecasting model.
- cumulative / era lens (v4): yearly rows cumulated from 2015
  (cumulative payout vs cumulative earnings and the cumulative payout
  ratio) and grouped into eras (2015-2019 pre-pandemic, 2020-2022
  shock and rebound, 2023-2024 late, plus the full period). The annual
  cuts show a mix that swings year to year; cumulation and era
  aggregation test whether that swing survives averaging -- it mostly
  does not: the era buyback share stays within about a point of 59-60%
  even though the annual share ranges over 12 points.
- retention lens (v5): the complement of the payout ratio -- operating
  earnings minus total payout, per year and cumulated, plus the same
  pooling by era. A payout ratio above 100% means the index paid out
  more than it earned that year; retention makes that concrete in
  dollars and shows when the cumulative balance turned. Dividends
  alone never took more than 47.4% of earnings in any year, so every
  over-payout year is arithmetically a buyback story.
- drawdown / recovery lens (v6): each channel's distance from its own
  prior peak, per year, plus every below-peak episode (peak, trough,
  depth, recovery year). Volatility (v1) counts year-to-year wiggle;
  drawdown counts how far a channel actually fell from where it had
  been and how long it took to get back. Buybacks spent 5 of the 9
  years after 2015 below a prior peak across 3 episodes, deepest
  -35.5% from the 2018 peak to the 2020 trough -- deeper than the
  -21.9% earnings drawdown in the same episode. Dividends had one
  episode, -0.5% in 2020, recovered the next year.
- rolling-window lens (v7): every trailing 3-year window pooled the
  same dollar-weighted way as the eras (v4). Eras are fixed blocks
  chosen around the shocks; rolling windows slide one year at a time,
  so they show whether the era stability is an artifact of where the
  block boundaries were drawn, and they date the payout-ratio decline
  continuously instead of in three steps. Each window also carries
  its pooled retention ratio, tying the v5 complement into the same
  smoothed view.
- incremental lens (v8): year-to-year changes instead of levels --
  the delta in each channel against the delta in operating earnings,
  plus the incremental payout ratio (delta total payout / delta
  earnings) and the buyback share of the incremental payout. Levels
  say buybacks are about 60% of payout; changes say where the action
  is: pooled over the 7 earnings-up years buybacks took 73.3% of the
  added payout (incremental payout ratio 49.9%), while pooled over
  the 2 earnings-down years dividends actually rose $51B, so buybacks
  absorbed 143.6% of the net payout cut. Single-year shares of a
  near-zero net change blow up arithmetically (2017: -304%), so the
  pooled summary is the read; the annual rows show the raw deltas.
- rolling-volatility lens (v9): the v1 volatility figure is one
  number per channel for the whole decade (buybacks 32.8 pts vs
  dividends 3.1). Rolling it -- the sample stdev of each channel's
  year-over-year growth inside every trailing 3-growth-year window --
  dates the flex: buyback volatility peaked at 52.1 pts in the
  2019-2021 window (the 2020 cut and the 2021 rebound inside one
  window) and fell to 16.2 pts in 2022-2024, its calmest window,
  while dividend volatility stayed between 1.6 and 5.5 pts in every
  window. The buyback-to-dividend volatility ratio never dropped
  below 5.2x, so the flex gap narrowed late but never closed.
"""

import csv
import os
import statistics
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# S&P Dow Jones Indices S&P 500 buyback reports ($ billions, calendar year).
# Sources and original press-release dates in SOURCES.md.
# ---------------------------------------------------------------------------
PAYOUT = [
    # year, dividends, buybacks, operating earnings
    (2015, 382.32, 572.16, 885.38),
    (2016, 397.21, 536.38, 919.85),
    (2017, 419.77, 519.40, 1066.00),
    (2018, 456.31, 806.41, 1281.66),
    (2019, 485.48, 728.74, 1304.76),
    (2020, 483.18, 519.76, 1019.04),
    (2021, 511.23, 881.72, 1762.75),
    (2022, 564.57, 922.68, 1656.66),
    (2023, 588.23, 795.16, 1787.36),
    (2024, 629.62, 942.55, 1966.53),
]


def build_rows(payout=PAYOUT):
    """One derived row per year (the original results.csv schema)."""
    rows = []
    for year, div, buy, op in payout:
        total = div + buy
        rows.append({
            "year": year,
            "dividends_$B": round(div, 2),
            "buybacks_$B": round(buy, 2),
            "total_payout_$B": round(total, 2),
            "buyback_share_pct": round(buy / total * 100, 1),
            "dividend_share_pct": round(div / total * 100, 1),
            "payout_ratio_op_earnings_pct": round(total / op * 100, 1),
            "buybacks_vs_op_pct": round(buy / op * 100, 1),
            "dividends_vs_op_pct": round(div / op * 100, 1),
            "buyback_to_dividend_ratio": round(buy / div, 2),
            "_op_earnings_$B": round(op, 2),
        })
    return rows


def public_rows(rows):
    """Rows without the private earnings helper column (results.csv)."""
    return [{k: v for k, v in r.items() if not k.startswith("_")}
            for r in rows]


def build_growth(rows):
    """Year-over-year growth per channel plus operating earnings.

    The first year has no predecessor, so growth starts in 2016.
    ``buyback_minus_dividend_gap_pts`` is the flex gap in a year:
    positive when buybacks outgrew dividends, negative when they were
    cut (or grew less) -- the signature of the flexible channel.
    """
    out = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        div_g = (cur["dividends_$B"] / prev["dividends_$B"] - 1) * 100
        buy_g = (cur["buybacks_$B"] / prev["buybacks_$B"] - 1) * 100
        earn_g = (cur["_op_earnings_$B"] / prev["_op_earnings_$B"] - 1) * 100
        out.append({
            "year": cur["year"],
            "dividend_growth_pct": round(div_g, 1),
            "buyback_growth_pct": round(buy_g, 1),
            "buyback_minus_dividend_gap_pts": round(buy_g - div_g, 1),
            "operating_earnings_growth_pct": round(earn_g, 1),
            "total_payout_growth_pct": round(
                (cur["total_payout_$B"] / prev["total_payout_$B"] - 1) * 100, 1),
        })
    return out


def build_counterfactual(rows):
    """Dividend-smooth counterfactual buybacks.

    Anchor: 2015 counterfactual = actual 2015 buybacks. Each later year
    the counterfactual grows at that year's dividend growth rate, so it
    is exactly the path buybacks would have taken with dividend-like
    smoothness and (by construction, up to rounding) the same endpoint
    growth. Annual and cumulative excess measure timing only.
    """
    out = []
    cf = rows[0]["buybacks_$B"]
    cum = 0.0
    for i, r in enumerate(rows):
        if i > 0:
            div_g = r["dividends_$B"] / rows[i - 1]["dividends_$B"]
            cf = cf * div_g
        excess = r["buybacks_$B"] - cf
        cum += excess
        out.append({
            "year": r["year"],
            "actual_buybacks_$B": r["buybacks_$B"],
            "counterfactual_buybacks_$B": round(cf, 2),
            "annual_excess_$B": round(excess, 2),
            "cumulative_excess_$B": round(cum, 2),
        })
    return out


def _raw_growth(rows, key):
    """Unrounded year-over-year growth (%) for a row field, 2016 on."""
    return [(rows[i][key] / rows[i - 1][key] - 1) * 100
            for i in range(1, len(rows))]


def build_responsiveness(rows):
    """How strongly each payout channel's growth tracks earnings growth.

    Beta is the OLS slope of channel growth on operating-earnings
    growth (both unrounded): a beta near 1 means the channel moves
    roughly point-for-point with earnings, near 0 means it grows on
    its own schedule regardless. The up/down split is the same point
    without any regression: average channel growth in the years
    earnings rose vs the years they fell.
    """
    earn = _raw_growth(rows, "_op_earnings_$B")
    channels = [
        ("dividends", "dividends_$B"),
        ("buybacks", "buybacks_$B"),
        ("total_payout", "total_payout_$B"),
    ]
    out = []
    mean_e = statistics.mean(earn)
    var_e = sum((e - mean_e) ** 2 for e in earn)
    for name, key in channels:
        growth = _raw_growth(rows, key)
        mean_g = statistics.mean(growth)
        cov = sum((e - mean_e) * (g - mean_g) for e, g in zip(earn, growth))
        var_g = sum((g - mean_g) ** 2 for g in growth)
        if var_e == 0 or var_g == 0:
            corr, beta = None, None
        else:
            corr = round(cov / (var_e * var_g) ** 0.5, 2)
            beta = round(cov / var_e, 2)
        up = [g for e, g in zip(earn, growth) if e > 0]
        down = [g for e, g in zip(earn, growth) if e < 0]
        out.append({
            "channel": name,
            "correlation_with_earnings_growth": corr,
            "beta_to_earnings_growth": beta,
            "avg_growth_earnings_up_pct": (
                round(statistics.mean(up), 1) if up else None),
            "avg_growth_earnings_down_pct": (
                round(statistics.mean(down), 1) if down else None),
            "earnings_up_years": len(up),
            "earnings_down_years": len(down),
        })
    return out


def build_cumulative(rows):
    """Running totals from the first year: payout vs earnings.

    The cumulative payout ratio is the decade-to-date version of the
    annual payout ratio in results.csv: total payout cumulated from
    2015 divided by operating earnings cumulated over the same span.
    Cumulation smooths the annual bounce (77-108%) into the question
    of whether the decade as a whole paid out more than it earned.
    """
    out = []
    cum_div = cum_buy = cum_earn = 0.0
    for r in rows:
        cum_div += r["dividends_$B"]
        cum_buy += r["buybacks_$B"]
        cum_earn += r["_op_earnings_$B"]
        cum_total = cum_div + cum_buy
        out.append({
            "year": r["year"],
            "cumulative_dividends_$B": round(cum_div, 2),
            "cumulative_buybacks_$B": round(cum_buy, 2),
            "cumulative_total_payout_$B": round(cum_total, 2),
            "cumulative_operating_earnings_$B": round(cum_earn, 2),
            "cumulative_payout_ratio_pct": round(cum_total / cum_earn * 100, 1),
            "cumulative_buyback_share_pct": round(cum_buy / cum_total * 100, 1),
        })
    return out


# Era boundaries follow the shocks in the series, not round numbers:
# the pre-pandemic run, the 2020 earnings/payout shock plus the 2021-
# 2022 rebound, and the two late years after the rebound faded.
ERAS = [
    ("2015-2019_pre_pandemic", 2015, 2019),
    ("2020-2022_shock_and_rebound", 2020, 2022),
    ("2023-2024_late", 2023, 2024),
    ("2015-2024_full_period", 2015, 2024),
]


def build_eras(rows, eras=ERAS):
    """Era totals: payout mix and payout ratio with the years pooled.

    Pooling is the point: an era's buyback share is total era buybacks
    over total era payout (a dollar-weighted mix), not the average of
    the annual shares, so big-payout years count for more -- the same
    way the decade total in v1 is computed.
    """
    out = []
    for name, start, end in eras:
        sel = [r for r in rows if start <= r["year"] <= end]
        div = sum(r["dividends_$B"] for r in sel)
        buy = sum(r["buybacks_$B"] for r in sel)
        earn = sum(r["_op_earnings_$B"] for r in sel)
        total = div + buy
        out.append({
            "era": name,
            "years": len(sel),
            "dividends_$B": round(div, 2),
            "buybacks_$B": round(buy, 2),
            "total_payout_$B": round(total, 2),
            "operating_earnings_$B": round(earn, 2),
            "buyback_share_pct": round(buy / total * 100, 1),
            "payout_ratio_op_earnings_pct": round(total / earn * 100, 1),
            "avg_annual_payout_$B": round(total / len(sel), 2),
        })
    return out


def build_retention(rows):
    """Retained operating earnings: what was left after total payout.

    retained = operating earnings - total payout, so the retention
    ratio is exactly 100 minus the payout ratio in results.csv. A
    negative year is an over-payout year: the index returned more
    than it earned, funded from prior retention or the balance sheet.
    The cumulative column is the running retained balance from 2015.
    """
    out = []
    cum = 0.0
    for r in rows:
        earn = r["_op_earnings_$B"]
        retained = earn - r["total_payout_$B"]
        cum += retained
        out.append({
            "year": r["year"],
            "operating_earnings_$B": round(earn, 2),
            "total_payout_$B": r["total_payout_$B"],
            "retained_$B": round(retained, 2),
            "retention_ratio_pct": round(retained / earn * 100, 1),
            "cumulative_retained_$B": round(cum, 2),
            "over_payout": "yes" if retained < 0 else "no",
        })
    return out


def build_retention_eras(rows, eras=ERAS):
    """Era-pooled retention: era earnings minus era payout.

    Pooling is dollar-weighted, as in build_eras: an era's retention
    ratio is its pooled retained dollars over its pooled earnings,
    not the average of the annual ratios.
    """
    by_year = {r["year"]: r for r in build_retention(rows)}
    out = []
    for name, start, end in eras:
        sel = [by_year[y] for y in sorted(by_year) if start <= y <= end]
        earn = sum(s["operating_earnings_$B"] for s in sel)
        retained = sum(s["retained_$B"] for s in sel)
        out.append({
            "era": name,
            "years": len(sel),
            "operating_earnings_$B": round(earn, 2),
            "retained_$B": round(retained, 2),
            "retention_ratio_pct": round(retained / earn * 100, 1),
            "over_payout_years": sum(
                1 for s in sel if s["over_payout"] == "yes"),
        })
    return out


DRAWDOWN_CHANNELS = [
    ("dividends", "dividends_$B"),
    ("buybacks", "buybacks_$B"),
    ("total_payout", "total_payout_$B"),
    ("operating_earnings", "_op_earnings_$B"),
]


def build_drawdowns(rows):
    """Distance from prior peak, per channel and year (v6).

    A drawdown of 0.0 means the year set a new peak for that channel;
    -35.5 means the year sat 35.5% below the highest earlier value.
    Peaks are running (2015 on) and include the year itself.
    """
    peaks = {name: None for name, _ in DRAWDOWN_CHANNELS}
    out = []
    for r in rows:
        rec = {"year": r["year"]}
        for name, key in DRAWDOWN_CHANNELS:
            v = r[key]
            if peaks[name] is None or v >= peaks[name]:
                peaks[name] = v
            rec[f"{name}_drawdown_pct"] = round(
                (v / peaks[name] - 1) * 100, 1)
        rec["buybacks_below_peak"] = (
            "yes" if rec["buybacks_drawdown_pct"] < 0 else "no")
        rec["dividends_below_peak"] = (
            "yes" if rec["dividends_drawdown_pct"] < 0 else "no")
        out.append(rec)
    return out


def build_episodes(rows):
    """Below-peak episodes per channel (v6).

    An episode opens in the first year a channel falls below its
    running peak and closes in the first later year it reaches or
    exceeds that peak (the recovery year). The trough is the lowest
    value inside the episode; years_to_recovery is measured from the
    peak year, so a 2018 peak recovered in 2021 took 3 years.
    """
    out = []
    for name, key in DRAWDOWN_CHANNELS:
        peak_year = rows[0]["year"]
        peak_val = rows[0][key]
        ep = None
        for r in rows[1:]:
            v = r[key]
            if ep is None:
                if v >= peak_val:
                    peak_year, peak_val = r["year"], v
                else:
                    ep = {"channel": name, "peak_year": peak_year,
                          "peak_value_$B": round(peak_val, 2),
                          "trough_year": r["year"],
                          "trough_value_$B": round(v, 2),
                          "years_below_peak": 1}
            elif v >= peak_val:
                depth = (ep["trough_value_$B"] / ep["peak_value_$B"]
                         - 1) * 100
                out.append({**ep,
                            "max_drawdown_pct": round(depth, 1),
                            "recovery_year": r["year"],
                            "years_to_recovery": r["year"] - peak_year})
                peak_year, peak_val = r["year"], v
                ep = None
            else:
                ep["years_below_peak"] += 1
                if v < ep["trough_value_$B"]:
                    ep["trough_year"] = r["year"]
                    ep["trough_value_$B"] = round(v, 2)
        if ep is not None:  # unrecovered at the end of the sample
            depth = (ep["trough_value_$B"] / ep["peak_value_$B"]
                     - 1) * 100
            out.append({**ep, "max_drawdown_pct": round(depth, 1),
                        "recovery_year": None,
                        "years_to_recovery": None})
    return out


def build_drawdown_summary(rows):
    """Per-channel drawdown summary (v6): episodes, depth, time below peak."""
    dd = build_drawdowns(rows)
    eps = build_episodes(rows)
    out = []
    for name, _ in DRAWDOWN_CHANNELS:
        col = [d[f"{name}_drawdown_pct"] for d in dd]
        chan_eps = [e for e in eps if e["channel"] == name]
        worst = min(col)
        out.append({
            "channel": name,
            "episodes": len(chan_eps),
            "max_drawdown_pct": worst,
            "worst_trough_year": dd[col.index(worst)]["year"],
            "years_below_peak": sum(1 for c in col if c < 0),
            "years_at_or_above_peak": sum(1 for c in col if c == 0),
        })
    return out


ROLLING_WINDOW = 3


def build_rolling(rows, window=ROLLING_WINDOW):
    """Trailing-window pooled payout mix, payout ratio, retention (v7).

    Each row pools the ``window`` years ending in that year, dollar-
    weighted exactly as in build_eras: the window buyback share is
    window buybacks over window payout, not the average of the annual
    shares. The first ``window - 1`` years have no full window and are
    omitted, so the series starts in 2017 for the default 3 years.
    Retention is pooled earnings minus pooled payout over pooled
    earnings -- the window version of the v5 complement.
    """
    out = []
    for end in range(window - 1, len(rows)):
        sel = rows[end - window + 1:end + 1]
        div = sum(r["dividends_$B"] for r in sel)
        buy = sum(r["buybacks_$B"] for r in sel)
        earn = sum(r["_op_earnings_$B"] for r in sel)
        total = div + buy
        out.append({
            "window": f"{sel[0]['year']}-{sel[-1]['year']}",
            "end_year": sel[-1]["year"],
            "years": len(sel),
            "dividends_$B": round(div, 2),
            "buybacks_$B": round(buy, 2),
            "total_payout_$B": round(total, 2),
            "operating_earnings_$B": round(earn, 2),
            "buyback_share_pct": round(buy / total * 100, 1),
            "payout_ratio_op_earnings_pct": round(total / earn * 100, 1),
            "retention_ratio_pct": round((earn - total) / earn * 100, 1),
            "avg_annual_payout_$B": round(total / len(sel), 2),
        })
    return out


def build_incremental(rows):
    """Year-to-year changes per channel vs the change in earnings (v8).

    The first year has no predecessor, so rows start in 2016. The
    incremental payout ratio is delta total payout over delta
    operating earnings: above 100 means payout rose by more than
    earnings did that year (2018: 150.0), negative means payout moved
    against earnings (2019 and 2023 payout fell while earnings rose).
    It is None when earnings did not change. The buyback share of
    the incremental payout is delta buybacks over delta total payout
    and is None when total payout did not change; it can sit outside
    0-100 whenever the two channels move in opposite directions,
    which is exactly the flex signature.
    """
    out = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        d_div = cur["dividends_$B"] - prev["dividends_$B"]
        d_buy = cur["buybacks_$B"] - prev["buybacks_$B"]
        d_total = d_div + d_buy
        d_earn = cur["_op_earnings_$B"] - prev["_op_earnings_$B"]
        out.append({
            "year": cur["year"],
            "delta_dividends_$B": round(d_div, 2),
            "delta_buybacks_$B": round(d_buy, 2),
            "delta_total_payout_$B": round(d_total, 2),
            "delta_operating_earnings_$B": round(d_earn, 2),
            "incremental_payout_ratio_pct": (
                round(d_total / d_earn * 100, 1) if d_earn != 0 else None),
            "buyback_share_of_incremental_payout_pct": (
                round(d_buy / d_total * 100, 1) if d_total != 0 else None),
            "earnings_direction": "up" if d_earn > 0 else "down",
        })
    return out


def build_incremental_summary(rows):
    """Pooled incremental cut: earnings-up years vs down years (v8).

    Pooling sums the deltas before dividing, so the ratios are
    dollar-weighted and the near-zero single-year denominators wash
    out. In the down years dividends pooled positive (+$51B: the
    2022 rise outweighs the small 2020 cut), so the buyback share of
    the pooled net cut exceeds 100% -- buybacks absorbed the whole
    cut and the dividend increase on top.
    """
    inc = build_incremental(rows)
    groups = [
        ("earnings_up_years", [r for r in inc
                               if r["earnings_direction"] == "up"]),
        ("earnings_down_years", [r for r in inc
                                 if r["earnings_direction"] == "down"]),
        ("all_years", inc),
    ]
    out = []
    for name, sel in groups:
        d_div = sum(r["delta_dividends_$B"] for r in sel)
        d_buy = sum(r["delta_buybacks_$B"] for r in sel)
        d_total = sum(r["delta_total_payout_$B"] for r in sel)
        d_earn = sum(r["delta_operating_earnings_$B"] for r in sel)
        out.append({
            "group": name,
            "years": len(sel),
            "delta_dividends_$B": round(d_div, 2),
            "delta_buybacks_$B": round(d_buy, 2),
            "delta_total_payout_$B": round(d_total, 2),
            "delta_operating_earnings_$B": round(d_earn, 2),
            "incremental_payout_ratio_pct": (
                round(d_total / d_earn * 100, 1) if d_earn != 0 else None),
            "buyback_share_of_incremental_payout_pct": (
                round(d_buy / d_total * 100, 1) if d_total != 0 else None),
        })
    return out


VOLATILITY_WINDOW = 3


def build_rolling_volatility(rows, window=VOLATILITY_WINDOW):
    """Trailing-window growth volatility per channel (v9).

    Volatility here is the sample stdev of the unrounded year-over-
    year growth rates inside each trailing window of ``window``
    growth years, so the first window is 2016-2018 and the series
    has 7 windows for the default 3 years. The v1 figure is the same
    stdev over all 9 growth years; rolling it shows WHEN the buyback
    flex was largest instead of averaging the calm and shock years
    together. The ratio is buyback volatility over dividend
    volatility in the same window (None if dividend volatility is 0).
    """
    series = [
        ("dividends", "dividends_$B"),
        ("buybacks", "buybacks_$B"),
        ("operating_earnings", "_op_earnings_$B"),
    ]
    growth = {name: _raw_growth(rows, key) for name, key in series}
    growth_years = [r["year"] for r in rows[1:]]
    out = []
    for end in range(window - 1, len(growth_years)):
        sel_years = growth_years[end - window + 1:end + 1]
        rec = {
            "window": f"{sel_years[0]}-{sel_years[-1]}",
            "end_year": sel_years[-1],
            "growth_years": len(sel_years),
        }
        for name, _ in series:
            rec[f"{name}_growth_volatility_pts"] = round(
                statistics.stdev(growth[name][end - window + 1:end + 1]), 1)
        div_vol = rec["dividends_growth_volatility_pts"]
        buy_vol = rec["buybacks_growth_volatility_pts"]
        rec["buyback_to_dividend_volatility_ratio"] = (
            round(buy_vol / div_vol, 1) if div_vol != 0 else None)
        rec["buyback_minus_dividend_volatility_pts"] = round(
            buy_vol - div_vol, 1)
        out.append(rec)
    return out


def fred_sp500_check():
    """Lightweight sanity check that FRED is reachable and returns S&P 500
    data (daily close, series SP500). This is context only -- the payout
    numbers above come from the S&P DJI reports, not FRED. Returns the
    latest observation string or None if unreachable."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2015-01-01&coed=2024-12-31"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            rows = resp.read().decode(errors="replace").strip().splitlines()
        dates = [r.split(",")[0] for r in rows[1:] if r]
        return rows[0], dates[0], dates[-1], len(dates)
    except Exception as exc:  # FRED unreachable -- analysis stands on its own
        print(f"  FRED check skipped (unreachable): {exc}")
        return None


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    print("S&P DJI report values (calendar years, $B):")
    rows = build_rows()
    growth = build_growth(rows)
    counter = build_counterfactual(rows)
    response = build_responsiveness(rows)
    cumulative = build_cumulative(rows)
    eras = build_eras(rows)
    retention = build_retention(rows)
    retention_eras = build_retention_eras(rows)
    drawdowns = build_drawdowns(rows)
    episodes = build_episodes(rows)
    dd_summary = build_drawdown_summary(rows)
    rolling = build_rolling(rows)
    incremental = build_incremental(rows)
    incremental_summary = build_incremental_summary(rows)
    rolling_volatility = build_rolling_volatility(rows)

    div_g = [g["dividend_growth_pct"] for g in growth]
    buy_g = [g["buyback_growth_pct"] for g in growth]
    # Volatility/CAGR on unrounded growth, as in v1.
    div_g_raw = [(rows[i]["dividends_$B"] / rows[i - 1]["dividends_$B"] - 1) * 100
                 for i in range(1, len(rows))]
    buy_g_raw = [(rows[i]["buybacks_$B"] / rows[i - 1]["buybacks_$B"] - 1) * 100
                 for i in range(1, len(rows))]
    div_vol = statistics.stdev(div_g_raw)
    buy_vol = statistics.stdev(buy_g_raw)
    n = len(rows)
    div_cagr = (rows[-1]["dividends_$B"] / rows[0]["dividends_$B"]) ** (1 / (n - 1)) - 1
    buy_cagr = (rows[-1]["buybacks_$B"] / rows[0]["buybacks_$B"]) ** (1 / (n - 1)) - 1
    total_buy = sum(r["buybacks_$B"] for r in rows)
    total_div = sum(r["dividends_$B"] for r in rows)
    total_all = total_buy + total_div
    total_cf = sum(c["counterfactual_buybacks_$B"] for c in counter)

    _write_csv(os.path.join(HERE, "results.csv"), public_rows(rows))
    _write_csv(os.path.join(HERE, "growth.csv"), growth)
    _write_csv(os.path.join(HERE, "counterfactual.csv"), counter)
    _write_csv(os.path.join(HERE, "responsiveness.csv"), response)
    _write_csv(os.path.join(HERE, "cumulative.csv"), cumulative)
    _write_csv(os.path.join(HERE, "eras.csv"), eras)
    _write_csv(os.path.join(HERE, "retention.csv"), retention)
    _write_csv(os.path.join(HERE, "retention_eras.csv"), retention_eras)
    _write_csv(os.path.join(HERE, "drawdowns.csv"), drawdowns)
    _write_csv(os.path.join(HERE, "episodes.csv"), episodes)
    _write_csv(os.path.join(HERE, "drawdown_summary.csv"), dd_summary)
    _write_csv(os.path.join(HERE, "rolling.csv"), rolling)
    _write_csv(os.path.join(HERE, "incremental.csv"), incremental)
    _write_csv(os.path.join(HERE, "incremental_summary.csv"),
               incremental_summary)
    _write_csv(os.path.join(HERE, "rolling_volatility.csv"),
               rolling_volatility)

    # Chart 1: stacked payout mix over time (unchanged from v1).
    years = [r["year"] for r in rows]
    divs = [r["dividends_$B"] for r in rows]
    buys = [r["buybacks_$B"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.bar(years, divs, label="Dividends", color="#1f77b4")
    ax1.bar(years, buys, bottom=divs, label="Buybacks", color="#ff7f0e")
    ax1.set_ylabel("$ billions")
    ax1.set_title("S&P 500 shareholder payouts, 2015-2024 (S&P DJI)")
    ax1.legend()
    for y, t in zip(years, [r["total_payout_$B"] for r in rows]):
        ax1.text(y, t + 18, f"${t:,.0f}B", ha="center", fontsize=7)
    buy_share = [r["buyback_share_pct"] for r in rows]
    ax2.plot(years, buy_share, marker="o", color="#ff7f0e")
    ax2.axhline(60, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Buybacks as % of total payout")
    ax2.set_xlabel("Calendar year")
    ax2.set_xticks(years)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results.png"), dpi=150)
    plt.close(fig)

    # Chart 2: actual vs dividend-smooth counterfactual buybacks, and
    # the cumulative timing gap underneath.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(years, buys, marker="o", color="#ff7f0e", label="Actual buybacks")
    ax1.plot(years, [c["counterfactual_buybacks_$B"] for c in counter],
             marker="s", color="#1f77b4", label="Dividend-smooth counterfactual")
    ax1.set_ylabel("$ billions")
    ax1.set_title("Buybacks vs a dividend-smooth path, 2015-2024")
    ax1.legend()
    cum = [c["cumulative_excess_$B"] for c in counter]
    ax2.bar(years, cum, color="#7f7f7f")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Cumulative excess, $B")
    ax2.set_xlabel("Calendar year")
    ax2.set_xticks(years)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "counterfactual.png"), dpi=150)
    plt.close(fig)

    # Chart 3: each channel's growth against earnings growth (the v3
    # responsiveness cut). Buybacks scatter along the earnings axis;
    # dividends sit in a flat band whatever earnings do.
    fig, ax = plt.subplots(figsize=(10, 6))
    earn_g = [g["operating_earnings_growth_pct"] for g in growth]
    ax.scatter(earn_g, [g["buyback_growth_pct"] for g in growth],
               color="#ff7f0e", s=70, label="Buybacks")
    ax.scatter(earn_g, [g["dividend_growth_pct"] for g in growth],
               color="#1f77b4", s=70, label="Dividends")
    for g in growth:
        ax.annotate(str(g["year"]), (g["operating_earnings_growth_pct"],
                                     g["buyback_growth_pct"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Operating earnings growth, %")
    ax.set_ylabel("Payout channel growth, %")
    ax.set_title("Payout growth vs earnings growth, 2016-2024")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "responsiveness.png"), dpi=150)
    plt.close(fig)

    # Chart 4: cumulative payout vs cumulative earnings, and the
    # cumulative payout ratio settling as the decade cumulates (v4).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(years, [c["cumulative_total_payout_$B"] for c in cumulative],
             marker="o", color="#333333", label="Cumulative total payout")
    ax1.plot(years,
             [c["cumulative_operating_earnings_$B"] for c in cumulative],
             marker="s", color="#2ca02c",
             label="Cumulative operating earnings")
    ax1.set_ylabel("$ billions")
    ax1.set_title("Cumulative payout vs cumulative earnings, 2015-2024")
    ax1.legend()
    ax2.plot(years, [c["cumulative_payout_ratio_pct"] for c in cumulative],
             marker="o", color="#333333")
    ax2.axhline(100, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Cumulative payout ratio, %")
    ax2.set_xlabel("Calendar year")
    ax2.set_xticks(years)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "cumulative.png"), dpi=150)
    plt.close(fig)

    # Chart 5: annual retained earnings (red when the year paid out
    # more than it earned) and the cumulative retained balance (v5).
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    retained = [r["retained_$B"] for r in retention]
    ax1.bar(years, retained,
            color=["#d62728" if v < 0 else "#2ca02c" for v in retained])
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("Retained, $ billions")
    ax1.set_title("Operating earnings retained after payout, 2015-2024")
    ax2.plot(years, [r["cumulative_retained_$B"] for r in retention],
             marker="o", color="#333333")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Cumulative retained, $B")
    ax2.set_xlabel("Calendar year")
    ax2.set_xticks(years)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "retention.png"), dpi=150)
    plt.close(fig)

    # Chart 6: distance from prior peak per channel (v6). Dividends hug
    # zero; buybacks plunge in 2020 and dip in two other episodes.
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, color in [("dividends", "#1f77b4"), ("buybacks", "#ff7f0e"),
                        ("total_payout", "#333333"),
                        ("operating_earnings", "#2ca02c")]:
        ax.plot(years, [d[f"{name}_drawdown_pct"] for d in drawdowns],
                marker="o", color=color, label=name.replace("_", " "))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Drawdown from prior peak, %")
    ax.set_xlabel("Calendar year")
    ax.set_xticks(years)
    ax.set_title("Payout and earnings drawdowns from prior peak, 2015-2024")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "drawdowns.png"), dpi=150)
    plt.close(fig)

    # Chart 7: trailing 3-year pooled buyback share and payout ratio
    # (v7). Both series move in a far narrower band than the annual
    # series in results.csv, and the payout ratio falls steadily.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    roll_years = [r["end_year"] for r in rolling]
    ax1.plot(roll_years, [r["buyback_share_pct"] for r in rolling],
             marker="o", color="#ff7f0e")
    ax1.axhline(59.5, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_ylabel("Buyback share of payout, % (3-yr pooled)")
    ax1.set_title("Trailing 3-year payout mix and payout ratio, 2017-2024")
    ax2.plot(roll_years,
             [r["payout_ratio_op_earnings_pct"] for r in rolling],
             marker="o", color="#333333", label="Payout ratio")
    ax2.plot(roll_years, [r["retention_ratio_pct"] for r in rolling],
             marker="s", color="#2ca02c", label="Retention ratio")
    ax2.set_ylabel("% of operating earnings (3-yr pooled)")
    ax2.set_xlabel("Window end year")
    ax2.set_xticks(roll_years)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "rolling.png"), dpi=150)
    plt.close(fig)

    # Chart 8: year-to-year changes per channel against the change in
    # earnings (v8). Dividends' bars stay small and mostly positive;
    # buybacks swing both ways and dwarf the earnings change in 2018.
    inc_years = [r["year"] for r in incremental]
    width = 0.38
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.bar([y - width / 2 for y in inc_years],
            [r["delta_dividends_$B"] for r in incremental], width=width,
            color="#1f77b4", label="Dividends change")
    ax1.bar([y + width / 2 for y in inc_years],
            [r["delta_buybacks_$B"] for r in incremental], width=width,
            color="#ff7f0e", label="Buybacks change")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("Change vs prior year, $ billions")
    ax1.set_title("Incremental payout: where each year's change came "
                  "from, 2016-2024")
    ax1.legend()
    d_earn = [r["delta_operating_earnings_$B"] for r in incremental]
    ax2.bar(inc_years, d_earn,
            color=["#d62728" if v < 0 else "#2ca02c" for v in d_earn])
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Earnings change, $B")
    ax2.set_xlabel("Calendar year")
    ax2.set_xticks(inc_years)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "incremental.png"), dpi=150)
    plt.close(fig)

    # Chart 9: trailing 3-growth-year volatility per channel (v9).
    # Buyback volatility towers over dividends in every window, peaks
    # in the window holding both the 2020 cut and the 2021 rebound,
    # then falls to its lowest in the final window.
    fig, ax = plt.subplots(figsize=(10, 6))
    rv_years = [r["end_year"] for r in rolling_volatility]
    ax.plot(rv_years,
            [r["buybacks_growth_volatility_pts"] for r in rolling_volatility],
            marker="o", color="#ff7f0e", label="Buybacks")
    ax.plot(rv_years,
            [r["operating_earnings_growth_volatility_pts"]
             for r in rolling_volatility],
            marker="s", color="#2ca02c", label="Operating earnings")
    ax.plot(rv_years,
            [r["dividends_growth_volatility_pts"] for r in rolling_volatility],
            marker="^", color="#1f77b4", label="Dividends")
    ax.set_ylabel("Growth volatility, pts (3 growth-yr stdev)")
    ax.set_xlabel("Window end year")
    ax.set_xticks(rv_years)
    ax.set_title("Rolling growth volatility by channel, 2018-2024 windows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "rolling_volatility.png"), dpi=150)
    plt.close(fig)

    print("\nHeadline numbers:")
    print(f"  Total payout 2024: ${rows[-1]['total_payout_$B']:,.1f}B "
          f"(record; dividends ${rows[-1]['dividends_$B']:,.1f}B, "
          f"buybacks ${rows[-1]['buybacks_$B']:,.1f}B)")
    print(f"  Buyback share: {rows[0]['buyback_share_pct']}% in 2015 -> "
          f"{rows[-1]['buyback_share_pct']}% in 2024 "
          f"(10-yr total: ${total_buy:,.0f}B of ${total_all:,.0f}B = "
          f"{total_buy / total_all * 100:.1f}%)")
    print(f"  10-yr CAGR: dividends {div_cagr * 100:.1f}%, "
          f"buybacks {buy_cagr * 100:.1f}%")
    print(f"  Growth volatility (YoY stdev): buybacks {buy_vol:.1f} pts vs "
          f"dividends {div_vol:.1f} pts")
    print(f"  2018 spike: buybacks {buy_g_raw[2]:+.1f}% after the TCJA vs "
          f"dividends {div_g_raw[2]:+.1f}%")
    print(f"  2020 cut: buybacks {buy_g_raw[4]:+.1f}% vs dividends {div_g_raw[4]:+.1f}%")
    peak = max(rows, key=lambda r: r["payout_ratio_op_earnings_pct"])
    print(f"  Payout ratio vs operating earnings: "
          f"{rows[0]['payout_ratio_op_earnings_pct']}% (2015) -> "
          f"{rows[-1]['payout_ratio_op_earnings_pct']}% (2024), "
          f"highest at {peak['payout_ratio_op_earnings_pct']:.1f}% "
          f"in {peak['year']}; 2020 stayed at 98.4% only because "
          f"earnings fell as fast as payouts")
    worst = min(counter, key=lambda c: c["cumulative_excess_$B"])
    print(f"  Counterfactual: 2024 smooth-path buybacks "
          f"${counter[-1]['counterfactual_buybacks_$B']:,.2f}B vs actual "
          f"${counter[-1]['actual_buybacks_$B']:,.2f}B; decade total "
          f"${total_cf:,.0f}B smooth vs ${total_buy:,.0f}B actual "
          f"({total_buy - total_cf:+,.0f}B); deepest cumulative timing "
          f"gap ${worst['cumulative_excess_$B']:,.2f}B at end-{worst['year']}")
    resp = {r["channel"]: r for r in response}
    print(f"  Earnings responsiveness: buyback growth beta "
          f"{resp['buybacks']['beta_to_earnings_growth']:.2f} / correlation "
          f"{resp['buybacks']['correlation_with_earnings_growth']:.2f} vs "
          f"dividends beta {resp['dividends']['beta_to_earnings_growth']:.2f} "
          f"/ correlation "
          f"{resp['dividends']['correlation_with_earnings_growth']:.2f}; "
          f"in the {resp['buybacks']['earnings_down_years']} earnings-down "
          f"years buybacks averaged "
          f"{resp['buybacks']['avg_growth_earnings_down_pct']:+.1f}% while "
          f"dividends averaged "
          f"{resp['dividends']['avg_growth_earnings_down_pct']:+.1f}%")
    era_by_name = {e["era"]: e for e in eras}
    era_shares = [era_by_name[n]["buyback_share_pct"] for n, _, _ in ERAS[:3]]
    print(f"  Cumulative / eras: decade payout "
          f"${cumulative[-1]['cumulative_total_payout_$B']:,.2f}B vs "
          f"cumulative earnings "
          f"${cumulative[-1]['cumulative_operating_earnings_$B']:,.2f}B "
          f"(cumulative payout ratio "
          f"{cumulative[-1]['cumulative_payout_ratio_pct']:.1f}%, down "
          f"from {cumulative[0]['cumulative_payout_ratio_pct']:.1f}% in "
          f"2015 alone); era buyback shares "
          f"{era_shares[0]:.1f}% / {era_shares[1]:.1f}% / "
          f"{era_shares[2]:.1f}% (pre-pandemic / shock+rebound / late) "
          f"vs an annual range of "
          f"{min(r['buyback_share_pct'] for r in rows):.1f}-"
          f"{max(r['buyback_share_pct'] for r in rows):.1f}%; era payout "
          f"ratios {era_by_name[ERAS[0][0]]['payout_ratio_op_earnings_pct']:.1f}% "
          f"-> {era_by_name[ERAS[1][0]]['payout_ratio_op_earnings_pct']:.1f}% "
          f"-> {era_by_name[ERAS[2][0]]['payout_ratio_op_earnings_pct']:.1f}%")
    over = [r for r in retention if r["over_payout"] == "yes"]
    trough = min(retention, key=lambda r: r["cumulative_retained_$B"])
    first_pos = next(r for r in retention
                     if r["cumulative_retained_$B"] > 0)
    ret_era = {e["era"]: e for e in retention_eras}
    print(f"  Retention: decade retained "
          f"${retention[-1]['cumulative_retained_$B']:,.2f}B "
          f"({ret_era[ERAS[-1][0]]['retention_ratio_pct']:.1f}% of "
          f"earnings); over-payout years "
          f"{[r['year'] for r in over]} totaling "
          f"${sum(r['retained_$B'] for r in over):,.2f}B, cumulative "
          f"retained trough ${trough['cumulative_retained_$B']:,.2f}B "
          f"at end-{trough['year']}, first positive at end-"
          f"{first_pos['year']} "
          f"(${first_pos['cumulative_retained_$B']:,.2f}B); era "
          f"retention ratios "
          f"{ret_era[ERAS[0][0]]['retention_ratio_pct']:.1f}% -> "
          f"{ret_era[ERAS[1][0]]['retention_ratio_pct']:.1f}% -> "
          f"{ret_era[ERAS[2][0]]['retention_ratio_pct']:.1f}%; dividends "
          f"alone never took more than "
          f"{max(r['dividends_vs_op_pct'] for r in rows):.1f}% of "
          f"earnings in any year")
    dd_by = {s["channel"]: s for s in dd_summary}
    buy_eps = [e for e in episodes if e["channel"] == "buybacks"]
    deepest = min(buy_eps, key=lambda e: e["max_drawdown_pct"])
    print(f"  Drawdowns: buybacks had "
          f"{dd_by['buybacks']['episodes']} below-peak episodes and "
          f"spent {dd_by['buybacks']['years_below_peak']} of 9 years "
          f"after 2015 below a prior peak (deepest "
          f"{deepest['max_drawdown_pct']:.1f}% from the "
          f"{deepest['peak_year']} peak of "
          f"${deepest['peak_value_$B']:,.2f}B to "
          f"${deepest['trough_value_$B']:,.2f}B in "
          f"{deepest['trough_year']}, recovered "
          f"{deepest['recovery_year']}); dividends had "
          f"{dd_by['dividends']['episodes']} episode at "
          f"{dd_by['dividends']['max_drawdown_pct']:.1f}%, vs earnings "
          f"max drawdown "
          f"{dd_by['operating_earnings']['max_drawdown_pct']:.1f}% and "
          f"total payout {dd_by['total_payout']['max_drawdown_pct']:.1f}%")
    roll_share = [r["buyback_share_pct"] for r in rolling]
    roll_ratio = [r["payout_ratio_op_earnings_pct"] for r in rolling]
    print(f"  Rolling 3-year: buyback share stays in a "
          f"{min(roll_share):.1f}-{max(roll_share):.1f}% band across "
          f"the {len(rolling)} windows ending 2017-2024 (vs the "
          f"{min(r['buyback_share_pct'] for r in rows):.1f}-"
          f"{max(r['buyback_share_pct'] for r in rows):.1f}% annual "
          f"range), while the pooled payout ratio falls from "
          f"{roll_ratio[0]:.1f}% ({rolling[0]['window']}) to "
          f"{roll_ratio[-1]:.1f}% ({rolling[-1]['window']}), peaking at "
          f"{max(roll_ratio):.1f}% in the window ending "
          f"{rolling[roll_ratio.index(max(roll_ratio))]['end_year']}; "
          f"pooled retention rises from "
          f"{rolling[0]['retention_ratio_pct']:.1f}% to "
          f"{rolling[-1]['retention_ratio_pct']:.1f}% over the same "
          f"windows")
    inc_by = {s["group"]: s for s in incremental_summary}
    up_s, dn_s, all_s = (inc_by["earnings_up_years"],
                         inc_by["earnings_down_years"], inc_by["all_years"])
    y2018 = next(r for r in incremental if r["year"] == 2018)
    print(f"  Incremental: from 2015 to 2024 earnings rose "
          f"${all_s['delta_operating_earnings_$B']:,.2f}B and total "
          f"payout rose ${all_s['delta_total_payout_$B']:,.2f}B "
          f"(incremental payout ratio "
          f"{all_s['incremental_payout_ratio_pct']:.1f}%), with "
          f"buybacks supplying "
          f"{all_s['buyback_share_of_incremental_payout_pct']:.1f}% of "
          f"the net increase; pooled over the {up_s['years']} "
          f"earnings-up years the incremental ratio was "
          f"{up_s['incremental_payout_ratio_pct']:.1f}% and buybacks "
          f"took {up_s['buyback_share_of_incremental_payout_pct']:.1f}% "
          f"of the added payout, while over the {dn_s['years']} "
          f"earnings-down years payout fell only "
          f"${abs(dn_s['delta_total_payout_$B']):,.2f}B against a "
          f"${abs(dn_s['delta_operating_earnings_$B']):,.2f}B earnings "
          f"drop ({dn_s['incremental_payout_ratio_pct']:.1f}%) because "
          f"dividends still rose "
          f"${dn_s['delta_dividends_$B']:,.2f}B pooled, leaving buybacks "
          f"to absorb "
          f"{dn_s['buyback_share_of_incremental_payout_pct']:.1f}% of "
          f"the net cut; the extreme single year was 2018, when payout "
          f"rose ${y2018['delta_total_payout_$B']:,.2f}B on a "
          f"${y2018['delta_operating_earnings_$B']:,.2f}B earnings "
          f"gain (incremental ratio "
          f"{y2018['incremental_payout_ratio_pct']:.1f}%)")
    rv_peak = max(rolling_volatility,
                  key=lambda r: r["buybacks_growth_volatility_pts"])
    rv_last = rolling_volatility[-1]
    div_vols = [r["dividends_growth_volatility_pts"]
                for r in rolling_volatility]
    ratios = [r["buyback_to_dividend_volatility_ratio"]
              for r in rolling_volatility]
    print(f"  Rolling volatility: buyback growth volatility peaked at "
          f"{rv_peak['buybacks_growth_volatility_pts']:.1f} pts in the "
          f"{rv_peak['window']} window and fell to "
          f"{rv_last['buybacks_growth_volatility_pts']:.1f} pts in "
          f"{rv_last['window']}, its calmest window, while dividend "
          f"volatility stayed between {min(div_vols):.1f} and "
          f"{max(div_vols):.1f} pts in every window; the buyback-to-"
          f"dividend volatility ratio ranged from {min(ratios):.1f}x "
          f"to {max(ratios):.1f}x and never closed")
    print("\n  FRED context check:")
    check = fred_sp500_check()
    if check:
        print(f"  {check[0]}: {check[3]} daily observations, "
              f"{check[1]} to {check[2]} (sanity context only)")
    print("\nWrote results.csv, growth.csv, counterfactual.csv, "
          "responsiveness.csv, cumulative.csv, eras.csv, retention.csv, "
          "retention_eras.csv, drawdowns.csv, episodes.csv, "
          "drawdown_summary.csv, rolling.csv, incremental.csv, "
          "incremental_summary.csv, rolling_volatility.csv, "
          "results.png, counterfactual.png, responsiveness.png, "
          "cumulative.png, retention.png, drawdowns.png, rolling.png, "
          "incremental.png and rolling_volatility.png")


if __name__ == "__main__":
    main()
